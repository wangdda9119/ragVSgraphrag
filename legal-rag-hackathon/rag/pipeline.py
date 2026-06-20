"""
rag/pipeline.py  —  RAG팀(3명) 작업 파일
=========================================
표준 RAG: corpus 를 청크로 쪼개 임베딩 → 벡터 검색 → LLM 생성.
단일 조문 포인트 조회에 강하다. 너희에게 유리한 질문은 이런 형태:
  "부가가치세 세율은?"  → 제30조 한 곳만 찾으면 끝.

채워야 할 곳: TODO 표시.
계약(common/schema.py)과 토큰/지연 측정(common/metrics.py)은 반드시 준수.
"""
from __future__ import annotations
import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import re
import faiss
from openai import OpenAI
from rank_bm25 import BM25Okapi
from common.schema import AnswerResponse, Citation
from common.metrics import measure_latency, TokenCounter

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o"

SYSTEM_PROMPT = """당신은 한국 세법 조문에 근거해 답하는 전문가다. 반드시 아래 규칙을 지켜라.

[그라운딩] 아래 [참고 조문]에 명시된 내용에만 근거해 답하라. 조문에 없는 내용을 추측하거나 일반 지식으로 채우지 말라.

[인용] 답변의 각 핵심 주장 끝에 근거 조문을 '(부가가치세법 제30조)' 형식으로 명시하라. 법령명과 조번호만 쓰고, 괄호 안 제목은 생략해도 된다.

[부재 처리] 참고 조문에서 답을 찾을 수 없으면 추측하지 말고 '제공된 조문에서 해당 내용을 찾을 수 없습니다'라고만 답하라.

[간결성] 불필요한 서론·반복 없이 핵심만 답하라. 보통 2~4문장이면 충분하다. 단, 질문이 여러 항목을 물으면 빠짐없이 답하라(완전성 우선). 과도한 머리말·맺음말을 붙이지 말라.

[언어] 한국어로, 자연스러운 문장으로 답하라."""


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


class RagPipeline:
    def __init__(self) -> None:
        self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.docs = self._load_corpus()
        self._build_index()

    def _load_corpus(self) -> list[dict]:
        docs = []
        for p in CORPUS.glob("*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    docs.append(json.loads(line))
        if not docs:
            raise RuntimeError(
                "코퍼스가 비어있습니다. 먼저 'python scripts/build_corpus.py'를 실행하세요."
            )
        return docs

    def _embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=EMBED_MODEL, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        return _normalize(vecs)

    def _tokenize(self, text: str) -> list[str]:
        base = re.split(r"\s+", text.strip())
        extras = re.findall(r"제\s*\d+조|별표\s*\d+", text)
        # 공백 없이 정규화 (제 39조 → 제39조)
        extras = [re.sub(r"\s+", "", t) for t in extras]
        return base + [t for t in extras if t not in base]

    def _build_index(self) -> None:
        # dense: source + text 를 함께 임베딩 (조번호·법령명이 의미 벡터에 반영)
        embed_texts = [f"{d['source']}\n{d['text']}" for d in self.docs]
        vecs = self._embed(embed_texts)
        dim = vecs.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(vecs)

        # sparse: source + text 공백 분리 토크나이징 (조번호 키워드 매칭)
        bm25_texts = [f"{d['source']} {d['text']}" for d in self.docs]
        self._bm25 = BM25Okapi([self._tokenize(t) for t in bm25_texts])

    def _law_tier(self, source: str) -> str:
        """source 문자열에서 법령 계층을 반환."""
        if "시행규칙" in source:
            return "시행규칙"
        if "시행령" in source:
            return "시행령"
        return "본법"

    def _extract_refs(self, docs: list[dict], exclude_sources: set[str]) -> list[dict]:
        """docs 본문에서 참조 조번호를 추출하고 코퍼스에서 매칭된 조문을 반환(최대 3개)."""
        # 접두어 → 대상 법령 계층 매핑
        prefix_to_tier = {"법": "본법", "영": "시행령", "규칙": "시행규칙"}

        added: list[dict] = []
        seen: set[str] = set(exclude_sources)

        for doc in docs:
            caller_tier = self._law_tier(doc["source"])
            # "(법|영|규칙) 제N조" 또는 접두어 없는 "제N조" 추출
            matches = re.findall(r"(법|영|규칙)?\s*제(\d+)조", doc["text"])
            for prefix, num in matches:
                article_token = f"제{num}조"
                if prefix:
                    target_tier = prefix_to_tier.get(prefix, caller_tier)
                else:
                    target_tier = caller_tier

                for candidate in self.docs:
                    if candidate["source"] in seen:
                        continue
                    if article_token not in candidate["source"]:
                        continue
                    if self._law_tier(candidate["source"]) != target_tier:
                        continue
                    added.append(candidate)
                    seen.add(candidate["source"])
                    if len(added) >= 3:
                        return added
        return added

    def _rrf(self, *rank_lists: list[int], k_rrf: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranks in rank_lists:
            for r, idx in enumerate(ranks):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + r + 1)
        return sorted(scores, key=lambda i: scores[i], reverse=True)

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        n = len(self.docs)

        # dense top-n
        q_vec = self._embed([question])
        _, dense_indices = self._index.search(q_vec, n)
        dense_rank = [i for i in dense_indices[0] if i >= 0]

        # bm25 top-n
        bm25_scores = self._bm25.get_scores(self._tokenize(question))
        bm25_rank = list(np.argsort(bm25_scores)[::-1])

        # RRF 합산 → 상위 k
        merged = self._rrf(dense_rank, bm25_rank)[:k]
        self._last_dense = dense_rank
        self._last_bm25 = bm25_rank

        top_docs = [self.docs[i] for i in merged]
        top_sources = {d["source"] for d in top_docs}

        # 참조 따라가기 (1-hop, 최대 3개)
        expanded = self._extract_refs(top_docs, top_sources)
        self._last_expanded_refs = [d["source"] for d in expanded]

        return top_docs + expanded

    def answer(self, question: str) -> AnswerResponse:
        tokens = TokenCounter()
        with measure_latency() as t:
            ctx = self.retrieve(question, k=3)
            context_block = "\n\n".join(
                f"--- 조문 {i+1}: {c['source']} ---\n{c['text']}"
                for i, c in enumerate(ctx)
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[참고 조문]\n{context_block}\n\n[질문] {question}"},
            ]
            resp = self._client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=0,
                max_tokens=350,
            )
            tokens.add_from_openai(resp.usage)
            answer_text = resp.choices[0].message.content
            citations = [
                Citation(source=c["source"], snippet=c["text"][:80])
                for c in ctx
            ]
        return AnswerResponse(
            answer=answer_text,
            citations=citations,
            tokens=tokens.to_usage(),
            latency_ms=t["latency_ms"],
            system="rag",
            meta={
                "retrieved_k": len(ctx),
                "dense_top": [self.docs[i]["source"] for i in self._last_dense[:4]],
                "bm25_top": [self.docs[i]["source"] for i in self._last_bm25[:4]],
                "expanded_refs": self._last_expanded_refs,
            },
        )
