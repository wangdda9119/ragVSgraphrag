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
from pathlib import Path
from common.schema import AnswerResponse, Citation
from common.metrics import measure_latency, TokenCounter

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"


class RagPipeline:
    def __init__(self) -> None:
        self.docs = self._load_corpus()
        # TODO: 임베딩 모델 초기화 (예: OpenAI text-embedding-3-small)
        # TODO: 벡터스토어 구축 (FAISS / Chroma). corpus 가 작으니 인메모리로 충분.
        self._build_index()

    def _load_corpus(self) -> list[dict]:
        docs = []
        import json
        for p in CORPUS.glob("*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    docs.append(json.loads(line))
        return docs

    def _build_index(self) -> None:
        # TODO: 각 조문(text)을 청크로 임베딩해 벡터 인덱스 구성.
        #   - 조문이 짧으니 조문 1개 = 청크 1개로 시작해도 됨.
        #   - source 필드를 메타데이터로 보존(인용 출처용).
        pass

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        # TODO: 질문 임베딩 → 상위 k개 조문 반환.
        #   반환 형식: [{"source":..., "text":...}, ...]
        raise NotImplementedError("RAG팀: 벡터 검색 구현")

    def answer(self, question: str) -> AnswerResponse:
        tokens = TokenCounter()
        with measure_latency() as t:
            ctx = self.retrieve(question)
            # TODO: ctx 를 프롬프트에 넣어 LLM 호출, 답변 생성.
            #   - LLM usage 를 tokens.add_from_openai(resp.usage) 로 누적.
            #   - 임베딩 호출 토큰도 가능하면 누적(공정 비교).
            answer_text = "TODO: LLM 생성 답변"
            citations = [Citation(source=c["source"], snippet=c["text"][:80])
                         for c in ctx]
        return AnswerResponse(
            answer=answer_text,
            citations=citations,
            tokens=tokens.to_usage(),
            latency_ms=t["latency_ms"],
            system="rag",
            meta={"retrieved_k": len(ctx)},
        )
