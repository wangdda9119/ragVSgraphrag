"""
Graph_rag_juhan/graph_rag.py
============================
규칙 기반으로 구성한 지식그래프(graph/nodes.json, edges.json)를 이용한
GraphRAG 질의응답 엔진. 그래프 구축은 LLM 0회, 답변 생성에만 GPT 사용.

검색 흐름(local/graph):
  1) BM25 키워드 점수로 질문과 관련된 '시드 조문' 선정
  2) 질문에 명시된 '제N조' 가 있으면 강제 시드로 추가
  3) 시드에서 참조/타법참조/위임 엣지를 따라 다홉(hop) 확장 → 관련 조문 수집
  4) 수집된 조문 본문을 컨텍스트로 GPT 에 전달해 한국어 답변 생성
  5) 사용 토큰(prompt+completion) 누적, 지연 측정, 근거 조문 반환

flat 모드: 그래프 확장 없이 시드 조문만 사용(RAG 베이스라인 비교용).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GRAPH_DIR = ROOT / "graph"

REF_RELATIONS = {"참조", "타법참조"}  # 조문-조문 확장에 쓰는 관계
HANGUL_RUN = re.compile(r"[가-힣]+")
ALNUM_RUN = re.compile(r"[A-Za-z0-9]+")
QUERY_ART_RE = re.compile(r"제(\d+)조(?:의(\d+))?")
LAW_HINT = [
    ("시행규칙", "부가가치세법 시행규칙"),
    ("시행령", "부가가치세법 시행령"),
    ("규칙", "부가가치세법 시행규칙"),
    ("영", "부가가치세법 시행령"),
    ("법", "부가가치세법"),
]


def tokenize(text: str) -> list[str]:
    """한국어 복합어 매칭을 위해 한글런 + 2-gram + 영숫자 토큰화."""
    toks: list[str] = []
    for run in HANGUL_RUN.findall(text):
        if len(run) >= 2:
            toks.append(run)
            for i in range(len(run) - 1):  # 2-gram
                toks.append(run[i:i + 2])
        elif run:
            toks.append(run)
    toks += [w.lower() for w in ALNUM_RUN.findall(text)]
    return toks


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = defaultdict(int)
        for d in docs_tokens:
            counts: dict[str, int] = defaultdict(int)
            for t in d:
                counts[t] += 1
            self.tf.append(counts)
            for t in counts:
                df[t] += 1
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def score(self, query_tokens: list[str], idx: int) -> float:
        counts = self.tf[idx]
        dl = self.doc_len[idx]
        s = 0.0
        for t in query_tokens:
            if t not in counts:
                continue
            idf = self.idf.get(t, 0.0)
            freq = counts[t]
            denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s += idf * (freq * (self.k1 + 1)) / denom
        return s


class GraphRAG:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("GRAPHRAG_LLM_MODEL", "gpt-4o-mini")
        self._load_graph()
        self._client = None

    # ---------- 그래프 로드 ----------
    def _load_graph(self) -> None:
        if not (GRAPH_DIR / "nodes.json").exists():
            raise FileNotFoundError(
                f"그래프가 없습니다({GRAPH_DIR}). 먼저 빌드: python Graph_rag_juhan/build_graph.py")
        nodes = json.loads((GRAPH_DIR / "nodes.json").read_text(encoding="utf-8"))
        edges = json.loads((GRAPH_DIR / "edges.json").read_text(encoding="utf-8"))
        self.nodes = {n["id"]: n for n in nodes}
        self.articles = [n for n in nodes if n["type"] == "article"]
        self.art_ids = [a["id"] for a in self.articles]

        # 인접 리스트(무방향, 조문-조문 참조 관계만)
        self.adj: dict[str, set[str]] = defaultdict(set)
        for e in edges:
            if e["relation"] in REF_RELATIONS:
                s, t = e["source"], e["target"]
                if s in self.nodes and t in self.nodes \
                        and self.nodes[s]["type"] == "article" \
                        and self.nodes[t]["type"] == "article":
                    self.adj[s].add(t)
                    self.adj[t].add(s)

        # BM25 인덱스(제목 가중치 위해 제목 2회 반복)
        docs_tokens = [
            tokenize((a.get("title", "") + " ") * 2 + a.get("text", ""))
            for a in self.articles
        ]
        self.bm25 = BM25(docs_tokens)

    # ---------- 검색 ----------
    def _direct_article_seeds(self, question: str) -> list[str]:
        """질문에 '제N조'가 있으면 해당 조문을 시드로."""
        seeds: list[str] = []
        # 법령 힌트 탐지
        target_laws = [law for kw, law in LAW_HINT if kw in question]
        for m in QUERY_ART_RE.finditer(question):
            no, sub = m.group(1), m.group(2)
            suffix = f"-{sub}" if sub else ""
            laws = target_laws or ["부가가치세법", "부가가치세법 시행령", "부가가치세법 시행규칙"]
            for law in laws:
                key = f"{law}|{no}{suffix}"
                if key in self.nodes:
                    seeds.append(key)
        return seeds

    def retrieve(self, question: str, top_k: int = 5, hops: int = 1,
                 max_articles: int = 12) -> tuple[list[str], dict]:
        """시드 선정 + 다홉 확장. (선정 조문 id 목록, meta) 반환."""
        q_tokens = tokenize(question)
        scored = sorted(
            ((self.bm25.score(q_tokens, i), self.art_ids[i]) for i in range(len(self.art_ids))),
            reverse=True,
        )
        seeds = [aid for s, aid in scored[:top_k] if s > 0]
        forced = self._direct_article_seeds(question)
        for f in forced:
            if f not in seeds:
                seeds.insert(0, f)
        if not seeds and scored:
            seeds = [scored[0][1]]

        # BFS 다홉 확장으로 후보 이웃 수집
        candidates: list[str] = []
        frontier = list(seeds)
        seen = set(seeds)
        for _ in range(max(0, hops)):
            nxt: list[str] = []
            for nid in frontier:
                for nb in self.adj.get(nid, ()):  # 참조 이웃
                    if nb not in seen:
                        seen.add(nb)
                        nxt.append(nb)
                        candidates.append(nb)
            frontier = nxt

        # 확장 이웃은 질문 관련도(BM25)로 재랭킹해 고차수 허브 노이즈 제거
        idx_of = {aid: i for i, aid in enumerate(self.art_ids)}
        cand_scored = sorted(
            candidates,
            key=lambda aid: self.bm25.score(q_tokens, idx_of[aid]),
            reverse=True,
        )
        selected = list(seeds)
        for aid in cand_scored:
            if len(selected) >= max_articles:
                break
            selected.append(aid)

        meta = {"seeds": seeds, "expanded": len(selected) - len(seeds),
                "total": len(selected), "hops": hops}
        return selected, meta

    # ---------- 답변 생성 ----------
    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            key = os.environ.get("GRAPHRAG_API_KEY") or os.environ.get("OPENAI_API_KEY")
            self._client = OpenAI(api_key=key)
        return self._client

    def _build_context(self, article_ids: list[str]) -> str:
        blocks = []
        for aid in article_ids:
            n = self.nodes[aid]
            blocks.append(f"[{n['label']}]\n{n.get('text', '').strip()}")
        return "\n\n".join(blocks)

    def answer(self, question: str, method: str = "graph",
               top_k: int = 5, hops: int = 1, max_articles: int = 12) -> dict:
        t0 = time.perf_counter()
        eff_hops = hops if method == "graph" else 0
        article_ids, meta = self.retrieve(
            question, top_k=top_k, hops=eff_hops, max_articles=max_articles)
        context = self._build_context(article_ids)

        system = (
            "너는 대한민국 부가가치세법 전문 어시스턴트다. "
            "아래 제공된 '조문'들만 근거로 한국어로 정확하게 답하라. "
            "여러 조문에 걸친 위임·준용 관계가 있으면 그 연결을 설명하라. "
            "추측하지 말고, 제공 조문에 근거가 없으면 모른다고 답하라. "
            "답변 마지막에 근거가 된 조문을 '근거: ...' 형태로 표기하라."
        )
        user = f"[제공 조문]\n{context}\n\n[질문]\n{question}"

        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0.0,
        )
        answer_text = resp.choices[0].message.content or ""
        usage = resp.usage
        latency_ms = (time.perf_counter() - t0) * 1000.0

        citations = [
            {"source": self.nodes[aid]["label"],
             "snippet": (self.nodes[aid].get("text", "")[:120] or None)}
            for aid in article_ids
        ]
        return {
            "answer": answer_text,
            "citations": citations,
            "tokens": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            },
            "latency_ms": latency_ms,
            "method": method,
            "meta": meta,
        }
