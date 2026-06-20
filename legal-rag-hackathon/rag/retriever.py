"""
rag/retriever.py
================
벡터 검색 모듈.
- FAISS 인덱스가 있을 때: 쿼리 임베딩 → L2 최근접 이웃 검색
- 없을 때(오프라인): 단순 키워드 빈도 기반 폴백 검색
"""
from __future__ import annotations
import time
import logging

from rag.config import (
    HAS_FAISS, EMBEDDING_MODEL, RETRIEVE_K,
    faiss, np,
)
from rag.indexer import VectorIndex

logger = logging.getLogger("rag.retriever")


class Retriever:
    """
    조문 검색기.

    Args:
        docs:    전체 조문 리스트
        index:   VectorIndex 인스턴스
        client:  OpenAI 클라이언트 (None이면 키워드 검색)
    """

    def __init__(
        self,
        docs: list[dict],
        index: VectorIndex,
        openai_client,
    ) -> None:
        self.docs = docs
        self.index = index
        self.client = openai_client

    def retrieve(self, question: str, k: int = RETRIEVE_K) -> list[dict]:
        """
        질문에 가장 관련 있는 조문 k개를 반환합니다.

        Returns:
            조문 딕셔너리 리스트 [{"source":..., "text":...}, ...]
        """
        logger.info(f"[Retriever] Query: '{question}' | top_k={k}")
        start = time.perf_counter()

        if self.client and HAS_FAISS and self.index.index is not None:
            result = self._vector_search(question, k, start)
            if result is not None:
                return result

        return self._keyword_search(question, k, start)

    # ── 벡터 검색 ─────────────────────────────────────────
    def _vector_search(
        self, question: str, k: int, start: float
    ) -> list[dict] | None:
        try:
            emb_start = time.perf_counter()
            q_resp = self.client.embeddings.create(
                input=[question], model=EMBEDDING_MODEL
            )
            q_vec = q_resp.data[0].embedding
            emb_latency = (time.perf_counter() - emb_start) * 1000.0
            logger.info(f"[Retriever] Query embedding: {emb_latency:.2f}ms")

            db_start = time.perf_counter()
            distances, indices = self.index.index.search(
                np.array([q_vec], dtype="float32"), k
            )
            db_latency = (time.perf_counter() - db_start) * 1000.0

            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.docs):
                    doc = self.docs[idx]
                    dist = float(distances[0][i])
                    results.append(doc)
                    logger.info(
                        f"[Retriever] [VECTOR] {doc['source']} | dist={dist:.4f}"
                    )

            total = (time.perf_counter() - start) * 1000.0
            logger.info(
                f"[Retriever] {len(results)} docs retrieved in {total:.2f}ms "
                f"(embed={emb_latency:.2f}ms, search={db_latency:.2f}ms)"
            )
            return results
        except Exception as e:
            logger.error(f"[Retriever] Vector search failed: {e}. Falling back.")
            return None

    # ── 키워드 폴백 검색 ───────────────────────────────────
    def _keyword_search(
        self, question: str, k: int, start: float
    ) -> list[dict]:
        logger.info("[Retriever] [KEYWORD] Fallback keyword search.")
        keywords = question.split()
        scored = []
        for doc in self.docs:
            score = sum(
                1 for kw in keywords
                if kw in doc["text"] or kw in doc["source"]
            )
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [d for _, d in scored[:k]]

        for doc in results:
            logger.info(f"[Retriever] [KEYWORD] {doc['source']}")

        total = (time.perf_counter() - start) * 1000.0
        logger.info(f"[Retriever] {len(results)} docs retrieved in {total:.2f}ms (keyword)")
        return results
