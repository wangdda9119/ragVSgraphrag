"""
rag/indexer.py
==============
벡터 인덱스 빌드 모듈.
OpenAI 임베딩 API를 사용해 조문 텍스트를 벡터화하고
FAISS 인메모리 인덱스를 구성합니다.
"""
from __future__ import annotations
import time
import logging

from rag.config import (
    HAS_FAISS, EMBEDDING_MODEL,
    faiss, np,      # config에서 조건부 임포트된 모듈 재사용
)

logger = logging.getLogger("rag.indexer")


class VectorIndex:
    """
    FAISS 기반 벡터 인덱스를 생성·보유하는 클래스.

    Attributes:
        index:      FAISS IndexFlatL2 인스턴스 (None이면 오프라인 모드)
        embeddings: 각 조문의 임베딩 벡터 리스트
    """

    def __init__(self) -> None:
        self.index = None
        self.embeddings: list[list[float]] = []

    def build(self, docs: list[dict], openai_client) -> None:
        """
        docs 리스트의 text 필드를 임베딩하여 FAISS 인덱스를 구성합니다.

        Args:
            docs:           조문 딕셔너리 리스트 (loader.load_corpus 결과)
            openai_client:  초기화된 OpenAI 클라이언트 (None이면 오프라인)
        """
        if not docs:
            logger.warning("No documents to index.")
            return

        logger.info(f"Building vector index for {len(docs)} documents...")
        start = time.perf_counter()

        if openai_client and HAS_FAISS:
            self._build_faiss(docs, openai_client, start)
        else:
            elapsed = (time.perf_counter() - start) * 1000.0
            logger.info(
                f"Offline mode: skipping vector index build. "
                f"({elapsed:.2f}ms) Keyword fallback will be used."
            )

    def _build_faiss(self, docs: list[dict], client, start: float) -> None:
        texts = [d["text"] for d in docs]
        logger.info(f"Requesting embeddings for {len(texts)} texts (model={EMBEDDING_MODEL})...")

        try:
            emb_start = time.perf_counter()
            response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
            emb_latency = (time.perf_counter() - emb_start) * 1000.0
            logger.info(f"Embeddings received in {emb_latency:.2f}ms.")

            self.embeddings = [item.embedding for item in response.data]
            dim = len(self.embeddings[0])
            self.index = faiss.IndexFlatL2(dim)
            self.index.add(np.array(self.embeddings, dtype="float32"))

            total_latency = (time.perf_counter() - start) * 1000.0
            logger.info(
                f"FAISS index built: {len(docs)} docs | "
                f"dim={dim} | total={total_latency:.2f}ms"
            )
        except Exception as e:
            logger.error(f"Failed to build FAISS index: {e}. Falling back to keyword search.")
            self.index = None
