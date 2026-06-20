"""
rag/pipeline.py
===============
RAG 파이프라인 오케스트레이터.
loader / indexer / retriever / generator 모듈을 조합해
POST /answer 와 CLI 양쪽에서 사용할 수 있는 RagPipeline 클래스를 제공합니다.
"""
from __future__ import annotations
import os
import logging

from common.schema import AnswerResponse, Citation
from common.metrics import measure_latency, TokenCounter

from rag.config import load_dotenv, HAS_OPENAI, OpenAI
from rag.loader import load_corpus
from rag.indexer import VectorIndex
from rag.retriever import Retriever
from rag.generator import Generator

logger = logging.getLogger("rag.pipeline")


class RagPipeline:
    """
    RAG 파이프라인 전체를 조합하는 클래스.

    초기화 순서:
        1. .env 로드 → API Key 확인
        2. Corpus 로딩 (loader)
        3. 벡터 인덱스 빌드 (indexer)
        4. Retriever / Generator 인스턴스 생성
    """

    def __init__(self) -> None:
        # 1. 환경 변수 로드
        load_dotenv()

        # 2. OpenAI 클라이언트 초기화
        api_key = os.environ.get("OPENAI_API_KEY")
        if HAS_OPENAI and api_key:
            self._client = OpenAI(api_key=api_key)
            logger.info("OpenAI client initialized.")
        else:
            self._client = None
            logger.warning(
                "OPENAI_API_KEY not set or openai package missing. "
                "Running in OFFLINE/MOCK mode."
            )

        # 3. Corpus 로딩
        self.docs = load_corpus()

        # 4. 벡터 인덱스 빌드
        self._vector_index = VectorIndex()
        self._vector_index.build(self.docs, self._client)

        # 5. Retriever / Generator 초기화
        self._retriever = Retriever(self.docs, self._vector_index, self._client)
        self._generator = Generator(self._client)

    # ── 공개 API ───────────────────────────────────────────

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        """외부에서 검색만 사용할 때의 진입점."""
        return self._retriever.retrieve(question, k)

    def answer(self, question: str) -> AnswerResponse:
        """질문에 대한 전체 RAG 파이프라인 실행."""
        tokens = TokenCounter()
        logger.info(f"[Pipeline] Start: '{question}'")

        with measure_latency() as t:
            # 검색
            ctx = self._retriever.retrieve(question)

            # 생성
            answer_text, llm_latency = self._generator.generate(
                question, ctx, tokens
            )

            citations = [
                Citation(source=d["source"], snippet=d["text"][:80])
                for d in ctx
            ]

        total_latency = t["latency_ms"]
        retrieval_latency = total_latency - llm_latency
        logger.info(
            f"[Pipeline] Done | total={total_latency:.2f}ms "
            f"retrieval={retrieval_latency:.2f}ms LLM={llm_latency:.2f}ms"
        )

        return AnswerResponse(
            answer=answer_text,
            citations=citations,
            tokens=tokens.to_usage(),
            latency_ms=total_latency,
            system="rag",
            meta={
                "retrieved_k": len(ctx),
                "retrieval_latency_ms": retrieval_latency,
                "llm_latency_ms": llm_latency,
            },
        )
