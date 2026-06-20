"""
rag/generator.py
================
LLM 답변 생성 모듈.
검색된 조문 컨텍스트를 바탕으로 OpenAI Chat API를 호출해 답변을 생성하고
토큰 사용량과 지연 시간을 측정합니다.
"""
from __future__ import annotations
import time
import logging

from common.metrics import TokenCounter
from rag.config import CHAT_MODEL

logger = logging.getLogger("rag.generator")

SYSTEM_PROMPT = (
    "당신은 대한민국 부가가치세법 전문가입니다. "
    "제시된 법령 컨텍스트를 기반으로 질문에 대해 정확하고 명확한 답변을 작성하세요. "
    "반드시 답변에 근거 조문을 명시하세요."
)


class Generator:
    """
    LLM 기반 답변 생성기.

    Args:
        openai_client: 초기화된 OpenAI 클라이언트 (None이면 오프라인 Mock)
    """

    def __init__(self, openai_client) -> None:
        self.client = openai_client

    def generate(
        self,
        question: str,
        context_docs: list[dict],
        tokens: TokenCounter,
    ) -> tuple[str, float]:
        """
        질문과 검색된 조문을 바탕으로 답변을 생성합니다.

        Returns:
            (answer_text, llm_latency_ms)
        """
        context_text = "\n\n".join(
            f"[{d['source']}]\n{d['text']}" for d in context_docs
        )
        start = time.perf_counter()

        if self.client:
            return self._call_openai(question, context_text, tokens, start)
        else:
            return self._mock_answer(question, tokens, start)

    # ── 실제 LLM 호출 ─────────────────────────────────────
    def _call_openai(
        self,
        question: str,
        context_text: str,
        tokens: TokenCounter,
        start: float,
    ) -> tuple[str, float]:
        logger.info(f"[Generator] Calling OpenAI ({CHAT_MODEL})...")
        try:
            response = self.client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"컨텍스트:\n{context_text}\n\n질문: {question}",
                    },
                ],
                temperature=0.0,
            )
            answer = response.choices[0].message.content
            tokens.add_from_openai(response.usage)

            latency = (time.perf_counter() - start) * 1000.0
            logger.info(
                f"[Generator] Answer generated in {latency:.2f}ms | "
                f"Prompt={response.usage.prompt_tokens}, "
                f"Completion={response.usage.completion_tokens}, "
                f"Total={response.usage.total_tokens}"
            )
            return answer, latency
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000.0
            logger.error(f"[Generator] LLM call failed: {e}")
            return f"답변 생성 중 오류가 발생했습니다: {e}", latency

    # ── 오프라인 Mock 답변 ─────────────────────────────────
    def _mock_answer(
        self,
        question: str,
        tokens: TokenCounter,
        start: float,
    ) -> tuple[str, float]:
        logger.info("[Generator] Offline mode: generating mock answer...")
        time.sleep(0.5)  # 생성 지연 시뮬레이션
        answer = (
            f"[오프라인 모드 답변] 질문 '{question}'에 대한 모의 답변입니다.\n"
            "검색된 조문들을 참고하여 주시기 바랍니다."
        )
        tokens.add(prompt_tokens=100, completion_tokens=50)
        latency = (time.perf_counter() - start) * 1000.0
        logger.info(
            f"[Generator] Mock answer generated in {latency:.2f}ms | "
            "Prompt=100, Completion=50, Total=150"
        )
        return answer, latency
