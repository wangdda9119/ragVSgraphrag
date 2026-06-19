"""
common/metrics.py
=================
토큰·지연 측정 헬퍼. 양 팀이 동일 로직으로 측정해야 비교가 공정하다.
"""
from __future__ import annotations
import time
from contextlib import contextmanager
from typing import Iterator
from common.schema import TokenUsage


@contextmanager
def measure_latency() -> Iterator[dict]:
    """with 블록의 wall-clock 지연(ms)을 잰다.

    사용:
        with measure_latency() as t:
            ... 파이프라인 ...
        print(t["latency_ms"])
    """
    box = {"latency_ms": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["latency_ms"] = (time.perf_counter() - start) * 1000.0


class TokenCounter:
    """여러 LLM 호출에 걸친 토큰을 누적.
    GraphRAG는 검색 단계에서 커뮤니티 요약 등 LLM 호출이 많으므로
    *모든* 호출의 usage 를 빠짐없이 add() 해야 공정하다.
    """
    def __init__(self) -> None:
        self.prompt = 0
        self.completion = 0

    def add(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        self.prompt += prompt_tokens
        self.completion += completion_tokens

    def add_from_openai(self, usage) -> None:
        """OpenAI/호환 응답의 usage 객체를 그대로 누적."""
        self.add(getattr(usage, "prompt_tokens", 0),
                 getattr(usage, "completion_tokens", 0))

    def to_usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt,
            completion_tokens=self.completion,
            total_tokens=self.prompt + self.completion,
        )
