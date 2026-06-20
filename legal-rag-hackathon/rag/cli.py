"""
rag/cli.py
==========
CLI 진입점.

실행 방법:
    # 대화형 모드 (질문 반복 입력)
    python -m rag.cli

    # 단발성 모드 (질문을 인자로 전달)
    python -m rag.cli "부가가치세 세율은 몇 퍼센트인가?"
"""
from __future__ import annotations
import sys
import logging

from rag.pipeline import RagPipeline

logger = logging.getLogger("rag.cli")


def _print_response(question: str, response) -> None:
    print("\n" + "=" * 55)
    print(f"질문: {question}")
    print("=" * 55)
    print(f"[답변]\n{response.answer}")
    print("=" * 55)
    print("[출처]")
    for cite in response.citations:
        preview = f" - '{cite.snippet}...'" if cite.snippet else ""
        print(f"  * {cite.source}{preview}")
    print("-" * 55)
    print(
        f"[지연 시간] 총 {response.latency_ms:.2f}ms  "
        f"(검색: {response.meta.get('retrieval_latency_ms', 0):.2f}ms | "
        f"LLM: {response.meta.get('llm_latency_ms', 0):.2f}ms)"
    )
    print(
        f"[토큰 사용] "
        f"Prompt={response.tokens.prompt_tokens} | "
        f"Completion={response.tokens.completion_tokens} | "
        f"Total={response.tokens.total_tokens}"
    )
    print("=" * 55)


def run_interactive(pipeline: RagPipeline) -> None:
    """대화형 CLI 루프."""
    print("=" * 55)
    print("[Legal RAG CLI - Interactive Mode]")
    print("종료: 'exit' 또는 'quit' 입력  |  Ctrl+C")
    print("=" * 55)

    while True:
        try:
            question = input("\n질문 입력 > ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                print("CLI 클라이언트를 종료합니다.")
                break
            _print_response(question, pipeline.answer(question))
        except KeyboardInterrupt:
            print("\n종료합니다.")
            break
        except Exception as e:
            print(f"\n[에러 발생] {e}")


def run_oneshot(pipeline: RagPipeline, question: str) -> None:
    """단발성 CLI 실행."""
    try:
        _print_response(question, pipeline.answer(question))
    except Exception as e:
        print(f"\n[에러 발생] {e}")
        sys.exit(1)


def main() -> None:
    try:
        pipeline = RagPipeline()
    except Exception as e:
        logger.error(f"Failed to initialize RagPipeline: {e}")
        sys.exit(1)

    if len(sys.argv) < 2:
        run_interactive(pipeline)
    else:
        run_oneshot(pipeline, " ".join(sys.argv[1:]))


if __name__ == "__main__":
    main()
