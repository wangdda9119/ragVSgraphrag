"""
scripts/chat.py  —  RAG 파이프라인 대화형 CLI 테스트 도구
실행: python scripts/chat.py   (프로젝트 루트에서)
"""
import sys
import os

# Windows PowerShell 한글 깨짐 방지
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")
if sys.stdin.encoding and sys.stdin.encoding.lower() != "utf-8":
    sys.stdin.reconfigure(encoding="utf-8")

# 프로젝트 루트를 sys.path에 추가 (어디서 실행해도 동작)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

print("RAG 파이프라인 로딩 중...", flush=True)
from rag.pipeline import RagPipeline

pipe = RagPipeline()
print(f"조문 {len(pipe.docs)}개 로드 완료 (모델: gpt-4o, k=3)")
print()
print("=" * 60)
print("  부가가치세법 RAG 테스트 CLI")
print("  질문을 입력하세요. 종료: exit / quit / q")
print("=" * 60)

DIVIDER = "-" * 60

while True:
    try:
        print()
        question = input("질문> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n종료합니다.")
        break

    if not question or question.lower() in ("exit", "quit", "q"):
        print("종료합니다.")
        break

    result = pipe.answer(question)

    print()
    print(DIVIDER)
    print(f"[답변]")
    print(result.answer)

    print()
    print(f"[출처]")
    for i, c in enumerate(result.citations, 1):
        snippet = c.snippet[:50] + "…" if c.snippet and len(c.snippet) > 50 else (c.snippet or "")
        print(f"  {i}. {c.source}")
        if snippet:
            print(f"     └ {snippet}")

    expanded = result.meta.get("expanded_refs", [])
    if expanded:
        print(f"  (참조 확장: {', '.join(expanded)})")

    print()
    print(f"[토큰] prompt={result.tokens.prompt_tokens}  completion={result.tokens.completion_tokens}  total={result.tokens.total_tokens}")
    print(f"[속도] {round(result.latency_ms)}ms")
    print(DIVIDER)
