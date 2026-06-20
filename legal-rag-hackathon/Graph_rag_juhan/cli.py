"""
Graph_rag_juhan/cli.py
======================
규칙 기반 지식그래프 + GPT 답변을 쓰는 대화형 질의응답 CLI.

- 루트 폴더(Graph_rag_juhan/)의 .env 를 읽어 API 키를 로드한다.
  (.env 의 GRAPHRAG_API_KEY 또는 OPENAI_API_KEY 사용)
- graph/ 의 지식그래프(LLM 없이 사전 구축)를 로드해 그래프 검색으로 조문을 모으고,
  답변 생성에만 GPT 를 호출한다.

사용:
    python Graph_rag_juhan/cli.py                       # 대화형(기본 graph 모드)
    python Graph_rag_juhan/cli.py -m flat               # 그래프 확장 없는 베이스라인
    python Graph_rag_juhan/cli.py -q "수출 증빙 서류는?" # 한 번만 질의

    # 배치: JSON/JSONL 질문 파일을 읽어 모든 질문에 답하고 JSON으로 저장
    python Graph_rag_juhan/cli.py -f questions.jsonl -o answers.json

대화 중 명령:
    /graph              그래프 다홉 검색 모드
    /flat               시드 조문만(확장 없음) 모드
    /hops N             확장 홉 수 변경(기본 1)
    /help, /quit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"


def load_env() -> str | None:
    """루트 폴더의 .env 를 환경변수로 올리고 API 키를 반환."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None

    if ENV_PATH.exists() and load_dotenv is not None:
        load_dotenv(ENV_PATH, override=False)
    elif ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    key = os.environ.get("GRAPHRAG_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key and not key.startswith("<"):
        os.environ["GRAPHRAG_API_KEY"] = key
        os.environ.setdefault("OPENAI_API_KEY", key)
        return key
    return None


def print_result(res: dict) -> None:
    print("\n" + "-" * 60)
    t = res["tokens"]
    print(f"[답변] method={res['method']}  {res['latency_ms']:.0f}ms  "
          f"tokens={t['total_tokens']}(in {t['prompt_tokens']}/out {t['completion_tokens']})\n")
    print(res["answer"])
    if res.get("citations"):
        print("\n[검색된 근거 조문]")
        for c in res["citations"]:
            print(f"  - {c['source']}")
    m = res.get("meta", {})
    if m:
        print(f"\n(시드 {len(m.get('seeds', []))}개 → 확장 {m.get('expanded')}개, hops={m.get('hops')})")
    print("-" * 60)


BANNER = """
============================================================
 부가가치세법 GraphRAG 질의응답 CLI (규칙기반 그래프 + GPT)
 - 모드 전환: /graph (다홉)  /flat (시드만)
 - 홉 수:   /hops N
 - 종료:    /quit
============================================================"""


def repl(engine, method: str, hops: int) -> int:
    print(BANNER)
    print(f"\n[mode] method={method}, hops={hops}, model={engine.model}")
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            return 0
        if not q:
            continue
        low = q.lower()
        if low in ("/quit", "/exit", "/q"):
            print("종료합니다.")
            return 0
        if low in ("/help", "/h"):
            print("명령: /graph /flat /hops N /quit")
            continue
        if low == "/graph":
            method = "graph"; print("[mode] graph(다홉)"); continue
        if low == "/flat":
            method = "flat"; print("[mode] flat(시드만)"); continue
        if low.startswith("/hops"):
            parts = low.split()
            if len(parts) == 2 and parts[1].isdigit():
                hops = int(parts[1]); print(f"[mode] hops={hops}")
            else:
                print("사용법: /hops 2")
            continue
        try:
            res = engine.answer(q, method=method, hops=hops)
        except Exception as e:  # noqa: BLE001
            print(f"[error] 질의 실패: {e}")
            continue
        print_result(res)


def run_batch(engine, questions_path: str, out_path: str | None,
              method: str, hops: int) -> int:
    """JSON/JSONL 질문 파일을 읽어 전체 답변 후 JSON 저장."""
    from qio import load_questions
    try:
        questions = load_questions(questions_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"[error] {e}")
        return 1
    if not questions:
        print("[error] 질문이 비어 있습니다.")
        return 1

    results = []
    for i, q in enumerate(questions, 1):
        qid, qtext = q["id"], q["question"]
        print(f"[{i}/{len(questions)}] {qid}: {qtext[:40]}...")
        try:
            res = engine.answer(qtext, method=method, hops=hops)
            rec = {"id": qid, "question": qtext, "system": "graphrag-juhan", **res}
        except Exception as e:  # noqa: BLE001
            rec = {"id": qid, "question": qtext, "error": str(e)}
            print(f"   [err] {e}")
        results.append(rec)

    out_path = out_path or "answers.json"
    Path(out_path).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {len(results)}개 답변 저장 → {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="부가가치세법 GraphRAG CLI")
    ap.add_argument("-m", "--method", default="graph", choices=["graph", "flat"],
                    help="graph=다홉 그래프검색, flat=시드 조문만 (기본 graph)")
    ap.add_argument("-q", "--query", default=None, help="한 번만 질의(비대화형)")
    ap.add_argument("-f", "--questions", default=None,
                    help="질문 JSON/JSONL 파일(배치 모드)")
    ap.add_argument("-o", "--out", default=None,
                    help="배치 답변 저장 경로(기본 answers.json)")
    ap.add_argument("--hops", type=int, default=1, help="그래프 확장 홉 수(기본 1)")
    ap.add_argument("--model", default=None, help="답변 생성 모델(기본 gpt-4o-mini)")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    key = load_env()
    if not key:
        print(f"[error] API 키가 없습니다. 루트 .env 를 확인하세요: {ENV_PATH}\n"
              "  예) GRAPHRAG_API_KEY=sk-...  (또는 OPENAI_API_KEY=sk-...)")
        return 1

    from graph_rag import GraphRAG
    try:
        engine = GraphRAG(model=args.model)
    except FileNotFoundError as e:
        print(f"[error] {e}")
        return 1

    if args.questions:
        return run_batch(engine, args.questions, args.out, args.method, args.hops)
    if args.query:
        res = engine.answer(args.query, method=args.method, hops=args.hops)
        print_result(res)
        return 0
    return repl(engine, args.method, args.hops)


if __name__ == "__main__":
    raise SystemExit(main())
