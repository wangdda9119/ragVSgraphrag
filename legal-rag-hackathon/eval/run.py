"""
eval/run.py
===========
양 팀 질문지(questions_*.jsonl)를 합쳐 두 시스템(RAG :8001 / GraphRAG :8002)에
던지고, 답변·지연·토큰을 results.jsonl 로 수집한다.

실행: python eval/run.py
사전: 두 FastAPI 서버가 떠 있어야 함.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import urllib.request

HERE = Path(__file__).parent
RAG_URL = "http://localhost:8001/answer"
GRAPHRAG_URL = "http://localhost:8002/answer"


def load_questions() -> list[dict]:
    qs = []
    for fn, owner in [("questions_rag.jsonl", "rag_team"),
                      ("questions_graphrag.jsonl", "graphrag_team")]:
        p = HERE / fn
        if not p.exists():
            print(f"[warn] {fn} 없음 — 건너뜀")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                q["author"] = owner
                qs.append(q)
    return qs


def call(url: str, question: str) -> dict:
    body = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read())
    resp["wall_latency_ms"] = (time.perf_counter() - t0) * 1000.0  # 독립 측정
    return resp


def main() -> None:
    questions = load_questions()
    if not questions:
        print("[error] 질문이 없습니다. eval/questions_*.jsonl 작성 필요.")
        return
    out = HERE / "results.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            qid = q.get("id", f"q{i}")
            print(f"[{i}/{len(questions)}] {qid}: {q['question'][:40]}...")
            rec = {"id": qid, "question": q["question"], "author": q["author"]}
            for name, url in [("rag", RAG_URL), ("graphrag", GRAPHRAG_URL)]:
                try:
                    rec[name] = call(url, q["question"])
                except Exception as e:
                    rec[name] = {"error": str(e)}
                    print(f"   [err] {name}: {e}")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[done] → {out}")


if __name__ == "__main__":
    main()
