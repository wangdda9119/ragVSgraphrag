"""
Graph_rag_juhan/compare.py
==========================
하나의 질문 JSON/JSONL 을 읽어, 등록된 여러 시스템(우리 GraphRAG + 병합된 RAG들)에
같은 질문을 던지고 답변을 나란히 비교한다.

시스템 레지스트리: systems.json
  - type=graphrag_local : 우리 그래프 엔진(graph_rag.GraphRAG)을 직접 호출
  - type=http           : 공통 'POST /answer'(AnswerResponse) 계약을 따르는 외부 서버
                          (각 팀원 RAG 서버가 머지되면 enabled:true + url 지정)

사용:
    python Graph_rag_juhan/compare.py -f questions.jsonl
    python Graph_rag_juhan/compare.py -f questions.jsonl -o out/compare
        → out/compare.json (구조화) + out/compare.md (사람이 보는 비교표)

병합 후 4-시스템 비교:
    1) 각 팀원이 자기 RAG 서버를 띄움(POST /answer)
    2) systems.json 에서 해당 항목 enabled:true 로, url 맞춤
    3) 위 명령 실행 → 한 질문에 4개 시스템 답변이 한눈에 비교됨
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "systems.json"

from cli import load_env   # 루트 .env 로더 재사용
from qio import load_questions


# ---------- 답변 정규화 ----------
def _normalize(resp: dict, wall_ms: float) -> dict:
    """다양한 응답을 공통 형태로 정규화."""
    tokens = resp.get("tokens") or {}
    return {
        "answer": resp.get("answer", ""),
        "citations": [
            c.get("source") if isinstance(c, dict) else str(c)
            for c in (resp.get("citations") or [])
        ],
        "tokens_total": tokens.get("total_tokens", 0),
        "tokens_prompt": tokens.get("prompt_tokens", 0),
        "tokens_completion": tokens.get("completion_tokens", 0),
        "latency_ms": round(resp.get("latency_ms", wall_ms), 1),
        "wall_ms": round(wall_ms, 1),
        "meta": resp.get("meta", {}),
    }


# ---------- 어댑터 ----------
class LocalGraphRagAdapter:
    def __init__(self, spec: dict):
        from graph_rag import GraphRAG
        self.method = spec.get("method", "graph")
        self.hops = spec.get("hops", 1)
        self.engine = GraphRAG(model=spec.get("model"))

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        res = self.engine.answer(question, method=self.method, hops=self.hops)
        return _normalize(res, (time.perf_counter() - t0) * 1000.0)


class HttpAdapter:
    def __init__(self, spec: dict):
        self.url = spec["url"]

    def answer(self, question: str) -> dict:
        body = json.dumps({"question": question}).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read())
        return _normalize(resp, (time.perf_counter() - t0) * 1000.0)


def build_adapter(spec: dict):
    t = spec.get("type")
    if t == "graphrag_local":
        return LocalGraphRagAdapter(spec)
    if t == "http":
        return HttpAdapter(spec)
    raise ValueError(f"알 수 없는 시스템 type: {t}")


# ---------- 비교 실행 ----------
def load_registry() -> list[dict]:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return [s for s in data.get("systems", []) if s.get("enabled", True)]


def write_markdown(records: list[dict], names: list[str], path: Path) -> None:
    lines = ["# 시스템 비교 결과\n",
             f"질문 {len(records)}개 · 시스템 {len(names)}개: {', '.join(names)}\n"]
    for rec in records:
        lines.append(f"\n## [{rec['id']}] {rec['question']}\n")
        # 지표 요약 표
        lines.append("| 시스템 | 지연(ms) | 총 토큰 | 근거 수 |")
        lines.append("|---|---:|---:|---:|")
        for name in names:
            r = rec["systems"].get(name, {})
            if "error" in r:
                lines.append(f"| {name} | - | - | (오류) |")
            else:
                lines.append(f"| {name} | {r['wall_ms']:.0f} | {r['tokens_total']} | {len(r['citations'])} |")
        # 답변 본문
        for name in names:
            r = rec["systems"].get(name, {})
            lines.append(f"\n### {name}")
            if "error" in r:
                lines.append(f"> 오류: {r['error']}")
                continue
            lines.append(r["answer"] or "(빈 답변)")
            if r["citations"]:
                lines.append("\n근거: " + ", ".join(r["citations"]))
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="여러 시스템 답변 비교 하네스")
    ap.add_argument("-f", "--questions", required=True, help="질문 JSON/JSONL")
    ap.add_argument("-o", "--out", default="comparison",
                    help="출력 파일 접두사(기본 comparison → .json/.md)")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    load_env()  # 로컬 GraphRAG 답변 생성용 키 (HTTP 시스템은 각자 처리)
    questions = load_questions(args.questions)
    specs = load_registry()
    if not specs:
        print("[error] 활성화된 시스템이 없습니다. systems.json 에서 enabled:true 설정.")
        return 1

    # 어댑터 준비
    adapters: dict[str, object] = {}
    names: list[str] = []
    for spec in specs:
        name = spec["name"]
        names.append(name)
        try:
            adapters[name] = build_adapter(spec)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] '{name}' 초기화 실패: {e}")
            adapters[name] = None

    records = []
    for i, q in enumerate(questions, 1):
        qid, qtext = q["id"], q["question"]
        print(f"[{i}/{len(questions)}] {qid}: {qtext[:40]}...")
        sys_results = {}
        for name in names:
            ad = adapters[name]
            if ad is None:
                sys_results[name] = {"error": "초기화 실패"}
                continue
            try:
                sys_results[name] = ad.answer(qtext)
                print(f"    - {name}: {sys_results[name]['wall_ms']:.0f}ms, "
                      f"{sys_results[name]['tokens_total']}토큰")
            except Exception as e:  # noqa: BLE001
                sys_results[name] = {"error": str(e)}
                print(f"    - {name}: 오류 {e}")
        records.append({"id": qid, "question": qtext, "systems": sys_results})

    out_json = Path(args.out + ".json")
    out_md = Path(args.out + ".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(records, names, out_md)
    print(f"\n[done] 비교 저장 → {out_json}  /  {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
