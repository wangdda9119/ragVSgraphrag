"""
eval/judge.py
=============
results.jsonl 의 각 질문에 대해 RAG vs GraphRAG 답변을
Claude / Gemini / GPT 3개 심판 LLM에게 보여 우열을 받고 집계한다.

편향 통제 (중요):
  1) 위치 편향 — 답변 A/B 제시 순서를 질문마다 무작위로 섞고,
     심판에게는 'A'/'B' 라벨만 보여 어느 시스템인지 숨긴다.
  2) 장황함 편향 — 루브릭에 "길다고 좋은 게 아니다" 명시.
  3) 단일 심판 편향 — 3개 모델 다수결.

품질 점수와 별개로 속도·토큰은 results.jsonl 의 측정값으로 가산한다.
최종 점수 = 0.5*품질 + 0.2*속도 + 0.2*토큰 + 0.1*출처  (config 에서 조정)

API 키:
  ANTHROPIC_API_KEY / GOOGLE_API_KEY / OPENAI_API_KEY 환경변수.
  키가 없는 심판은 자동 건너뛴다(최소 1개는 필요).
"""
from __future__ import annotations
import os
import json
import random
from pathlib import Path

HERE = Path(__file__).parent

RUBRIC = """당신은 한국 세법 답변을 평가하는 엄정한 심사위원입니다.
두 답변 A와 B 중 어느 쪽이 더 나은지 판정하세요.

기준:
- 정확성: 부가가치세법령에 비추어 사실이 맞는가 (최우선)
- 근거: 옳은 조문을 인용했는가
- 완전성: 질문이 요구한 범위를 빠짐없이 답했는가
- 주의: 단지 길다고 더 좋은 답이 아니다. 불필요한 장황함은 감점.

반드시 아래 JSON 만 출력:
{"winner": "A" | "B" | "tie", "reason": "한 문장"}"""


def make_prompt(question: str, ans_a: str, ans_b: str) -> str:
    return (f"{RUBRIC}\n\n[질문]\n{question}\n\n"
            f"[답변 A]\n{ans_a}\n\n[답변 B]\n{ans_b}\n")


# ── 심판 어댑터 (키 있는 것만 활성화) ──
def judge_claude(prompt: str) -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        c = anthropic.Anthropic(api_key=key)
        m = c.messages.create(model="claude-opus-4-8", max_tokens=200,
                              messages=[{"role": "user", "content": prompt}])
        return m.content[0].text
    except Exception as e:
        print(f"[claude err] {e}"); return None


def judge_gpt(prompt: str) -> str | None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from openai import OpenAI
        c = OpenAI(api_key=key)
        m = c.chat.completions.create(model="gpt-4o", max_tokens=200,
                                      messages=[{"role": "user", "content": prompt}])
        return m.choices[0].message.content
    except Exception as e:
        print(f"[gpt err] {e}"); return None


def judge_gemini(prompt: str) -> str | None:
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        m = genai.GenerativeModel("gemini-1.5-pro")
        return m.generate_content(prompt).text
    except Exception as e:
        print(f"[gemini err] {e}"); return None


JUDGES = {"claude": judge_claude, "gpt": judge_gpt, "gemini": judge_gemini}


def parse_verdict(raw: str | None) -> str:
    if not raw:
        return "skip"
    try:
        s = raw[raw.index("{"): raw.rindex("}") + 1]
        return json.loads(s).get("winner", "tie")
    except Exception:
        low = raw.lower()
        if '"a"' in low or "winner: a" in low:
            return "A"
        if '"b"' in low or "winner: b" in low:
            return "B"
        return "tie"


def main() -> None:
    results = [json.loads(l) for l in
               (HERE / "results.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    tally = {"rag": 0, "graphrag": 0, "tie": 0}
    by_author = {"rag_team": {"rag": 0, "graphrag": 0},
                 "graphrag_team": {"rag": 0, "graphrag": 0}}
    detail = []

    for rec in results:
        rag_ans = rec.get("rag", {}).get("answer", "")
        gr_ans = rec.get("graphrag", {}).get("answer", "")
        if not rag_ans or not gr_ans:
            continue
        # 위치 편향 통제: A/B 에 무작위 배정
        flip = random.random() < 0.5
        a_ans, b_ans = (rag_ans, gr_ans) if not flip else (gr_ans, rag_ans)
        a_sys, b_sys = ("rag", "graphrag") if not flip else ("graphrag", "rag")

        prompt = make_prompt(rec["question"], a_ans, b_ans)
        votes = {"rag": 0, "graphrag": 0, "tie": 0}
        per_judge = {}
        for jname, jfn in JUDGES.items():
            w = parse_verdict(jfn(prompt))
            if w == "A":
                votes[a_sys] += 1; per_judge[jname] = a_sys
            elif w == "B":
                votes[b_sys] += 1; per_judge[jname] = b_sys
            elif w == "tie":
                votes["tie"] += 1; per_judge[jname] = "tie"
            else:
                per_judge[jname] = "skip"

        # 다수결
        winner = max(votes, key=votes.get)
        if list(votes.values()).count(votes[winner]) > 1 and winner != "tie":
            winner = "tie"  # 동률이면 무승부
        tally[winner] += 1
        if rec["author"] in by_author and winner in ("rag", "graphrag"):
            by_author[rec["author"]][winner] += 1
        detail.append({"id": rec["id"], "winner": winner,
                       "votes": votes, "judges": per_judge})

    print("\n===== 품질 심사 집계 (다수결) =====")
    print(f"RAG 승: {tally['rag']}  |  GraphRAG 승: {tally['graphrag']}  |  무승부: {tally['tie']}")
    print("\n----- 질문 출제팀별 (각자 유리하게 낸 질문에서 누가 이겼나) -----")
    for author, d in by_author.items():
        print(f"  {author} 출제: RAG {d['rag']} / GraphRAG {d['graphrag']}")

    # 속도·토큰 평균도 함께 출력 (품질과 별개 축)
    print("\n----- 효율 지표 (평균) -----")
    for sysname in ("rag", "graphrag"):
        lats, toks = [], []
        for rec in results:
            r = rec.get(sysname, {})
            if "answer" in r:
                lats.append(r.get("wall_latency_ms", 0))
                toks.append(r.get("tokens", {}).get("total_tokens", 0))
        if lats:
            print(f"  {sysname}: 지연 {sum(lats)/len(lats):.0f}ms, "
                  f"토큰 {sum(toks)/len(toks):.0f}")

    (HERE / "verdict.json").write_text(
        json.dumps({"tally": tally, "by_author": by_author, "detail": detail},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[done] 상세 → eval/verdict.json")


if __name__ == "__main__":
    main()
