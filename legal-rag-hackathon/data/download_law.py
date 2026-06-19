"""
data/download_law.py
====================
부가가치세법 세트(본법+시행령+시행규칙)를 국가법령정보 Open API로 받아
data/corpus/ 에 조문 단위 JSON + 평문 텍스트로 저장한다.

⚠️ 중요: Open API 키 승인은 1~2일 소요. 수업 전날 신청해서 못 받을 수 있다.
   → 이 스크립트를 **미리 한 번 실행해 data/corpus/ 결과를 레포에 커밋**한다.
   → 학생들은 재다운로드 없이 커밋된 corpus 를 그대로 쓴다.

OC(인증키)가 없으면 안내만 하고 종료. 이미 corpus 가 있으면 그것으로 충분.

사용:
    OC=<발급받은OC값> python data/download_law.py
"""
from __future__ import annotations
import os
import re
import json
import sys
import time
from pathlib import Path
import urllib.request
import urllib.parse

CORPUS = Path(__file__).parent / "corpus"
CORPUS.mkdir(exist_ok=True)

# 부가가치세법 세트. 필요 시 소득세법 세트로 교체 가능.
TARGETS = [
    "부가가치세법",
    "부가가치세법 시행령",
    "부가가치세법 시행규칙",
]

BASE = "http://www.law.go.kr/DRF"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hackathon/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def search_law_id(oc: str, name: str) -> str | None:
    """법령명으로 법령ID(MST) 조회."""
    q = urllib.parse.urlencode({
        "OC": oc, "target": "law", "type": "JSON", "query": name,
    })
    data = json.loads(_get(f"{BASE}/lawSearch.do?{q}"))
    items = data.get("LawSearch", {}).get("law", [])
    if isinstance(items, dict):
        items = [items]
    for it in items:
        # 정확히 일치하는 현행 법령 우선
        if it.get("법령명한글", "").strip() == name:
            return it.get("법령일련번호") or it.get("MST")
    return items[0].get("법령일련번호") if items else None


def fetch_law_body(oc: str, mst: str) -> dict:
    q = urllib.parse.urlencode({
        "OC": oc, "target": "law", "type": "JSON", "MST": mst,
    })
    return json.loads(_get(f"{BASE}/lawService.do?{q}"))


def parse_articles(body: dict, law_name: str) -> list[dict]:
    """JSON 본문에서 조문 단위로 평탄화. 참조 관계 후처리는 인덱싱 단계에서."""
    out = []
    law = body.get("법령", {})
    arts = law.get("조문", {}).get("조문단위", [])
    if isinstance(arts, dict):
        arts = [arts]
    for a in arts:
        no = a.get("조문번호", "")
        title = a.get("조문제목", "")
        content = a.get("조문내용", "")
        if isinstance(content, list):
            content = "\n".join(content)
        # 항·호 펼치기
        extra = []
        for hang in _as_list(a.get("항", [])):
            htxt = hang.get("항내용", "")
            if htxt:
                extra.append(htxt)
            for ho in _as_list(hang.get("호", [])):
                htext = ho.get("호내용", "")
                if htext:
                    extra.append(htext)
        full = "\n".join([str(content)] + [str(x) for x in extra]).strip()
        out.append({
            "law": law_name,
            "article_no": str(no).strip(),
            "title": str(title).strip(),
            "text": full,
            "source": f"{law_name} 제{no}조" + (f"({title})" if title else ""),
        })
    return out


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def main() -> int:
    oc = os.environ.get("OC")
    existing = list(CORPUS.glob("*.jsonl"))
    if not oc:
        if existing:
            print(f"[skip] OC 미설정이나 corpus 존재({len(existing)} 파일). 그대로 사용.")
            return 0
        print("[error] OC(Open API 인증키)가 없고 corpus도 비어 있음.\n"
              "  1) open.law.go.kr 에서 OPEN API 신청(승인 1~2일)\n"
              "  2) OC=<값> python data/download_law.py\n"
              "  또는 미리 받아둔 corpus 파일을 data/corpus/ 에 넣으세요.")
        return 1

    all_records = []
    for name in TARGETS:
        print(f"[fetch] {name}")
        mst = search_law_id(oc, name)
        if not mst:
            print(f"  [warn] '{name}' 법령ID 조회 실패, 건너뜀")
            continue
        body = fetch_law_body(oc, mst)
        arts = parse_articles(body, name)
        out_path = CORPUS / f"{_slug(name)}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in arts:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        all_records.extend(arts)
        print(f"  [ok] {len(arts)} 조문 → {out_path.name}")
        time.sleep(1)  # 트래픽 매너

    # RAG용 단일 평문 텍스트도 함께 생성
    with (CORPUS / "all_articles.txt").open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(f"### {rec['source']}\n{rec['text']}\n\n")
    print(f"[done] 총 {len(all_records)} 조문 저장 (corpus/)")
    return 0


def _slug(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip())


if __name__ == "__main__":
    sys.exit(main())
