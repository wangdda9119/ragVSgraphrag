"""
Graph_rag_juhan/build_graph.py
==============================
LLM 없이(=비용·시간 0) 부가가치세법 전문에서 규칙 기반으로 지식그래프를 구성한다.
법령 텍스트의 상호참조가 매우 규칙적인 점을 이용한다.

노드 스키마
-----------
- law       : 법령 노드 (부가가치세법 / 시행령 / 시행규칙)
- article   : 조문 노드 (제N조[의M]) — title, text, law, chapter 포함
- ext_law   : 본문에 「」로 인용된 외부 법령 (소득세법 등)

엣지 스키마(관계)
-----------------
- 소속    : article -> law            (조문이 속한 법령)
- 시행    : law(하위) -> law(상위)     (시행령->본법, 시행규칙->시행령)
- 참조    : article -> article         (같은 법령 내 '제N조' 참조)
- 타법참조 : article -> article         ('법 제N조'/'영 제N조'/'규칙 제N조' 명시 참조 = 위임사슬 핵심)
- 위임    : article -> law             ('대통령령/기획재정부령으로 정한다' 식 위임)
- 외부참조 : article -> ext_law         (「소득세법」 등)

산출물: Graph_rag_juhan/graph/ 에
  nodes.json, edges.json, graph.graphml, stats.json

실행: python Graph_rag_juhan/build_graph.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "_work" / "input"
OUTDIR = ROOT / "graph"

# 법령 표준명 → 짧은 별칭
LAW_ALIAS = {
    "부가가치세법": "본법",
    "부가가치세법 시행령": "시행령",
    "부가가치세법 시행규칙": "시행규칙",
}
# 본문 약칭(법/영/규칙) → 표준 법령명
SHORT_TO_LAW = {
    "법": "부가가치세법",
    "영": "부가가치세법 시행령",
    "규칙": "부가가치세법 시행규칙",
}

# [법령명 제N조(제목)] 블록 헤더
HEADER_RE = re.compile(
    r"^\[(?P<law>.+?) (?P<art>제\d+조(?:의\d+)?)(?:\((?P<title>.*?)\))?\]$"
)
# 조문번호 정규화용
ART_NUM_RE = re.compile(r"제(\d+)조(?:의(\d+))?")
# 외부 법령 인용: 「소득세법」 [제N조...] (같은 줄 안에서만)
EXT_RE = re.compile(r"「([^」\n]+)」[ \t]*(?:제(\d+)조(?:의(\d+))?)?")
# 법령으로 인정할 접미사 (이걸로 끝나야 외부법령 노드로 채택)
LAW_SUFFIX_RE = re.compile(r"(법|법률|령|규칙|규정|조약|협정|조례|헌장|특례)$")
# 명시적 타법 참조: '법 제N조', '영 제N조', '규칙 제N조'
QUALIFIED_REF_RE = re.compile(r"(?<![가-힣])(법|영|규칙)\s*제(\d+)조(?:의(\d+))?")
# 일반 조문 참조: '제N조[의M]'
BARE_REF_RE = re.compile(r"제(\d+)조(?:의(\d+))?")
# 위임 표현
DELEG_DECREE_RE = re.compile(r"대통령령으로\s*정")
DELEG_RULE_RE = re.compile(r"(기획재정부령|총리령|부령)으로\s*정")


def art_key(law: str, no: str, sub: str | None) -> str:
    """조문 노드 id. 예: '부가가치세법|21' 또는 '부가가치세법 시행령|31-1'."""
    suffix = f"-{sub}" if sub else ""
    return f"{law}|{no}{suffix}"


def art_label(law: str, no: str, sub: str | None, title: str = "") -> str:
    base = f"{law} 제{no}조" + (f"의{sub}" if sub else "")
    return base + (f"({title})" if title else "")


def parse_articles() -> list[dict]:
    """입력 txt들을 조문 단위로 파싱."""
    articles: list[dict] = []
    for path in sorted(INPUT.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        cur: dict | None = None
        buf: list[str] = []

        def flush(cur, buf):
            if cur is not None:
                cur["text"] = "\n".join(buf).strip()
                articles.append(cur)

        for line in lines:
            m = HEADER_RE.match(line.strip())
            if m:
                flush(cur, buf)
                law = m.group("law").strip()
                num_m = ART_NUM_RE.match(m.group("art"))
                no, sub = num_m.group(1), num_m.group(2)
                cur = {
                    "key": art_key(law, no, sub),
                    "type": "article",
                    "law": law,
                    "law_alias": LAW_ALIAS.get(law, law),
                    "article_no": no,
                    "article_sub": sub or "",
                    "title": (m.group("title") or "").strip(),
                    "label": art_label(law, no, sub, (m.group("title") or "").strip()),
                }
                buf = []
            else:
                if cur is not None:
                    buf.append(line)
        flush(cur, buf)
    return articles


def build_graph():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    articles = parse_articles()

    # 조문 키 집합 (참조 해소용)
    art_index: dict[str, dict] = {a["key"]: a for a in articles}

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    edge_seen: set[tuple] = set()

    def add_node(node_id: str, **attrs):
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, **attrs}
        else:
            nodes[node_id].update({k: v for k, v in attrs.items() if v})

    def add_edge(src: str, dst: str, rel: str):
        if src == dst:
            return
        sig = (src, dst, rel)
        if sig in edge_seen:
            # 가중치 누적
            for e in edges:
                if (e["source"], e["target"], e["relation"]) == sig:
                    e["weight"] += 1
                    break
            return
        edge_seen.add(sig)
        edges.append({"source": src, "target": dst, "relation": rel, "weight": 1})

    # 1) 법령 노드 + 계층(시행) 엣지
    for law, alias in LAW_ALIAS.items():
        add_node(f"LAW::{law}", type="law", label=law, alias=alias)
    add_edge("LAW::부가가치세법 시행령", "LAW::부가가치세법", "시행")
    add_edge("LAW::부가가치세법 시행규칙", "LAW::부가가치세법 시행령", "시행")

    # 2) 조문 노드 + 소속 엣지
    for a in articles:
        add_node(a["key"], type="article", label=a["label"], law=a["law"],
                 law_alias=a["law_alias"], article_no=a["article_no"],
                 article_sub=a["article_sub"], title=a["title"],
                 text=a["text"])
        add_edge(a["key"], f"LAW::{a['law']}", "소속")

    # 3) 참조/위임/외부 엣지 추출
    for a in articles:
        law = a["law"]
        text = a["text"]
        masked = text  # 매칭된 구간을 지워가며 중복 매칭 방지

        # (a) 외부 법령 「...」
        for m in EXT_RE.finditer(text):
            ext_name = re.sub(r"\s+", " ", m.group(1).strip())
            if ext_name in LAW_ALIAS:  # 자기 세트는 외부 아님
                continue
            if not LAW_SUFFIX_RE.search(ext_name):  # 법령명이 아닌 인용구 제외
                continue
            ext_id = f"EXT::{ext_name}"
            add_node(ext_id, type="ext_law", label=ext_name)
            add_edge(a["key"], ext_id, "외부참조")
        masked = EXT_RE.sub(lambda mm: " " * len(mm.group(0)), masked)

        # (b) 명시적 타법 참조: 법/영/규칙 제N조
        for m in QUALIFIED_REF_RE.finditer(masked):
            short, no, sub = m.group(1), m.group(2), m.group(3)
            target_law = SHORT_TO_LAW[short]
            tkey = art_key(target_law, no, sub)
            if tkey in art_index:
                rel = "참조" if target_law == law else "타법참조"
                add_edge(a["key"], tkey, rel)
        masked = QUALIFIED_REF_RE.sub(lambda mm: " " * len(mm.group(0)), masked)

        # (c) 같은 법령 내 일반 참조: 제N조 (자기 조문 제외)
        for m in BARE_REF_RE.finditer(masked):
            no, sub = m.group(1), m.group(2)
            tkey = art_key(law, no, sub)
            if tkey in art_index and tkey != a["key"]:
                add_edge(a["key"], tkey, "참조")

        # (d) 위임: 대통령령 -> 시행령, 기획재정부령 -> 시행규칙
        if DELEG_DECREE_RE.search(text) and law != "부가가치세법 시행령":
            add_edge(a["key"], "LAW::부가가치세법 시행령", "위임")
        if DELEG_RULE_RE.search(text) and law != "부가가치세법 시행규칙":
            add_edge(a["key"], "LAW::부가가치세법 시행규칙", "위임")

    # 4) 노드 degree 계산
    deg = Counter()
    for e in edges:
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    for nid, n in nodes.items():
        n["degree"] = deg.get(nid, 0)

    # 저장: nodes.json / edges.json
    (OUTDIR / "nodes.json").write_text(
        json.dumps(list(nodes.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTDIR / "edges.json").write_text(
        json.dumps(edges, ensure_ascii=False, indent=2), encoding="utf-8")

    # graphml (시각화용; 본문 텍스트는 길이 제한)
    try:
        import networkx as nx
        G = nx.DiGraph()
        for nid, n in nodes.items():
            G.add_node(nid, type=n.get("type", ""), label=n.get("label", ""),
                       law=n.get("law_alias", n.get("alias", "")),
                       degree=n.get("degree", 0))
        for e in edges:
            G.add_edge(e["source"], e["target"], relation=e["relation"], weight=e["weight"])
        nx.write_graphml(G, OUTDIR / "graph.graphml", encoding="utf-8")
        graphml_ok = True
    except Exception as ex:  # noqa: BLE001
        graphml_ok = False
        print(f"[warn] graphml 저장 실패: {ex}")

    # 통계
    node_by_type = Counter(n["type"] for n in nodes.values())
    edge_by_rel = Counter(e["relation"] for e in edges)
    stats = {
        "nodes_total": len(nodes),
        "nodes_by_type": dict(node_by_type),
        "edges_total": len(edges),
        "edges_by_relation": dict(edge_by_rel),
        "articles": sum(1 for n in nodes.values() if n["type"] == "article"),
    }
    (OUTDIR / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 출력
    print("=" * 56)
    print(" 규칙 기반 지식그래프 구성 완료 (LLM 미사용)")
    print("=" * 56)
    print(f"노드 합계: {stats['nodes_total']}")
    for t, c in node_by_type.most_common():
        print(f"  - {t:<10}: {c}")
    print(f"엣지 합계: {stats['edges_total']}")
    for r, c in edge_by_rel.most_common():
        print(f"  - {r:<8}: {c}")
    # 허브(연결 많은 조문) 상위
    top = sorted(
        (n for n in nodes.values() if n["type"] == "article"),
        key=lambda x: x["degree"], reverse=True)[:8]
    print("\n[연결 상위 조문(허브)]")
    for n in top:
        print(f"  {n['degree']:>3}  {n['label']}")
    print(f"\n[저장] {OUTDIR}")
    print("  nodes.json, edges.json, stats.json" + (", graph.graphml" if graphml_ok else ""))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    build_graph()
