"""
Graph_rag_juhan/prepare_corpus.py
=================================
data/raw/*.md (부가가치세법 본법+시행령+시행규칙 실제 전문)을 읽어
GraphRAG 인덱싱 입력(_work/input/)으로 변환한다.

- YAML frontmatter 제거
- 조문(##### 제N조 ...) 단위로 분할
- 각 조문 앞에 '[법령명 제N조(제목)]' 출처 태그를 붙여
  엔티티 추출/인용 시 조문 출처가 보존되도록 한다.
- 법령별로 하나의 .txt 파일로 저장 (GraphRAG가 문서 단위로 청킹)

실행: python Graph_rag_juhan/prepare_corpus.py
"""
from __future__ import annotations
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # legal-rag-hackathon
RAW = ROOT / "data" / "raw"
OUT = HERE / "_work" / "input"

# 조문 헤더: '##### 제1조 (목적)', '##### 제3조의2 (...)' 등
ARTICLE_RE = re.compile(r'^#{1,6}\s*(제\d+조(?:의\d+)?)\s*[\(（]?\s*([^)\n）]*)[\)）]?\s*$')


def strip_frontmatter(text: str) -> tuple[str, str]:
    """YAML frontmatter 제거 후 (법령명, 본문) 반환."""
    law_name = ""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[3:end]
            m = re.search(r'^제목:\s*(.+)$', fm, re.M)
            if m:
                law_name = m.group(1).strip()
            text = text[end + 4:]
    if not law_name:
        m = re.search(r'^#\s+(.+)$', text, re.M)
        if m:
            law_name = m.group(1).strip()
    return law_name, text


def convert(path: Path) -> tuple[str, str, int]:
    raw = path.read_text(encoding="utf-8")
    law_name, body = strip_frontmatter(raw)

    lines = body.splitlines()
    chunks: list[str] = []
    cur_header: str | None = None
    cur_lines: list[str] = []

    def flush():
        if cur_header is not None:
            text = "\n".join(cur_lines).strip()
            chunks.append(f"[{cur_header}]\n{text}\n")

    for line in lines:
        m = ARTICLE_RE.match(line)
        if m:
            flush()
            art_no, title = m.group(1), m.group(2).strip()
            cur_header = f"{law_name} {art_no}" + (f"({title})" if title else "")
            cur_lines = []
        else:
            if cur_header is not None:
                cur_lines.append(line)
    flush()

    out_text = "\n".join(chunks).strip() + "\n"
    return law_name, out_text, len(chunks)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    total_articles = 0
    for path in sorted(RAW.glob("*.md")):
        law_name, text, n = convert(path)
        slug = (law_name or path.stem).replace(" ", "_")
        out_path = OUT / f"{slug}.txt"
        out_path.write_text(text, encoding="utf-8")
        total_articles += n
        print(f"[ok] {law_name:<20} 조문 {n:>4}개 -> {out_path.relative_to(ROOT)}")
    print(f"[done] 총 {total_articles} 조문 변환 (input: {OUT.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
