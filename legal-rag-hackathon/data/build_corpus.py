"""
data/build_corpus.py
=====================
data/raw/*.md (국가법령정보 전문 마크다운)을 조문 단위 jsonl 코퍼스로 변환한다.
부칙(addenda)은 제외하고 본문 조문만 추출한다.

출력: data/corpus/{법령명}.jsonl  (공백 → '_')

실행: python data/build_corpus.py
"""
from __future__ import annotations
import re
import json
from pathlib import Path

RAW = Path(__file__).parent / "raw"
CORPUS = Path(__file__).parent / "corpus"
CORPUS.mkdir(exist_ok=True)

ARTICLE_RE = re.compile(r"^#####\s*제(\d+)조(?:의(\d+))?\s*\(([^)]*)\)\s*$")
LAW_NAME_RE = re.compile(r"^제목:\s*(.+)$")


def parse_file(path: Path) -> tuple[str, list[dict]]:
    lines = path.read_text(encoding="utf-8").splitlines()

    law_name = path.stem
    for line in lines[:20]:
        m = LAW_NAME_RE.match(line.strip())
        if m:
            law_name = m.group(1).strip()
            break

    records: list[dict] = []
    current: dict | None = None
    body_lines: list[str] = []

    def flush() -> None:
        if current is None:
            return
        body = "\n".join(l for l in body_lines if l.strip())
        if body:
            current["text"] = body
            records.append(current)

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("부칙"):
            break  # 부칙은 코퍼스 대상에서 제외

        m = ARTICLE_RE.match(stripped)
        if m:
            flush()
            no, sub, title = m.groups()
            article_no = f"{no}의{sub}" if sub else no
            current = {
                "law": law_name,
                "article_no": article_no,
                "title": title,
                "source": f"{law_name} 제{article_no}조({title})",
            }
            body_lines = []
        elif stripped.startswith("#"):
            continue  # 장/절 제목 등은 본문에서 제외
        elif current is not None:
            body_lines.append(line)

    flush()
    return law_name, records


def main() -> None:
    total = 0
    for path in sorted(RAW.glob("*.md")):
        law_name, records = parse_file(path)
        out_path = CORPUS / f"{law_name.replace(' ', '_')}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{path.name} -> {out_path.name}: {len(records)}개 조문")
        total += len(records)
    print(f"총 {total}개 조문 변환 완료")


if __name__ == "__main__":
    main()
