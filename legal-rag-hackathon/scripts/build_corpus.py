"""
scripts/build_corpus.py
data/corpus/all_articles.txt → data/corpus/articles.jsonl 변환
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "corpus" / "all_articles.txt"
DST = ROOT / "data" / "corpus" / "articles.jsonl"


def parse(text: str) -> list[dict]:
    articles = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("### "):
            source = line[4:].strip()
            body_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("### "):
                body_lines.append(lines[i])
                i += 1
            body = " ".join(l.strip() for l in body_lines if l.strip())
            if source and body:
                articles.append({"source": source, "text": body})
        else:
            i += 1
    return articles


def main() -> None:
    raw = SRC.read_text(encoding="utf-8")
    articles = parse(raw)
    with DST.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"변환 완료: {len(articles)}개 조문 → {DST}")
    print("첫 번째 줄:", DST.read_text(encoding="utf-8").splitlines()[0])


if __name__ == "__main__":
    main()
