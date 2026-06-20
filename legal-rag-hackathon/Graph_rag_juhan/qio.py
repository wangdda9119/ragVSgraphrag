"""
Graph_rag_juhan/qio.py
======================
질문 입력 파일 로더(공용). cli.py(배치 모드)와 compare.py 가 함께 쓴다.

지원 포맷:
  - .jsonl : 각 줄이 {"id","question",...} 또는 "질문문자열"
  - .json  : 다음 중 하나
       ["질문1","질문2", ...]
       [{"id":"q1","question":"..."}, ...]
       {"questions": [ ...위 둘 중 하나... ]}
정규화 결과: [{"id": str, "question": str, ...원본필드}]
"""
from __future__ import annotations

import json
from pathlib import Path


def _normalize(items: list) -> list[dict]:
    out: list[dict] = []
    for i, it in enumerate(items, 1):
        if isinstance(it, str):
            out.append({"id": f"q{i}", "question": it})
        elif isinstance(it, dict):
            q = it.get("question") or it.get("q") or it.get("text")
            if not q:
                continue
            rec = dict(it)
            rec["question"] = q
            rec.setdefault("id", f"q{i}")
            out.append(rec)
    return out


def load_questions(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"질문 파일 없음: {path}")
    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".jsonl":
        items = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                items.append(line)  # 평문 한 줄을 질문으로
        return _normalize(items)

    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("questions", [])
    if not isinstance(data, list):
        raise ValueError("JSON 질문 파일 형식이 올바르지 않습니다.")
    return _normalize(data)
