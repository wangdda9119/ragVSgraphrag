"""
rag/loader.py
=============
Corpus 로딩 모듈.
data/corpus/*.jsonl 파일을 읽어 조문 단위 딕셔너리 리스트로 반환합니다.
"""
from __future__ import annotations
import json
import logging
from pathlib import Path

from rag.config import CORPUS_DIR

logger = logging.getLogger("rag.loader")


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """
    corpus_dir 안의 모든 *.jsonl 파일을 읽어 조문 목록을 반환합니다.

    각 조문 딕셔너리 형식:
        {
            "law": "부가가치세법",
            "article_no": "1",
            "title": "목적",
            "text": "이 법은 ...",
            "source": "부가가치세법 제1조(목적)"
        }
    """
    docs: list[dict] = []
    for p in sorted(corpus_dir.glob("*.jsonl")):
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            if raw_line.strip():
                docs.append(json.loads(raw_line))
    logger.info(f"Loaded {len(docs)} documents from {corpus_dir}")
    return docs
