"""
rag/config.py
=============
공통 설정: 로깅, .env 로드, 경로, 선택적 라이브러리 임포트.
모든 모듈에서 이 파일을 임포트해 설정값을 공유합니다.
"""
from __future__ import annotations
import os
import logging
from pathlib import Path

# ── 로깅 공통 설정 ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)

# ── 프로젝트 경로 ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent          # legal-rag-hackathon/
CORPUS_DIR = ROOT / "data" / "corpus"                  # data/corpus/
ENV_FILE = ROOT / ".env"                               # .env


def load_dotenv() -> None:
    """프로젝트 루트의 .env 파일을 환경 변수로 로드합니다."""
    logger = logging.getLogger("rag.config")
    if not ENV_FILE.exists():
        logger.warning(f".env file not found at {ENV_FILE}. Set OPENAI_API_KEY manually.")
        return
    try:
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip("'\"")
                os.environ[k.strip()] = v
        logger.info(f"Loaded environment variables from {ENV_FILE}")
    except Exception as e:
        logger.error(f"Failed to read .env file: {e}")


# ── 선택적 라이브러리 임포트 ──────────────────────────────
_logger = logging.getLogger("rag.config")

try:
    import faiss
    import numpy as np
    HAS_FAISS = True
except ImportError:
    faiss = None  # type: ignore
    np = None     # type: ignore
    HAS_FAISS = False
    _logger.warning("faiss-cpu or numpy not installed. Falling back to keyword search.")

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    OpenAI = None  # type: ignore
    HAS_OPENAI = False
    _logger.warning("openai package not installed. Running in OFFLINE/MOCK mode.")

# ── LLM 모델 상수 ─────────────────────────────────────────
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
RETRIEVE_K = 4
