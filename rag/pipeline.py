"""
RAG pipeline for the legal hackathon.

Strategy:
- Keep work inside rag/ to avoid merge conflicts with the GraphRAG team.
- Chunk by legal article first, then split only oversized articles.
- Embed child chunks, retrieve with FAISS, then rerank with legal keyword signals.
- Give the LLM the parent article context for cited, compact answers.
"""
from __future__ import annotations

import hashlib
import logging
import os
import pickle
import re
from dataclasses import asdict, dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
from openai import OpenAI
import tiktoken

from common.metrics import TokenCounter, measure_latency
from common.schema import AnswerResponse, Citation

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
CORPUS_FILE = CORPUS / "all_articles.txt"
CACHE_DIR = ROOT / "rag" / "_vector_db"
LOG_DIR = ROOT / "rag" / "logs"

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"

LEGAL_KEYWORDS = {
    "세율": {"세율", "100분의", "영세율", "제30조"},
    "영세율": {"영세율", "수출", "제21조", "제30조"},
    "납부세액": {"납부세액", "매출세액", "매입세액", "공제", "제37조"},
    "매입세액": {"매입세액", "공제하지", "접대비", "제39조", "제78조"},
    "접대비": {"접대비", "판정", "거래처", "제53조", "제78조"},
    "면세": {"면세", "미가공", "의료보건", "교육", "제26조", "제34조"},
    "수출": {"수출", "증빙", "수출신고필증", "선하증권", "제21조", "제31조"},
    "증빙": {"증빙", "수출신고필증", "선하증권", "항공화물운송장", "제21조"},
    "사업자": {"사업자", "정의", "독립적", "재화", "용역", "제2조"},
    "납세의무자": {"납세의무자", "납부", "수입", "제3조"},
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str
    parent_text: str
    level: str
    child_index: int


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("rag.pipeline")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(
            LOG_DIR / "rag.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        logger.addHandler(handler)
    return logger


def _tokenize(text: str) -> set[str]:
    terms = set(re.findall(r"[가-힣A-Za-z0-9]+", text.lower()))
    return {term for term in terms if len(term) >= 2}


def _tokenize_list(text: str) -> list[str]:
    return re.findall(r"[가-힣A-Za-z0-9]+", text.lower())


def _cosine_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _estimate_tokens(text: str, model: str) -> int:
    try:
        encoding = tiktoken.encoding_for_model(model)
    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


class RagPipeline:
    def __init__(self) -> None:
        _load_dotenv()
        self.logger = _setup_logger()
        self.client = OpenAI()
        self.embedding_model = os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.chat_model = os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        self.top_k = int(os.getenv("RAG_TOP_K", "6"))
        self.final_k = int(os.getenv("RAG_FINAL_K", "4"))
        self.max_answer_tokens = int(os.getenv("RAG_MAX_ANSWER_TOKENS", "450"))
        self.max_context_chars = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "5500"))
        self.article_chunk_chars = int(os.getenv("RAG_ARTICLE_CHUNK_CHARS", "1200"))
        self.chunk_overlap_chars = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "160"))

        self.chunks = self._build_chunks()
        self.source_to_chunk = self._build_source_lookup()
        self.bm25_docs = [_tokenize_list(f"{chunk.source} {chunk.parent_text}") for chunk in self.chunks]
        self.bm25_idf = self._build_bm25_idf()
        self.bm25_avgdl = sum(len(doc) for doc in self.bm25_docs) / max(len(self.bm25_docs), 1)
        self.index = self._load_or_build_index()
        self.logger.info(
            "pipeline_ready chunks=%s embedding_model=%s chat_model=%s top_k=%s final_k=%s",
            len(self.chunks),
            self.embedding_model,
            self.chat_model,
            self.top_k,
            self.final_k,
        )

    def _build_source_lookup(self) -> dict[str, Chunk]:
        lookup: dict[str, Chunk] = {}
        for chunk in self.chunks:
            lookup.setdefault(chunk.source, chunk)
        return lookup

    def _build_bm25_idf(self) -> dict[str, float]:
        import math

        doc_count = max(len(self.bm25_docs), 1)
        df: dict[str, int] = {}
        for doc in self.bm25_docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        return {
            term: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _load_corpus_text(self) -> str:
        if not CORPUS_FILE.exists():
            raise FileNotFoundError(f"Corpus file not found: {CORPUS_FILE}")
        return CORPUS_FILE.read_text(encoding="utf-8")

    def _build_chunks(self) -> list[Chunk]:
        text = self._load_corpus_text()
        articles = self._split_articles(text)
        chunks: list[Chunk] = []
        for source, body in articles:
            parent_text = f"{source}\n{body}".strip()
            parts = self._split_long_text(body)
            for idx, part in enumerate(parts):
                chunk_text = f"{source}\n{part}".strip()
                chunk_hash = hashlib.sha1(chunk_text.encode("utf-8")).hexdigest()[:12]
                chunks.append(
                    Chunk(
                        chunk_id=f"{chunk_hash}-{idx}",
                        source=source,
                        text=chunk_text,
                        parent_text=parent_text,
                        level="article" if len(parts) == 1 else "article_child",
                        child_index=idx,
                    )
                )
        return chunks

    def _split_articles(self, text: str) -> list[tuple[str, str]]:
        pattern = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)
        matches = list(pattern.finditer(text))
        articles: list[tuple[str, str]] = []
        for i, match in enumerate(matches):
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            source = match.group(1).strip()
            body = text[start:end].strip()
            if source and body:
                articles.append((source, body))
        if articles:
            return articles
        return [("data/corpus/all_articles.txt", text.strip())]

    def _split_long_text(self, text: str) -> list[str]:
        if len(text) <= self.article_chunk_chars:
            return [text]
        sentences = re.split(r"(?<=[.!?。다])\s+", text)
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = f"{current} {sentence}".strip()
            if len(candidate) <= self.article_chunk_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = sentence
        if current:
            chunks.append(current)

        if self.chunk_overlap_chars <= 0 or len(chunks) <= 1:
            return chunks

        overlapped: list[str] = []
        previous_tail = ""
        for chunk in chunks:
            with_overlap = f"{previous_tail} {chunk}".strip()
            overlapped.append(with_overlap)
            previous_tail = chunk[-self.chunk_overlap_chars :]
        return overlapped

    def _cache_key(self) -> str:
        digest = hashlib.sha256()
        digest.update(self._load_corpus_text().encode("utf-8"))
        digest.update(self.embedding_model.encode("utf-8"))
        digest.update(str(self.article_chunk_chars).encode("utf-8"))
        digest.update(str(self.chunk_overlap_chars).encode("utf-8"))
        return digest.hexdigest()[:16]

    def _load_or_build_index(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        key = self._cache_key()
        index_path = CACHE_DIR / f"{key}.faiss"
        chunks_path = CACHE_DIR / f"{key}.chunks.pkl"

        if index_path.exists() and chunks_path.exists():
            with chunks_path.open("rb") as f:
                cached_chunks = pickle.load(f)
            if cached_chunks == [asdict(c) for c in self.chunks]:
                self.logger.info("vector_db_cache_hit path=%s chunks=%s", index_path, len(self.chunks))
                return faiss.read_index(str(index_path))

        self.logger.info("vector_db_build_start chunks=%s", len(self.chunks))
        embeddings = self._embed_texts([chunk.text for chunk in self.chunks])
        vectors = _cosine_normalize(np.array(embeddings, dtype="float32"))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(index_path))
        with chunks_path.open("wb") as f:
            pickle.dump([asdict(c) for c in self.chunks], f)
        self.logger.info("vector_db_build_done path=%s vectors=%s", index_path, index.ntotal)
        return index

    def _embed_texts(self, texts: Iterable[str]) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        batch: list[str] = []
        for text in texts:
            batch.append(text)
            if len(batch) >= 64:
                all_vectors.extend(self._embed_batch(batch))
                batch = []
        if batch:
            all_vectors.extend(self._embed_batch(batch))
        return all_vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=batch,
        )
        self.logger.info("embedding_call model=%s inputs=%s", self.embedding_model, len(batch))
        return [item.embedding for item in response.data]

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        profile = self._question_profile(question, k)
        requested_k = profile["final_k"]

        direct = self._direct_article_matches(question)
        if direct and profile["mode"] == "single":
            selected = direct[:requested_k]
            self.logger.info(
                "direct_article_retrieve question_hash=%s returned=%s top_sources=%s",
                hashlib.sha1(question.encode("utf-8")).hexdigest()[:10],
                len(selected),
                [row["source"] for row in selected],
            )
            return selected

        vector_k = min(max(profile["vector_k"], requested_k), len(self.chunks))
        query_vector = np.array(self._embed_batch([question]), dtype="float32")
        query_vector = _cosine_normalize(query_vector)
        scores, indices = self.index.search(query_vector, vector_k)

        query_terms = _tokenize(question)
        bm25_scores = self._bm25_scores(question)
        bm25_top_indices = self._top_score_indices(bm25_scores, limit=vector_k)
        candidate_indices = {int(idx) for idx in indices[0] if idx >= 0}
        candidate_indices.update(bm25_top_indices)

        vector_by_index = {
            int(idx): float(score)
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        }
        max_bm25 = max((bm25_scores[idx] for idx in candidate_indices), default=0.0)

        candidates: list[dict] = direct[:]
        for idx in candidate_indices:
            chunk = self.chunks[idx]
            vector_score = vector_by_index.get(idx, 0.0)
            bm25_score = bm25_scores[idx]
            bm25_norm = bm25_score / max_bm25 if max_bm25 > 0 else 0.0
            keyword = self._legal_keyword_score(query_terms, chunk)
            final_score = (vector_score * 0.52) + (bm25_norm * 0.34) + (keyword * 0.14)
            candidates.append(
                self._row_for_chunk(
                    chunk,
                    score=final_score,
                    vector_score=vector_score,
                    bm25_score=bm25_score,
                    lexical_score=keyword,
                    retrieval_route="hybrid",
                )
            )

        deduped = self._dedupe_by_source(candidates)
        reranked = sorted(deduped, key=lambda row: row["score"], reverse=True)
        selected = reranked[:requested_k]
        self.logger.info(
            "hybrid_retrieve question_hash=%s mode=%s vector_k=%s bm25_k=%s returned=%s top_sources=%s",
            hashlib.sha1(question.encode("utf-8")).hexdigest()[:10],
            profile["mode"],
            vector_k,
            len(bm25_top_indices),
            len(selected),
            [row["source"] for row in selected],
        )
        return selected

    def _question_profile(self, question: str, k: int | None) -> dict:
        if k is not None:
            return {"mode": "manual", "vector_k": max(k, self.top_k), "final_k": k, "citation_k": k}

        multi_patterns = [
            "본법과 시행령",
            "본법, 시행령",
            "시행령과 시행규칙",
            "연결",
            "비교",
            "관계",
            "순서로",
            "구체화",
            "종합",
        ]
        single_patterns = [
            "몇 퍼센트",
            "얼마",
            "누구",
            "무엇",
            "정의",
            "어떻게 계산",
            "어떤 기준",
            "무엇인가",
            "누구인가",
        ]

        if any(pattern in question for pattern in multi_patterns):
            return {"mode": "multi", "vector_k": 8, "final_k": 6, "citation_k": 4}
        if any(pattern in question for pattern in single_patterns):
            return {"mode": "single", "vector_k": 3, "final_k": 3, "citation_k": 1}
        return {"mode": "default", "vector_k": self.top_k, "final_k": self.final_k, "citation_k": 2}

    def _direct_article_matches(self, question: str) -> list[dict]:
        matches = re.findall(r"(부가가치세법|시행령|시행규칙)?\s*제?\s*(\d+)\s*조", question)
        if not matches:
            return []

        rows: list[dict] = []
        for qualifier, article_no in matches:
            wanted = f"제{int(article_no)}조"
            for chunk in self.source_to_chunk.values():
                source = chunk.source.replace(" ", "")
                if wanted not in source:
                    continue
                if qualifier == "부가가치세법" and (
                    "시행령" in chunk.source or "시행규칙" in chunk.source
                ):
                    continue
                if qualifier and qualifier != "부가가치세법" and qualifier not in chunk.source:
                    continue
                rows.append(
                    self._row_for_chunk(
                        chunk,
                        score=2.0,
                        vector_score=0.0,
                        bm25_score=0.0,
                        lexical_score=1.0,
                        retrieval_route="direct_article",
                    )
                )
        return self._dedupe_by_source(rows)

    def _bm25_scores(self, question: str) -> list[float]:
        query_terms = _tokenize_list(question)
        if not query_terms:
            return [0.0 for _ in self.bm25_docs]

        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for doc in self.bm25_docs:
            doc_len = len(doc)
            freqs: dict[str, int] = {}
            for term in doc:
                freqs[term] = freqs.get(term, 0) + 1

            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self.bm25_idf.get(term, 0.0)
                denom = tf + k1 * (1 - b + b * doc_len / max(self.bm25_avgdl, 1))
                score += idf * (tf * (k1 + 1)) / denom
            scores.append(score)
        return scores

    def _top_score_indices(self, scores: list[float], limit: int) -> set[int]:
        ranked = sorted(
            ((score, idx) for idx, score in enumerate(scores) if score > 0),
            reverse=True,
        )
        return {idx for _, idx in ranked[:limit]}

    def _row_for_chunk(
        self,
        chunk: Chunk,
        score: float,
        vector_score: float,
        bm25_score: float,
        lexical_score: float,
        retrieval_route: str,
    ) -> dict:
        return {
            "source": chunk.source,
            "text": chunk.parent_text,
            "chunk_text": chunk.text,
            "score": score,
            "vector_score": vector_score,
            "bm25_score": bm25_score,
            "lexical_score": lexical_score,
            "level": chunk.level,
            "chunk_id": chunk.chunk_id,
            "retrieval_route": retrieval_route,
        }

    def _legal_keyword_score(self, query_terms: set[str], chunk: Chunk) -> float:
        if not query_terms:
            return 0.0
        haystack = f"{chunk.source} {chunk.parent_text}"
        query_text = " ".join(query_terms).lower()
        text_terms = _tokenize(haystack)
        overlap = len(query_terms & text_terms) / max(len(query_terms), 1)
        boosts = 0.0
        for key, signals in LEGAL_KEYWORDS.items():
            if key in query_terms or any(signal.lower() in query_text for signal in signals):
                matched = sum(1 for signal in signals if signal.lower() in haystack.lower())
                boosts += min(0.35, matched * 0.08)
        for article_no in re.findall(r"제\s*\d+\s*조|\d+\s*조", " ".join(query_terms)):
            if article_no.replace(" ", "") in chunk.source.replace(" ", ""):
                boosts += 0.35
        return min(1.0, overlap + boosts)

    def _legacy_vector_rows(
        self,
        question: str,
        query_terms: set[str],
        scores,
        indices,
    ) -> list[dict]:
        candidates: list[dict] = []
        for vector_score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            lexical = self._lexical_score(query_terms, chunk)
            final_score = (float(vector_score) * 0.72) + (lexical * 0.28)
            candidates.append(
                self._row_for_chunk(
                    chunk,
                    score=final_score,
                    vector_score=float(vector_score),
                    bm25_score=0.0,
                    lexical_score=lexical,
                    retrieval_route="legacy_vector",
                )
            )
        return candidates

    def _lexical_score(self, query_terms: set[str], chunk: Chunk) -> float:
        if not query_terms:
            return 0.0
        text_terms = _tokenize(f"{chunk.source} {chunk.parent_text}")
        overlap = len(query_terms & text_terms) / max(len(query_terms), 1)
        article_boost = 0.0
        for article_no in re.findall(r"제\s*\d+\s*조|\d+\s*조", " ".join(query_terms)):
            if article_no.replace(" ", "") in chunk.source.replace(" ", ""):
                article_boost += 0.25
        return min(1.0, overlap + article_boost)

    def _dedupe_by_source(self, candidates: list[dict]) -> list[dict]:
        best: dict[str, dict] = {}
        for row in candidates:
            source = row["source"]
            if source not in best or row["score"] > best[source]["score"]:
                best[source] = row
        return list(best.values())

    def _make_context(self, retrieved: list[dict]) -> str:
        blocks: list[str] = []
        total = 0
        for i, item in enumerate(retrieved, 1):
            block = (
                f"[{i}] 출처: {item['source']}\n"
                f"{item['text']}\n"
                f"검색점수: {item['score']:.4f}"
            )
            if total + len(block) > self.max_context_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)

    def answer(self, question: str) -> AnswerResponse:
        tokens = TokenCounter()
        with measure_latency() as t:
            profile = self._question_profile(question, None)
            ctx = self.retrieve(question)
            if not ctx or ctx[0].get("retrieval_route") != "direct_article":
                tokens.add(prompt_tokens=_estimate_tokens(question, self.embedding_model))
            context = self._make_context(ctx)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "너는 한국 부가가치세 법령 RAG 답변기다. "
                        "주어진 검색 컨텍스트에 있는 내용만 근거로 답한다. "
                        "항상 아래 형식을 지킨다.\n"
                        "답: 한두 문장으로 결론을 쓴다.\n"
                        "근거: 사용한 조문명과 그 조문의 핵심 문구를 쓴다.\n"
                        "컨텍스트에 없으면 답: 알 수 없습니다. 근거: 제공된 조문에 근거가 없습니다."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"질문: {question}\n\n"
                        f"검색 컨텍스트:\n{context}\n\n"
                        "위 근거만 사용해서 답변하라."
                    ),
                },
            ]
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0,
                max_tokens=self.max_answer_tokens,
            )
            tokens.add_from_openai(response.usage)
            answer_text = response.choices[0].message.content or ""
            citation_rows = self._select_citations(question, answer_text, ctx)
            citations = [
                Citation(source=c["source"], snippet=c["text"][:140])
                for c in citation_rows
            ]

        usage = tokens.to_usage()
        self.logger.info(
            "answer_done question_hash=%s latency_ms=%.2f prompt_tokens=%s completion_tokens=%s total_tokens=%s citations=%s max_answer_tokens=%s",
            hashlib.sha1(question.encode("utf-8")).hexdigest()[:10],
            t["latency_ms"],
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            len(citations),
            self.max_answer_tokens,
        )
        return AnswerResponse(
            answer=answer_text.strip(),
            citations=citations,
            tokens=usage,
            latency_ms=t["latency_ms"],
            system="rag",
            meta={
                "retrieved_k": len(ctx),
                "citation_k": len(citations),
                "question_mode": profile["mode"],
                "effective_final_k": profile["final_k"],
                "effective_vector_k": profile["vector_k"],
                "vector_top_k": self.top_k,
                "final_k": self.final_k,
                "embedding_model": self.embedding_model,
                "chat_model": self.chat_model,
                "max_answer_tokens": self.max_answer_tokens,
                "chunking": "article_parent_with_child_chunks",
                "retrieval": "direct_article_plus_faiss_dense_plus_bm25_rerank",
            },
        )

    def _select_citations(self, question: str, answer_text: str, ctx: list[dict]) -> list[dict]:
        if not ctx:
            return []
        direct = [row for row in ctx if row.get("retrieval_route") == "direct_article"]
        if direct:
            return direct[:1]

        mentioned = [
            row for row in ctx
            if row["source"] in answer_text or self._source_article_no(row["source"]) in answer_text
        ]
        if mentioned:
            return mentioned[:1]

        profile = self._question_profile(question, None)
        top_score = max(row["score"] for row in ctx)
        threshold = top_score * (0.82 if profile["mode"] == "single" else 0.68)
        selected = [row for row in ctx if row["score"] >= threshold]
        return selected[: profile["citation_k"]] or ctx[:1]

    def _source_article_no(self, source: str) -> str:
        match = re.search(r"제\s*\d+\s*조", source)
        return match.group(0).replace(" ", "") if match else source
