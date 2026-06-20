# RAG Team Implementation

## Chunking strategy

This RAG implementation uses hierarchical legal chunking:

1. Split `data/corpus/all_articles.txt` by legal article headings such as `### 부가가치세법 제30조(세율)`.
2. Keep each article as the parent context for citation quality.
3. Split only long articles into child chunks for embedding.
4. Directly match article numbers such as `제30조`, `30조`, and `시행규칙 제53조`.
5. Retrieve child chunks with FAISS dense search.
6. Add BM25 lexical search for legal keywords and exact terms.
7. Deduplicate by parent article and rerank with dense + BM25 + legal keyword scores.

This favors exact article lookup, low token use, and reliable citations.

## Retrieval strategy

- Single-article questions such as `몇 퍼센트인가`, `누구인가`, `무엇인가`, and `어떻게 계산하는가` use a smaller search window.
- Multi-hop questions such as `본법과 시행령`, `연결`, `비교`, and `구체화` use a larger search window.
- Article-number questions are resolved before embedding search when possible.
- Answers are formatted as `답:` and `근거:` so judge LLMs can evaluate correctness and citation support easily.

## CLI

```bash
python -m rag.cli index
python -m rag.cli retrieve "부가가치세의 세율은 몇 퍼센트인가?"
python -m rag.cli ask "부가가치세의 세율은 몇 퍼센트인가?"
python -m rag.cli ask "부가가치세의 세율은 몇 퍼센트인가?" --json
```

## Server

```bash
python -m rag.app
```

Then call `POST http://localhost:8001/answer`.

## Environment

`.env` is loaded automatically. Useful settings:

```bash
OPENAI_API_KEY=...
RAG_EMBEDDING_MODEL=text-embedding-3-small
RAG_CHAT_MODEL=gpt-4o-mini
RAG_TOP_K=6
RAG_FINAL_K=4
RAG_MAX_ANSWER_TOKENS=450
RAG_MAX_CONTEXT_CHARS=5500
```

## Logging

Logs are written to `rag/logs/rag.log`.

The log records index cache hits/builds, embedding calls, vector DB retrieval counts, top sources, latency, and OpenAI token usage. API keys are never logged.

## Good RAG comparison questions

```text
부가가치세의 기본 세율은 얼마인가?
납부세액은 어떻게 계산하는가?
부가가치세법 제2조에서 사업자는 어떻게 정의되는가?
시행규칙 제21조에 따른 수출 증빙 서류는 무엇인가?
시행규칙 제53조에 따르면 접대비는 어떤 기준으로 판정하는가?
```
