---
paths:
  - "src/fish/search.py"
  - "src/fish/keyword_index.py"
  - "src/fish/rerank.py"
  - "src/fish/rank.py"
  - "src/fish/qdrant_store.py"
  - "src/fish/context.py"
  - "tests/test_hybrid_search.py"
  - "docs/context.md"
  - "docs/deploy.md"
  - "docs/cloud.md"
---
# Hybrid search (fish)

- **Search** (`src/fish/search.py`, 2026-11-12): (1) Qdrant ANN on the raw OpenAI embedding
  (`fish_legacy`; a PRISM `--model-id` only when passed); (2) SQLite FTS5 / BM25 over subject,
  people and body (`src/fish/keyword_index.py`, kept in step by triggers on `corpus_items`);
  (3) reciprocal rank fusion; (4) the RelevanceAgent prompt reranks the top `FISH_RERANK_K`
  (default 20) hits on gpt-4o-mini (`src/fish/rerank.py`; `FISH_RERANK=off` or `--no-rerank`
  skips it). Metadata filters (`--since`, `--until`, `--from`, `--account`, …) bind BOTH arms
  through one Qdrant filter (`qdrant_store.filter_ids`). **After deploying this, run
  `fish fts-reindex` once on gcp-e2-mcp**: search refuses until the keyword index is built.
