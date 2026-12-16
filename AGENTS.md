# Agent onboarding — fish (personal corpus: hybrid RAG over mail, SMS, chat)

> **Status**: Active at `/home/ken/ws/fish`. GitHub: [kenseehart/imap_sorting_hat](https://github.com/kenseehart/imap_sorting_hat).

**No PRs: merge finished work straight to `main` and push, in the session that did it**
(Ken, 2026-11-12, all of Ken's repos; a forgotten stale branch is the bigger risk).

## Shared resources

Cross-project assets: **`/home/ken/ws/shared`**. Workspace index: **`/home/ken/ws/AGENTS.md`**.

## What this project is

Personal knowledge corpus with **hybrid RAG search** (vector + BM25 keywords,
fused by rank, relevance-reranked). **PRISM is SHELVED** (Ken, 2026-11-12): its
training pipeline cost more in time, RAM and idle GPUs than its unmeasured gain;
the code stays, nothing runs it, and real queries are still logged for a revisit
(`docs/prism.md`). Sources:

- **Email** — multi-account IMAP sync (1 message = 1 chunk)
- **SMS** — Android Backup & Restore XML (default filter `(831)535-2442`)
- **Chat** — ChatGPT / Claude.ai official export ZIPs (turn-level chunks)
- **Memory** — agent-written facts (`fish_memory_upsert`); similar facts are reconciled by LLM (duplicate / merge / distinct)

Storage: SQLite **`fish.db`** (documents + durable raw embeds: combined / header / body)
+ **Qdrant** ANN (`legacy` → collection `fish_legacy`).

**Production corpus:** canonical db on GCP **`gcp-e2-mcp`** (VM `mcp-services`) at `/data/fish/fish.db` (PD `fish-data`). See [`docs/cloud.md`](docs/cloud.md).

## Architecture

- **Identity**: `{source_id}.{message_id}` as `corpus_items.source_key` (UNIQUE); integer PK is surrogate for Qdrant/training only — see [`docs/identity.md`](docs/identity.md)
- **Sync**: `imapclient` → `messages` + mirrored `corpus_items` (kind=email) — **cloud cron on gcp-e2-mcp**
- **Import**: `fish import-corpus` — SMS, ChatGPT, Claude — see [`docs/import-runbook.md`](docs/import-runbook.md)
- **Search** (`src/fish/search.py`): Qdrant ANN + SQLite FTS5/BM25, reciprocal rank fusion, RelevanceAgent rerank — detail (and the post-deploy `fish fts-reindex` step) in `.claude/rules/search.md`
- **MCP (remote)**: `https://mcp-fish.agi.green/mcp` (Claude.ai connector; GitHub sign-in through the "AGI Green MCP gateway" GitHub App)
- **MCP (local dev)**: `python -m fish.mcp_server` — optional; reads local db unless `FISH_DB_PATH` set
- **Write lock**: exclusive flock for sync / import / corpus collect / freeze / train register (not epochs or `corpus label`) — `fish write-lock-status`

## Topic rules

Topic rules live in `.claude/rules/` (Claude Code loads each when its files are touched; other agents: read the one for your task):
`search.md` (hybrid search), `cli-setup-config.md` (setup, command catalogue, config paths),
`mcp-tools.md` (MCP tool list), `prism-training.md` (PRISM — shelved — training corpus, task progress).
