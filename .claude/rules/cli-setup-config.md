---
paths:
  - "src/fish/cli.py"
  - "src/fish/corpus_cli.py"
  - "src/fish/__main__.py"
  - "src/fish/config.py"
  - "src/fish/secrets.py"
  - "src/fish/accounts.py"
  - "src/fish/connect.py"
  - "src/fish/status.py"
  - "src/fish/context.py"
  - "pyproject.toml"
  - ".env.example"
  - "config/accounts.yaml.example"
  - "docs/deploy.md"
  - "docs/cloud.md"
  - "docs/import-runbook.md"
---
# fish setup, CLI commands and config paths

## Setup

```bash
cd /home/ken/ws/fish
uv sync
mkdo fish -d ~/.local/bin -t global   # or project .venv

mkdir -p ~/.config/fish
cp config/accounts.yaml.example ~/.config/fish/accounts.yaml
cp .env.example ~/.config/fish/fish.env
fish connect <email>
```

## Commands

| Command | Purpose |
|---------|---------|
| `fish connect <email>` | Interactive IMAP/SMTP setup |
| `fish search <query>` | Hybrid search (`--since`, `--until`, `--from`, `--kinds`, `--account`, `--folder`; `--no-keyword`, `--no-rerank`, `--model-id`) |
| `fish fts-reindex` | Build the BM25 keyword index (resumable; once after upgrade; `--rebuild` from scratch) |
| `fish get <id>` | Get corpus item / message by id |
| `fish import-corpus <source> <path>` | Import `android-sms`, `chatgpt`, or `claude` |
| `fish memory` / MCP | `fish_memory_upsert` for agent memories |
| `fish embedding-get <id>` | Stored embedding vector for a corpus item |
| `fish embed` | Embed pending combined vectors (SQLite + Qdrant); also embeds header/body into SQLite |
| `fish embed --fields` | Backfill `header_json` + header/body raw embeddings in SQLite only (no Qdrant) |
| `fish prism-train` | Train from frozen `.tcz` (`--corpus latest`) → `{config}.{timestamp}.prz`; `--from-db` freezes first; `--gpu` / `--overfit` |
| `fish runpod-setup` | Persist venv + `FISH_DATA_DIR=/workspace/fish` on the RunPod volume (first session: `python3 src/fish/runpod_setup.py`) |
| `fish prism-reembed` | Rewrite PRISM Qdrant collection from raw (streamed, skips existing; `--force` rewrites); `--limit` / `--like` / `--since` for smoke |
| `fish qdrant-migrate` | One-shot: copy sqlite-vec → `corpus_raw_embeddings` + upsert legacy Qdrant collection |
| `fish qdrant-reindex` | Upsert `corpus_raw_embeddings` into legacy Qdrant (skips existing ids; `--force` rewrites) |
| `fish corpus collect` | `--retriever legacy\|personal`, synthesize queries, top-k samples |
| `fish corpus inject-positives` | Force (query, doc) pairs into training set (cold-start) |
| `fish corpus label` | RelevanceAgent labels (`target_relevance`) |
| `fish pipeline-status` / MCP `fish_pipeline_status` | Lock, label counts, frozen corpora (`n_labels`), models, local compute jobs — prefer over SSH |
| `fish corpus freeze-training` | Snapshot labeled embeds → `models/corpora/train_corpus_{ts}.tcz` (v2 JSON header + zip; lists `n_labels`) |
| `fish corpus corpora` | List frozen `.tcz` files with label counts |
| `fish corpus stats` | Query/sample counts (+ frozen corpora) |
| `fish corpus queries` | Dump training queries (`--origin gold\|curated\|synth`, `--source`, `--json`) |
| `fish corpus add-curated` | Load `config/gold_queries.jsonl` as `origin=curated` (`add-gold` alias) |
| `fish corpus purge` | Remove stale or superseded samples |
| `fish corpus browse` | Local Datasette UI for `fish.db` (alias: `dbserv fish`) |
| `fish sync` | IMAP sync + embed |
| `fish repair-headers` | Rebuild email `header_json` via source_key→message (not id); neutralize `test:sms:1` |
| `fish migrate-canonical-ids` | Rewrite `source_key` → `{source_id}.{message_id}` (keeps integer PKs); `--dry-run` |
| `fish status` | Config, connectivity, corpus counts by kind |

## Config paths

| File | Purpose |
|------|---------|
| `~/.config/fish/accounts.yaml` | IMAP/SMTP accounts |
| `~/.config/fish/fish.env` | `OPENAI_API_KEY`, `FISH_QDRANT_URL`, optional `FISH_RERANK` (on/off), `FISH_RERANK_K`, `FISH_RELEVANCE_MODEL`, `FISH_DATA_DIR`, `FISH_DB_PATH` (`FISH_PRISM_MODEL` no longer affects search) |
| `fish.db` | Corpus + IMAP state + raw embeddings — **cloud:** `/data/fish/fish.db`; **local dev:** `~/.config/fish/fish.db` |
| Qdrant | ANN indexes — **cloud:** Docker on `gcp-e2-mcp` (`FISH_QDRANT_URL=http://127.0.0.1:6333`) |
| `models/` | PRISM `.prz` files — **cloud:** `/data/fish/models/` |
| `~/.config/fish/context_rules.yaml` | Context-based retrieval boosts |
| `imports/` | Drop zone for export files — **cloud:** `/data/fish/imports/` |

