---
paths:
  - "src/fish/prism/**"
  - "src/fish/corpus.py"
  - "src/fish/corpus_cli.py"
  - "src/fish/embed.py"
  - "src/fish/runpod_setup.py"
  - "src/fish/progress_eta.py"
  - "src/fish/pipeline_status.py"
  - "scripts/prism_train_only.sh"
  - "config/prism_models.yaml"
  - "config/gold_queries.jsonl"
  - "compute.yaml"
  - "docs/prism.md"
---
# PRISM, training corpus and task progress (fish)

Storage: **Qdrant** ANN for combined/adapted vectors only
(`retrieval_models`: **`legacy` → `fish_legacy`**; **`{config}.{timestamp}` → `fish_{…}`**).
Binary zip `.prz`. See [`docs/prism.md`](docs/prism.md).
Heavy train/label/freeze: RunPod per [`compute.yaml`](compute.yaml) — not the MCP host.

**PRISM** trains dual adapters so \(\cos(A_q(q), A_c(c))\) predicts **RelevanceAgent** scores — not raw semantic similarity. See [`docs/prism.md`](docs/prism.md) and workspace `prism_whitepaper.md`.

- **Training**: RelevanceAgent labels → `fish prism-train` (MSE) → `.prz`; then `fish prism-reembed` (from stored raw, no OpenAI) — see [`docs/prism.md`](docs/prism.md), [`docs/cloud.md`](docs/cloud.md)

## Training corpus

Real queries are logged automatically on every `fish search` / `fish_search` call into `training_queries`.

| Table | Purpose |
|-------|---------|
| `training_queries` | **gold** (logged searches), **curated** (JSONL seeds), **synth** (LLM expansions of gold) |

| `origin` | Meaning | Timestamp |
|----------|---------|-----------|
| `gold` | Actual logged searches | `created_at` at log time; `source=logged` |
| `curated` | Hand-authored seeds from `config/gold_queries.jsonl` | `created_at` at load; `source` e.g. `curated:email-kb:2026-08-13` |
| `synth` | LLM “like these but different” from gold | `created_at` at synth; `source=synth:…` |

Load curated: `fish corpus add-curated` (alias: `add-gold`). Synth fills until `gold+synth ≥ --min-queries` (curated excluded from that count).
| `training_samples` | (query, corpus item) pairs with metadata |

Key sample fields:

| Field | Meaning |
|-------|---------|
| `retrieval_similarity` | Eval only — cosine from retriever at collect time |
| `target_relevance` | RelevanceAgent label — **training target** |
| `retriever` | `legacy` or model stem without `.prz` (e.g. `personal`) |

Workflow (full detail: [`docs/prism.md`](docs/prism.md)):

```bash
fish search "some query" --since 2026-07-16   # logs real query; adapted cos if .prz active
fish corpus collect --retriever legacy --min-queries 50 --top-k 20
fish corpus inject-positives --query "…" --like "%pattern%"   # cold-start hard positives
fish corpus label --limit 500           # RelevanceAgent → target_relevance
fish corpus freeze-training --chunk-repr combined  # → models/corpora/train_corpus_*.tcz
fish corpus stats
fish prism-train                        # MSE from --corpus latest; checkpoints under models/checkpoints/
fish prism-reembed --limit 200           # re-index ANN from raw (smoke); no OpenAI
fish prism-reembed                       # full re-index from raw_embedding
```

`split` configs auto-prep field embeds for **labeled training items only** before train (not full corpus). Full corpus: `fish embed --fields`.

Compare retrievers by collecting with `--retriever legacy` vs `--retriever personal` (separate runs).

## PRISM (shelved 2026-11-12)

Nothing in search or the deploy runs PRISM now; search uses a PRISM model only
when `--model-id` / `model_id` names one. What follows is kept for a revisit.

Objective: \(\mathrm{MSE}(\cos(A_q(q), A_c(c)), r)\) with \(r\) = RelevanceAgent — see [`docs/prism.md`](docs/prism.md).

```bash
# fish.env — then prism-reembed so the ANN index stores Ac(c)
FISH_PRISM_MODEL=personal.prz
```

If revived: the adapters train in minutes on CPU, so train on `gcp-e2-mcp` or the laptop;
never leave a GPU pod up for it (the whole $348 RunPod bill, Jun-Sep 2026, was an idle L4).
On RunPod, `FISH_DATA_DIR` must be under `/workspace` (fail-fast); MCP and
`fish.db` stay on `gcp-e2-mcp` — no cross-cloud shared filesystem.

## Task progress (shared)

Label / freeze / train report into compute’s task store (`TaskProgress`). Poll on MCP:

```bash
compute tasks --module fish
# HTML UI (on MCP): http://127.0.0.1:8765/tasks/ui
```

Remote workers: set `COMPUTE_TASKS_URL` (+ `COMPUTE_TASKS_TOKEN`) to the MCP tasks API. Soft cancel: `compute tasks cancel <id>` (worker notices on next tick). See [`../compute/AGENTS.md`](../compute/AGENTS.md).
