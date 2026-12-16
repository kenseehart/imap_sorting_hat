# Remote MCP deploy (Claude mobile)

**Production corpus** lives on GCP `gcp-e2-mcp` — see [`docs/cloud.md`](cloud.md).

```bash
sitehost setup-fish-cloud
sitehost deploy-mcp-gateway
```

## Claude.ai connector

Registered at [claude.ai/customize/connectors](https://claude.ai/customize/connectors):

- URL: `https://mcp-fish.agi.green/mcp` (leave the OAuth fields blank: Claude registers itself)
- Sign-in: GitHub, through the GitHub App "AGI Green MCP gateway" (callback
  `https://mcp-fish.agi.green/auth/callback`). Its `MCP_GITHUB_CLIENT_ID`,
  `MCP_GITHUB_CLIENT_SECRET` and `MCP_ALLOWED_GITHUB_USERS=kenseehart` go in `~/.config/fish/fish.env`.
- Runs on cyberpower as user services: `deploy/cyberpower/install.sh` (sync + server),
  `deploy/cyberpower/import-signin.sh` (starts the server once the sign-in settings are in).
- Until Nov 2026 the connector was `https://mcp.seehart.com/fish/mcp` with a fixed client ID
  `fish-mcp` and secret typed into Claude's Advanced settings; that is gone.

## PRISM training (RunPod)

**Training** uses `compute` — see `fish/compute.yaml` (`runpod-l4`: L4, 86 GB RAM, ~$0.39/hr; label/freeze on `runpod-cpu32`). Train from a frozen `.tcz`, not a copy of canonical `fish.db`. On RunPod, `FISH_DATA_DIR` must be `/workspace/fish` (see [`cloud.md`](cloud.md) bootstrap).

```bash
compute up runpod-l4
# first session on the volume:
#   python3 src/fish/runpod_setup.py
source /workspace/fish/env.sh
fish prism-train --config bakeoff --gpu
compute sync gcp-e2-mcp --push models/
```

Bind the live pod after IP/port changes (RunPod console → **SSH over exposed TCP**):

```bash
compute bind runpod-l4 --ssh root@HOST:PORT \
  --proxy-user lutibaqqa6gnbi-64411dc8 --identity ~/.ssh/id_ed25519_personal
compute ssh runpod-l4
```

## Embedding model

fish.db records which model made its vectors and refuses to start if
`FISH_EMBEDDING_MODEL` names another one. Settings in `~/.config/fish/fish.env`:

| Variable | Values |
|---|---|
| `FISH_EMBEDDING_MODEL` | `text-embedding-3-small` (default, 1536-dim), `text-embedding-3-large`, `Qwen/Qwen3-Embedding-0.6B` (1024-dim) |
| `FISH_EMBED_BACKEND` | `openai` (default), `deepinfra` (hosted, needs `DEEPINFRA_API_KEY`), `local` (needs the `local` extra) |
| `FISH_EMBED_MAX_TOKENS` | truncation before embedding, same for every backend (default 8192) |
| `FISH_EMBED_FIELDS` | `1` to also embed header and body separately (PRISM only; off by default) |

Switching a database to Qwen3-Embedding-0.6B with a hosted backfill:

```sh
# fish.env: FISH_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B, FISH_EMBED_BACKEND=deepinfra,
#           FISH_EMBED_MAX_TOKENS=2048, DEEPINFRA_API_KEY=...
fish embed-switch      # keeps old vectors in a renamed table, new Qdrant collection
fish embed             # re-embed everything through DeepInfra
fish embed-check       # hosted vs local vectors must agree (cosine >= 0.99)
# then FISH_EMBED_BACKEND=local for new mail
```

Queries to Qwen get an instruction prefix (`Instruct: ...\nQuery: ...`);
documents are embedded as plain text.
