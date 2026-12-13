---
paths:
  - "src/fish/mcp_server.py"
  - "src/fish/http_server.py"
  - "src/fish/tools_registry.py"
  - "src/fish/actions.py"
  - "src/fish/bulk.py"
  - "src/fish/smtp_client.py"
---
# fish MCP tools

Read: `fish_search` (hybrid; auto-syncs when stale; fails loudly on auth errors; `context_json`, `kinds`, `keyword`, `rerank`), `fish_corpus_get`, `fish_embedding_get`, `fish_message_get`, `fish_thread_get`, `fish_sync_status`, `fish_pipeline_status`, `fish_priority_inbox`, `fish_digest`, `fish_topics_*`, `fish_import`, `fish_memory_upsert`

Write: `fish_sync_run`, `fish_message_move`, `fish_message_archive`, `fish_bulk_action`, `fish_compose`, `fish_send`

