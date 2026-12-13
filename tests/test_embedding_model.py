"""Embedding model switch (OpenAI small -> Qwen3-Embedding-0.6B).

- unknown models, wrong backends and missing keys raise;
- Qwen queries get the instruction prefix, documents don't; vectors are
  size-checked and normalized the same way for every backend;
- fish.db records its model and refuses to mix; `embed-switch` keeps the old
  vectors, gives the new model its own collection and queues everything.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

QWEN = "Qwen/Qwen3-Embedding-0.6B"


@pytest.fixture()
def env(monkeypatch, tmp_path):
    for var in ("FISH_EMBEDDING_MODEL", "FISH_EMBED_BACKEND", "DEEPINFRA_API_KEY",
                "FISH_EMBED_MAX_TOKENS", "FISH_EMBED_FIELDS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FISH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FISH_DB_PATH", str(tmp_path / "fish.db"))
    import fish.embed as embed

    embed.reset_client()
    # Word tokenizer in place of tiktoken's cl100k (no download in tests).
    monkeypatch.setattr(embed, "_get_encoding", lambda: _Words())
    return monkeypatch


class _Words:
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_model_and_backend_settings(env):
    from fish import config

    assert config.embedding_model() == "text-embedding-3-small"
    assert config.embed_dim() == 1536 and config.embed_backend() == "openai"
    env.setenv("FISH_EMBEDDING_MODEL", QWEN)
    assert config.embed_dim() == 1024
    with pytest.raises(RuntimeError, match="not served by OpenAI"):
        config.embed_backend()
    env.setenv("FISH_EMBED_BACKEND", "deepinfra")
    assert config.embed_backend() == "deepinfra"
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        config.deepinfra_api_key()
    env.setenv("FISH_EMBEDDING_MODEL", "mystery-model")
    with pytest.raises(RuntimeError, match="not a known model"):
        config.embedding_model()
    env.setenv("FISH_EMBEDDING_MODEL", QWEN)
    env.setenv("FISH_EMBED_BACKEND", "carrier-pigeon")
    with pytest.raises(RuntimeError, match="FISH_EMBED_BACKEND"):
        config.embed_backend()


def _fake_api(monkeypatch, dim):
    import fish.embed as embed

    seen: list[list[str]] = []

    def create(*, input, model, encoding_format):
        seen.append(list(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0] + [0.0] * (dim - 2))
                                     for _ in input])

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr(embed, "get_client", lambda backend=None: client)
    return seen


def test_qwen_queries_get_instruction_documents_do_not(env):
    env.setenv("FISH_EMBEDDING_MODEL", QWEN)
    env.setenv("FISH_EMBED_BACKEND", "deepinfra")
    import fish.embed as embed

    seen = _fake_api(env, 1024)
    vec = embed.embed_query("dentist appointment")
    doc = embed.embed_texts(["From: Dr. Lee. Subject: appointment"])[0]
    assert seen[0][0].startswith("Instruct: ") and seen[0][0].endswith("\nQuery: dentist appointment")
    assert seen[1] == ["From: Dr. Lee. Subject: appointment"]
    assert len(vec) == 1024 and np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(doc[:2], [0.6, 0.8])


def test_openai_query_is_plain_and_wrong_size_raises(env):
    import fish.embed as embed

    seen = _fake_api(env, 1536)
    embed.embed_query("dentist")
    assert seen[0] == ["dentist"]
    env.setenv("FISH_EMBEDDING_MODEL", QWEN)
    env.setenv("FISH_EMBED_BACKEND", "deepinfra")
    _fake_api(env, 1536)
    with pytest.raises(RuntimeError, match="1536-dim vector, expected 1024"):
        embed.embed_text("x")


def test_truncation_limit_is_shared_setting(env):
    import fish.embed as embed

    env.setenv("FISH_EMBED_MAX_TOKENS", "5")
    text = "one two three four five six seven eight"
    assert embed.token_count(text) == 5
    assert embed.truncate_for_embed(text) == "one two three four five"


def test_fields_only_embedded_when_enabled(env):
    import fish.sync as sync

    calls: list[int] = []
    rows = [{"id": 1, "text_for_embed": "t", "header_json": "h", "body_text": "b"},
            {"id": 2, "text_for_embed": "u", "header_json": "", "body_text": ""}]

    class _Db:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Lock(_Db):
        pass

    env.setattr(sync, "init_db", lambda: None)
    env.setattr(sync, "db_conn", lambda: _Db())
    env.setattr(sync, "corpus_needing_embedding", lambda *a, **k: rows if not calls else [])
    env.setattr(sync, "embed_texts", lambda texts: calls.append(len(texts)) or [[0.0]] * len(texts))
    stored: list[dict] = []
    env.setattr(sync, "set_corpus_embedding",
                lambda db, i, v, **k: stored.append(k))
    import fish.config as config

    prism_calls: list[int] = []
    env.setattr(config, "active_prism_model_id", lambda: prism_calls.append(1))
    import fish.write_lock as wl

    env.setattr(wl, "fish_write_lock", lambda *a, **k: _Lock())
    sync.embed_pending(batch_size=10)
    assert calls == [2] and stored[0]["header_embedding"] is None
    # PRISM model looked up once, before the write connection (not per row:
    # its own connection would wait on ours until SQLite's busy timeout).
    assert prism_calls == [1]
    calls.clear()
    stored.clear()
    env.setenv("FISH_EMBED_FIELDS", "1")
    sync.embed_pending(batch_size=10)
    assert calls == [6] and stored[0]["header_embedding"] is not None


@pytest.fixture()
def fishdb(env):
    import fish.prism.registry as registry
    import fish.qdrant_store as qs

    created: list[str] = []
    env.setattr(registry, "ensure_collection", lambda name: created.append(name))
    env.setattr(qs, "ensure_collection", lambda name: created.append(name))
    env.setattr(qs, "get_qdrant_client",
                lambda: SimpleNamespace(get_collections=lambda: None))
    from fish.store import db_conn, init_db

    init_db()
    return db_conn, created


def _item_with_openai_vector(db):
    cur = db.execute(
        "INSERT INTO corpus_items (kind, source, source_key, text_for_embed, occurred_at, payload)"
        " VALUES ('email', 'test', 'k1', 'hello', '2026-11-01', ?)", (json.dumps({}),))
    item = int(cur.lastrowid)
    db.execute(
        "INSERT INTO corpus_raw_embeddings (item_id, embedding, updated_at) VALUES (?, ?, 'now')",
        (item, np.zeros(1536, dtype=np.float32).tobytes()))
    return item


def test_db_refuses_mixed_models_until_switched(fishdb):
    db_conn, created = fishdb
    from fish.store import corpus_needing_embedding, init_db, switch_embedding_model

    with db_conn() as db:
        db.execute("DELETE FROM fish_meta")  # as a database from before the record
        item = _item_with_openai_vector(db)
    init_db()  # still OpenAI small: recognised by vector size, fine
    with db_conn() as db:
        assert db.execute("SELECT value FROM fish_meta").fetchone()[0] == "text-embedding-3-small"

    import os

    os.environ["FISH_EMBEDDING_MODEL"] = QWEN
    try:
        with pytest.raises(RuntimeError, match="fish embed-switch"):
            init_db()
        with db_conn() as db:
            result = switch_embedding_model(db)
        assert result["old_model"] == "text-embedding-3-small"
        assert result["new_model"] == QWEN
        assert result["collection"] == "fish_legacy_qwen_qwen3_embedding_0_6b"
        assert result["collection"] in created
        assert result["items_to_embed"] == 1
        init_db()  # now consistent
        with db_conn() as db:
            kept = result["old_vectors_kept_in"]
            assert db.execute(f'SELECT COUNT(*) FROM "{kept}"').fetchone()[0] == 1
            assert db.execute("SELECT COUNT(*) FROM corpus_raw_embeddings").fetchone()[0] == 0
            assert [r["id"] for r in corpus_needing_embedding(db, limit=10)] == [item]
            with pytest.raises(RuntimeError, match="already uses"):
                switch_embedding_model(db)
    finally:
        del os.environ["FISH_EMBEDDING_MODEL"]


def test_compare_backends_uses_each_backend_even_if_env_file_names_one(env):
    """fish.env is reloaded on every call (override=True), so the comparison
    must pass the backend explicitly, not through FISH_EMBED_BACKEND."""
    import fish.config as config
    import fish.embed as embed

    env.setenv("FISH_EMBEDDING_MODEL", QWEN)
    env.setenv("FISH_EMBED_BACKEND", "deepinfra")
    env.setattr(config, "load_env", lambda: None)
    used: list[str] = []

    def fake_batch(texts, backend=None):
        backend = backend or config.embed_backend()
        used.append(backend)
        return [[1.0, 0.0] if backend == "deepinfra" else [0.0, 1.0] for _ in texts]

    env.setattr(embed, "_embed_api_batch", fake_batch)
    assert embed.compare_backends(["a", "b"], "deepinfra", "local") == [0.0, 0.0]
    assert used == ["deepinfra", "local"]
    with pytest.raises(RuntimeError, match="different"):
        embed.compare_backends(["a"], "local", "local")


def test_inactive_prism_models_get_no_collection(fishdb):
    db_conn, created = fishdb
    from fish.prism.registry import ensure_model_vec_tables

    with db_conn() as db:
        db.execute(
            "INSERT INTO retrieval_models (model_id, config_name, vec_table, created_at, active)"
            " VALUES ('p_old', 'p', 'fish_p_old', 'now', 0), ('p_on', 'p', 'fish_p_on', 'now', 1)")
        created.clear()
        ensure_model_vec_tables(db)
    assert "fish_p_on" in created and "fish_p_old" not in created
    assert "fish_legacy" in created
