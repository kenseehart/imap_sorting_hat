"""Keep tests off the real ~/.config/fish: load_env() reloads fish.env with
override=True, which would replace the paths and model each test sets (and
point tests at the live fish.db)."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_user_fish_env(tmp_path, monkeypatch):
    import fish.config as config

    monkeypatch.setattr(config, "ENV_PATH", tmp_path / "no-fish.env")
    for var in ("FISH_DATA_DIR", "FISH_DB_PATH", "FISH_EMBEDDING_MODEL", "FISH_EMBED_BACKEND",
                "FISH_EMBED_MAX_TOKENS", "FISH_EMBED_FIELDS", "FISH_PRISM_MODEL",
                "FISH_QDRANT_URL", "FISH_QDRANT_PATH", "DEEPINFRA_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FISH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FISH_DB_PATH", str(tmp_path / "data" / "fish.db"))
