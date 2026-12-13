"""Failures that used to be swallowed now surface (Ken's no-hidden-fallbacks rule):

- a folder that fails to sync for a non-sign-in reason is listed in
  stats["folder_errors"] and reported by search's sync step;
- creating a Qdrant payload index raises on anything but "already exists".
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client.http.exceptions import UnexpectedResponse


def _sync_account_with(monkeypatch, failing: dict[str, Exception]):
    import fish.sync as sync

    class _Bar(list):
        def set_postfix_str(self, *a, **k):
            pass

    class _Db:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sync, "init_db", lambda: None)
    monkeypatch.setattr(sync, "list_folders", lambda account: ["INBOX", "Broken", "Sent"])
    monkeypatch.setattr(sync, "ignore_folders_for_account", lambda account: set())
    monkeypatch.setattr(sync, "db_conn", lambda: _Db())
    monkeypatch.setattr(sync, "upsert_account", lambda *a, **k: 1)
    monkeypatch.setattr(sync, "progress_bar", lambda items, **k: _Bar(items))
    monkeypatch.setattr(sync, "progress_write", lambda msg: None)
    monkeypatch.setattr(sync, "embed_all_pending", lambda **k: 0)

    def one_folder(account, folder, *a, **k):
        if folder in failing:
            raise failing[folder]
        return {"uids": 2}

    monkeypatch.setattr(sync, "_sync_one_folder", one_folder)
    account = SimpleNamespace(
        email="ken@example.com", password="x", id=1, imap_host="h", smtp_host="h",
        username="ken", archive_folder="Archive",
    )
    return sync.sync_account(account, show_progress=False)


def test_non_auth_folder_failure_is_listed_and_others_still_sync(monkeypatch):
    stats = _sync_account_with(monkeypatch, {"Broken": RuntimeError("SELECT failed: mailbox gone")})
    assert stats["fetched"] == 4  # INBOX and Sent still synced
    assert [f["folder"] for f in stats["folder_errors"]] == ["Broken"]
    assert "mailbox gone" in stats["folder_errors"][0]["error"]
    assert "auth_error" not in stats


def test_clean_sync_has_no_folder_errors(monkeypatch):
    stats = _sync_account_with(monkeypatch, {})
    assert "folder_errors" not in stats


def test_search_sync_reports_folder_failures(monkeypatch):
    import fish.freshness as fr

    monkeypatch.setattr(fr, "require_account_passwords", lambda email=None: None)
    monkeypatch.setattr(fr, "corpus_sync_age_sec", lambda: None)
    monkeypatch.setattr(
        fr,
        "sync_all",
        lambda **k: [{
            "account": "ken@example.com", "fetched": 4, "new_or_changed": 0, "embedded": 0,
            "skipped_existing": 0, "folders": {"Broken": {"error": "mailbox gone"}},
            "folder_errors": [{"folder": "Broken", "error": "mailbox gone"}],
        }],
    )
    report = fr.ensure_search_ready()
    assert report["sync_errors"] == [
        {"account": "ken@example.com", "folder": "Broken", "error": "mailbox gone"}
    ]
    assert "Broken" in report["warning"]


class _FakeClient:
    def __init__(self, exc: Exception | None):
        self.exc = exc
        self.indexed: list[str] = []

    def get_collections(self):
        return SimpleNamespace(collections=[])

    def create_collection(self, **k):
        pass

    def create_payload_index(self, *, collection_name, field_name, field_schema):
        if self.exc is not None:
            raise self.exc
        self.indexed.append(field_name)


def _ensure(monkeypatch, exc):
    import fish.qdrant_store as qs

    client = _FakeClient(exc)
    monkeypatch.setattr(qs, "get_qdrant_client", lambda: client)
    qs.ensure_collection("test_collection")
    return client


def test_payload_index_errors_raise(monkeypatch):
    with pytest.raises(RuntimeError, match="disk full"):
        _ensure(monkeypatch, RuntimeError("disk full"))
    with pytest.raises(UnexpectedResponse):
        _ensure(monkeypatch, UnexpectedResponse(500, "Internal Server Error", b"boom", {}))


def test_payload_index_already_exists_is_fine(monkeypatch):
    _ensure(monkeypatch, UnexpectedResponse(400, "Bad Request", b'{"status":{"error":"index already exists"}}', {}))


def test_payload_indexes_created(monkeypatch):
    client = _ensure(monkeypatch, None)
    assert "account_email" in client.indexed and "unread" in client.indexed
