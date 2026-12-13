"""init_db runs on every CLI command and every embed batch, so it must not redo
the old messages -> corpus migration each time. Copies of one mail in several
folders share one corpus item, so "fewer corpus items than messages" is the
normal state and is no reason to re-upsert every message."""

from __future__ import annotations

import pytest


@pytest.fixture()
def fishdb(monkeypatch, tmp_path):
    import fish.prism.registry as registry
    import fish.qdrant_store as qdrant_store

    (tmp_path / "data").mkdir()
    monkeypatch.setattr(qdrant_store, "ensure_collection", lambda *a, **k: None)
    monkeypatch.setattr(registry, "ensure_collection", lambda *a, **k: None)
    from fish.store import db_conn, init_db

    init_db()
    return db_conn


def _parsed():
    from fish.parse import ParsedMessage

    return ParsedMessage(
        subject="Lunch", from_addrs=["a@example.com"], to_addrs=["ken@example.com"],
        cc_addrs=[], message_id="<m1@example.com>", in_reply_to="", date="2026-11-01",
        flags=[], body_text="see you at noon", body_for_embed="see you at noon",
        content_hash="h1",
    )


def test_second_init_db_does_not_reupsert_messages(fishdb, monkeypatch):
    import fish.store as store

    with fishdb() as db:
        store.upsert_account(db, 1, "ken@seehart.com", "imap", "smtp", "ken", "Archive")
        store.upsert_message(db, 1, "INBOX", 1, _parsed())
        store.upsert_message(db, 1, "Archive", 7, _parsed())  # same mail, 2nd folder
        emails = db.execute("SELECT COUNT(*) FROM corpus_items WHERE kind='email'").fetchone()[0]
        msgs = db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert (emails, msgs) == (1, 2)

    calls = []
    real = store._upsert_email_corpus_from_row
    monkeypatch.setattr(store, "_upsert_email_corpus_from_row",
                        lambda db, row: calls.append(row["id"]) or real(db, row))
    store.init_db()
    assert calls == []


def test_unmapped_message_is_migrated_once(fishdb, monkeypatch):
    import fish.store as store

    with fishdb() as db:
        store.upsert_account(db, 1, "ken@seehart.com", "imap", "smtp", "ken", "Archive")
        db.execute(
            "INSERT INTO messages (account_id, folder, uid, message_id, in_reply_to, subject,"
            " from_addr, to_addrs, cc_addrs, date, flags, body_text, body_for_embed,"
            " content_hash) VALUES (1, 'INBOX', 3, '<old@example.com>', '', 'Old', "
            "'b@example.com', '[]', '[]', '2020-01-01', '[]', 'old mail', 'old mail', 'h0')")
    calls = []
    real = store._upsert_email_corpus_from_row
    monkeypatch.setattr(store, "_upsert_email_corpus_from_row",
                        lambda db, row: calls.append(row["id"]) or real(db, row))
    store.init_db()
    store.init_db()
    assert len(calls) == 1
    with fishdb() as db:
        cid = db.execute("SELECT canonical_id FROM messages WHERE uid = 3").fetchone()[0]
        assert cid
        assert db.execute("SELECT COUNT(*) FROM corpus_items WHERE source_key = ?",
                          (cid,)).fetchone()[0] == 1
