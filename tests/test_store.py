from __future__ import annotations

import sqlite3

import pytest

from memory_gateway.store import MemoryStore, SCHEMA_VERSION, pair_hash


@pytest.fixture
def store(tmp_path):
    instance = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        yield instance
    finally:
        instance.close()


def test_fact_upsert_update_delete_and_fts(store):
    first = store.upsert_fact("User likes tea.", key="drink", pinned=True, source="manual")
    second = store.upsert_fact("User likes coffee.", key="drink", pinned=True)
    assert first["id"] == second["id"]
    assert second["content"] == "User likes coffee."
    assert second["source"] == "manual"
    assert second["pinned"] is True

    rows = store.search_facts('"tea"')
    assert rows == []
    rows = store.search_facts('"coffee"')
    assert [row["id"] for row in rows] == [first["id"]]
    assert rows[0]["rank"] <= 0

    assert store.delete_fact(first["id"]) is True
    assert store.search_facts('"coffee"') == []
    assert store.delete_fact(first["id"]) is False


def test_facts_without_keys_and_pinned_listing(store):
    one = store.upsert_fact("First fact.")
    two = store.upsert_fact("Second fact.", pinned=True)
    assert one["key"] is None
    three = store.upsert_fact("Another fact.")
    assert three["id"] != one["id"]
    assert [item["id"] for item in store.pinned_facts()] == [two["id"]]
    assert {item["id"] for item in store.list_facts()} == {one["id"], two["id"], three["id"]}


def test_fact_search_uses_porter_stemming(store):
    fact = store.upsert_fact("User likes green tea.", key="drink")
    assert [row["id"] for row in store.search_facts('"like"')] == [fact["id"]]
    assert [row["id"] for row in store.search_facts('"likes"')] == [fact["id"]]
    assert store.get_fact_by_key("drink")["id"] == fact["id"]
    assert store.delete_fact_by_key("drink") is True
    assert store.get_fact_by_key("drink") is None


def test_exchange_dedupe_and_delete(store):
    inserted, first_id = store.add_exchange(
        "My favorite color is teal.",
        "Noted.",
        conversation_hint="chat-1",
        created_at=1000,
    )
    assert inserted is True
    duplicate, second_id = store.add_exchange(
        "My favorite color is teal.",
        "Noted.",
        conversation_hint="chat-2",
        created_at=2000,
    )
    assert duplicate is False
    assert second_id == first_id
    assert store.stats()["exchanges"] == 1

    rows = store.search_exchanges('"teal"')
    assert len(rows) == 1
    assert rows[0]["conversation_hint"] == "chat-1"
    assert rows[0]["created_at"] == 1000
    assert store.delete_exchange(first_id) is True
    assert store.search_exchanges('"teal"') == []
    assert store.delete_exchange(first_id) is False


def test_exchange_pair_hash_is_stable():
    assert pair_hash("a", "b") == pair_hash("a", "b")
    assert pair_hash("a", "b") != pair_hash("a", "b ")
    assert pair_hash("\x00", "") != pair_hash("", "\x00")


def test_export_import_round_trip(store, tmp_path):
    store.upsert_fact("User prefers Celsius.", key="units", pinned=True, source="manual")
    store.add_exchange("Question?", "Answer.", conversation_hint="chat-a", created_at=1234)
    exported = store.export_data()
    assert exported["facts"][0]["content"] == "User prefers Celsius."
    assert exported["exchanges"][0]["user_text"] == "Question?"

    other = MemoryStore(tmp_path / "copy.sqlite3")
    try:
        result = other.import_data(exported)
        assert result == {"facts": 1, "exchanges": 1}
        assert other.stats()["facts"] == 1
        assert other.stats()["exchanges"] == 1
        assert other.search_facts('"Celsius"')
        assert other.search_exchanges('"Question"')
        again = other.import_data(exported)
        assert again["exchanges"] == 0
        assert other.stats()["exchanges"] == 1
    finally:
        other.close()


def test_import_rejects_bad_payloads(store):
    with pytest.raises(ValueError):
        store.import_data({"facts": [{"content": ""}]})
    with pytest.raises(ValueError):
        store.import_data({"exchanges": [{"user_text": "x"}]})
    with pytest.raises(ValueError):
        store.import_data({"facts": "not-a-list"})
    with pytest.raises(ValueError):
        store.add_exchange("", "answer")
    with pytest.raises(ValueError):
        store.upsert_fact("   ")


def test_schema_version_and_health(store):
    assert store.health() is True
    assert store.stats()["schema_version"] == SCHEMA_VERSION
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
