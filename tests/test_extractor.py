from __future__ import annotations

import pytest

from memory_gateway.config import Config
from memory_gateway.extractor import (
    apply_extraction_update,
    build_visible_conversation,
    normalize_memory_key,
    parse_extraction_update,
)
from memory_gateway.store import MemoryStore


@pytest.fixture
def store(tmp_path):
    instance = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        yield instance
    finally:
        instance.close()


def test_parse_extraction_update_handles_fences_and_bad_shapes():
    assert parse_extraction_update("") is None
    assert parse_extraction_update("no json") is None
    parsed = parse_extraction_update(
        'Here:\n```json\n{"remember": [{"key": "x", "content": "y"}], "forget": []}\n```\n'
    )
    assert parsed == {"remember": [{"key": "x", "content": "y"}], "forget": []}
    assert parse_extraction_update('{"remember": [], "forget": []}') == {
        "remember": [],
        "forget": [],
    }
    assert parse_extraction_update('{"remember": "bad", "forget": []}') is None
    assert normalize_memory_key("Favorite Color!") == "favorite_color"
    assert normalize_memory_key(" ") is None
    assert normalize_memory_key(123) is None


def test_apply_extraction_update_updates_and_forgets(store):
    config = Config()
    store.upsert_fact("The user's favorite color is teal.", key="favorite_color", source="auto")
    update = {
        "remember": [
            {
                "key": "Favorite Color!",
                "content": "The user's favorite color is navy.",
            }
        ],
        "forget": ["favorite_color"],
    }
    counts = apply_extraction_update(store, update, config)
    assert counts == {"remembered": 1, "forgotten": 0}
    facts = store.list_facts()
    assert len(facts) == 1
    assert facts[0]["key"] == "favorite_color"
    assert facts[0]["content"] == "The user's favorite color is navy."
    assert facts[0]["source"] == "auto"
    assert facts[0]["pinned"] is False

    counts = apply_extraction_update(
        store,
        {"remember": [], "forget": ["favorite_color", "missing_key"]},
        config,
    )
    assert counts == {"remembered": 0, "forgotten": 1}
    assert store.list_facts() == []


def test_apply_extraction_update_limits_and_clips(store):
    config = Config()
    items = [
        {"key": f"item_{index}", "content": "x" * (config.extract_fact_max_chars + 100)}
        for index in range(config.extract_max_items + 3)
    ]
    counts = apply_extraction_update(
        store,
        {"remember": items, "forget": []},
        config,
    )
    assert counts["remembered"] == config.extract_max_items
    facts = store.list_facts(limit=100)
    assert len(facts) == config.extract_max_items
    assert all(len(item["content"]) <= config.extract_fact_max_chars for item in facts)


def test_build_visible_conversation_drops_tools_and_reasoning():
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Visible.", "reasoning_content": "hidden"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "tool result", "tool_call_id": "x"},
    ]
    visible = build_visible_conversation(
        messages,
        "Final answer.",
        max_messages=8,
        max_chars=1000,
    )
    assert visible == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Visible."},
        {"role": "assistant", "content": "Final answer."},
    ]
