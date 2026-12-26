from __future__ import annotations

import time

import pytest

from memory_gateway.retrieval import (
    build_fts_match,
    collect_candidates,
    current_message_texts,
    estimate_request_tokens,
    estimate_tokens,
    media_stripped,
    render_block,
    tokenize_for_search,
    user_query_text,
    user_text_from_message,
)
from memory_gateway.store import MemoryStore


@pytest.fixture
def store(tmp_path):
    instance = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        yield instance
    finally:
        instance.close()


def test_tokenizer_removes_stopwords_and_fts_syntax():
    terms = tokenize_for_search('What is my favorite color? Say "OR" AND (tea) * :')
    assert terms == ["favorite", "color", "say", "tea"]
    assert build_fts_match(terms) == '"favorite" OR "color" OR "say" OR "tea"'
    assert tokenize_for_search("the and or a an is") == []
    assert build_fts_match(['foo"bar']) == '"foo""bar"'


def test_tokenizer_is_bounded_and_unique():
    text = " ".join(f"term{i}" for i in range(100)) + " term0 term1"
    terms = tokenize_for_search(text)
    assert len(terms) == 32
    assert terms[0] == "term0"
    assert len(set(terms)) == len(terms)


def test_user_text_extracts_media_placeholders():
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe these."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}},
            {"type": "text", "text": "Be brief."},
        ],
    }
    assert user_text_from_message(message) == "Describe these.\n[image]\n[video]\nBe brief."
    assert user_query_text(message) == "Describe these.\nBe brief."
    assert user_text_from_message({"role": "user", "content": "Hello"}) == "Hello"
    assert user_text_from_message({"role": "user", "content": None}) == ""


def test_current_message_texts_include_reasoning_and_tool_calls():
    messages = [
        {"role": "system", "content": "System."},
        {
            "role": "assistant",
            "content": "Visible.",
            "reasoning_content": "Hidden reasoning.",
            "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "Tool result."},
    ]
    texts = current_message_texts(messages)
    assert texts == [
        "System.",
        "Visible.",
        "Hidden reasoning.",
        '[{"id":"x","function":{"name":"f","arguments":"{}"}}]',
        "Tool result.",
    ]


def test_estimate_replaces_media_data_urls():
    body = {
        "messages": [
            {"role": "user", "content": "Look at this."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 100_000}}
                ],
            },
        ]
    }
    stripped = media_stripped(body)
    assert stripped["messages"][1]["content"][0]["image_url"]["url"] == "[media]"
    tokens = estimate_request_tokens(body)
    assert 0 < tokens < 1000
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello") > 0


def test_collect_candidates_prefers_pinned_facts(store):
    pinned = store.upsert_fact("User prefers metric units.", key="units", pinned=True)
    relevant = store.upsert_fact("User likes green tea.", key="drink")
    store.upsert_fact("Unrelated fact.", key="other")
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "What tea do I like?"}],
        "What tea do I like?",
        top_facts=8,
        top_exchanges=8,
    )
    assert [candidate.kind for candidate in candidates] == ["fact", "fact"]
    assert candidates[0].id == pinned["id"]
    assert candidates[0].pinned is True
    assert candidates[1].id == relevant["id"]
    assert candidates[1].pinned is False


def test_collect_candidates_finds_exchanges_and_skips_live_history(store):
    inserted, exchange_id = store.add_exchange(
        "My favorite color is teal.",
        "Noted, your favorite color is teal.",
        created_at=int(time.time()),
    )
    assert inserted
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "What is my favorite color?"}],
        "What is my favorite color?",
        include_exchanges=True,
    )
    assert len(candidates) == 1
    assert candidates[0].kind == "exchange"
    assert candidates[0].id == exchange_id

    covered = collect_candidates(
        store,
        [
            {"role": "user", "content": "My favorite color is teal."},
            {"role": "assistant", "content": "Noted, your favorite color is teal."},
            {"role": "user", "content": "What is my favorite color?"},
        ],
        "What is my favorite color?",
        include_exchanges=True,
    )
    assert covered == []


def test_collect_candidates_excludes_exchanges_by_default(store):
    store.add_exchange("My favorite color is teal.", "Noted.")
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "What is my favorite color?"}],
        "What is my favorite color?",
    )
    assert candidates == []


def test_collect_candidates_includes_recent_auto_facts_without_query_match(store):
    store.upsert_fact(
        "The user is planning a trip to Kyoto in January 2027.",
        key="kyoto_trip",
        source="auto",
    )
    store.upsert_fact("Unrelated manual fact.", key="manual")
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "Where am I traveling next month?"}],
        "Where am I traveling next month?",
    )
    assert len(candidates) == 1
    assert "Kyoto" in (candidates[0].content or "")
    assert candidates[0].kind == "fact"


def test_collect_candidates_skips_fact_already_present(store):
    store.upsert_fact("My favorite color is teal.", key="color", pinned=True)
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "My favorite color is teal."}],
        "favorite color",
    )
    assert candidates == []


def test_collect_candidates_limits_top_k(store):
    for index in range(12):
        store.add_exchange(
            f"Question about project {index}?",
            f"Answer about project {index}.",
            created_at=1000 + index,
        )
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "Tell me about project."}],
        "Tell me about project.",
        top_facts=8,
        top_exchanges=3,
        include_exchanges=True,
    )
    assert len(candidates) == 3
    assert all(candidate.kind == "exchange" for candidate in candidates)


def test_render_block_formats_and_respects_budget(store):
    fact = store.upsert_fact("User prefers metric units.", key="units", pinned=True)
    store.add_exchange("My favorite color is teal.", "Noted.", created_at=1000)
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "What units and favorite color?"}],
        "What units and favorite color?",
        include_exchanges=True,
    )
    block = render_block(candidates, 3000)
    assert block is not None
    assert block.text.startswith("<long_term_memory>\n")
    assert block.text.endswith("</long_term_memory>")
    assert "User prefers metric units." in block.text
    assert "Exchange: User: My favorite color is teal. / Assistant: Noted." in block.text
    assert len(block.text) <= 3000

    tiny = render_block(candidates, 100)
    assert tiny is None
    assert render_block([], 3000) is None

    clipped = render_block(candidates, 430)
    assert clipped is not None
    assert len(clipped.text) <= 430
    assert clipped.items >= 1


def test_render_block_truncates_long_items(store):
    store.upsert_fact("x" * 2000, key="long", pinned=True)
    candidates = collect_candidates(
        store,
        [{"role": "user", "content": "anything"}],
        "anything",
    )
    block = render_block(candidates, 800)
    assert block is not None
    assert len(block.text) <= 800
    assert "..." in block.text
