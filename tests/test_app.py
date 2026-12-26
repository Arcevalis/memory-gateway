from __future__ import annotations

import asyncio
import json

from memory_gateway.config import Config
from memory_gateway.extractor import EXTRACTION_MARKER
from memory_gateway.retrieval import SILENT_MEMORY_POLICY


AUTH = {"Authorization": "Bearer test-token"}


def chat_payload(messages, **extra):
    payload = {"model": "mock-model", "messages": messages, "stream": False}
    payload.update(extra)
    return payload


async def get_stats(client):
    response = await client.get("/memory/stats", headers=AUTH)
    assert response.status_code == 200
    return response.json()


def lower_headers(headers):
    return {key.lower(): value for key, value in headers.items()}


async def test_health_auth_and_header_stripping(gateway):
    client, state, app = gateway
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    healthz = await client.get("/memory/healthz")
    assert healthz.status_code == 200
    assert healthz.json()["db"] == "ok"
    assert healthz.json()["upstream"] == "ok"

    assert (await client.get("/memory/stats")).status_code == 401
    unauthorized = await client.post(
        "/v1/chat/completions",
        json=chat_payload([{"role": "user", "content": "Hello"}]),
    )
    assert unauthorized.status_code == 401
    assert state.chat_requests == []

    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Hello"}]),
    )
    assert response.status_code == 200
    received_headers = lower_headers(state.chat_requests[0]["headers"])
    assert "authorization" not in received_headers
    assert received_headers["accept-encoding"] == "identity"


async def test_cross_conversation_memory_is_injected(gateway):
    client, state, app = gateway
    state.queue_chat(kind="json", content="Noted, your favorite color is teal.")
    state.queue_chat(kind="json", content="Teal.")

    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "My favorite color is teal. Please remember it."}]
        ),
    )
    assert first.status_code == 200
    assert first.json()["choices"][0]["message"]["content"] == "Noted, your favorite color is teal."
    assert len(state.chat_requests[0]["json"]["messages"]) == 1
    assert (await get_stats(client))["exchanges"] == 1

    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "What is my favorite color? Answer in one word."}]
        ),
    )
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "Teal."
    injected_messages = state.chat_requests[1]["json"]["messages"]
    assert [message["role"] for message in injected_messages] == ["system", "user"]
    memory_message = injected_messages[0]["content"]
    assert memory_message.startswith("<long_term_memory>")
    assert "favorite color is teal" in memory_message.lower()
    assert injected_messages[-1]["content"] == "What is my favorite color? Answer in one word."

    exchanges = (await client.get("/memory/exchanges", headers=AUTH)).json()["exchanges"]
    assert len(exchanges) == 2
    assert all("reasoning_content" not in item for item in exchanges)
    assert all(
        "secret" not in item["assistant_text"].lower() for item in exchanges
    )


async def test_live_history_prevents_reinjection(gateway):
    client, state, app = gateway
    app.state.store.add_exchange(
        "My favorite color is teal.",
        "Noted, your favorite color is teal.",
        created_at=1000,
    )
    messages = [
        {"role": "user", "content": "My favorite color is teal."},
        {"role": "assistant", "content": "Noted, your favorite color is teal."},
        {"role": "user", "content": "What is my favorite color?"},
    ]
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(messages),
    )
    assert response.status_code == 200
    upstream_messages = state.chat_requests[0]["json"]["messages"]
    assert upstream_messages == messages
    assert all(message["role"] != "system" for message in upstream_messages)


async def test_pinned_fact_api_injection_and_search(gateway):
    client, state, app = gateway
    assert (await client.post("/memory/facts", json={"content": "x"})).status_code == 401
    created = await client.post(
        "/memory/facts",
        headers=AUTH,
        json={"content": "User's favorite color is teal.", "key": "color", "pinned": True},
    )
    assert created.status_code == 200
    fact = created.json()["fact"]
    assert fact["pinned"] is True

    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "What is my favorite color? Answer in one word."}]
        ),
    )
    assert response.status_code == 200
    upstream_messages = state.chat_requests[0]["json"]["messages"]
    assert [message["role"] for message in upstream_messages] == ["system", "user"]
    assert "favorite color is teal" in upstream_messages[0]["content"].lower()
    assert "Fact:" in upstream_messages[0]["content"]

    listed = await client.get("/memory/facts", headers=AUTH)
    assert listed.status_code == 200
    assert listed.json()["facts"][0]["key"] == "color"
    search = await client.get("/memory/search", headers=AUTH, params={"q": "favorite color"})
    assert search.status_code == 200
    assert search.json()["facts"][0]["id"] == fact["id"]

    deleted = await client.delete(f"/memory/facts/{fact['id']}", headers=AUTH)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert (await client.delete(f"/memory/facts/{fact['id']}", headers=AUTH)).status_code == 404
    bad = await client.post(
        "/memory/facts",
        headers=AUTH,
        json={"content": "  "},
    )
    assert bad.status_code == 400


async def test_sse_bytes_are_preserved_and_reasoning_is_not_archived(gateway):
    client, state, app = gateway
    await client.post(
        "/memory/facts",
        headers=AUTH,
        json={"content": "User's favorite color is teal.", "key": "color", "pinned": True},
    )
    state.queue_chat(
        kind="sse",
        reasoning=["thinking ", "about memory"],
        content=["Teal", "."],
        finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        chunk_size=13,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look something up.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Earlier question?"},
        {
            "role": "assistant",
            "content": "Earlier answer.",
            "reasoning_content": "private old reasoning",
        },
        {"role": "user", "content": "What is my favorite color? Answer in one word."},
    ]
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            messages,
            stream=True,
            tools=tools,
            chat_template_kwargs={"reasoning_effort": "high"},
            stream_options={"include_usage": True},
        ),
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == state.sse_bodies[-1]

    received = state.chat_requests[0]["json"]
    assert received["tools"] == tools
    assert received["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert received["stream_options"] == {"include_usage": True}
    upstream_messages = received["messages"]
    assert upstream_messages[2]["reasoning_content"] == "private old reasoning"
    assert upstream_messages[3]["role"] == "system"
    assert "favorite color is teal" in upstream_messages[3]["content"].lower()
    assert upstream_messages[4]["role"] == "user"

    exchanges = (await client.get("/memory/exchanges", headers=AUTH)).json()["exchanges"]
    assert len(exchanges) == 1
    assert exchanges[0]["assistant_text"] == "Teal."
    assert "thinking" not in exchanges[0]["assistant_text"]
    assert exchanges[0]["user_text"] == "What is my favorite color? Answer in one word."


async def test_tool_call_responses_are_not_archived_until_final_answer(gateway):
    client, state, app = gateway
    state.queue_chat(
        kind="sse",
        tool_calls=True,
        finish_reason="tool_calls",
        done=True,
    )
    state.queue_chat(kind="json", content="Final answer.", finish_reason="stop")
    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "Look it up."}],
            stream=True,
        ),
    )
    assert first.status_code == 200
    assert (await get_stats(client))["exchanges"] == 0

    tool_history = [
        {"role": "user", "content": "Look it up."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    ]
    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(tool_history),
    )
    assert second.status_code == 200
    exchanges = (await client.get("/memory/exchanges", headers=AUTH)).json()["exchanges"]
    assert len(exchanges) == 1
    assert exchanges[0]["user_text"] == "Look it up."
    assert exchanges[0]["assistant_text"] == "Final answer."


async def test_truncated_empty_and_error_responses_are_not_archived(gateway):
    client, state, app = gateway
    state.queue_chat(
        kind="sse",
        content=["partial"],
        finish_reason="length",
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Write."}], stream=True),
    )
    assert response.status_code == 200
    assert (await get_stats(client))["exchanges"] == 0

    state.queue_chat(kind="json", content="", finish_reason="stop")
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Empty."}]),
    )
    assert response.status_code == 200
    assert (await get_stats(client))["exchanges"] == 0

    state.queue_chat(kind="error", status=500)
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Fail."}]),
    )
    assert response.status_code == 500
    assert (await get_stats(client))["exchanges"] == 0


async def test_non_chat_pass_through_and_404_preservation(gateway):
    client, state, app = gateway
    models = await client.get("/v1/models", headers=AUTH, params={"details": "1"})
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "mock-model"
    recorded = [item for item in state.proxy_requests if item["path"] == "/v1/models"]
    assert recorded and recorded[-1]["query"] == "details=1"
    assert "authorization" not in lower_headers(recorded[-1]["headers"])

    v0 = await client.get("/api/v0/models", headers=AUTH)
    assert v0.status_code == 404
    responses_get = await client.get("/v1/responses", headers=AUTH)
    assert responses_get.status_code == 404
    responses_post = await client.post("/v1/responses", headers=AUTH, json={"input": "hi"})
    assert responses_post.status_code == 404

    props = await client.get("/props", headers=AUTH)
    assert props.status_code == 200
    assert props.json()["default_generation_settings"]["n_ctx"] == state.n_ctx
    assert (await client.get("/props")).status_code == 401

    completion_body = {"model": "mock-model", "prompt": "hi", "max_tokens": 4}
    completion = await client.post("/v1/completions", headers=AUTH, json=completion_body)
    assert completion.status_code == 200
    recorded_completion = [
        item for item in state.proxy_requests if item["path"] == "/v1/completions"
    ]
    assert len(recorded_completion) == 1
    assert recorded_completion[0]["json"] == completion_body
    assert (await get_stats(client))["exchanges"] == 0


async def test_malformed_chat_body_is_forwarded_unchanged(gateway):
    client, state, app = gateway
    invalid = b'{"model": "mock-model", "messages": ['
    response = await client.post(
        "/v1/chat/completions",
        headers={**AUTH, "content-type": "application/json"},
        content=invalid,
    )
    assert response.status_code == 400
    assert len(state.chat_requests) == 1
    assert state.chat_requests[0]["raw"] == invalid
    assert (await get_stats(client))["exchanges"] == 0


async def test_media_turn_archives_placeholders_not_base64(gateway):
    client, state, app = gateway
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }
    state.queue_chat(kind="json", content="It looks like an image.", finish_reason="stop")
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([message]),
    )
    assert response.status_code == 200
    exchanges = (await client.get("/memory/exchanges", headers=AUTH)).json()["exchanges"]
    assert len(exchanges) == 1
    assert exchanges[0]["user_text"] == "Describe this image.\n[image]"
    assert "data:image" not in exchanges[0]["user_text"]


async def test_oversized_body_is_passed_through_without_memory(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(max_body_bytes=200_000)
    large_text = "x" * 300_000
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": large_text}]),
    )
    assert response.status_code == 200
    assert len(state.chat_requests) == 1
    assert len(state.chat_requests[0]["raw"]) > 200_000
    assert (await get_stats(client))["exchanges"] == 0


async def test_chunked_chat_body_is_passed_through_without_memory(gateway):
    client, state, app = gateway
    payload = chat_payload([{"role": "user", "content": "Chunked body."}])
    encoded = json.dumps(payload).encode("utf-8")

    async def chunks():
        yield encoded[:17]
        yield encoded[17:]

    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        content=chunks(),
    )
    assert response.status_code == 200
    assert len(state.chat_requests) == 1
    assert state.chat_requests[0]["json"]["messages"] == [
        {"role": "user", "content": "Chunked body."}
    ]
    assert (await get_stats(client))["exchanges"] == 0


async def test_two_large_bodies_use_the_parse_gate(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(max_body_bytes=200_000, large_body_bytes=100)
    first_payload = chat_payload(
        [{"role": "user", "content": "First large body " + "x" * 500}]
    )
    second_payload = chat_payload(
        [{"role": "user", "content": "Second large body " + "y" * 500}]
    )
    first, second = await asyncio.gather(
        client.post("/v1/chat/completions", headers=AUTH, json=first_payload),
        client.post("/v1/chat/completions", headers=AUTH, json=second_payload),
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert len(state.chat_requests) == 2
    assert (await get_stats(client))["exchanges"] == 2


async def test_context_guard_skips_injection_when_prompt_is_too_large(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(n_ctx_fallback=300)
    state.props_fail = True
    await client.post(
        "/memory/facts",
        headers=AUTH,
        json={"content": "User's favorite color is teal.", "key": "color", "pinned": True},
    )
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "What is my favorite color? Answer in one word."}]
        ),
    )
    assert response.status_code == 200
    upstream_messages = state.chat_requests[0]["json"]["messages"]
    assert [message["role"] for message in upstream_messages] == ["user"]


async def test_memory_healthz_reports_upstream_down(gateway):
    client, state, app = gateway
    state.health_ok = False
    healthz = await client.get("/memory/healthz")
    assert healthz.status_code == 503
    assert healthz.json()["upstream"] == "down"


async def test_memory_export_import_api(gateway):
    client, state, app = gateway
    await client.post(
        "/memory/facts",
        headers=AUTH,
        json={"content": "User prefers Celsius.", "key": "units", "pinned": True},
    )
    exported = await client.get("/memory/export", headers=AUTH)
    assert exported.status_code == 200
    data = exported.json()
    assert data["facts"][0]["key"] == "units"
    assert "exchanges" in data
    imported = await client.post("/memory/import", headers=AUTH, json=data)
    assert imported.status_code == 200
    assert imported.json()["facts"] == 1
    import_stats = await get_stats(client)
    assert import_stats["facts"] == 1


def test_default_memory_policy_flags():
    config = Config()
    assert config.auto_extract is True
    assert config.inject_exchanges is False
    assert config.silent_memory is True


async def test_silent_memory_policy_is_injected_but_not_visible(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=False,
        silent_memory=True,
        inject_exchanges=False,
    )
    state.queue_chat(kind="json", content="Plain answer.")
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ]
        ),
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Plain answer."
    assert SILENT_MEMORY_POLICY not in response.text
    upstream_messages = state.chat_requests[0]["json"]["messages"]
    assert upstream_messages[0]["content"] == "You are helpful."
    assert upstream_messages[1] == {"role": "system", "content": SILENT_MEMORY_POLICY}
    assert upstream_messages[2] == {"role": "user", "content": "Hello"}
    exchanges = (await client.get("/memory/exchanges", headers=AUTH)).json()["exchanges"]
    assert len(exchanges) == 1
    assert exchanges[0]["user_text"] == "Hello"
    assert SILENT_MEMORY_POLICY not in exchanges[0]["user_text"]


async def test_raw_exchanges_are_not_injected_when_curated_only(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=False,
        silent_memory=False,
        inject_exchanges=False,
    )
    app.state.store.add_exchange("My favorite color is teal.", "Noted.")
    messages = [{"role": "user", "content": "What is my favorite color?"}]
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(messages),
    )
    assert response.status_code == 200
    assert state.chat_requests[0]["json"]["messages"] == messages


async def test_auto_extraction_saves_and_recalls_a_fact(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=True,
        silent_memory=False,
        inject_exchanges=False,
    )
    state.queue_chat(kind="json", content="Noted.")
    state.queue_chat(kind="json", content="Teal.")
    state.queue_extraction(
        {
            "remember": [
                {
                    "key": "favorite_color",
                    "content": "User's favorite color is teal.",
                }
            ],
            "forget": [],
        }
    )
    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "My favorite color is teal. Please remember it."}]
        ),
    )
    assert first.status_code == 200
    assert first.json()["choices"][0]["message"]["content"] == "Noted."
    await app.state.extractor.wait_idle(5.0)

    stats = await get_stats(client)
    assert stats["facts"] == 1
    assert stats["exchanges"] == 1
    facts = (await client.get("/memory/facts", headers=AUTH)).json()["facts"]
    assert facts[0]["key"] == "favorite_color"
    assert facts[0]["source"] == "auto"
    assert facts[0]["pinned"] is False
    assert len(state.extraction_requests) == 1
    extraction = state.extraction_requests[0]["json"]
    assert EXTRACTION_MARKER in extraction["messages"][0]["content"]
    assert "favorite color is teal" in extraction["messages"][1]["content"].lower()

    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "What is my favorite color? Answer in one word."}]
        ),
    )
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "Teal."
    second_upstream = state.chat_requests[1]["json"]["messages"]
    assert [message["role"] for message in second_upstream] == ["system", "user"]
    assert "User's favorite color is teal." in second_upstream[0]["content"]
    assert "Exchange:" not in second_upstream[0]["content"]


async def test_auto_extraction_honors_explicit_forget(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=True,
        silent_memory=False,
        inject_exchanges=False,
    )
    app.state.store.upsert_fact(
        "User's favorite color is teal.",
        key="favorite_color",
        source="auto",
    )
    state.queue_chat(kind="json", content="Okay.")
    state.queue_extraction({"remember": [], "forget": ["favorite_color"]})
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Forget my favorite color."}]),
    )
    assert response.status_code == 200
    await app.state.extractor.wait_idle(5.0)
    stats = await get_stats(client)
    assert stats["facts"] == 0
    assert stats["exchanges"] == 1
    assert "favorite_color" in state.extraction_requests[0]["json"]["messages"][1]["content"]


async def test_pending_extraction_is_awaited_before_next_recall(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=True,
        silent_memory=False,
        inject_exchanges=False,
    )
    state.queue_chat(kind="json", content="Noted.")
    state.queue_chat(kind="json", content="Teal.")
    state.queue_extraction(
        {
            "remember": [
                {
                    "key": "favorite_color",
                    "content": "User's favorite color is teal.",
                }
            ],
            "forget": [],
        },
        delay=0.4,
    )
    first = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "My favorite color is teal. Please remember it."}]
        ),
    )
    assert first.status_code == 200
    second = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload(
            [{"role": "user", "content": "What is my favorite color? Answer in one word."}]
        ),
    )
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "Teal."
    second_messages = state.chat_requests[1]["json"]["messages"]
    assert [message["role"] for message in second_messages] == ["system", "user"]
    assert "User's favorite color is teal." in second_messages[0]["content"]


async def test_invalid_extraction_output_does_not_break_chat(gateway_factory):
    factory, state = gateway_factory
    app, client = await factory(
        auto_extract=True,
        silent_memory=False,
        inject_exchanges=False,
    )
    state.queue_chat(kind="json", content="Still works.")
    state.queue_extraction("not valid json")
    response = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json=chat_payload([{"role": "user", "content": "Remember something."}]),
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Still works."
    await app.state.extractor.wait_idle(5.0)
    stats = await get_stats(client)
    assert stats["facts"] == 0
    assert stats["exchanges"] == 1
