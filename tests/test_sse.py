from __future__ import annotations

import json

from memory_gateway.sse import AssistantCapture, SSEParser, extract_nonstream


def encode_event(data: str, *, crlf: bool = False) -> bytes:
    end = b"\r\n" if crlf else b"\n"
    return b"data: " + data.encode("utf-8") + end + end


def test_sse_parser_handles_split_chunks_and_multiline_data():
    parser = SSEParser()
    body = (
        b": keep-alive\n\n"
        b"event: completion\n"
        b"id: 1\n"
        b"data: {\"a\": 1}\n\n"
        b"data: first line\n"
        b"data: second line\n\n"
        b"data:ok\n\n"
    )
    events: list[str] = []
    for index in range(0, len(body), 3):
        events.extend(parser.feed(body[index : index + 3]))
    events.extend(parser.finish())
    assert events == ['{"a": 1}', "first line\nsecond line", "ok"]


def test_sse_parser_handles_crlf_and_split_utf8():
    parser = SSEParser()
    payload = "data: " + json.dumps({"text": "caf\u00e9 \u2615"}, ensure_ascii=False) + "\r\n\r\n"
    encoded = payload.encode("utf-8")
    events: list[str] = []
    for index in range(0, len(encoded), 2):
        events.extend(parser.feed(encoded[index : index + 2]))
    events.extend(parser.finish())
    assert len(events) == 1
    assert json.loads(events[0])["text"] == "caf\u00e9 \u2615"


def test_sse_parser_dispatches_trailing_data_without_blank_line():
    parser = SSEParser()
    assert parser.feed(b"data: tail") == []
    assert parser.finish() == ["tail"]


def _chunk(role: str = "assistant", **delta):
    return json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": None,
                    "delta": {"role": role, **delta},
                }
            ]
        }
    )


def test_assistant_capture_ignores_reasoning_and_collects_content():
    capture = AssistantCapture(max_chars=1000)
    events = [
        _chunk(content=None),
        _chunk(reasoning_content="private "),
        _chunk(reasoning_content="thoughts"),
        _chunk(content="Teal"),
        _chunk(content="."),
        json.dumps(
            {
                "choices": [
                    {"index": 0, "finish_reason": "stop", "delta": {}}
                ]
            }
        ),
        json.dumps({"choices": [], "usage": {"total_tokens": 5}}),
        "[DONE]",
    ]
    body = b"".join(encode_event(event) for event in events)
    for index in range(0, len(body), 11):
        capture.feed_bytes(body[index : index + 11])
    capture.finish()
    assert capture.visible_text() == "Teal."
    assert capture.saw_done is True


def test_assistant_capture_rejects_tool_calls_and_non_stop_finish():
    capture = AssistantCapture(max_chars=1000)
    capture.feed_bytes(encode_event(_chunk(tool_calls=[{"index": 0}])))
    capture.feed_bytes(
        encode_event(
            json.dumps(
                {
                    "choices": [
                        {"index": 0, "finish_reason": "tool_calls", "delta": {}}
                    ]
                }
            )
        )
    )
    capture.finish()
    assert capture.visible_text() is None

    length_capture = AssistantCapture(max_chars=1000)
    length_capture.feed_bytes(encode_event(_chunk(content="Partial")))
    length_capture.feed_bytes(
        encode_event(
            json.dumps(
                {
                    "choices": [
                        {"index": 0, "finish_reason": "length", "delta": {}}
                    ]
                }
            )
        )
    )
    length_capture.finish()
    assert length_capture.visible_text() is None

    empty_capture = AssistantCapture(max_chars=1000)
    empty_capture.feed_bytes(encode_event(_chunk(content="   ")))
    empty_capture.finish()
    assert empty_capture.visible_text() is None


def test_assistant_capture_overflow_drops_answer():
    capture = AssistantCapture(max_chars=5)
    capture.feed_bytes(encode_event(_chunk(content="123456")))
    capture.finish()
    assert capture.overflow is True
    assert capture.visible_text() is None


def test_extract_nonstream():
    good = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Answer."},
            }
        ]
    }
    assert extract_nonstream(json.dumps(good).encode(), 100) == "Answer."

    tool_call = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "x"}],
                },
            }
        ]
    }
    assert extract_nonstream(json.dumps(tool_call).encode(), 100) is None

    length = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Cut"},
            }
        ]
    }
    assert extract_nonstream(json.dumps(length).encode(), 100) is None
    assert extract_nonstream(b"not-json", 100) is None
    assert extract_nonstream(json.dumps(good).encode(), 3) is None


def test_assistant_capture_handles_nonstandard_data_without_crashing():
    capture = AssistantCapture(max_chars=1000)
    capture.feed_bytes(b"data: not-json\n\n")
    capture.feed_bytes(b"data: [DONE]\n\n")
    capture.finish()
    assert capture.visible_text() is None
