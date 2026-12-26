use memory_gateway::sse::{AssistantCapture, SSEParser, extract_nonstream};
use serde_json::{Value, json};

fn encode_event(data: &str) -> Vec<u8> {
    encode_event_with(data, false)
}

fn encode_event_with(data: &str, crlf: bool) -> Vec<u8> {
    let end: &[u8] = if crlf { b"\r\n" } else { b"\n" };
    let mut encoded = Vec::with_capacity(data.len() + 8);
    encoded.extend_from_slice(b"data: ");
    encoded.extend_from_slice(data.as_bytes());
    encoded.extend_from_slice(end);
    encoded.extend_from_slice(end);
    encoded
}

/// Port of the Python test helper `_chunk`: a streaming delta chunk with
/// `role: "assistant"`, `finish_reason: null`, and the given delta fields.
fn chunk(delta: Value) -> String {
    let mut delta_obj = serde_json::Map::new();
    delta_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
    if let Value::Object(extra) = delta {
        for (key, value) in extra {
            delta_obj.insert(key, value);
        }
    }
    let mut choice = serde_json::Map::new();
    choice.insert("index".to_owned(), json!(0));
    choice.insert("finish_reason".to_owned(), Value::Null);
    choice.insert("delta".to_owned(), Value::Object(delta_obj));
    let mut root = serde_json::Map::new();
    root.insert(
        "choices".to_owned(),
        Value::Array(vec![Value::Object(choice)]),
    );
    Value::Object(root).to_string()
}

/// A chunk that only carries a finish reason and an empty delta.
fn finish_chunk(reason: &str) -> String {
    json!({
        "choices": [{
            "index": 0,
            "finish_reason": reason,
            "delta": {},
        }]
    })
    .to_string()
}

/// A non-streaming response body with `finish_reason: "stop"` and the given
/// message content value.
fn stop_body(content: Value) -> Vec<u8> {
    json!({
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": content},
        }]
    })
    .to_string()
    .into_bytes()
}

// ---------------------------------------------------------------------------
// Ported Python tests
// ---------------------------------------------------------------------------

#[test]
fn sse_parser_handles_split_chunks_and_multiline_data() {
    let mut parser = SSEParser::new();
    let body: &[u8] = br#": keep-alive

event: completion
id: 1
data: {"a": 1}

data: first line
data: second line

data:ok

"#;
    let mut events = Vec::new();
    for part in body.chunks(3) {
        events.extend(parser.feed(part));
    }
    events.extend(parser.finish());
    assert_eq!(events, vec![r#"{"a": 1}"#, "first line\nsecond line", "ok"]);
}

#[test]
fn sse_parser_handles_crlf_and_split_utf8() {
    let mut parser = SSEParser::new();
    let payload = json!({"text": "café ☕"}).to_string();
    let encoded = encode_event_with(&payload, true);
    let mut events = Vec::new();
    for part in encoded.chunks(2) {
        events.extend(parser.feed(part));
    }
    events.extend(parser.finish());
    assert_eq!(events.len(), 1);
    let parsed: Value = serde_json::from_str(&events[0]).expect("event payload should be JSON");
    assert_eq!(parsed.get("text").and_then(Value::as_str), Some("café ☕"));
}

#[test]
fn sse_parser_dispatches_trailing_data_without_blank_line() {
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: tail").is_empty());
    assert_eq!(parser.finish(), vec!["tail"]);
}

#[test]
fn assistant_capture_ignores_reasoning_and_collects_content() {
    let mut capture = AssistantCapture::new(1000);
    let events = [
        chunk(json!({"content": null})),
        chunk(json!({"reasoning_content": "private "})),
        chunk(json!({"reasoning_content": "thoughts"})),
        chunk(json!({"content": "Teal"})),
        chunk(json!({"content": "."})),
        json!({"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}]}).to_string(),
        json!({"choices": [], "usage": {"total_tokens": 5}}).to_string(),
        "[DONE]".to_owned(),
    ];
    let mut body = Vec::new();
    for event in &events {
        body.extend_from_slice(&encode_event(event));
    }
    for part in body.chunks(11) {
        capture.feed_bytes(part);
    }
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("Teal."));
    assert!(capture.saw_done());
    assert_eq!(capture.finish_reason(), Some("stop"));
    assert!(!capture.saw_tool_calls());
    assert!(!capture.overflow());
}

#[test]
fn assistant_capture_rejects_tool_calls_and_non_stop_finish() {
    let mut capture = AssistantCapture::new(1000);
    capture.feed_bytes(&encode_event(&chunk(json!({"tool_calls": [{"index": 0}]}))));
    capture.feed_bytes(&encode_event(
        &json!({"choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {}}]}).to_string(),
    ));
    capture.finish();
    assert!(capture.visible_text().is_none());
    assert!(capture.saw_tool_calls());
    assert_eq!(capture.finish_reason(), Some("tool_calls"));

    let mut length_capture = AssistantCapture::new(1000);
    length_capture.feed_bytes(&encode_event(&chunk(json!({"content": "Partial"}))));
    length_capture.feed_bytes(&encode_event(
        &json!({"choices": [{"index": 0, "finish_reason": "length", "delta": {}}]}).to_string(),
    ));
    length_capture.finish();
    assert!(length_capture.visible_text().is_none());
    assert_eq!(length_capture.finish_reason(), Some("length"));
    assert!(!length_capture.saw_tool_calls());

    let mut empty_capture = AssistantCapture::new(1000);
    empty_capture.feed_bytes(&encode_event(&chunk(json!({"content": "   "}))));
    empty_capture.finish();
    assert!(empty_capture.visible_text().is_none());
    assert_eq!(empty_capture.finish_reason(), None);
}

#[test]
fn assistant_capture_overflow_drops_answer() {
    let mut capture = AssistantCapture::new(5);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "123456"}))));
    capture.finish();
    assert!(capture.overflow());
    assert!(capture.visible_text().is_none());
    assert_eq!(capture.finish_reason(), None);
}

#[test]
fn extract_nonstream_basic_cases() {
    let good = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Answer."},
        }]
    });
    assert_eq!(
        extract_nonstream(good.to_string().as_bytes(), 100).as_deref(),
        Some("Answer.")
    );

    let tool_call = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "x"}],
            },
        }]
    });
    assert!(extract_nonstream(tool_call.to_string().as_bytes(), 100).is_none());

    let length = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "length",
            "message": {"role": "assistant", "content": "Cut"},
        }]
    });
    assert!(extract_nonstream(length.to_string().as_bytes(), 100).is_none());
    assert!(extract_nonstream(b"not-json", 100).is_none());
    assert!(extract_nonstream(good.to_string().as_bytes(), 3).is_none());
}

#[test]
fn assistant_capture_handles_nonstandard_data_without_crashing() {
    let mut capture = AssistantCapture::new(1000);
    capture.feed_bytes(b"data: not-json\n\n");
    capture.feed_bytes(b"data: [DONE]\n\n");
    capture.finish();
    assert!(capture.visible_text().is_none());
    assert!(capture.saw_done());
}

// ---------------------------------------------------------------------------
// SSE parser edge cases
// ---------------------------------------------------------------------------

#[test]
fn sse_parser_handles_data_field_variants_and_ignores_comments() {
    let mut parser = SSEParser::new();
    let body = concat!(
        ": comment\n",
        "event: message\n",
        "id: 7\n",
        "retry: 1000\n",
        "data:  leading space kept once\n",
        "data:no-space\n",
        "data:\n",
        "\n",
        "data\n",
        "\n",
    );
    assert_eq!(
        parser.feed(body.as_bytes()),
        vec![" leading space kept once\nno-space\n", ""]
    );
    assert!(parser.finish().is_empty());

    // Comments, non-data fields, and blank lines alone never dispatch.
    assert!(parser.feed(b": only comment\n\n").is_empty());
    assert!(parser.feed(b"event: ping\n\n").is_empty());
    assert!(parser.feed(b"\n\n").is_empty());

    // A line consisting of only "data" contributes an empty payload line.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data\n\n"), vec![""]);

    // Empty chunks do not disturb buffering.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"").is_empty());
    assert!(parser.feed(b"data: kept\n").is_empty());
    assert!(parser.feed(b"").is_empty());
    assert_eq!(parser.feed(b"\n"), vec!["kept"]);

    // Default matches new().
    let mut parser = SSEParser::default();
    assert_eq!(parser.feed(b"data: default\n\n"), vec!["default"]);
    assert!(parser.finish().is_empty());
}

#[test]
fn sse_parser_keeps_multiline_data_until_dispatch() {
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: first\n").is_empty());
    assert!(parser.feed(b"data: second\n").is_empty());
    assert_eq!(parser.feed(b"\n"), vec!["first\nsecond"]);
    // Data lines from later events do not leak into earlier ones.
    assert!(parser.feed(b"data: a\n").is_empty());
    assert_eq!(parser.feed(b"\n"), vec!["a"]);
    assert!(parser.feed(b"data: b\n").is_empty());
    assert_eq!(parser.feed(b"\n"), vec!["b"]);
    assert!(parser.finish().is_empty());
}

#[test]
fn sse_parser_handles_trailing_carriage_return_and_crlf_variants() {
    // A trailing CR at end of input is stripped from the final data line.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: tail\r").is_empty());
    assert_eq!(parser.finish(), vec!["tail"]);

    // CRLF line endings, including a CRLF blank line.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: one\r\n\r\n"), vec!["one"]);

    // A CR-only line after data still terminates the event.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: two\n\r\n"), vec!["two"]);

    // Only one trailing CR is stripped; a second one belongs to the value.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: three\r\r\n\r\n"), vec!["three\r"]);

    // Only LF terminates lines at the framing level; a lone CR does not.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: a\rdata: b\n\n"), vec!["a\rdata: b"]);

    // CRLF split across chunk boundaries.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: split\r").is_empty());
    assert_eq!(parser.feed(b"\n\r\n"), vec!["split"]);

    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: crlf\r").is_empty());
    assert!(parser.feed(b"\n\r").is_empty());
    assert_eq!(parser.feed(b"\n"), vec!["crlf"]);

    // Trailing event without a blank line, with a CR before EOF.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: end\n\ndata: eof\r"), vec!["end"]);
    assert_eq!(parser.finish(), vec!["eof"]);

    // A trailing data line with a newline but no blank line dispatches at finish().
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: no-blank\n").is_empty());
    assert_eq!(parser.finish(), vec!["no-blank"]);

    // A CR-only trailing line acts as the blank line at finish().
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: cr-tail\n\r").is_empty());
    assert_eq!(parser.finish(), vec!["cr-tail"]);

    // Trailing comments are ignored by finish().
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: x\n\n: trailing comment"), vec!["x"]);
    assert!(parser.finish().is_empty());

    // finish() twice is a no-op the second time.
    let mut parser = SSEParser::new();
    assert_eq!(parser.feed(b"data: once\n\n"), vec!["once"]);
    assert!(parser.finish().is_empty());
    assert!(parser.finish().is_empty());
}

#[test]
fn sse_parser_decodes_multibyte_utf8_split_across_chunks() {
    let mut parser = SSEParser::new();
    let text = "héllo ☕ 😀";
    let payload = json!({"text": text}).to_string();
    let body = encode_event(&payload);
    // Feed one byte at a time so every multi-byte scalar is split.
    let mut events = Vec::new();
    for part in body.chunks(1) {
        events.extend(parser.feed(part));
    }
    events.extend(parser.finish());
    assert_eq!(events.len(), 1);
    let parsed: Value = serde_json::from_str(&events[0]).expect("event payload should be JSON");
    assert_eq!(parsed.get("text").and_then(Value::as_str), Some(text));
}

#[test]
fn sse_parser_replaces_invalid_utf8_bytes() {
    let mut parser = SSEParser::new();
    let mut events = Vec::new();
    events.extend(parser.feed(b"data: a\xffb\n\n"));
    events.extend(parser.feed(b"data: x\xe1\x80A\n\n"));
    events.extend(parser.feed(b"data: y\xed\xa0\x80z\n\n"));
    events.extend(parser.feed(b"data: z\xc3\x28\n\n"));
    events.extend(parser.feed(b"data: w\xe0\x80\x80\n\n"));
    events.extend(parser.finish());
    // One U+FFFD per maximal invalid subpart, matching Python's UTF-8
    // decoder with errors="replace".
    assert_eq!(
        events,
        vec![
            "a\u{FFFD}b",
            "x\u{FFFD}A",
            "y\u{FFFD}\u{FFFD}\u{FFFD}z",
            "z\u{FFFD}(",
            "w\u{FFFD}\u{FFFD}\u{FFFD}",
        ]
    );
}

#[test]
fn sse_parser_handles_split_invalid_utf8_and_pending_prefix() {
    // A valid multi-byte scalar split across three feeds is decoded intact.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: ").is_empty());
    assert!(parser.feed(b"\xe2").is_empty());
    assert!(parser.feed(b"\x82").is_empty());
    assert_eq!(parser.feed(b"\xac\n\n"), vec!["\u{20ac}"]);

    // A truncated valid prefix completed by an invalid byte in the next chunk.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: x\xe1\x80").is_empty());
    assert_eq!(parser.feed(b"A\n\n"), vec!["x\u{FFFD}A"]);

    // Invalid surrogate bytes split across chunks: one replacement per
    // maximal subpart (the lead byte, then each stray continuation byte).
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: y\xed\xa0").is_empty());
    assert_eq!(parser.feed(b"\x80\n\n"), vec!["y\u{FFFD}\u{FFFD}\u{FFFD}"]);

    // A trailing invalid byte at the end of a chunk is replaced immediately.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: q\xff").is_empty());
    assert_eq!(parser.feed(b"r\n\n"), vec!["q\u{FFFD}r"]);
}

#[test]
fn sse_parser_finish_flushes_incomplete_utf8_as_one_replacement() {
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: ok \xe2\x82").is_empty());
    assert_eq!(parser.finish(), vec!["ok \u{FFFD}"]);

    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: \xf0\x9f\x92").is_empty());
    assert_eq!(parser.finish(), vec!["\u{FFFD}"]);

    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: lone \xc3").is_empty());
    assert_eq!(parser.finish(), vec!["lone \u{FFFD}"]);

    // An incomplete scalar completed by a split line ending still dispatches.
    let mut parser = SSEParser::new();
    assert!(parser.feed(b"data: z\xc3").is_empty());
    assert_eq!(parser.feed(b"\n\n"), vec!["z\u{FFFD}"]);
}

// ---------------------------------------------------------------------------
// Assistant capture edge cases
// ---------------------------------------------------------------------------

#[test]
fn assistant_capture_visible_text_is_untrimmed_and_requires_non_whitespace() {
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "  Answer.  "}))));
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("  Answer.  "));

    // Python's str.strip() whitespace set (including U+001C..U+001F).
    for content in ["   ", "\t\n", "\u{00a0}\u{3000}", "\u{1c}\u{1d}\u{1f}"] {
        let mut capture = AssistantCapture::new(100);
        capture.feed_bytes(&encode_event(&chunk(json!({"content": content}))));
        capture.feed_bytes(&encode_event(&finish_chunk("stop")));
        capture.finish();
        assert!(
            capture.visible_text().is_none(),
            "whitespace-only content {content:?} must not be visible"
        );
        assert_eq!(capture.finish_reason(), Some("stop"));
        assert!(!capture.overflow());
    }
}

#[test]
fn assistant_capture_ignores_list_and_non_string_content() {
    let ignored = [
        json!([{"type": "text", "text": "Hi"}]),
        json!(123),
        json!(true),
        json!({"text": "Hi"}),
        json!(null),
    ];
    for content in ignored {
        let label = content.to_string();
        let mut capture = AssistantCapture::new(100);
        capture.feed_bytes(&encode_event(&chunk(json!({"content": content}))));
        capture.feed_bytes(&encode_event(&finish_chunk("stop")));
        capture.finish();
        assert!(
            capture.visible_text().is_none(),
            "content {label} must be ignored"
        );
        assert!(!capture.overflow());
        assert_eq!(capture.finish_reason(), Some("stop"));
    }

    // List content is ignored, so later string content still forms the answer.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({
        "content": [{"type": "text", "text": "ignored "}]
    }))));
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "kept"}))));
    capture.feed_bytes(&encode_event(&finish_chunk("stop")));
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("kept"));
    assert!(!capture.saw_tool_calls());
}

#[test]
fn assistant_capture_tool_call_flag_edge_cases() {
    // Empty or non-list tool_calls values do not mark the response as tool-calling.
    let not_tool_calls = [json!([]), json!(null), json!("x"), json!({"index": 0})];
    for tool_calls in not_tool_calls {
        let label = tool_calls.to_string();
        let mut capture = AssistantCapture::new(100);
        capture.feed_bytes(&encode_event(&chunk(json!({
            "content": "ok",
            "tool_calls": tool_calls,
        }))));
        capture.feed_bytes(&encode_event(&finish_chunk("stop")));
        capture.finish();
        assert!(
            !capture.saw_tool_calls(),
            "tool_calls {label} must not set the flag"
        );
        assert_eq!(capture.visible_text().as_deref(), Some("ok"));
    }

    // A non-empty tool_calls list marks the capture and drops the answer.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({
        "content": "dropped",
        "tool_calls": [{"index": 0}],
    }))));
    capture.feed_bytes(&encode_event(&finish_chunk("stop")));
    capture.finish();
    assert!(capture.saw_tool_calls());
    assert!(capture.visible_text().is_none());
    assert!(!capture.overflow());

    // Only choices[0] is inspected: content, tool calls and finish_reason on
    // other choices are ignored.
    let mut capture = AssistantCapture::new(100);
    let payload = json!({"choices": [
        {"index": 0, "finish_reason": "stop", "delta": {"content": "first"}},
        {"index": 1, "finish_reason": "tool_calls", "delta": {"content": "second", "tool_calls": [{"index": 0}]}},
    ]});
    capture.feed_bytes(&encode_event(&payload.to_string()));
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("first"));
    assert!(!capture.saw_tool_calls());
    assert_eq!(capture.finish_reason(), Some("stop"));

    // finish_reason "tool_calls" alone also sets the flag.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&finish_chunk("tool_calls")));
    capture.finish();
    assert!(capture.saw_tool_calls());
    assert_eq!(capture.finish_reason(), Some("tool_calls"));
}

#[test]
fn assistant_capture_tracks_last_non_null_finish_reason() {
    // A null finish_reason does not overwrite an earlier value (here: none).
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
    capture.feed_bytes(&encode_event(
        &json!({"choices": [{"index": 0, "finish_reason": null, "delta": {}}]}).to_string(),
    ));
    capture.finish();
    assert_eq!(capture.finish_reason(), None);
    assert_eq!(capture.visible_text().as_deref(), Some("ok"));

    // A null finish_reason after "stop" keeps "stop".
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
    capture.feed_bytes(&encode_event(&finish_chunk("stop")));
    capture.feed_bytes(&encode_event(
        &json!({"choices": [{"index": 0, "finish_reason": null, "delta": {}}]}).to_string(),
    ));
    capture.finish();
    assert_eq!(capture.finish_reason(), Some("stop"));
    assert_eq!(capture.visible_text().as_deref(), Some("ok"));

    // The last non-null finish_reason wins in either direction.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
    capture.feed_bytes(&encode_event(&finish_chunk("stop")));
    capture.feed_bytes(&encode_event(&finish_chunk("length")));
    capture.finish();
    assert_eq!(capture.finish_reason(), Some("length"));
    assert!(capture.visible_text().is_none());
    assert!(!capture.saw_tool_calls());

    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
    capture.feed_bytes(&encode_event(&finish_chunk("length")));
    capture.feed_bytes(&encode_event(&finish_chunk("stop")));
    capture.finish();
    assert_eq!(capture.finish_reason(), Some("stop"));
    assert_eq!(capture.visible_text().as_deref(), Some("ok"));

    // Scalar non-string finish reasons follow Python str() semantics.
    let scalar_cases = [
        (json!(true), "True"),
        (json!(false), "False"),
        (json!(7), "7"),
    ];
    for (value, expected) in scalar_cases {
        let mut capture = AssistantCapture::new(100);
        capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
        let payload =
            json!({"choices": [{"index": 0, "finish_reason": value, "delta": {}}]}).to_string();
        capture.feed_bytes(&encode_event(&payload));
        capture.finish();
        assert_eq!(capture.finish_reason(), Some(expected));
        // None of these equal "stop", so the answer is not visible.
        assert!(capture.visible_text().is_none());
        assert!(!capture.saw_tool_calls());
    }
}

#[test]
fn assistant_capture_ignores_malformed_and_nonstandard_chunks() {
    let mut capture = AssistantCapture::new(100);
    let payloads = [
        "not-json",
        "null",
        "[1, 2, 3]",
        "\"text\"",
        "123",
        "{}",
        r#"{"choices": "not-a-list"}"#,
        r#"{"choices": []}"#,
        r#"{"choices": [null]}"#,
        r#"{"choices": ["text"]}"#,
        r#"{"choices": [{"index": 0}]}"#,
        r#"{"choices": [{"index": 0, "finish_reason": null, "delta": null}]}"#,
    ];
    for payload in payloads {
        capture.feed_bytes(&encode_event(payload));
    }
    capture.finish();
    assert!(capture.visible_text().is_none());
    assert_eq!(capture.finish_reason(), None);
    assert!(!capture.saw_done());
    assert!(!capture.saw_tool_calls());
    assert!(!capture.overflow());

    // A non-object delta is ignored while the choice's finish_reason is tracked.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "kept"}))));
    capture.feed_bytes(&encode_event(
        r#"{"choices": [{"index": 0, "finish_reason": "stop", "delta": "not-an-object"}]}"#,
    ));
    capture.finish();
    assert_eq!(capture.finish_reason(), Some("stop"));
    assert_eq!(capture.visible_text().as_deref(), Some("kept"));
}

#[test]
fn assistant_capture_handles_done_with_whitespace_and_multiline_data() {
    // [DONE] may be surrounded by whitespace and split across single-byte chunks.
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&encode_event(&chunk(json!({"content": "ok"}))));
    for part in b"data:   [DONE]  \n\n".chunks(1) {
        capture.feed_bytes(part);
    }
    assert!(capture.saw_done());
    assert_eq!(capture.visible_text().as_deref(), Some("ok"));
    assert_eq!(capture.finish_reason(), None);
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("ok"));

    // Multi-line data that strips down to [DONE] counts as done.
    let mut multiline = AssistantCapture::new(100);
    multiline.feed_bytes(b"data: [DONE]\ndata: \n\n");
    assert!(multiline.saw_done());
    multiline.finish();
    assert!(multiline.visible_text().is_none());
    assert!(!multiline.overflow());

    // Whitespace-only payloads are ignored, and [DONE] alone is not content.
    let mut whitespace = AssistantCapture::new(100);
    whitespace.feed_bytes(&encode_event("   "));
    whitespace.feed_bytes(&encode_event("[DONE]"));
    whitespace.finish();
    assert!(whitespace.saw_done());
    assert!(whitespace.visible_text().is_none());

    // A trailing [DONE] without a blank line is only seen at finish().
    let mut trailing = AssistantCapture::new(100);
    trailing.feed_bytes(b"data: [DONE]");
    assert!(!trailing.saw_done());
    trailing.finish();
    assert!(trailing.saw_done());
}

#[test]
fn assistant_capture_handles_crlf_stream() {
    let mut capture = AssistantCapture::new(100);
    let mut body = Vec::new();
    body.extend_from_slice(&encode_event_with(&chunk(json!({"content": "CRLF"})), true));
    body.extend_from_slice(&encode_event_with(&finish_chunk("stop"), true));
    for part in body.chunks(7) {
        capture.feed_bytes(part);
    }
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("CRLF"));
    assert_eq!(capture.finish_reason(), Some("stop"));

    // CRLF framing with no blank line at EOF still completes at finish().
    let mut capture = AssistantCapture::new(100);
    let mut trailing = encode_event_with(&chunk(json!({"content": "Tail"})), true);
    trailing.truncate(trailing.len() - 4);
    capture.feed_bytes(&trailing);
    assert!(capture.visible_text().is_none());
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("Tail"));
}

#[test]
fn assistant_capture_char_limits_use_unicode_scalar_counts() {
    // "café" is 4 scalars but 5 UTF-8 bytes: the exact limit is allowed.
    let mut exact = AssistantCapture::new(4);
    exact.feed_bytes(&encode_event(&chunk(json!({"content": "caf"}))));
    exact.feed_bytes(&encode_event(&chunk(json!({"content": "é"}))));
    exact.finish();
    assert!(!exact.overflow());
    assert_eq!(exact.visible_text().as_deref(), Some("café"));

    let mut over = AssistantCapture::new(3);
    over.feed_bytes(&encode_event(&chunk(json!({"content": "café"}))));
    over.finish();
    assert!(over.overflow());
    assert!(over.visible_text().is_none());

    // Emoji are one scalar each even though they take 4 UTF-8 bytes.
    let mut emoji = AssistantCapture::new(2);
    emoji.feed_bytes(&encode_event(&chunk(json!({"content": "😀"}))));
    emoji.feed_bytes(&encode_event(&chunk(json!({"content": "🚀"}))));
    emoji.finish();
    assert!(!emoji.overflow());
    assert_eq!(emoji.visible_text().as_deref(), Some("😀🚀"));

    let mut emoji_over = AssistantCapture::new(1);
    emoji_over.feed_bytes(&encode_event(&chunk(json!({"content": "😀"}))));
    emoji_over.feed_bytes(&encode_event(&chunk(json!({"content": "🚀"}))));
    emoji_over.finish();
    assert!(emoji_over.overflow());
    assert!(emoji_over.visible_text().is_none());

    // Limits accumulate across chunks; once overflowed the capture stays dropped.
    let mut cumulative = AssistantCapture::new(4);
    cumulative.feed_bytes(&encode_event(&chunk(json!({"content": "ab"}))));
    cumulative.feed_bytes(&encode_event(&chunk(json!({"content": "cd"}))));
    assert!(!cumulative.overflow());
    cumulative.feed_bytes(&encode_event(&chunk(json!({"content": "e"}))));
    cumulative.feed_bytes(&encode_event(&chunk(json!({"content": "x"}))));
    cumulative.finish();
    assert!(cumulative.overflow());
    assert!(cumulative.visible_text().is_none());

    // Whitespace counts toward the limit even though it would not be visible.
    let mut whitespace_over = AssistantCapture::new(2);
    whitespace_over.feed_bytes(&encode_event(&chunk(json!({"content": "   "}))));
    whitespace_over.finish();
    assert!(whitespace_over.overflow());
    assert!(whitespace_over.visible_text().is_none());

    // A zero budget admits no non-empty content.
    let mut zero = AssistantCapture::new(0);
    zero.feed_bytes(&encode_event(&chunk(json!({"content": "a"}))));
    zero.finish();
    assert!(zero.overflow());

    let mut zero_empty = AssistantCapture::new(0);
    zero_empty.feed_bytes(&encode_event(&chunk(json!({"content": ""}))));
    zero_empty.feed_bytes(&encode_event(&finish_chunk("stop")));
    zero_empty.finish();
    assert!(!zero_empty.overflow());
    assert!(zero_empty.visible_text().is_none());
}

#[test]
fn assistant_capture_processes_trailing_event_at_finish() {
    let trailing = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "delta": {"content": "Tail"},
        }]
    })
    .to_string();
    let mut body = encode_event(&trailing);
    // Drop the trailing blank line: the event is only completed by finish().
    body.truncate(body.len() - 2);
    let mut capture = AssistantCapture::new(100);
    capture.feed_bytes(&body);
    assert!(capture.visible_text().is_none());
    assert_eq!(capture.finish_reason(), None);
    capture.finish();
    assert_eq!(capture.visible_text().as_deref(), Some("Tail"));
    assert_eq!(capture.finish_reason(), Some("stop"));
    assert!(!capture.saw_done());
}

// ---------------------------------------------------------------------------
// extract_nonstream edge cases
// ---------------------------------------------------------------------------

#[test]
fn extract_nonstream_handles_content_variants() {
    // Untrimmed content is returned as-is once it is non-blank.
    assert_eq!(
        extract_nonstream(&stop_body(json!("  Answer.  ")), 100).as_deref(),
        Some("  Answer.  ")
    );
    // Exact limit is allowed.
    assert_eq!(
        extract_nonstream(&stop_body(json!("Answer.")), 7).as_deref(),
        Some("Answer.")
    );

    // Blank and non-string content are rejected, including list content.
    let rejected = [
        json!(""),
        json!("   "),
        json!("\u{00a0}\u{3000}"),
        json!([{"type": "text", "text": "Hi"}]),
        json!(123),
        json!(true),
        json!({"text": "Hi"}),
        json!(null),
    ];
    for content in rejected {
        let label = content.to_string();
        assert!(
            extract_nonstream(&stop_body(content), 100).is_none(),
            "content {label} must be rejected"
        );
    }

    // A zero budget rejects any non-blank content.
    assert!(extract_nonstream(&stop_body(json!("a")), 0).is_none());
}

#[test]
fn extract_nonstream_char_limits_use_unicode_scalar_counts() {
    // "café" is 4 scalars but 5 UTF-8 bytes.
    assert_eq!(
        extract_nonstream(&stop_body(json!("café")), 4).as_deref(),
        Some("café")
    );
    assert!(extract_nonstream(&stop_body(json!("café")), 3).is_none());
    assert!(extract_nonstream(&stop_body(json!("Answer.")), 6).is_none());

    // Emoji are one scalar each even though they take 4 UTF-8 bytes.
    assert_eq!(
        extract_nonstream(&stop_body(json!("😀🚀")), 2).as_deref(),
        Some("😀🚀")
    );
    assert!(extract_nonstream(&stop_body(json!("😀🚀")), 1).is_none());

    // Escaped JSON unicode is decoded before counting scalars.
    let escaped = br#"{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"caf\u00e9"}}]}"#;
    assert_eq!(extract_nonstream(escaped, 4).as_deref(), Some("café"));
    assert!(extract_nonstream(escaped, 3).is_none());
}

#[test]
fn extract_nonstream_handles_finish_reason_and_tool_call_variants() {
    let message = json!({"role": "assistant", "content": "Answer."});
    // Missing or null finish_reason is accepted, like Python's (None, "stop").
    let missing = json!({"choices": [{"index": 0, "message": message.clone()}]});
    assert_eq!(
        extract_nonstream(missing.to_string().as_bytes(), 100).as_deref(),
        Some("Answer.")
    );
    let null_finish =
        json!({"choices": [{"index": 0, "finish_reason": null, "message": message.clone()}]});
    assert_eq!(
        extract_nonstream(null_finish.to_string().as_bytes(), 100).as_deref(),
        Some("Answer.")
    );

    // Any other finish_reason rejects the answer.
    let rejected_finishes = [
        json!("tool_calls"),
        json!("length"),
        json!(""),
        json!("stop "),
        json!(true),
        json!(1),
        json!([]),
        json!({}),
    ];
    for finish in rejected_finishes {
        let label = finish.to_string();
        let body = json!({
            "choices": [{
                "index": 0,
                "finish_reason": finish,
                "message": message.clone(),
            }]
        });
        assert!(
            extract_nonstream(body.to_string().as_bytes(), 100).is_none(),
            "finish_reason {label} must be rejected"
        );
    }

    // Only a non-empty tool_calls list rejects; empty or non-list values pass.
    let accepted_tool_calls = [json!([]), json!(null), json!("x"), json!({})];
    for tool_calls in accepted_tool_calls {
        let label = tool_calls.to_string();
        let body = json!({
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Answer.",
                    "tool_calls": tool_calls,
                },
            }]
        });
        assert_eq!(
            extract_nonstream(body.to_string().as_bytes(), 100).as_deref(),
            Some("Answer."),
            "tool_calls {label} must be accepted"
        );
    }
    let with_tool_calls = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "Answer.",
                "tool_calls": [{"id": "x"}],
            },
        }]
    });
    assert!(extract_nonstream(with_tool_calls.to_string().as_bytes(), 100).is_none());

    // "stop" with tool_calls and no content is still rejected.
    let stop_with_tool_calls = json!({
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "x"}],
            },
        }]
    });
    assert!(extract_nonstream(stop_with_tool_calls.to_string().as_bytes(), 100).is_none());
}

#[test]
fn extract_nonstream_rejects_malformed_and_non_object_bodies() {
    let bodies: &[&[u8]] = &[
        b"",
        b"not-json",
        b"null",
        b"true",
        b"123",
        b"\"text\"",
        b"[1, 2, 3]",
        b"{}",
        br#"{"choices": "not-a-list"}"#,
        br#"{"choices": []}"#,
        br#"{"choices": [null]}"#,
        br#"{"choices": [{"finish_reason": "stop"}]}"#,
        br#"{"choices": [{"finish_reason": "stop", "message": "text"}]}"#,
    ];
    for body in bodies {
        assert!(extract_nonstream(body, 100).is_none());
    }

    // Trailing garbage and truncated JSON are rejected.
    let good = stop_body(json!("Answer."));
    let mut with_garbage = good.clone();
    with_garbage.extend_from_slice(b" trailing");
    assert!(extract_nonstream(&with_garbage, 100).is_none());
    assert!(extract_nonstream(&good[..good.len() - 1], 100).is_none());

    // Invalid UTF-8 anywhere in the body is rejected.
    let invalid_utf8 =
        b"{\"choices\":[{\"finish_reason\":\"stop\",\"message\":{\"content\":\"\xff\"}}]}";
    assert!(extract_nonstream(invalid_utf8, 100).is_none());

    // Surrounding JSON whitespace is allowed.
    let mut padded = b"  \r\n\t".to_vec();
    padded.extend_from_slice(&good);
    padded.extend_from_slice(b"\n ");
    assert_eq!(extract_nonstream(&padded, 100).as_deref(), Some("Answer."));
}

#[test]
fn extract_nonstream_accepts_utf8_bom() {
    // Python's json.loads(bytes) decodes a leading UTF-8 BOM as utf-8-sig.
    let mut body = vec![0xEF, 0xBB, 0xBF];
    body.extend_from_slice(&stop_body(json!("With BOM")));
    assert_eq!(extract_nonstream(&body, 100).as_deref(), Some("With BOM"));
}
