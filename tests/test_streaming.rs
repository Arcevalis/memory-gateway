mod common;

use std::time::{Duration, Instant};

use bytes::Bytes;
use common::*;
use futures_util::StreamExt;
use memory_gateway::config::Config;
use serde_json::{Value, json};
use tokio::time::timeout;

fn chat_payload(messages: Value) -> Value {
    json!({"model": "mock-model", "messages": messages, "stream": false})
}

async fn setup_with(
    adjust: impl FnOnce(&mut Config),
) -> (tempfile::TempDir, MockUpstream, GatewayServer) {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();
    let mut config = test_config(&mock.url, dir.path().join("memory.sqlite3"));
    adjust(&mut config);
    let gw = GatewayServer::start(config).await;
    (dir, mock, gw)
}

async fn setup() -> (tempfile::TempDir, MockUpstream, GatewayServer) {
    setup_with(|_| {}).await
}

async fn stats(gw: &GatewayServer) -> Value {
    let response = gw
        .client
        .get(gw.url("/memory/stats"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    response.json().await.unwrap()
}

async fn exchanges(gw: &GatewayServer) -> Vec<Value> {
    let response = gw
        .client
        .get(gw.url("/memory/exchanges"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    body["exchanges"].as_array().cloned().unwrap_or_default()
}

#[tokio::test]
async fn test_sse_streams_incrementally_and_preserves_raw_bytes() {
    let (_dir, mock, gw) = setup().await;
    let mut spec = ChatSpec::sse(&["Hel", "lo", "!"]);
    spec.chunk_size = 250;
    spec.chunk_delay_ms = 150;
    mock.state.queue_chat(spec);

    let payload = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Say hello."}],
        "stream": true,
    });
    let started = Instant::now();
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let mut stream = response.bytes_stream();
    let first = timeout(Duration::from_millis(900), stream.next())
        .await
        .expect("first SSE bytes should arrive before the stream completes")
        .expect("stream item")
        .expect("first chunk");
    assert!(
        started.elapsed() < Duration::from_millis(900),
        "first chunk should not be buffered until upstream completion"
    );
    let mut body = Vec::from(first.as_ref());
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk.unwrap());
    }
    let expected = mock.state.sse_bodies().pop().unwrap();
    assert_eq!(Bytes::from(body), expected);
    assert_eq!(stats(&gw).await["exchanges"], 1);
    let rows = exchanges(&gw).await;
    assert_eq!(rows[0]["assistant_text"], "Hello!");
}

#[tokio::test]
async fn test_raw_sse_bytes_with_crlf_comments_multiline_and_utf8_are_preserved() {
    let (_dir, mock, gw) = setup().await;
    let raw = concat!(
        ": keep-alive\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"delta\":{\"reasoning_content\":\"secret\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"delta\":{\"content\":\"Caf\u{00e9} \"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"delta\":{\"content\":\"\u{2615}\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\n",
        "data: \"finish_reason\":\"stop\",\"delta\":{}}]}\n\n",
        "data: [DONE]\n\n",
    )
    .as_bytes()
    .to_vec();
    let mut spec = ChatSpec::raw_sse(raw.clone());
    spec.chunk_size = 5;
    mock.state.queue_chat(spec);

    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Say something."}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body = response.bytes().await.unwrap();
    assert_eq!(body.as_ref(), raw.as_slice());
    let rows = exchanges(&gw).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["assistant_text"], "Caf\u{00e9} \u{2615}");
    assert!(
        !rows[0]["assistant_text"]
            .as_str()
            .unwrap()
            .contains("secret")
    );
}

#[tokio::test]
async fn test_pre_eof_cancellation_drops_upstream_and_does_not_archive() {
    let (_dir, mock, gw) = setup().await;
    let mut spec = ChatSpec::sse(&["Partial", " answer"]);
    spec.chunk_size = 100;
    spec.chunk_delay_ms = 150;
    mock.state.queue_chat(spec);

    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Write slowly."}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let mut stream = response.bytes_stream();
    let first = timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("first chunk")
        .expect("item")
        .expect("chunk");
    assert!(!first.is_empty());
    drop(stream);

    // The gateway should drop the upstream request promptly once the client
    // goes away; the mock response body guard observes that cancellation.
    let mut dropped = false;
    for _ in 0..80 {
        if mock.state.streams_dropped() > 0 {
            dropped = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        dropped,
        "upstream streaming request should be dropped on client disconnect"
    );
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(
        stats(&gw).await["exchanges"],
        0,
        "a cancelled stream must not archive a partial answer"
    );
}

#[tokio::test]
async fn test_clean_eof_finalizes_archive_after_client_completion() {
    let (_dir, mock, gw) = setup().await;
    let mut spec = ChatSpec::sse(&["Clean", " answer."]);
    spec.chunk_size = 1000;
    mock.state.queue_chat(spec);

    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Finish cleanly."}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    let rows = exchanges(&gw).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["assistant_text"], "Clean answer.");
    assert_eq!(rows[0]["user_text"], "Finish cleanly.");
}

#[tokio::test]
async fn test_broken_upstream_stream_is_not_archived() {
    let (_dir, mock, gw) = setup().await;
    let mut spec = ChatSpec::sse(&["Broken"]);
    spec.chunk_size = 20;
    spec.abort_after = Some(2);
    mock.state.queue_chat(spec);

    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "Break."}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    // Depending on whether upstream headers arrived before the break, the
    // gateway either starts a 200 stream that is aborted or reports 502.
    assert!(
        matches!(response.status().as_u16(), 200 | 502),
        "unexpected status {}",
        response.status()
    );
    // The relay is expected to terminate with an error; the exact client-side
    // error is transport-dependent, so only the archive invariant is checked.
    let _ = response.bytes().await;
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(stats(&gw).await["exchanges"], 0);
}

#[tokio::test]
async fn test_known_length_pass_through_preserves_content_length() {
    let (_dir, mock, gw) = setup().await;
    let body = json!({"model": "mock-model", "prompt": "hi", "max_tokens": 4});
    let expected_len = serde_json::to_vec(&body).unwrap().len();
    let response = gw
        .client
        .post(gw.url("/v1/completions"))
        .bearer_auth(TOKEN)
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    let proxy_requests = mock.state.proxy_requests();
    let recorded = proxy_requests
        .iter()
        .rev()
        .find(|item| item.path == "/v1/completions")
        .unwrap();
    assert_eq!(
        recorded.header("content-length"),
        Some(expected_len.to_string().as_str()),
        "known-length pass-through must keep the declared Content-Length"
    );
    assert!(
        recorded.header("transfer-encoding").is_none(),
        "known-length pass-through must not switch to chunked transfer encoding"
    );
}

#[tokio::test]
async fn test_oversized_known_length_chat_passes_through_with_content_length() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 1000;
    })
    .await;
    let payload = chat_payload(json!([{
        "role": "user",
        "content": "x".repeat(5000),
    }]));
    let raw_len = serde_json::to_vec(&payload).unwrap().len();
    mock.state.queue_chat(ChatSpec::json("Passed through."));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    let chat_requests = mock.state.chat_requests();
    assert_eq!(chat_requests.len(), 1);
    assert_eq!(chat_requests[0].raw.len(), raw_len);
    assert_eq!(
        chat_requests[0].header("content-length"),
        Some(raw_len.to_string().as_str())
    );
    assert!(chat_requests[0].header("transfer-encoding").is_none());
    assert_eq!(stats(&gw).await["exchanges"], 0);
}

#[tokio::test]
async fn test_response_multi_value_headers_preserved_and_hop_headers_stripped() {
    let (_dir, mock, gw) = setup().await;
    let response = gw
        .client
        .get(gw.url("/proxy/multi"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let headers = response.headers();
    let cookies: Vec<&str> = headers
        .get_all("set-cookie")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect();
    assert_eq!(cookies, vec!["a=1", "b=2"]);
    let multi: Vec<&str> = headers
        .get_all("x-multi")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect();
    assert_eq!(multi, vec!["one", "two"]);
    assert!(headers.get("content-encoding").is_none());
    assert!(headers.get("content-length").is_none());
    assert_eq!(
        headers
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(response.text().await.unwrap(), "multi-body");
    let _ = mock;
}

#[tokio::test]
async fn test_incremental_proxy_streams_without_buffering() {
    let (_dir, _mock, gw) = setup().await;
    let response = gw
        .client
        .get(gw.url("/proxy/stream"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let mut stream = response.bytes_stream();
    let first = timeout(Duration::from_millis(900), stream.next())
        .await
        .expect("first proxy chunk should arrive promptly")
        .expect("item")
        .expect("chunk");
    assert_eq!(first.as_ref(), b"first-");
    let mut body = Vec::from(first.as_ref());
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk.unwrap());
    }
    assert_eq!(body, b"first-second-third");
}

#[tokio::test]
async fn test_concurrent_requests_and_db_serialization() {
    let (_dir, mock, gw) = setup().await;
    mock.state.queue_chat(ChatSpec::json("Okay."));
    let mut tasks = Vec::new();
    for index in 0..16 {
        let client = gw.client.clone();
        let url = gw.url("/memory/facts");
        tasks.push(tokio::spawn(async move {
            let response = client
                .post(url)
                .bearer_auth(TOKEN)
                .json(&json!({
                    "content": format!("Concurrent fact number {index}."),
                    "key": format!("concurrent_{index}"),
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
        }));
    }
    for index in 0..8 {
        let client = gw.client.clone();
        let url = gw.url("/v1/chat/completions");
        tasks.push(tokio::spawn(async move {
            let response = client
                .post(url)
                .bearer_auth(TOKEN)
                .json(&chat_payload(json!([{
                    "role": "user",
                    "content": format!("Concurrent chat {index}."),
                }])))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
            let _ = response.bytes().await.unwrap();
        }));
    }
    for index in 0..8 {
        let client = gw.client.clone();
        let url = gw.url(&format!("/memory/search?q=concurrent&limit={}", index + 1));
        tasks.push(tokio::spawn(async move {
            let response = client.get(url).bearer_auth(TOKEN).send().await.unwrap();
            assert_eq!(response.status(), 200);
            let _ = response.json::<Value>().await.unwrap();
        }));
    }
    for task in tasks {
        task.await.expect("concurrent task");
    }
    let final_stats = stats(&gw).await;
    assert_eq!(final_stats["facts"], 16);
    assert_eq!(final_stats["exchanges"], 8);
}

#[tokio::test]
async fn test_large_body_parse_gate_serializes_large_parses() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 200_000;
        config.large_body_bytes = 100;
    })
    .await;
    let mut first_spec = ChatSpec::json("first");
    first_spec.response_delay_ms = 250;
    let mut second_spec = ChatSpec::json("second");
    second_spec.response_delay_ms = 250;
    mock.state.queue_chat(first_spec);
    mock.state.queue_chat(second_spec);

    let first_payload = chat_payload(json!([{
        "role": "user",
        "content": format!("First large body {}", "x".repeat(500)),
    }]));
    let second_payload = chat_payload(json!([{
        "role": "user",
        "content": format!("Second large body {}", "y".repeat(500)),
    }]));
    let started = Instant::now();
    let (first, second) = tokio::join!(
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&first_payload)
            .send(),
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&second_payload)
            .send()
    );
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.status(), 200);
    assert_eq!(second.status(), 200);
    let _ = first.bytes().await.unwrap();
    let _ = second.bytes().await.unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(430),
        "large bodies should be parsed one at a time, elapsed was {elapsed:?}"
    );
}

fn payload_of_exact_len(target: usize) -> Value {
    let base = chat_payload(json!([{"role": "user", "content": ""}]));
    let base_len = serde_json::to_vec(&base).unwrap().len();
    assert!(
        target > base_len,
        "target {target} too small for base {base_len}"
    );
    let payload = chat_payload(json!([{
        "role": "user",
        "content": "x".repeat(target - base_len),
    }]));
    assert_eq!(serde_json::to_vec(&payload).unwrap().len(), target);
    payload
}

#[tokio::test]
async fn test_large_body_gate_boundary_at_large_body_bytes() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 4096;
        config.large_body_bytes = 1024;
    })
    .await;

    // Exactly MEMORY_LARGE_BODY_BYTES is not gated, so two such parses overlap
    // at the upstream.
    for _ in 0..2 {
        let mut spec = ChatSpec::json("exact");
        spec.response_delay_ms = 300;
        mock.state.queue_chat(spec);
    }
    let exact = payload_of_exact_len(1024);
    let (first, second) = tokio::join!(
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&exact)
            .send(),
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&exact)
            .send()
    );
    assert_eq!(first.unwrap().status(), 200);
    assert_eq!(second.unwrap().status(), 200);
    assert!(
        mock.state.max_chat_in_flight() >= 2,
        "bodies at the boundary should not be serialized"
    );

    // One byte above is gated, so the second parse starts only after the first
    // has completed.
    mock.state.reset_max_chat_in_flight();
    for _ in 0..2 {
        let mut spec = ChatSpec::json("over");
        spec.response_delay_ms = 300;
        mock.state.queue_chat(spec);
    }
    let over = payload_of_exact_len(1025);
    let (first, second) = tokio::join!(
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&over)
            .send(),
        gw.client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&over)
            .send()
    );
    assert_eq!(first.unwrap().status(), 200);
    assert_eq!(second.unwrap().status(), 200);
    assert_eq!(
        mock.state.max_chat_in_flight(),
        1,
        "bodies above the boundary must be serialized by the parse gate"
    );
}
