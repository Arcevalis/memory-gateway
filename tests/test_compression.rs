mod common;

use std::time::Duration;

use axum::http::header::{CONTENT_ENCODING, HeaderMap, HeaderValue};
use bytes::Bytes;
use common::*;
use flate2::Compression;
use flate2::write::{GzEncoder, ZlibEncoder};
use memory_gateway::config::Config;
use memory_gateway::upstream::{UpstreamClient, decode_content_encoding};
use serde_json::{Value, json};
use std::io::Write;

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

#[tokio::test]
async fn test_buffered_chat_gzip_and_deflate_are_decoded_archived_and_forwarded() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    for (index, encoding) in ["gzip", "deflate"].into_iter().enumerate() {
        let mut spec = ChatSpec::json("Compressed answer.");
        spec.encoding = Some(encoding.to_owned());
        mock.state.queue_chat(spec);
        let response = gw
            .client
            .post(gw.url("/v1/chat/completions"))
            .bearer_auth(TOKEN)
            .json(&chat_payload(json!([{
                "role": "user",
                "content": format!("Compressed question {index}?"),
            }])))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{encoding}");
        assert!(
            response.headers().get("content-encoding").is_none(),
            "{encoding}: decoded response must not carry Content-Encoding"
        );
        let header_len: usize = response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .parse()
            .unwrap();
        let body = response.bytes().await.unwrap();
        assert_eq!(
            header_len,
            body.len(),
            "{encoding}: Content-Length is decoded length"
        );
        let parsed: Value = serde_json::from_slice(&body).expect("decoded JSON body");
        assert_eq!(
            parsed["choices"][0]["message"]["content"],
            "Compressed answer."
        );
    }

    let exchanges: Value = gw
        .client
        .get(gw.url("/memory/exchanges"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rows = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row["assistant_text"], "Compressed answer.");
    }
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_probe_paths_and_health_route_decode_gzip_and_deflate() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;
    let upstream = UpstreamClient::new(
        &mock.url,
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(60),
    )
    .unwrap();

    for encoding in ["gzip", "deflate"] {
        mock.state.set_health_encoding(Some(encoding));
        mock.state.set_props_encoding(Some(encoding));
        mock.state.set_tokenize_encoding(Some(encoding));

        let (reachable, status, body, content_type) = upstream.health().await;
        assert!(reachable, "{encoding}: health should be reachable");
        assert_eq!(status, 200, "{encoding}");
        assert_eq!(content_type, "application/json");
        let parsed: Value = serde_json::from_slice(&body).expect("decoded health JSON");
        assert_eq!(parsed, json!({"status": "ok"}));

        assert_eq!(
            upstream.get_n_ctx(true).await,
            Some(32768),
            "{encoding}: /props JSON should decode"
        );
        assert_eq!(
            upstream.count_tokens("hello world").await,
            Some(2),
            "{encoding}: /tokenize JSON should decode"
        );

        // The public /health route forwards the decoded body.
        let health = gw.client.get(gw.url("/health")).send().await.unwrap();
        assert_eq!(health.status(), 200);
        assert!(health.headers().get("content-encoding").is_none());
        let body: Value = health.json().await.unwrap();
        assert_eq!(body, json!({"status": "ok"}));
    }

    mock.state.set_health_encoding(None);
    mock.state.set_props_encoding(None);
    mock.state.set_tokenize_encoding(None);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_extraction_gzip_response_is_decoded() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.set_extraction_encoding(Some("gzip"));
    mock.state.queue_chat(ChatSpec::json("Noted."));
    mock.state.queue_extraction(
        json!({
            "remember": [{
                "key": "compressed_fact",
                "content": "The user's compressed fact is blue.",
            }],
            "forget": [],
        }),
        Duration::ZERO,
    );
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{
            "role": "user",
            "content": "Remember that my compressed fact is blue.",
        }])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    gw.state
        .extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    let facts: Value = gw
        .client
        .get(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(facts["facts"][0]["key"], "compressed_fact");
    assert_eq!(
        facts["facts"][0]["content"],
        "The user's compressed fact is blue."
    );
    gw.stop().await;
    mock.stop().await;
}

fn gzip_bytes(data: &[u8]) -> Bytes {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).unwrap();
    Bytes::from(encoder.finish().unwrap())
}

fn deflate_bytes(data: &[u8]) -> Bytes {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).unwrap();
    Bytes::from(encoder.finish().unwrap())
}

#[test]
fn test_decode_content_encoding_multiple_headers_unknown_tokens_and_errors() {
    let original = b"decoded payload";

    // Multiple Content-Encoding headers are combined; unknown tokens (br here,
    // with no brotli decoder installed) are skipped while gzip is decoded.
    for order in [["gzip", "br"], ["br", "gzip"]] {
        let mut headers = HeaderMap::new();
        headers.append(CONTENT_ENCODING, HeaderValue::from_static(order[0]));
        headers.append(CONTENT_ENCODING, HeaderValue::from_static(order[1]));
        let decoded = decode_content_encoding(&headers, gzip_bytes(original)).unwrap();
        assert_eq!(decoded.as_ref(), original, "order {order:?}");
    }

    // A single comma-separated header works as well.
    let mut headers = HeaderMap::new();
    headers.append(CONTENT_ENCODING, HeaderValue::from_static("gzip, br"));
    assert_eq!(
        decode_content_encoding(&headers, gzip_bytes(original))
            .unwrap()
            .as_ref(),
        original
    );
    let mut headers = HeaderMap::new();
    headers.append(CONTENT_ENCODING, HeaderValue::from_static("deflate"));
    assert_eq!(
        decode_content_encoding(&headers, deflate_bytes(original))
            .unwrap()
            .as_ref(),
        original
    );

    // Identity and unknown-only encodings are passed through unchanged.
    let mut headers = HeaderMap::new();
    headers.append(CONTENT_ENCODING, HeaderValue::from_static("identity"));
    assert_eq!(
        decode_content_encoding(&headers, Bytes::from_static(original))
            .unwrap()
            .as_ref(),
        original
    );
    let mut headers = HeaderMap::new();
    headers.append(CONTENT_ENCODING, HeaderValue::from_static("br"));
    assert_eq!(
        decode_content_encoding(&headers, Bytes::from_static(original))
            .unwrap()
            .as_ref(),
        original
    );

    // Malformed compressed data is an error, matching httpx DecodingError.
    let mut headers = HeaderMap::new();
    headers.append(CONTENT_ENCODING, HeaderValue::from_static("gzip"));
    assert!(decode_content_encoding(&headers, Bytes::from_static(b"not-gzip")).is_err());
}

#[tokio::test]
async fn test_malformed_compression_fails_health_and_buffered_chat() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;

    // Malformed gzip on /health is an unreachable probe in Python, so the
    // gateway returns its 503 fallback JSON.
    mock.state.set_health_encoding(Some("gzip"));
    mock.state.set_health_encoding_corrupt(true);
    let health = gw.client.get(gw.url("/health")).send().await.unwrap();
    assert_eq!(health.status(), 503);
    let body: Value = health.json().await.unwrap();
    assert_eq!(
        body,
        json!({"status": "error", "error": "upstream unreachable"})
    );
    mock.state.set_health_encoding(None);
    mock.state.set_health_encoding_corrupt(false);

    // Malformed gzip on a buffered chat response yields 502 and no archive.
    let mut spec = ChatSpec::raw_json(
        br#"{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"unreachable"}}]}"#
            .to_vec(),
        "application/json",
    );
    spec.encoding = Some("gzip".to_owned());
    spec.corrupt_encoding = true;
    mock.state.queue_chat(spec);
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{
            "role": "user",
            "content": "Malformed gzip?",
        }])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 502);
    let body: Value = response.json().await.unwrap();
    assert_eq!(
        body,
        json!({"error": {"message": "upstream response failed", "type": "upstream_error"}})
    );
    let exchanges: Value = gw
        .client
        .get(gw.url("/memory/exchanges"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(exchanges["exchanges"].as_array().unwrap().len(), 0);
    gw.stop().await;
    mock.stop().await;
}
