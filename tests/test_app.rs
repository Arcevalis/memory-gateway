mod common;

use std::time::Duration;

use common::*;
use sensen::config::Config;
use sensen::extractor::EXTRACTION_MARKER;
use sensen::question_guard::{QUESTION_GUARD, REPEATED_QUESTION_GUARD};
use sensen::retrieval::SILENT_SENSEN_POLICY;
use sensen::store::NewEvidence;
use serde_json::{Value, json};

fn chat_payload(messages: Value) -> Value {
    json!({"model": "mock-model", "messages": messages, "stream": false})
}

fn chat_payload_with(messages: Value, extra: Value) -> Value {
    let mut payload = chat_payload(messages);
    if let (Some(target), Some(extra)) = (payload.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            target.insert(key.clone(), value.clone());
        }
    }
    payload
}

async fn get_stats(gw: &GatewayServer) -> Value {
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

async fn get_authed(gw: &GatewayServer, path: &str) -> reqwest::Response {
    gw.client
        .get(gw.url(path))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
}

async fn post_authed(gw: &GatewayServer, path: &str, body: &Value) -> reqwest::Response {
    gw.client
        .post(gw.url(path))
        .bearer_auth(TOKEN)
        .json(body)
        .send()
        .await
        .unwrap()
}

async fn post_chat(gw: &GatewayServer, payload: &Value) -> reqwest::Response {
    post_authed(gw, "/v1/chat/completions", payload).await
}

async fn setup() -> (tempfile::TempDir, MockUpstream, GatewayServer) {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();
    let cfg = test_config(&mock.url, dir.path().join("sensen.sqlite3"));
    let gw = GatewayServer::start(cfg).await;
    (dir, mock, gw)
}

async fn setup_with(
    adjust: impl FnOnce(&mut Config),
) -> (tempfile::TempDir, MockUpstream, GatewayServer) {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(&mock.url, dir.path().join("sensen.sqlite3"));
    adjust(&mut cfg);
    let gw = GatewayServer::start(cfg).await;
    (dir, mock, gw)
}

#[tokio::test]
async fn test_health_auth_and_header_stripping() {
    let (_dir, mock, gw) = setup().await;

    let health = gw.client.get(gw.url("/health")).send().await.unwrap();
    assert_eq!(health.status(), 200);
    assert_eq!(
        health.json::<Value>().await.unwrap(),
        json!({"status": "ok"})
    );

    let healthz = gw
        .client
        .get(gw.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(healthz.status(), 200);
    let healthz_json: Value = healthz.json().await.unwrap();
    assert_eq!(healthz_json["db"], "ok");
    assert_eq!(healthz_json["upstream"], "ok");
    assert_eq!(healthz_json["gateway"], "ok");

    let stats_unauth = gw.client.get(gw.url("/memory/stats")).send().await.unwrap();
    assert_eq!(stats_unauth.status(), 401);
    assert_eq!(
        stats_unauth
            .headers()
            .get("www-authenticate")
            .and_then(|value| value.to_str().ok()),
        Some("Bearer")
    );
    let stats_error: Value = stats_unauth.json().await.unwrap();
    assert_eq!(
        stats_error,
        json!({"error": {"message": "Invalid or missing gateway token", "type": "authentication_error"}})
    );

    let unauthorized = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .json(&chat_payload(json!([{"role": "user", "content": "Hello"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthorized.status(), 401);
    assert!(mock.state.chat_requests().is_empty());

    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": "Hello"}])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let chat_requests = mock.state.chat_requests();
    assert_eq!(chat_requests.len(), 1);
    let received = &chat_requests[0];
    assert!(received.header("authorization").is_none());
    assert_eq!(received.header("accept-encoding"), Some("identity"));
    // The incoming Host is stripped and reqwest supplies the upstream Host.
    assert!(
        received
            .header("host")
            .is_some_and(|host| host.ends_with(&mock.url["http://".len()..]))
    );
    assert!(
        !received
            .header("host")
            .is_some_and(|host| host.ends_with(&gw.url["http://".len()..]))
    );

    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_connection_nominated_and_hop_by_hop_request_headers_are_stripped() {
    let (_dir, mock, gw) = setup().await;
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .header("x-custom", "keep-me")
        .header("connection", "x-remove-me, keep-alive")
        .header("x-remove-me", "secret")
        .header("keep-alive", "timeout=5")
        .header("proxy-authorization", "Basic abc")
        .header("accept-encoding", "gzip, br")
        .json(&chat_payload(json!([{"role": "user", "content": "Hello"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let received = &requests[0];
    assert_eq!(received.header("x-custom"), Some("keep-me"));
    assert!(received.header("x-remove-me").is_none());
    assert!(received.header("keep-alive").is_none());
    assert!(received.header("proxy-authorization").is_none());
    assert!(received.header("authorization").is_none());
    assert_eq!(received.header("accept-encoding"), Some("identity"));
    assert_eq!(received.header("content-type"), Some("application/json"));
    assert!(received.header("content-length").is_some());
    assert!(received.header("transfer-encoding").is_none());
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_cross_conversation_memory_is_injected() {
    let (_dir, mock, gw) = setup().await;
    mock.state
        .queue_chat(ChatSpec::json("Noted, your favorite color is teal."));
    mock.state.queue_chat(ChatSpec::json("Teal."));

    let first = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "My favorite color is teal. Please remember it."
        }])),
    )
    .await;
    assert_eq!(first.status(), 200);
    let first_json: Value = first.json().await.unwrap();
    assert_eq!(
        first_json["choices"][0]["message"]["content"],
        "Noted, your favorite color is teal."
    );
    let requests = mock.state.chat_requests();
    assert_eq!(
        requests[0].json.as_ref().unwrap()["messages"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(get_stats(&gw).await["exchanges"], 1);

    let second = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "What is my favorite color? Answer in one word."
        }])),
    )
    .await;
    assert_eq!(second.status(), 200);
    let second_json: Value = second.json().await.unwrap();
    assert_eq!(second_json["choices"][0]["message"]["content"], "Teal.");
    let requests = mock.state.chat_requests();
    let injected = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = injected
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    let memory = injected[0]["content"].as_str().unwrap();
    assert!(memory.starts_with("<long_term_memory>"));
    assert!(memory.to_lowercase().contains("favorite color is teal"));
    assert_eq!(
        injected.last().unwrap()["content"],
        "What is my favorite color? Answer in one word."
    );

    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 2);
    for item in exchanges {
        assert!(item.get("reasoning_content").is_none());
        assert!(
            !item["assistant_text"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("secret")
        );
    }
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_live_history_prevents_reinjection() {
    let (_dir, mock, gw) = setup().await;
    gw.state
        .store
        .add_exchange(
            "My favorite color is teal.",
            "Noted, your favorite color is teal.",
            None,
            Some(1000),
        )
        .unwrap();
    let messages = json!([
        {"role": "user", "content": "My favorite color is teal."},
        {"role": "assistant", "content": "Noted, your favorite color is teal."},
        {"role": "user", "content": "What is my favorite color?"}
    ]);
    let response = post_chat(&gw, &chat_payload(messages.clone())).await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(requests[0].json.as_ref().unwrap()["messages"], messages);
    assert!(
        requests[0].json.as_ref().unwrap()["messages"]
            .as_array()
            .unwrap()
            .iter()
            .all(|message| message["role"] != "system")
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_question_guard_serializes_without_memory_or_silent_policy() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.silent_memory = false;
        config.inject_exchanges = false;
        config.question_guard = true;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Starting."));
    let messages = json!([
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Shall we begin?"},
        {"role": "user", "content": "Yes."},
    ]);
    let response = post_chat(&gw, &chat_payload(messages.clone())).await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let upstream = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream.len(), 4);
    assert_eq!(upstream[0], messages[0]);
    assert_eq!(upstream[1], messages[1]);
    assert_eq!(
        upstream[2],
        json!({"role": "system", "content": QUESTION_GUARD})
    );
    assert_eq!(upstream[3], messages[2]);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_question_guard_can_be_disabled() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.silent_memory = false;
        config.inject_exchanges = false;
        config.question_guard = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Answer."));
    let messages = json!([
        {"role": "assistant", "content": "Shall we begin?"},
        {"role": "user", "content": "Keep going."},
        {"role": "assistant", "content": "Shall we begin?"},
        {"role": "user", "content": "Continue."},
    ]);
    let response = post_chat(&gw, &chat_payload(messages.clone())).await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(requests[0].json.as_ref().unwrap()["messages"], messages);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_repeated_question_guard_precedes_memory_and_is_not_persisted() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
        config.question_guard = true;
    })
    .await;
    let created = post_authed(
        &gw,
        "/memory/facts",
        &json!({"content": "User's favorite color is teal.", "key": "color", "pinned": true}),
    )
    .await;
    assert_eq!(created.status(), 200);
    mock.state.queue_chat(ChatSpec::json("Continuing."));
    mock.state
        .queue_extraction(json!({"remember": [], "forget": []}), Duration::ZERO);
    let messages = json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Let's plan the afternoon."},
        {"role": "assistant", "content": "Would you like tea or coffee?"},
        {"role": "user", "content": "Let's keep going."},
        {"role": "assistant", "content": "Would you like tea or coffee?"},
        {
            "role": "user",
            "content": "Continue without asking that again. What is my favorite color?"
        }
    ]);
    let response = post_chat(&gw, &chat_payload(messages.clone())).await;
    assert_eq!(response.status(), 200);
    let response_json: Value = response.json().await.unwrap();
    assert_eq!(
        response_json["choices"][0]["message"]["content"],
        "Continuing."
    );
    gw.state.wait_for_memory_idle(Duration::from_secs(5)).await;

    let requests = mock.state.chat_requests();
    let upstream = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream.len(), 8);
    assert_eq!(upstream[0], messages[0]);
    assert_eq!(upstream[1], messages[1]);
    assert_eq!(upstream[2], messages[2]);
    assert_eq!(upstream[3], messages[3]);
    assert_eq!(upstream[4], messages[4]);
    assert_eq!(
        upstream[5],
        json!({"role": "system", "content": REPEATED_QUESTION_GUARD})
    );
    assert_eq!(upstream[6]["role"], "system");
    let memory = upstream[6]["content"].as_str().unwrap();
    assert!(memory.starts_with("<long_term_memory>\n"));
    assert!(memory.contains("User's favorite color is teal."));
    assert_eq!(upstream[7], messages[5]);

    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0]["user_text"], messages[5]["content"]);
    assert_eq!(exchanges[0]["assistant_text"], "Continuing.");
    assert!(
        !exchanges[0]["user_text"]
            .as_str()
            .unwrap()
            .contains("<conversation_guard>")
    );
    assert!(
        !exchanges[0]["assistant_text"]
            .as_str()
            .unwrap()
            .contains("<conversation_guard>")
    );

    let extractions = mock.state.extraction_requests();
    assert_eq!(extractions.len(), 1);
    let serialized = extractions[0].json.as_ref().unwrap().to_string();
    assert!(!serialized.contains("<conversation_guard>"));
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_pinned_fact_api_injection_and_search() {
    let (_dir, mock, gw) = setup().await;
    let unauth = gw
        .client
        .post(gw.url("/memory/facts"))
        .json(&json!({"content": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);

    let created = post_authed(
        &gw,
        "/memory/facts",
        &json!({"content": "User's favorite color is teal.", "key": "color", "pinned": true}),
    )
    .await;
    assert_eq!(created.status(), 200);
    let created_json: Value = created.json().await.unwrap();
    let fact = &created_json["fact"];
    assert_eq!(fact["pinned"], true);
    let fact_id = fact["id"].as_i64().unwrap();

    let response = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "What is my favorite color? Answer in one word."
        }])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let injected = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = injected
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    let content = injected[0]["content"].as_str().unwrap();
    assert!(content.to_lowercase().contains("favorite color is teal"));
    assert!(content.contains("Fact:"));

    let listed: Value = get_authed(&gw, "/memory/facts").await.json().await.unwrap();
    assert_eq!(listed["facts"][0]["key"], "color");
    let search: Value = get_authed(&gw, "/memory/search?q=favorite%20color")
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(search["facts"][0]["id"], fact_id);

    let deleted = gw
        .client
        .delete(gw.url(&format!("/memory/facts/{fact_id}")))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 200);
    let deleted_json: Value = deleted.json().await.unwrap();
    assert_eq!(deleted_json["deleted"], true);
    assert_eq!(deleted_json["id"], fact_id);
    let again = gw
        .client
        .delete(gw.url(&format!("/memory/facts/{fact_id}")))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(again.status(), 404);
    let bad = post_authed(&gw, "/memory/facts", &json!({"content": "  "})).await;
    assert_eq!(bad.status(), 400);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_sse_bytes_are_preserved_and_reasoning_is_not_archived() {
    let (_dir, mock, gw) = setup().await;
    post_authed(
        &gw,
        "/memory/facts",
        &json!({"content": "User's favorite color is teal.", "key": "color", "pinned": true}),
    )
    .await;
    let mut spec = ChatSpec::sse(&["Teal", "."]);
    spec.reasoning = vec!["thinking ".to_owned(), "about memory".to_owned()];
    spec.usage = Some(json!({"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}));
    spec.chunk_size = 13;
    mock.state.queue_chat(spec);

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look something up.",
            "parameters": {"type": "object", "properties": {}},
        },
    }]);
    let messages = json!([
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Earlier question?"},
        {
            "role": "assistant",
            "content": "Earlier answer.",
            "reasoning_content": "private old reasoning",
        },
        {"role": "user", "content": "What is my favorite color? Answer in one word."}
    ]);
    let payload = chat_payload_with(
        messages,
        json!({
            "stream": true,
            "tools": tools,
            "chat_template_kwargs": {"reasoning_effort": "high"},
            "stream_options": {"include_usage": true},
        }),
    );
    let response = post_chat(&gw, &payload).await;
    assert_eq!(response.status(), 200);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .starts_with("text/event-stream")
    );
    let body = response.bytes().await.unwrap();
    let sse_bodies = mock.state.sse_bodies();
    assert_eq!(body, *sse_bodies.last().unwrap());

    let requests = mock.state.chat_requests();
    let received = requests[0].json.as_ref().unwrap();
    assert_eq!(received["tools"], tools);
    assert_eq!(
        received["chat_template_kwargs"],
        json!({"reasoning_effort": "high"})
    );
    assert_eq!(received["stream_options"], json!({"include_usage": true}));
    let upstream_messages = received["messages"].as_array().unwrap();
    assert_eq!(
        upstream_messages[2]["reasoning_content"],
        "private old reasoning"
    );
    assert_eq!(upstream_messages[3]["role"], "system");
    assert!(
        upstream_messages[3]["content"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("favorite color is teal")
    );
    assert_eq!(upstream_messages[4]["role"], "user");

    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0]["assistant_text"], "Teal.");
    assert!(
        !exchanges[0]["assistant_text"]
            .as_str()
            .unwrap()
            .contains("thinking")
    );
    assert_eq!(
        exchanges[0]["user_text"],
        "What is my favorite color? Answer in one word."
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_tool_call_responses_are_not_archived_until_final_answer() {
    let (_dir, mock, gw) = setup().await;
    let mut tool_spec = ChatSpec::sse(&[]);
    tool_spec.tool_calls = true;
    tool_spec.finish_reason = Some("tool_calls".to_owned());
    tool_spec.done = true;
    mock.state.queue_chat(tool_spec);
    mock.state.queue_chat(ChatSpec::json("Final answer."));

    let first = post_chat(
        &gw,
        &chat_payload_with(
            json!([{"role": "user", "content": "Look it up."}]),
            json!({"stream": true}),
        ),
    )
    .await;
    assert_eq!(first.status(), 200);
    let _ = first.bytes().await.unwrap();
    assert_eq!(get_stats(&gw).await["exchanges"], 0);

    let tool_history = json!([
        {"role": "user", "content": "Look it up."},
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    ]);
    let second = post_chat(&gw, &chat_payload(tool_history)).await;
    assert_eq!(second.status(), 200);
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0]["user_text"], "Look it up.");
    assert_eq!(exchanges[0]["assistant_text"], "Final answer.");
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_truncated_empty_and_error_responses_are_not_archived() {
    let (_dir, mock, gw) = setup().await;
    let mut length_spec = ChatSpec::sse(&["partial"]);
    length_spec.finish_reason = Some("length".to_owned());
    mock.state.queue_chat(length_spec);
    let response = post_chat(
        &gw,
        &chat_payload_with(
            json!([{"role": "user", "content": "Write."}]),
            json!({"stream": true}),
        ),
    )
    .await;
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(get_stats(&gw).await["exchanges"], 0);

    mock.state.queue_chat(ChatSpec::json(""));
    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": "Empty."}])),
    )
    .await;
    assert_eq!(response.status(), 200);
    assert_eq!(get_stats(&gw).await["exchanges"], 0);

    mock.state.queue_chat(ChatSpec::error(500));
    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": "Fail."}])),
    )
    .await;
    assert_eq!(response.status(), 500);
    assert_eq!(get_stats(&gw).await["exchanges"], 0);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_non_chat_pass_through_and_404_preservation() {
    let (_dir, mock, gw) = setup().await;
    let models = get_authed(&gw, "/v1/models?details=1").await;
    assert_eq!(models.status(), 200);
    let models_json: Value = models.json().await.unwrap();
    assert_eq!(models_json["data"][0]["id"], "mock-model");
    let proxy_requests = mock.state.proxy_requests();
    let recorded = proxy_requests
        .iter()
        .rev()
        .find(|item| item.path == "/v1/models")
        .unwrap();
    assert_eq!(recorded.query, "details=1");
    assert!(recorded.header("authorization").is_none());

    let v0 = get_authed(&gw, "/api/v0/models").await;
    assert_eq!(v0.status(), 404);
    let responses_get = get_authed(&gw, "/v1/responses").await;
    assert_eq!(responses_get.status(), 404);
    let responses_post = post_authed(&gw, "/v1/responses", &json!({"input": "hi"})).await;
    assert_eq!(responses_post.status(), 404);

    let props = get_authed(&gw, "/props").await;
    assert_eq!(props.status(), 200);
    let props_json: Value = props.json().await.unwrap();
    assert_eq!(props_json["default_generation_settings"]["n_ctx"], 32768);
    assert_eq!(
        gw.client
            .get(gw.url("/props"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    let completion_body = json!({"model": "mock-model", "prompt": "hi", "max_tokens": 4});
    let completion = post_authed(&gw, "/v1/completions", &completion_body).await;
    assert_eq!(completion.status(), 200);
    let proxy_requests = mock.state.proxy_requests();
    let recorded: Vec<_> = proxy_requests
        .iter()
        .filter(|item| item.path == "/v1/completions")
        .collect();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].json, Some(completion_body));
    assert_eq!(get_stats(&gw).await["exchanges"], 0);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_malformed_chat_body_is_forwarded_unchanged() {
    let (_dir, mock, gw) = setup().await;
    let invalid = b"{\"model\": \"mock-model\", \"messages\": [";
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .header("content-type", "application/json")
        .body(invalid.to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let requests = mock.state.chat_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].raw.as_ref(), invalid);
    assert_eq!(get_stats(&gw).await["exchanges"], 0);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_media_turn_archives_placeholders_not_base64() {
    let (_dir, mock, gw) = setup().await;
    mock.state
        .queue_chat(ChatSpec::json("It looks like an image."));
    let message = json!({
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    });
    let response = post_chat(&gw, &chat_payload(json!([message]))).await;
    assert_eq!(response.status(), 200);
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0]["user_text"], "Describe this image.\n[image]");
    assert!(
        !exchanges[0]["user_text"]
            .as_str()
            .unwrap()
            .contains("data:image")
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_oversized_body_is_passed_through_without_memory() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 200_000;
    })
    .await;
    let large_text = "x".repeat(300_000);
    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": large_text}])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].raw.len() > 200_000);
    assert_eq!(get_stats(&gw).await["exchanges"], 0);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_chunked_chat_body_is_passed_through_without_memory() {
    let (_dir, mock, gw) = setup().await;
    let payload = chat_payload(json!([{"role": "user", "content": "Chunked body."}]));
    let encoded = serde_json::to_vec(&payload).unwrap();
    let chunks = vec![
        Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(&encoded[..17])),
        Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(&encoded[17..])),
    ];
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .body(reqwest::Body::wrap_stream(futures_util::stream::iter(
            chunks,
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].json.as_ref().unwrap()["messages"],
        json!([{"role": "user", "content": "Chunked body."}])
    );
    // A chunked request has no declared Content-Length, so it is passed
    // through as chunked without memory injection or archiving.
    assert!(requests[0].header("content-length").is_none());
    assert_eq!(requests[0].header("transfer-encoding"), Some("chunked"));
    assert_eq!(get_stats(&gw).await["exchanges"], 0);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_two_large_bodies_use_the_parse_gate() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 200_000;
        config.large_body_bytes = 100;
    })
    .await;
    let first_payload = chat_payload(json!([{
        "role": "user",
        "content": format!("First large body {}", "x".repeat(500))
    }]));
    let second_payload = chat_payload(json!([{
        "role": "user",
        "content": format!("Second large body {}", "y".repeat(500))
    }]));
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
    assert_eq!(first.unwrap().status(), 200);
    assert_eq!(second.unwrap().status(), 200);
    assert_eq!(mock.state.chat_requests().len(), 2);
    assert_eq!(get_stats(&gw).await["exchanges"], 2);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_context_guard_skips_injection_when_prompt_is_too_large() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.n_ctx_fallback = 300;
    })
    .await;
    mock.state.set_props_fail(true);
    post_authed(
        &gw,
        "/memory/facts",
        &json!({"content": "User's favorite color is teal.", "key": "color", "pinned": true}),
    )
    .await;
    let response = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "What is my favorite color? Answer in one word."
        }])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let messages = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["user"]);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_memory_healthz_reports_upstream_down() {
    let (_dir, mock, gw) = setup().await;
    mock.state.set_health_ok(false);
    let healthz = gw
        .client
        .get(gw.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(healthz.status(), 503);
    let body: Value = healthz.json().await.unwrap();
    assert_eq!(body["upstream"], "down");
    assert_eq!(body["db"], "ok");
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_memory_export_import_api() {
    let (_dir, mock, gw) = setup().await;
    post_authed(
        &gw,
        "/memory/facts",
        &json!({"content": "User prefers Celsius.", "key": "units", "pinned": true}),
    )
    .await;
    let exported = get_authed(&gw, "/memory/export").await;
    assert_eq!(exported.status(), 200);
    let data: Value = exported.json().await.unwrap();
    assert_eq!(data["facts"][0]["key"], "units");
    assert!(data.get("exchanges").is_some());
    let imported = post_authed(&gw, "/memory/import", &data).await;
    assert_eq!(imported.status(), 200);
    let imported_json: Value = imported.json().await.unwrap();
    assert_eq!(imported_json["facts"], 1);
    assert_eq!(get_stats(&gw).await["facts"], 1);
    gw.stop().await;
    mock.stop().await;
}

#[test]
fn test_default_memory_policy_flags() {
    let config = Config::default();
    assert!(config.auto_extract);
    assert!(!config.inject_exchanges);
    assert!(config.silent_memory);
    assert!(config.question_guard);
}

#[tokio::test]
async fn test_silent_memory_policy_is_injected_but_not_visible() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.silent_memory = true;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Plain answer."));
    let response = post_chat(
        &gw,
        &chat_payload(json!([
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let body = response.text().await.unwrap();
    assert!(body.contains("Plain answer."));
    assert!(!body.contains(SILENT_SENSEN_POLICY));
    let requests = mock.state.chat_requests();
    let upstream_messages = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream_messages[0]["content"], "You are helpful.");
    assert_eq!(
        upstream_messages[1],
        json!({"role": "system", "content": SILENT_SENSEN_POLICY})
    );
    assert_eq!(
        upstream_messages[2],
        json!({"role": "user", "content": "Hello"})
    );
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let exchanges = exchanges["exchanges"].as_array().unwrap();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0]["user_text"], "Hello");
    assert!(
        !exchanges[0]["user_text"]
            .as_str()
            .unwrap()
            .contains(SILENT_SENSEN_POLICY)
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_raw_exchanges_are_not_injected_when_curated_only() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    gw.state
        .store
        .add_exchange("My favorite color is teal.", "Noted.", None, None)
        .unwrap();
    let messages = json!([{"role": "user", "content": "What is my favorite color?"}]);
    let response = post_chat(&gw, &chat_payload(messages.clone())).await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(requests[0].json.as_ref().unwrap()["messages"], messages);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_auto_extraction_saves_and_recalls_a_fact() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Noted."));
    mock.state.queue_chat(ChatSpec::json("Teal."));
    mock.state.queue_extraction(
        json!({
            "remember": [{
                "key": "favorite_color",
                "content": "User's favorite color is teal.",
            }],
            "forget": [],
        }),
        Duration::ZERO,
    );
    let first = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "My favorite color is teal. Please remember it."
        }])),
    )
    .await;
    assert_eq!(first.status(), 200);
    let first_json: Value = first.json().await.unwrap();
    assert_eq!(first_json["choices"][0]["message"]["content"], "Noted.");
    gw.state
        .extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;

    let stats = get_stats(&gw).await;
    assert_eq!(stats["facts"], 1);
    assert_eq!(stats["exchanges"], 1);
    let facts: Value = get_authed(&gw, "/memory/facts").await.json().await.unwrap();
    assert_eq!(facts["facts"][0]["key"], "favorite_color");
    assert_eq!(facts["facts"][0]["source"], "auto");
    assert_eq!(facts["facts"][0]["pinned"], false);
    let extraction_requests = mock.state.extraction_requests();
    assert_eq!(extraction_requests.len(), 1);
    let extraction = extraction_requests[0].json.as_ref().unwrap();
    assert!(
        extraction["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains(EXTRACTION_MARKER)
    );
    assert!(
        extraction["messages"][1]["content"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("favorite color is teal")
    );
    assert_eq!(extraction["chat_template_kwargs"]["enable_thinking"], false);
    assert_eq!(
        extraction["chat_template_kwargs"]["reasoning_effort"],
        "off"
    );
    assert_eq!(extraction["temperature"], 0);
    assert_eq!(extraction["stream"], false);
    assert!(extraction.get("tools").is_none());

    let second = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "What is my favorite color? Answer in one word."
        }])),
    )
    .await;
    assert_eq!(second.status(), 200);
    let second_json: Value = second.json().await.unwrap();
    assert_eq!(second_json["choices"][0]["message"]["content"], "Teal.");
    let requests = mock.state.chat_requests();
    let second_upstream = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = second_upstream
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    assert!(
        second_upstream[0]["content"]
            .as_str()
            .unwrap()
            .contains("User's favorite color is teal.")
    );
    assert!(
        !second_upstream[0]["content"]
            .as_str()
            .unwrap()
            .contains("Exchange:")
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_auto_extraction_honors_explicit_forget() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    gw.state
        .store
        .upsert_fact(
            "User's favorite color is teal.",
            Some("favorite_color"),
            None,
            Some("auto"),
        )
        .unwrap();
    mock.state.queue_chat(ChatSpec::json("Okay."));
    mock.state.queue_extraction(
        json!({"remember": [], "forget": ["favorite_color"]}),
        Duration::ZERO,
    );
    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": "Forget my favorite color."}])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    gw.state
        .extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    let stats = get_stats(&gw).await;
    assert_eq!(stats["facts"], 0);
    assert_eq!(stats["exchanges"], 1);
    let extraction_requests = mock.state.extraction_requests();
    assert!(
        extraction_requests[0].json.as_ref().unwrap()["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("favorite_color")
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_pending_extraction_is_awaited_before_next_recall() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Noted."));
    mock.state.queue_chat(ChatSpec::json("Teal."));
    mock.state.queue_extraction(
        json!({
            "remember": [{
                "key": "favorite_color",
                "content": "User's favorite color is teal.",
            }],
            "forget": [],
        }),
        Duration::from_millis(400),
    );
    let first = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "My favorite color is teal. Please remember it."
        }])),
    )
    .await;
    assert_eq!(first.status(), 200);
    let _ = first.bytes().await.unwrap();
    let second = post_chat(
        &gw,
        &chat_payload(json!([{
            "role": "user",
            "content": "What is my favorite color? Answer in one word."
        }])),
    )
    .await;
    assert_eq!(second.status(), 200);
    let second_json: Value = second.json().await.unwrap();
    assert_eq!(second_json["choices"][0]["message"]["content"], "Teal.");
    let requests = mock.state.chat_requests();
    let second_messages = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = second_messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    assert!(
        second_messages[0]["content"]
            .as_str()
            .unwrap()
            .contains("User's favorite color is teal.")
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_invalid_extraction_output_does_not_break_chat() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Still works."));
    mock.state
        .queue_extraction(Value::String("not valid json".to_owned()), Duration::ZERO);
    let response = post_chat(
        &gw,
        &chat_payload(json!([{"role": "user", "content": "Remember something."}])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let response_json: Value = response.json().await.unwrap();
    assert_eq!(
        response_json["choices"][0]["message"]["content"],
        "Still works."
    );
    gw.state
        .extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    let stats = get_stats(&gw).await;
    assert_eq!(stats["facts"], 0);
    assert_eq!(stats["exchanges"], 1);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_session_summary_injection_and_automatic_linking() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.session_summary = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    gw.state
        .store
        .upsert_conversation_summary("chat-1", "The user is planning a trip to Kyoto.")
        .expect("seed summary");
    mock.state.queue_chat(ChatSpec::json("Pack layers."));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .header("x-memory-conversation", "chat-1")
        .json(&chat_payload(json!([
            {"role": "user", "content": "What should I pack?"}
        ])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let upstream = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream.len(), 2);
    assert_eq!(upstream[0]["role"], "system");
    let memory = upstream[0]["content"].as_str().unwrap();
    assert!(memory.starts_with("<long_term_memory>\n"));
    assert!(memory.contains("Session: The user is planning a trip to Kyoto."));
    gw.state.wait_for_archives(Duration::from_secs(5)).await;
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(exchanges["exchanges"][0]["conversation_hint"], "chat-1");

    gw.state
        .store
        .add_exchange(
            "Where should I go?",
            "Consider Kyoto.",
            Some("chat-auto"),
            Some(1000),
        )
        .expect("seed prior exchange");
    gw.state
        .store
        .upsert_conversation_summary("chat-auto", "The user is considering Kyoto.")
        .expect("seed linked summary");
    mock.state.queue_chat(ChatSpec::json("Try the temples."));
    let linked = post_chat(
        &gw,
        &chat_payload(json!([
            {"role": "user", "content": "Where should I go?"},
            {"role": "assistant", "content": "Consider Kyoto."},
            {"role": "user", "content": "What should I pack?"}
        ])),
    )
    .await;
    assert_eq!(linked.status(), 200);
    let requests = mock.state.chat_requests();
    let linked_upstream = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let linked_memory = linked_upstream
        .iter()
        .find_map(|message| {
            (message["role"] == "system")
                .then(|| message["content"].as_str())
                .flatten()
        })
        .expect("linked memory block");
    assert!(linked_memory.contains("The user is considering Kyoto."));
    gw.state.wait_for_archives(Duration::from_secs(5)).await;
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let archived = exchanges["exchanges"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["assistant_text"] == "Try the temples.")
        .expect("new linked exchange");
    assert_eq!(archived["conversation_hint"], "chat-auto");
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_unkeyed_session_gets_generated_key_for_later_linking() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.session_summary = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.queue_chat(ChatSpec::json("Hi there."));
    let response = post_chat(
        &gw,
        &chat_payload(json!([
            {"role": "user", "content": "Hello"}
        ])),
    )
    .await;
    assert_eq!(response.status(), 200);
    gw.state.wait_for_archives(Duration::from_secs(5)).await;
    let exchanges: Value = get_authed(&gw, "/memory/exchanges")
        .await
        .json()
        .await
        .unwrap();
    let hint = exchanges["exchanges"][0]["conversation_hint"]
        .as_str()
        .expect("generated conversation key");
    assert!(hint.starts_with("auto:"));
    assert_eq!(
        gw.state
            .store
            .conversation_key_for_pair("Hello", "Hi there.")
            .expect("lookup paired key")
            .as_deref(),
        Some(hint)
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_context_query_recalls_facts_from_prior_user_turn() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.session_summary = false;
        config.recall_turns = 2;
        config.recent_auto_facts = 0;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    gw.state
        .store
        .upsert_fact(
            "The user is planning a trip to Kyoto.",
            Some("trip"),
            None,
            Some("manual"),
        )
        .expect("seed trip fact");
    mock.state.queue_chat(ChatSpec::json("Pack layers."));
    let response = post_chat(
        &gw,
        &chat_payload(json!([
            {"role": "user", "content": "I am planning a trip to Kyoto."},
            {"role": "assistant", "content": "That sounds fun."},
            {"role": "user", "content": "What should I pack?"}
        ])),
    )
    .await;
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let upstream = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let memory = upstream
        .iter()
        .find_map(|message| {
            (message["role"] == "system")
                .then(|| message["content"].as_str())
                .flatten()
        })
        .expect("context memory block");
    assert!(memory.contains("planning a trip to Kyoto"));
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_history_conversations_and_consolidate_admin_routes() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.auto_extract = false;
        config.consolidate = true;
        config.session_summary = true;
        config.silent_memory = false;
        config.inject_exchanges = false;
    })
    .await;
    let evidence = gw
        .state
        .store
        .add_evidence_batch(&[NewEvidence {
            exchange_id: Some(1),
            model: Some("mock-model".to_string()),
            key_hint: Some("drink".to_string()),
            content: "User likes tea.".to_string(),
            observed_at: 9_999_999_999,
        }])
        .expect("seed pending evidence");
    mock.state.queue_consolidation(
        json!({
            "kind": "lasting",
            "existing": [],
            "new": [{"key": "drink", "content": "User likes tea."}],
            "merges": []
        }),
        Duration::ZERO,
    );
    let response = gw
        .client
        .post(gw.url("/memory/consolidate"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let queued: Value = response.json().await.unwrap();
    assert_eq!(queued, json!({"failed_reset": 0, "queued": true}));
    gw.state.wait_for_memory_idle(Duration::from_secs(5)).await;
    let fact = gw
        .state
        .store
        .get_fact_by_key("drink")
        .expect("get drink fact")
        .expect("drink fact created");
    assert_eq!(fact.content, "User likes tea.");

    let history = get_authed(&gw, &format!("/memory/facts/{}/history", fact.id))
        .await
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(history["fact"]["id"], fact.id);
    assert_eq!(history["history"], json!([]));
    assert_eq!(history["evidence_count"], 1);
    assert_eq!(history["evidence"][0]["role"], "support");
    assert_eq!(history["evidence"][0]["content"], "User likes tea.");
    assert_eq!(history["evidence"][0]["exchange_id"], 1);
    assert_eq!(history["evidence"][0]["evidence_id"], evidence[0]);

    gw.state
        .store
        .upsert_conversation_summary("chat-admin", "The user is testing admin routes.")
        .expect("seed summary");
    let conversations: Value = get_authed(&gw, "/memory/conversations")
        .await
        .json()
        .await
        .unwrap();
    let conversation = &conversations["conversations"][0];
    assert_eq!(conversation["conversation_key"], "chat-admin");
    let conversation_id = conversation["id"].as_i64().unwrap();
    let deleted = gw
        .client
        .delete(gw.url(&format!("/memory/conversations/{conversation_id}")))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 200);
    assert_eq!(
        deleted.json::<Value>().await.unwrap(),
        json!({"deleted": true, "id": conversation_id})
    );
    let remaining: Value = get_authed(&gw, "/memory/conversations")
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(remaining["conversations"], json!([]));

    let stats = get_stats(&gw).await;
    assert_eq!(stats["schema_version"], 3);
    assert_eq!(stats["conversations"], 0);
    assert_eq!(stats["evidence_pending"], 0);
    assert_eq!(stats["evidence_failed"], 0);
    gw.stop().await;
    mock.stop().await;
}
