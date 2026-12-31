mod common;

use common::*;
use reqwest::Method;
use sensen::app::{AppError, create_app};
use sensen::config::Config;
use sensen::retrieval::SILENT_SENSEN_POLICY;
use serde_json::{Value, json};

fn chat_payload(messages: Value) -> Value {
    json!({"model": "mock-model", "messages": messages, "stream": false})
}

async fn setup_with(
    adjust: impl FnOnce(&mut Config),
) -> (tempfile::TempDir, MockUpstream, GatewayServer) {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();
    let mut config = test_config(&mock.url, dir.path().join("sensen.sqlite3"));
    adjust(&mut config);
    let gw = GatewayServer::start(config).await;
    (dir, mock, gw)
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

async fn proxy_seen(mock: &MockUpstream, method: Method, path: &str) -> bool {
    mock.state
        .proxy_requests()
        .iter()
        .any(|item| item.method == method.as_str() && item.path == path)
}

async fn post_chat(gw: &GatewayServer, payload: &Value) -> reqwest::Response {
    gw.client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(payload)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_route_fallback_and_method_semantics() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;

    // Admin paths with unmatched methods fall through to the authenticated
    // proxy instead of producing a local 405/404.
    for (method, path) in [
        (Method::DELETE, "/memory/facts"),
        (Method::DELETE, "/memory/facts/abc"),
        (Method::GET, "/memory/facts/1"),
        (Method::POST, "/memory/facts/1"),
        (Method::GET, "/memory/facts/abc"),
        (Method::GET, "/memory/import"),
        (Method::DELETE, "/memory/healthz"),
        (Method::GET, "/memory/healthz/extra"),
        (Method::DELETE, "/memory/exchanges"),
        (Method::DELETE, "/memory/exchanges/abc"),
        (Method::OPTIONS, "/memory/facts"),
        (Method::POST, "/health"),
        (Method::GET, "/v1/chat/completions"),
        (Method::DELETE, "/v1/chat/completions"),
    ] {
        let unauth = gw
            .client
            .request(method.clone(), gw.url(path))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), 401, "unauth {method} {path}");
        let response = gw
            .client
            .request(method.clone(), gw.url(path))
            .bearer_auth(TOKEN)
            .send()
            .await
            .unwrap();
        assert!(
            proxy_seen(&mock, method.clone(), path).await,
            "{method} {path} should be proxied"
        );
        assert_eq!(
            response.status(),
            404,
            "proxied upstream status {method} {path}"
        );
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["path"], path);
    }

    // A non-numeric id is not the local DELETE route; it is proxied rather than
    // returning the local "fact not found" shape.
    let non_numeric = gw
        .client
        .delete(gw.url("/memory/facts/not-a-number"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(non_numeric.status(), 404);
    let body: Value = non_numeric.json().await.unwrap();
    assert_eq!(body["error"], "not found");

    // HEAD is added to GET routes by Starlette; the two health endpoints are
    // unauthenticated for HEAD as well and suppress the body.
    let get_health = gw.client.get(gw.url("/health")).send().await.unwrap();
    let health_len = get_health.bytes().await.unwrap().len();
    let head_health = gw.client.head(gw.url("/health")).send().await.unwrap();
    assert_eq!(head_health.status(), 200);
    assert_eq!(
        head_health
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok()),
        Some(health_len.to_string().as_str())
    );
    assert!(head_health.bytes().await.unwrap().is_empty());

    let get_healthz = gw
        .client
        .get(gw.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    let healthz_len = get_healthz.bytes().await.unwrap().len();
    let head_healthz = gw
        .client
        .head(gw.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(head_healthz.status(), 200);
    assert_eq!(
        head_healthz
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok()),
        Some(healthz_len.to_string().as_str())
    );
    assert!(head_healthz.bytes().await.unwrap().is_empty());

    // HEAD /memory/facts hits the GET route (auto-HEAD) and the Python handler
    // falls into its POST branch because it only checks GET; empty body yields
    // the "invalid JSON object" shape with the body suppressed.
    let head_facts_unauth = gw
        .client
        .head(gw.url("/memory/facts"))
        .send()
        .await
        .unwrap();
    assert_eq!(head_facts_unauth.status(), 401);
    let expected_auth = serde_json::to_vec(&json!({
        "error": {"message": "Invalid or missing gateway token", "type": "authentication_error"}
    }))
    .unwrap();
    assert_eq!(
        head_facts_unauth
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok()),
        Some(expected_auth.len().to_string().as_str())
    );
    assert!(head_facts_unauth.bytes().await.unwrap().is_empty());
    let head_facts = gw
        .client
        .head(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(head_facts.status(), 400);
    let expected_bad = serde_json::to_vec(&json!({
        "error": {"message": "invalid JSON object", "type": "gateway_error"}
    }))
    .unwrap();
    assert_eq!(
        head_facts
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok()),
        Some(expected_bad.len().to_string().as_str())
    );
    assert!(head_facts.bytes().await.unwrap().is_empty());

    // HEAD /props is proxied (not a local GET route) and stays authenticated.
    assert_eq!(
        gw.client
            .head(gw.url("/props"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let head_props = gw
        .client
        .head(gw.url("/props"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(head_props.status(), 200);
    assert!(head_props.bytes().await.unwrap().is_empty());

    // TRACE is not in the fallback method list and returns Starlette's 405
    // plain-text response without auth (routing happens before auth).
    let trace_health = gw
        .client
        .request(Method::TRACE, gw.url("/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(trace_health.status(), 405);
    assert_eq!(
        trace_health
            .headers()
            .get("allow")
            .and_then(|value| value.to_str().ok()),
        Some("GET, HEAD")
    );
    assert_eq!(
        trace_health
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(trace_health.text().await.unwrap(), "Method Not Allowed");

    let trace_props = gw
        .client
        .request(Method::TRACE, gw.url("/props"))
        .send()
        .await
        .unwrap();
    assert_eq!(trace_props.status(), 405);
    assert_eq!(
        trace_props
            .headers()
            .get("allow")
            .and_then(|value| value.to_str().ok()),
        Some("DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT")
    );
    assert_eq!(trace_props.text().await.unwrap(), "Method Not Allowed");

    let trace_fact_id = gw
        .client
        .request(Method::TRACE, gw.url("/memory/facts/1"))
        .send()
        .await
        .unwrap();
    assert_eq!(trace_fact_id.status(), 405);
    assert_eq!(
        trace_fact_id
            .headers()
            .get("allow")
            .and_then(|value| value.to_str().ok()),
        Some("DELETE")
    );

    for (path, allow) in [
        ("/memory/facts", "GET, HEAD, POST"),
        ("/memory/exchanges", "GET, HEAD"),
        ("/memory/exchanges/1", "DELETE"),
        ("/memory/import", "POST"),
        ("/v1/chat/completions", "POST"),
    ] {
        let trace = gw
            .client
            .request(Method::TRACE, gw.url(path))
            .send()
            .await
            .unwrap();
        assert_eq!(trace.status(), 405, "TRACE {path}");
        assert_eq!(
            trace
                .headers()
                .get("allow")
                .and_then(|value| value.to_str().ok()),
            Some(allow),
            "TRACE {path} Allow"
        );
        assert_eq!(trace.text().await.unwrap(), "Method Not Allowed");
    }

    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_admin_validation_and_import_export_shapes() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;

    async fn post_fact(gw: &GatewayServer, body: Value) -> reqwest::Response {
        gw.client
            .post(gw.url("/memory/facts"))
            .bearer_auth(TOKEN)
            .json(&body)
            .send()
            .await
            .unwrap()
    }
    async fn error_message(response: reqwest::Response) -> (u16, String, String) {
        let status = response.status().as_u16();
        let body: Value = response.json().await.unwrap();
        (
            status,
            body["error"]["message"].as_str().unwrap().to_owned(),
            body["error"]["type"].as_str().unwrap().to_owned(),
        )
    }

    for (body, expected) in [
        (json!([1, 2]), "invalid JSON object"),
        (json!({}), "content must be a non-empty string"),
        (json!({"content": 5}), "content must be a non-empty string"),
        (
            json!({"content": "  "}),
            "content must be a non-empty string",
        ),
        (
            json!({"content": "x", "key": 5}),
            "key must be a string or null",
        ),
        (
            json!({"content": "x", "pinned": "yes"}),
            "pinned must be a boolean or null",
        ),
        (
            json!({"content": "x", "source": 5}),
            "source must be a string or null",
        ),
    ] {
        let (status, message, error_type) = error_message(post_fact(&gw, body).await).await;
        assert_eq!(status, 400);
        assert_eq!(message, expected);
        assert_eq!(error_type, "gateway_error");
    }

    // Null optional fields are accepted and unknown extra fields are ignored.
    let created = post_fact(
        &gw,
        json!({
            "content": "First fact.",
            "key": null,
            "pinned": null,
            "source": null,
            "unknown": {"ignored": true}
        }),
    )
    .await;
    assert_eq!(created.status(), 200);
    let created: Value = created.json().await.unwrap();
    assert_eq!(created["fact"]["key"], Value::Null);
    assert_eq!(created["fact"]["pinned"], false);
    for index in 0..5 {
        let response = post_fact(
            &gw,
            json!({"content": format!("Fact {index}."), "key": format!("fact_{index}"), "pinned": true}),
        )
        .await;
        assert_eq!(response.status(), 200);
    }

    let limited: Value = gw
        .client
        .get(gw.url("/memory/facts?limit=2&offset=1"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(limited["facts"].as_array().unwrap().len(), 2);
    let defaulted: Value = gw
        .client
        .get(gw.url("/memory/facts?limit=nope&offset=-3"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(defaulted["facts"].as_array().unwrap().len(), 6);

    let empty_search: Value = gw
        .client
        .get(gw.url("/memory/search?q=the%20and%20or"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(empty_search, json!({"facts": [], "exchanges": []}));

    let missing_fact = gw
        .client
        .delete(gw.url("/memory/facts/999999"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(missing_fact.status(), 404);
    let body: Value = missing_fact.json().await.unwrap();
    assert_eq!(body["error"]["message"], "fact not found");
    assert_eq!(body["error"]["type"], "gateway_error");

    let missing_exchange = gw
        .client
        .delete(gw.url("/memory/exchanges/999999"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(missing_exchange.status(), 404);
    let body: Value = missing_exchange.json().await.unwrap();
    assert_eq!(body["error"]["message"], "exchange not found");

    // Import validation and round trip.
    async fn post_import(gw: &GatewayServer, body: Value) -> reqwest::Response {
        gw.client
            .post(gw.url("/memory/import"))
            .bearer_auth(TOKEN)
            .json(&body)
            .send()
            .await
            .unwrap()
    }
    for (body, expected) in [
        (json!([1, 2]), "invalid JSON object"),
        (
            json!({"facts": "not-a-list"}),
            "facts and exchanges must be lists",
        ),
        (
            json!({"exchanges": "not-a-list"}),
            "facts and exchanges must be lists",
        ),
        (
            json!({"facts": [{"content": ""}]}),
            "each fact needs non-empty content",
        ),
        (
            json!({"facts": [{"content": "ok"}, "bad"]}),
            "each fact must be an object",
        ),
        (
            json!({"exchanges": [{"user_text": "x"}]}),
            "each exchange needs user_text and assistant_text",
        ),
        (
            json!({"exchanges": [{"user_text": " ", "assistant_text": "a"}]}),
            "exchange text must not be empty",
        ),
    ] {
        let (status, message, error_type) = error_message(post_import(&gw, body).await).await;
        assert_eq!(status, 400, "{message}");
        assert_eq!(message, expected);
        assert_eq!(error_type, "gateway_error");
    }

    let import_payload = json!({
        "facts": [{
            "content": "Imported fact.",
            "key": "imported",
            "pinned": true,
            "source": "manual",
            "created_at": 1234,
            "updated_at": 2345,
        }],
        "exchanges": [{
            "user_text": "Imported question?",
            "assistant_text": "Imported answer.",
            "conversation_hint": "chat-x",
            "created_at": 1000,
        }],
    });
    let imported = post_import(&gw, import_payload.clone()).await;
    assert_eq!(imported.status(), 200);
    let imported: Value = imported.json().await.unwrap();
    assert_eq!(imported, json!({"facts": 1, "exchanges": 1}));

    let facts: Value = gw
        .client
        .get(gw.url("/memory/facts?limit=1000"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let fact = facts["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["key"] == "imported")
        .expect("imported fact");
    assert_eq!(fact["content"], "Imported fact.");
    assert_eq!(fact["pinned"], true);
    assert_eq!(fact["source"], "manual");
    assert_eq!(fact["created_at"], 1234);
    assert_eq!(fact["updated_at"], 2345);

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
    let exchange = exchanges["exchanges"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["user_text"] == "Imported question?")
        .expect("imported exchange");
    assert_eq!(exchange["conversation_hint"], "chat-x");
    assert_eq!(exchange["created_at"], 1000);

    let again = post_import(&gw, import_payload).await;
    assert_eq!(again.status(), 200);
    let again: Value = again.json().await.unwrap();
    assert_eq!(again, json!({"facts": 1, "exchanges": 0}));

    let exported: Value = gw
        .client
        .get(gw.url("/memory/export"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(exported["version"], 1);
    assert!(exported["exported_at"].as_i64().is_some());
    assert!(exported["facts"].is_array());
    assert!(exported["exchanges"].is_array());

    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_silent_policy_placement_after_system_and_developer() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.silent_memory = true;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([
            {"role": "system", "content": "System one."},
            {"role": "developer", "content": "Developer two."},
            {"role": "user", "content": "Hello"},
        ])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let upstream = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream.len(), 4);
    assert_eq!(upstream[0]["content"], "System one.");
    assert_eq!(upstream[1]["content"], "Developer two.");
    assert_eq!(upstream[2]["role"], "system");
    assert_eq!(upstream[2]["content"], SILENT_SENSEN_POLICY);
    assert_eq!(upstream[3]["role"], "user");

    let second = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(
            json!([{"role": "user", "content": "Hello again"}]),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(second.status(), 200);
    let requests = mock.state.chat_requests();
    let upstream = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(upstream.len(), 2);
    assert_eq!(upstream[0]["role"], "system");
    assert_eq!(upstream[0]["content"], SILENT_SENSEN_POLICY);
    assert_eq!(upstream[1]["role"], "user");
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_context_guard_uses_props_and_max_tokens_reserve() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.n_ctx_fallback = 300;
        config.reserve_tokens = 1024;
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.set_n_ctx(300);
    gw.client
        .post(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .json(&json!({"content": "User likes tea.", "key": "drink", "pinned": true}))
        .send()
        .await
        .unwrap();

    // With a positive max_tokens, 50 tokens are reserved instead of 1024, so
    // the short memory block fits in the 300-token context reported by /props.
    let injected = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "What do I like?"}],
            "stream": false,
            "max_tokens": 50,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(injected.status(), 200);
    let requests = mock.state.chat_requests();
    let first_messages = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(first_messages[0]["role"], "system");
    assert!(
        first_messages[0]["content"]
            .as_str()
            .unwrap()
            .contains("User likes tea.")
    );

    // Without max_tokens the default 1024-token reserve leaves no room.
    let skipped = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(
            json!([{"role": "user", "content": "What do I like?"}]),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(skipped.status(), 200);
    let requests = mock.state.chat_requests();
    let second_messages = requests[1].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = second_messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["user"]);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_context_guard_reduces_block_budget_when_tokenize_fails() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.n_ctx_fallback = 500;
        config.reserve_tokens = 200;
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.set_props_fail(true);
    mock.state.set_tokenize_fail(true);
    let long_content = "User likes tea. ".repeat(300);
    gw.client
        .post(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .json(&json!({"content": long_content, "key": "long", "pinned": true}))
        .send()
        .await
        .unwrap();

    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(
            json!([{"role": "user", "content": "What do I like?"}]),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    let messages = requests[0].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user"]);
    let memory = messages[0]["content"].as_str().unwrap();
    assert!(memory.starts_with("<long_term_memory>"));
    assert!(memory.contains("User likes tea."));
    assert!(
        memory.chars().count() < 800,
        "the block should have been budget-reduced; got {} chars",
        memory.chars().count()
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_injected_body_preserves_unknown_multimodal_tool_and_sampling_fields() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    gw.client
        .post(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .json(&json!({"content": "User's favorite color is teal.", "key": "color", "pinned": true}))
        .send()
        .await
        .unwrap();
    mock.state.queue_chat(ChatSpec::json("Teal."));

    let payload = json!({
        "model": "mock-model",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Here is a picture."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {
                "role": "assistant",
                "content": "I see it.",
                "reasoning_content": "hidden old reasoning",
                "tool_calls": [{
                    "id": "call_old",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_old", "content": "tool result"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is my favorite color?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                ],
            },
        ],
        "stream": false,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 128,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look something up.",
                "parameters": {"type": "object", "properties": {}},
            },
        }],
        "chat_template_kwargs": {"reasoning_effort": "high"},
        "stream_options": {"include_usage": true},
        "custom_unknown": {"nested": [1, true, null, "caf\u{00e9}"]},
        "stop": ["END"],
    });
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let response_json: Value = response.json().await.unwrap();
    assert_eq!(response_json["choices"][0]["message"]["content"], "Teal.");

    let requests = mock.state.chat_requests();
    let received = requests[0].json.as_ref().unwrap();
    // Every non-message field must survive the injected reserialization.
    for key in [
        "model",
        "stream",
        "temperature",
        "top_p",
        "max_tokens",
        "tools",
        "chat_template_kwargs",
        "stream_options",
        "custom_unknown",
        "stop",
    ] {
        assert_eq!(received[key], payload[key], "top-level field {key}");
    }
    let messages = received["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(
        roles,
        vec!["system", "user", "assistant", "tool", "system", "user"]
    );
    assert_eq!(messages[0], payload["messages"][0]);
    assert_eq!(messages[1], payload["messages"][1]);
    assert_eq!(messages[2]["reasoning_content"], "hidden old reasoning");
    assert_eq!(
        messages[2]["tool_calls"],
        payload["messages"][2]["tool_calls"]
    );
    assert_eq!(messages[3], payload["messages"][3]);
    assert_eq!(messages[4]["role"], "system");
    assert!(
        messages[4]["content"]
            .as_str()
            .unwrap()
            .contains("User's favorite color is teal.")
    );
    assert_eq!(messages[5], payload["messages"][4]);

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
    let exchange = &exchanges["exchanges"][0];
    assert_eq!(exchange["user_text"], "What is my favorite color?\n[image]");
    assert_eq!(exchange["assistant_text"], "Teal.");
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_archive_limits_dedupe_and_tool_rules_through_app() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_archive_chars = 10;
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;

    // 11 chars exceeds SENSEN_MAX_ARCHIVE_CHARS=10 -> not archived.
    mock.state.queue_chat(ChatSpec::json("12345678901"));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{"role": "user", "content": "u1"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 0);

    // Exactly 10 chars is allowed; sending the same pair again dedupes it.
    mock.state.queue_chat(ChatSpec::json("1234567890"));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{"role": "user", "content": "u1"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    mock.state.queue_chat(ChatSpec::json("1234567890"));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{"role": "user", "content": "u1"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    // Streaming overflow (content > 10 chars across chunks) -> not archived.
    let mut overflow = ChatSpec::sse(&["12345", "678901"]);
    overflow.chunk_size = 1000;
    mock.state.queue_chat(overflow);
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "u2"}],
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    // JSON tool-call responses are not archived either.
    let mut tool_json = ChatSpec::json("ignored");
    tool_json.tool_calls = true;
    tool_json.finish_reason = Some("tool_calls".to_owned());
    mock.state.queue_chat(tool_json);
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{"role": "user", "content": "u3"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_auth_required_for_proxy_and_admin_routes() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;
    let checks: &[(Method, &str)] = &[
        (Method::GET, "/props"),
        (Method::GET, "/v1/models"),
        (Method::GET, "/api/v0/models"),
        (Method::GET, "/v1/responses"),
        (Method::POST, "/v1/responses"),
        (Method::GET, "/memory/facts"),
        (Method::POST, "/memory/facts"),
        (Method::DELETE, "/memory/facts/1"),
        (Method::GET, "/memory/facts/1/history"),
        (Method::GET, "/memory/exchanges"),
        (Method::DELETE, "/memory/exchanges/1"),
        (Method::GET, "/memory/conversations"),
        (Method::DELETE, "/memory/conversations/1"),
        (Method::POST, "/memory/consolidate"),
        (Method::GET, "/memory/search"),
        (Method::GET, "/memory/stats"),
        (Method::GET, "/memory/export"),
        (Method::POST, "/memory/import"),
        (Method::POST, "/v1/chat/completions"),
        (Method::GET, "/unknown/path"),
        (Method::POST, "/health"),
        (Method::POST, "/memory/healthz"),
        (Method::OPTIONS, "/props"),
    ];
    for (method, path) in checks {
        let response = gw
            .client
            .request(method.clone(), gw.url(path))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 401, "unauth {method} {path}");
        assert_eq!(
            response
                .headers()
                .get("www-authenticate")
                .and_then(|value| value.to_str().ok()),
            Some("Bearer")
        );
        let body: Value = response.json().await.unwrap();
        assert_eq!(
            body,
            json!({"error": {"message": "Invalid or missing gateway token", "type": "authentication_error"}}),
            "{method} {path}"
        );
    }
    assert!(mock.state.chat_requests().is_empty());
    assert!(mock.state.proxy_requests().is_empty());
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_auth_disabled_mode_and_missing_token_rejection() {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();

    // Missing token with authentication enabled is rejected before opening the
    // store, with the exact configuration error message.
    let invalid = Config {
        upstream: mock.url.clone(),
        db_path: dir.path().join("invalid.sqlite3"),
        ..Config::default()
    };
    match create_app(invalid) {
        Err(AppError::Config(message)) => assert_eq!(
            message,
            "SENSEN_TOKEN is required unless SENSEN_ALLOW_NO_AUTH=1 is set"
        ),
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("missing token should be rejected"),
    }

    // SENSEN_ALLOW_NO_AUTH=1 permits an empty token and all routes bypass auth.
    let mut config = test_config(&mock.url, dir.path().join("no-auth.sqlite3"));
    config.allow_no_auth = true;
    config.token.clear();
    config.silent_memory = false;
    let gw = GatewayServer::start(config).await;
    let stats = gw.client.get(gw.url("/memory/stats")).send().await.unwrap();
    assert_eq!(stats.status(), 200);
    let healthz = gw
        .client
        .get(gw.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(healthz.status(), 200);
    let chat = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .json(&chat_payload(
            json!([{"role": "user", "content": "No auth."}]),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(chat.status(), 200);
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_conversation_hint_is_archived_truncated_and_forwarded() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;
    let hint = format!("chat-{}", "x".repeat(400));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .header("x-memory-conversation", &hint)
        .json(&chat_payload(json!([{"role": "user", "content": "Hello"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let requests = mock.state.chat_requests();
    assert_eq!(
        requests[0].header("x-memory-conversation"),
        Some(hint.as_str())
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
    let archived_hint = exchanges["exchanges"][0]["conversation_hint"]
        .as_str()
        .unwrap();
    assert_eq!(archived_hint.chars().count(), 256);
    assert!(hint.starts_with(archived_hint));
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_health_raw_status_and_unreachable_fallback() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;
    mock.state.set_health_ok(false);
    let health = gw.client.get(gw.url("/health")).send().await.unwrap();
    assert_eq!(health.status(), 503);
    assert_eq!(
        health
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/json")
    );
    let body: Value = health.json().await.unwrap();
    assert_eq!(body, json!({"status": "error"}));
    gw.stop().await;
    mock.stop().await;

    // An unreachable upstream produces the gateway's 503 JSON health shape and
    // /memory/healthz reports db ok + upstream down.
    let dir = tempfile::tempdir().unwrap();
    let mut config = test_config("http://127.0.0.1:1", dir.path().join("dead.sqlite3"));
    config.silent_memory = false;
    let dead = GatewayServer::start(config).await;
    let health = dead.client.get(dead.url("/health")).send().await.unwrap();
    assert_eq!(health.status(), 503);
    let body: Value = health.json().await.unwrap();
    assert_eq!(
        body,
        json!({"status": "error", "error": "upstream unreachable"})
    );
    let healthz = dead
        .client
        .get(dead.url("/memory/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(healthz.status(), 503);
    let body: Value = healthz.json().await.unwrap();
    assert_eq!(
        body,
        json!({"gateway": "ok", "db": "ok", "upstream": "down"})
    );
    dead.stop().await;
}

#[tokio::test]
async fn test_nonstream_json_response_bytes_and_content_length() {
    let (_dir, mock, gw) = setup_with(|_| {}).await;
    let raw_body = b"{\n \"id\":\"raw\", \"choices\":[{\"index\":0,\"finish_reason\":\"stop\",\"message\":{\"role\":\"assistant\",\"content\":\"Raw exact.\"}}],\n \"extra\": [1, 2, 3]\n}".to_vec();
    mock.state.queue_chat(ChatSpec::raw_json(
        raw_body.clone(),
        "application/json; charset=utf-8",
    ));
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .json(&chat_payload(json!([{"role": "user", "content": "Raw?"}])))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(
        response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok()),
        Some(raw_body.len().to_string().as_str())
    );
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/json; charset=utf-8")
    );
    assert_eq!(
        response.bytes().await.unwrap().as_ref(),
        raw_body.as_slice()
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
    assert_eq!(exchanges["exchanges"][0]["assistant_text"], "Raw exact.");
    gw.stop().await;
    mock.stop().await;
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
async fn test_body_limit_boundaries_and_chunked_oversize_pass_through() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.max_body_bytes = 1024;
        config.large_body_bytes = 1024;
    })
    .await;

    // Declared length exactly at SENSEN_MAX_BODY_BYTES is parsed and archived.
    let exact = payload_of_exact_len(1024);
    let response = post_chat(&gw, &exact).await;
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    // One byte above is passed through unchanged and not archived.
    let over = payload_of_exact_len(1025);
    let response = post_chat(&gw, &over).await;
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    // A chunked body (unknown declared length) above the cap is also passed
    // through and not archived.
    let chunked_payload = chat_payload(json!([{
        "role": "user",
        "content": "y".repeat(1400),
    }]));
    let encoded = serde_json::to_vec(&chunked_payload).unwrap();
    let chunks = vec![
        Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(&encoded[..500])),
        Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(&encoded[500..])),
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
    let _ = response.bytes().await.unwrap();
    assert_eq!(stats(&gw).await["exchanges"], 1);

    let requests = mock.state.chat_requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].raw.len(), 1024);
    assert_eq!(requests[1].header("content-length"), Some("1025"));
    assert_eq!(requests[1].raw.len(), 1025);
    assert!(requests[2].raw.len() > 1024);
    assert!(requests[2].header("content-length").is_none());
    assert_eq!(requests[2].header("transfer-encoding"), Some("chunked"));
    assert_eq!(
        requests[2].json.as_ref().unwrap()["messages"][0]["content"],
        "y".repeat(1400)
    );
    gw.stop().await;
    mock.stop().await;
}

#[tokio::test]
async fn test_context_guard_handles_huge_and_overflowing_max_tokens() {
    let (_dir, mock, gw) = setup_with(|config| {
        config.n_ctx_fallback = 300;
        config.reserve_tokens = 0;
        config.silent_memory = false;
        config.auto_extract = false;
        config.inject_exchanges = false;
    })
    .await;
    mock.state.set_props_fail(true);
    gw.client
        .post(gw.url("/memory/facts"))
        .bearer_auth(TOKEN)
        .json(&json!({"content": "User likes tea.", "key": "drink", "pinned": true}))
        .send()
        .await
        .unwrap();

    async fn check(gw: &GatewayServer, mock: &MockUpstream, payload: Value, expect_injected: bool) {
        let before = mock.state.chat_requests().len();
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
        let requests = mock.state.chat_requests();
        assert_eq!(requests.len(), before + 1);
        let messages = requests[before].json.as_ref().unwrap()["messages"]
            .as_array()
            .unwrap();
        let injected = messages
            .first()
            .is_some_and(|message| message["role"] == "system");
        assert_eq!(injected, expect_injected, "messages: {messages:?}");
    }

    // Control: with reserve_tokens=0 and no max_tokens the memory block fits
    // and is injected.
    check(
        &gw,
        &mock,
        chat_payload(json!([{"role": "user", "content": "What do I like?"}])),
        true,
    )
    .await;

    // i64::MAX must not overflow the available-token arithmetic.
    check(
        &gw,
        &mock,
        json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "What do I like?"}],
            "stream": false,
            "max_tokens": i64::MAX,
        }),
        false,
    )
    .await;

    // A JSON integer literal above u64::MAX is parsed as an integral f64 by
    // serde_json but is still an arbitrarily large reserve in Python; it must
    // suppress injection rather than falling back to reserve_tokens=0.
    let raw = r#"{"model":"mock-model","messages":[{"role":"user","content":"What do I like?"}],"stream":false,"max_tokens":99999999999999999999999999}"#;
    let before = mock.state.chat_requests().len();
    let response = gw
        .client
        .post(gw.url("/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .header("content-type", "application/json")
        .body(raw)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    let requests = mock.state.chat_requests();
    assert_eq!(requests.len(), before + 1);
    let messages = requests[before].json.as_ref().unwrap()["messages"]
        .as_array()
        .unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");

    gw.stop().await;
    mock.stop().await;
}
