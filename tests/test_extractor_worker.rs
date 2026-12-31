//! Background worker tests for `MemoryExtractor`: lazy startup, single-worker
//! FIFO processing, `wait_idle`/`close` semantics, configuration gating, the
//! exact internal request payload, HTTP 200-only acceptance, and error logging
//! without breaking the worker.
//!
//! The upstream is a local axum mock; stores are temporary SQLite files and all
//! data is synthetic.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use sensen::config::Config;
use sensen::consolidation::{
    CONSOLIDATION_MARKER, CONSOLIDATION_SYSTEM_PROMPT, MERGE_CONFIRM_MARKER,
};
use sensen::extractor::{ConversationEntry, EXTRACTION_SYSTEM_PROMPT, MemoryExtractor};
use sensen::store::{Fact, MemoryStore};
use sensen::upstream::UpstreamClient;

// ----- Mock upstream -----

#[derive(Clone)]
struct Spec {
    status: u16,
    body: Vec<u8>,
    content_type: &'static str,
    delay: Duration,
}

impl Spec {
    fn ok_update(update: Value) -> Self {
        Self::ok_content(&update.to_string())
    }

    fn ok_content(content: &str) -> Self {
        Self {
            status: 200,
            body: serde_json::to_vec(&json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1,
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }],
            }))
            .expect("serialize mock extraction response"),
            content_type: "application/json",
            delay: Duration::ZERO,
        }
    }

    fn ok_parts(parts: &[&str]) -> Self {
        let content: Vec<Value> = parts
            .iter()
            .map(|text| json!({"type": "text", "text": text}))
            .collect();
        Self {
            status: 200,
            body: serde_json::to_vec(&json!({
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }],
            }))
            .expect("serialize mock parts response"),
            content_type: "application/json",
            delay: Duration::ZERO,
        }
    }

    fn status(status: u16, body: &str) -> Self {
        Self {
            status,
            body: body.as_bytes().to_vec(),
            content_type: "application/json",
            delay: Duration::ZERO,
        }
    }

    fn raw_body(status: u16, body: &[u8]) -> Self {
        Self {
            status,
            body: body.to_vec(),
            content_type: "application/json",
            delay: Duration::ZERO,
        }
    }

    fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    headers: Vec<(String, String)>,
    raw: Vec<u8>,
    json: Option<Value>,
}

#[derive(Default)]
struct MockInner {
    specs: VecDeque<Spec>,
    requests: Vec<RecordedRequest>,
    in_flight: usize,
    max_in_flight: usize,
}

struct MockState {
    inner: Mutex<MockInner>,
    arrivals: tokio::sync::mpsc::UnboundedSender<()>,
}

async fn handle_completion(
    State(state): State<Arc<MockState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let raw = body.to_vec();
    let parsed = serde_json::from_slice::<Value>(&raw).ok();
    let recorded_headers = headers
        .iter()
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap_or("").to_string()))
        .collect();
    let spec = {
        let mut inner = state.inner.lock().expect("mock state lock");
        inner.in_flight += 1;
        inner.max_in_flight = inner.max_in_flight.max(inner.in_flight);
        inner.requests.push(RecordedRequest {
            headers: recorded_headers,
            raw,
            json: parsed,
        });
        inner
            .specs
            .pop_front()
            .unwrap_or_else(|| Spec::ok_update(json!({"remember": [], "forget": []})))
    };
    let _ = state.arrivals.send(());
    if !spec.delay.is_zero() {
        tokio::time::sleep(spec.delay).await;
    }
    {
        let mut inner = state.inner.lock().expect("mock state lock");
        inner.in_flight = inner.in_flight.saturating_sub(1);
    }
    let mut response = Response::new(Body::from(spec.body));
    *response.status_mut() =
        StatusCode::from_u16(spec.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(spec.content_type),
    );
    response
}

struct Mock {
    state: Arc<MockState>,
    arrivals: tokio::sync::mpsc::UnboundedReceiver<()>,
    server: JoinHandle<()>,
    url: String,
}

impl Mock {
    async fn start() -> Self {
        let (arrivals_tx, arrivals) = tokio::sync::mpsc::unbounded_channel();
        let state = Arc::new(MockState {
            inner: Mutex::new(MockInner::default()),
            arrivals: arrivals_tx,
        });
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock upstream");
        let addr = listener.local_addr().expect("mock upstream address");
        let app = Router::new()
            .route("/v1/chat/completions", post(handle_completion))
            .with_state(state.clone());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            state,
            arrivals,
            server,
            url: format!("http://{addr}"),
        }
    }

    fn queue(&self, spec: Spec) {
        self.state
            .inner
            .lock()
            .expect("mock state lock")
            .specs
            .push_back(spec);
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.state
            .inner
            .lock()
            .expect("mock state lock")
            .requests
            .clone()
    }

    fn request_count(&self) -> usize {
        self.state
            .inner
            .lock()
            .expect("mock state lock")
            .requests
            .len()
    }

    fn max_in_flight(&self) -> usize {
        self.state
            .inner
            .lock()
            .expect("mock state lock")
            .max_in_flight
    }

    async fn wait_request(&mut self) {
        tokio::time::timeout(Duration::from_secs(10), self.arrivals.recv())
            .await
            .expect("timed out waiting for the mock upstream to receive a request")
            .expect("mock arrival channel closed");
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.server.abort();
    }
}

// ----- Helpers -----

fn temp_store() -> (TempDir, MemoryStore) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let store = MemoryStore::open(dir.path().join("sensen.sqlite3")).expect("open temp store");
    (dir, store)
}

fn config_for(url: &str) -> Config {
    Config {
        upstream: url.to_string(),
        extract_model: "extract-model".to_string(),
        consolidate: false,
        session_summary: false,
        recall_turns: 0,
        ..Config::default()
    }
}

fn extractor_for(config: Config, store: &MemoryStore, url: &str) -> MemoryExtractor {
    let upstream = UpstreamClient::new(
        url,
        Duration::from_secs(5),
        Duration::from_secs(10),
        Duration::from_secs(60),
    )
    .expect("build upstream client");
    MemoryExtractor::new(config, store.clone(), upstream)
}

fn conversation(entries: &[(&str, &str)]) -> Vec<ConversationEntry> {
    entries
        .iter()
        .map(|(role, content)| ConversationEntry {
            role: (*role).to_string(),
            content: (*content).to_string(),
        })
        .collect()
}

fn facts(store: &MemoryStore) -> Vec<Fact> {
    store.list_facts(100, 0).expect("list facts")
}

fn fact_keys_sorted(store: &MemoryStore) -> Vec<String> {
    let mut keys: Vec<String> = facts(store)
        .into_iter()
        .map(|fact| fact.key.unwrap_or_else(|| "<none>".to_string()))
        .collect();
    keys.sort();
    keys
}

fn auto_key(content: &str) -> String {
    let digest = Sha256::digest(content.as_bytes());
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("auto_{}", &hex[..12])
}

// ----- Tests -----

#[tokio::test]
async fn worker_sends_exact_payload_and_applies_update() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    store
        .upsert_fact("User lives in Paris.", Some("timezone"), None, Some("auto"))
        .expect("seed existing fact");
    mock.queue(Spec::ok_update(json!({
        "remember": [{"key": "favorite_color", "content": "User's favorite color is teal."}],
        "forget": ["timezone"],
    })));

    let mut config = config_for(&mock.url);
    config.extract_model = "  extract-model  ".to_string();
    config.extract_max_tokens = 256;
    let extractor = extractor_for(config, &store, &mock.url);

    extractor.submit(
        conversation(&[
            ("user", "My favorite color is teal. Please remember it."),
            ("assistant", "Noted."),
        ]),
        None,
    );
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    let recorded = &requests[0];
    let body = recorded.json.as_ref().expect("request body must be JSON");

    // Exact field set and insertion order from the Python payload dict.
    let keys: Vec<&str> = body
        .as_object()
        .expect("payload is an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        [
            "model",
            "messages",
            "stream",
            "temperature",
            "max_tokens",
            "chat_template_kwargs"
        ]
    );
    // Raw bytes preserve that order on the wire.
    let raw = String::from_utf8(recorded.raw.clone()).expect("request body is UTF-8");
    let mut previous = 0usize;
    for needle in [
        "\"model\"",
        "\"messages\"",
        "\"stream\"",
        "\"temperature\"",
        "\"max_tokens\"",
        "\"chat_template_kwargs\"",
    ] {
        let position = raw
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle} in {raw}"));
        assert!(
            position >= previous,
            "payload keys out of order at {needle}: {raw}"
        );
        previous = position;
    }
    let thinking = raw
        .find("\"enable_thinking\"")
        .expect("enable_thinking present");
    let reasoning = raw
        .find("\"reasoning_effort\"")
        .expect("reasoning_effort present");
    assert!(thinking < reasoning, "chat_template_kwargs order: {raw}");
    assert!(!raw.contains("\"tools\""));

    assert_eq!(body["model"], json!("extract-model"));
    assert_eq!(body["stream"], json!(false));
    assert_eq!(body["temperature"], json!(0));
    assert_eq!(body["max_tokens"], json!(256));
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking": false, "reasoning_effort": "off"})
    );
    let messages = body["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 2);
    assert_eq!(
        messages[0],
        json!({"role": "system", "content": EXTRACTION_SYSTEM_PROMPT})
    );
    assert_eq!(
        messages[1],
        json!({
            "role": "user",
            "content": "Existing memories (key -> content):\n- timezone: User lives in Paris.\n\nRecent conversation:\nUSER: My favorite color is teal. Please remember it.\nASSISTANT: Noted.\n\nReturn the memory update JSON now.",
        })
    );

    let content_type = recorded
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("content-type"))
        .map(|(_, value)| value.as_str());
    assert!(
        content_type.is_some_and(|value| value.starts_with("application/json")),
        "content-type headers: {:?}",
        recorded.headers
    );
    assert!(
        !recorded
            .headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("authorization")),
        "internal extraction must not forward authorization"
    );

    // The update was applied to the store: new key added, existing key forgotten.
    let color = store
        .get_fact_by_key("favorite_color")
        .expect("read fact")
        .expect("favorite_color fact");
    assert_eq!(color.content, "User's favorite color is teal.");
    assert_eq!(color.source.as_deref(), Some("auto"));
    assert!(!color.pinned);
    assert!(
        store
            .get_fact_by_key("timezone")
            .expect("read fact")
            .is_none()
    );
    assert_eq!(fact_keys_sorted(&store), vec!["favorite_color".to_string()]);

    extractor.close().await;
}

#[tokio::test]
async fn worker_model_precedence_and_skips_without_model() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;

    // Job model wins when non-empty; missing/empty falls back to config; a
    // whitespace-only job model is truthy in Python and trims to empty, so it
    // skips instead of falling back to the config model.
    let mut config = config_for(&mock.url);
    config.extract_model = "  cfg-model  ".to_string();
    let extractor = extractor_for(config, &store, &mock.url);

    extractor.submit(conversation(&[("user", "job one")]), None);
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(mock.request_count(), 1);

    extractor.submit(
        conversation(&[("user", "job two")]),
        Some("   ".to_string()),
    );
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(
        mock.request_count(),
        1,
        "whitespace-only job model must skip"
    );

    extractor.submit(
        conversation(&[("user", "job three")]),
        Some("job-model".to_string()),
    );
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(mock.request_count(), 2);

    extractor.submit(conversation(&[("user", "job four")]), Some(String::new()));
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(mock.request_count(), 3);

    // Empty config model + missing job model skips without contacting upstream.
    let mut empty_config = config_for(&mock.url);
    empty_config.extract_model = String::new();
    let empty_extractor = extractor_for(empty_config, &store, &mock.url);
    empty_extractor.submit(conversation(&[("user", "job five")]), None);
    empty_extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    assert_eq!(empty_extractor.pending(), 0);
    assert_eq!(
        mock.request_count(),
        3,
        "no model available must skip without a request"
    );

    // A trimmed non-empty job model works even when config has no model.
    empty_extractor.submit(
        conversation(&[("user", "job six")]),
        Some("  spaced-model  ".to_string()),
    );
    empty_extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    assert_eq!(mock.request_count(), 4);

    let models: Vec<String> = mock
        .requests()
        .iter()
        .map(|request| {
            request.json.as_ref().expect("json body")["model"]
                .as_str()
                .expect("model string")
                .to_string()
        })
        .collect();
    assert_eq!(
        models,
        ["cfg-model", "job-model", "cfg-model", "spaced-model"]
    );
    assert!(facts(&store).is_empty());

    extractor.close().await;
    empty_extractor.close().await;
}

#[tokio::test]
async fn worker_processes_jobs_one_at_a_time_in_fifo_order() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    for index in 1..=3 {
        mock.queue(
            Spec::ok_update(json!({
                "remember": [{
                    "key": format!("job_{index}"),
                    "content": format!("Fact from job {index}."),
                }],
                "forget": [],
            }))
            .with_delay(Duration::from_millis(120)),
        );
    }
    let extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    for label in ["first", "second", "third"] {
        let user_content = format!("turn {label}");
        extractor.submit(
            conversation(&[("user", user_content.as_str()), ("assistant", "Done.")]),
            Some("extract-model".to_string()),
        );
    }
    assert_eq!(extractor.pending(), 3, "all submitted jobs are pending");

    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);

    assert_eq!(mock.request_count(), 3);
    assert_eq!(
        mock.max_in_flight(),
        1,
        "single worker runs one job at a time"
    );

    let prompts: Vec<String> = mock
        .requests()
        .iter()
        .map(|request| {
            request.json.as_ref().expect("json body")["messages"][1]["content"]
                .as_str()
                .expect("user prompt")
                .to_string()
        })
        .collect();
    // Each job sees the facts written by the jobs before it, which also proves
    // the responses were applied in FIFO order.
    let expected: Vec<String> = [
        "Existing memories (key -> content):\n- (none)\n\nRecent conversation:\nUSER: turn first\nASSISTANT: Done.\n\nReturn the memory update JSON now.",
        "Existing memories (key -> content):\n- job_1: Fact from job 1.\n\nRecent conversation:\nUSER: turn second\nASSISTANT: Done.\n\nReturn the memory update JSON now.",
        "Existing memories (key -> content):\n- job_2: Fact from job 2.\n- job_1: Fact from job 1.\n\nRecent conversation:\nUSER: turn third\nASSISTANT: Done.\n\nReturn the memory update JSON now.",
    ]
    .map(str::to_string)
    .to_vec();
    assert_eq!(prompts, expected, "jobs are extracted in FIFO order");
    assert_eq!(
        fact_keys_sorted(&store),
        vec![
            "job_1".to_string(),
            "job_2".to_string(),
            "job_3".to_string()
        ]
    );
    let job_2 = store
        .get_fact_by_key("job_2")
        .expect("read fact")
        .expect("job_2 fact");
    assert_eq!(job_2.content, "Fact from job 2.");

    extractor.close().await;
}

#[tokio::test]
async fn worker_consolidates_candidates_and_stores_conversation_summary() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    let seeded = store
        .upsert_fact("User likes tea.", Some("drink"), None, Some("auto"))
        .expect("seed drink fact");
    let observed_at = 9_999_999_999i64;

    mock.queue(Spec::ok_update(json!({
        "remember": [
            {"key": "drink", "content": "User likes coffee."},
            {"key": "color", "content": "User's favorite color is teal."}
        ],
        "forget": [],
        "summary": "The user is choosing a drink and a favorite color."
    })));
    mock.queue(Spec::ok_update(json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "changes", "content": "User likes coffee."}
        ],
        "new": [],
        "merges": []
    })));
    mock.queue(Spec::ok_update(json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "unrelated"}
        ],
        "new": [
            {"key": "color", "content": "User's favorite color is teal."}
        ],
        "merges": []
    })));

    let mut config = config_for(&mock.url);
    config.consolidate = true;
    config.session_summary = true;
    let extractor = extractor_for(config, &store, &mock.url);
    extractor.submit_archived(
        conversation(&[
            ("user", "I now like coffee, and my favorite color is teal."),
            ("assistant", "Noted."),
        ]),
        None,
        Some(42),
        Some("chat-1".to_string()),
        Some(observed_at),
    );
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);

    let requests = mock.requests();
    assert_eq!(requests.len(), 3, "extraction plus two consolidation calls");
    let extraction = requests[0].json.as_ref().expect("extraction json");
    assert_eq!(
        extraction["messages"][0]["content"],
        json!(EXTRACTION_SYSTEM_PROMPT)
    );
    let extraction_prompt = extraction["messages"][1]["content"]
        .as_str()
        .expect("extraction user prompt");
    assert!(extraction_prompt.contains("Prior conversation summary:\n(none)"));
    assert!(extraction_prompt.contains("Summary limit: 1000 characters."));

    for request in &requests[1..] {
        let body = request.json.as_ref().expect("consolidation json");
        assert_eq!(
            body["messages"][0]["content"],
            json!(CONSOLIDATION_SYSTEM_PROMPT)
        );
        assert!(
            body["messages"][1]["content"]
                .as_str()
                .expect("consolidation user prompt")
                .contains("[F1]")
        );
    }

    let drink = store
        .get_fact_by_key("drink")
        .expect("get drink")
        .expect("drink exists");
    assert_eq!(drink.id, seeded.id);
    assert_eq!(drink.content, "User likes coffee.");
    let history = store.history_for_fact(drink.id).expect("drink history");
    assert_eq!(history.len(), 1);
    assert_eq!(
        history[0].previous_content.as_deref(),
        Some("User likes tea.")
    );
    assert_eq!(history[0].new_content, "User likes coffee.");
    assert_eq!(history[0].operation, "update");
    let color = store
        .get_fact_by_key("color")
        .expect("get color")
        .expect("color exists");
    assert_eq!(color.content, "User's favorite color is teal.");
    assert_eq!(store.evidence_count(drink.id).expect("drink evidence"), 1);
    assert_eq!(store.evidence_count(color.id).expect("color evidence"), 1);
    let stats = store.stats().expect("stats");
    assert_eq!(
        (stats.facts, stats.evidence_pending, stats.evidence_failed),
        (2, 0, 0)
    );
    let conversation = store
        .get_conversation_by_key("chat-1")
        .expect("get conversation")
        .expect("conversation exists");
    assert_eq!(
        conversation.summary,
        "The user is choosing a drink and a favorite color."
    );
    extractor.close().await;
}

#[tokio::test]
async fn worker_requires_merge_confirmation_before_removing_a_fact() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    let keep = store
        .upsert_fact("User likes tea.", Some("tea_a"), None, Some("auto"))
        .expect("keep fact");
    let duplicate = store
        .upsert_fact("User enjoys tea.", Some("tea_b"), None, Some("auto"))
        .expect("duplicate fact");
    let observed_at = 9_999_999_999i64;

    mock.queue(Spec::ok_update(json!({
        "remember": [{"key": "tea_a", "content": "User likes tea."}],
        "forget": [],
        "summary": ""
    })));
    mock.queue(Spec::ok_update(json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "repeats"},
            {"fact_id": "O2", "effect": "repeats"}
        ],
        "new": [],
        "merges": [{"keep": "O1", "merge": ["O2"]}]
    })));
    mock.queue(Spec::ok_content(r#"{"decision":"merge"}"#));

    let mut config = config_for(&mock.url);
    config.consolidate = true;
    let extractor = extractor_for(config, &store, &mock.url);
    extractor.submit_archived(
        conversation(&[("user", "I still like tea."), ("assistant", "Noted.")]),
        None,
        Some(1),
        Some("chat-merge".to_string()),
        Some(observed_at),
    );
    extractor.wait_idle(Some(Duration::from_secs(15))).await;
    assert_eq!(extractor.pending(), 0);

    let requests = mock.requests();
    assert_eq!(
        requests.len(),
        3,
        "extraction, consolidation, merge confirmation"
    );
    let merge_prompt = requests[2].json.as_ref().expect("merge json")["messages"][1]["content"]
        .as_str()
        .expect("merge prompt");
    assert!(merge_prompt.contains("Fact A:"));
    assert!(merge_prompt.contains("Fact B:"));
    let merge_body = requests[2].json.as_ref().expect("merge json");
    assert!(
        merge_body["messages"][0]["content"]
            .as_str()
            .expect("merge system")
            .contains(MERGE_CONFIRM_MARKER)
    );
    assert!(
        requests[1].json.as_ref().expect("consolidation json")["messages"][0]["content"]
            .as_str()
            .expect("consolidation system")
            .contains(CONSOLIDATION_MARKER)
    );

    assert!(
        store
            .get_fact(duplicate.id)
            .expect("get duplicate")
            .is_none(),
        "confirmed duplicate must be merged away"
    );
    assert!(store.get_fact(keep.id).expect("get keep").is_some());
    extractor.close().await;
}

#[tokio::test]
async fn start_is_lazy_idempotent_and_clone_shares_state() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    let mut config = config_for(&mock.url);
    config.extract_model = "cfg-model".to_string();
    let extractor = extractor_for(config, &store, &mock.url);
    assert_eq!(extractor.config().extract_model, "cfg-model");

    // Lazy: no worker request until work is submitted; start() on an empty queue
    // sends nothing, and repeated start() calls are safe.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(mock.request_count(), 0);
    extractor.start();
    extractor.start();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(mock.request_count(), 0);
    assert_eq!(extractor.pending(), 0);

    // Repeated start() calls must not create a second concurrent worker.
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "start_1", "content": "First fact."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(100)),
    );
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "start_2", "content": "Second fact."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(100)),
    );
    extractor.submit(conversation(&[("user", "one")]), Some("m".to_string()));
    extractor.submit(conversation(&[("user", "two")]), Some("m".to_string()));
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(mock.request_count(), 2);
    assert_eq!(
        mock.max_in_flight(),
        1,
        "start() must not spawn a second concurrent worker"
    );

    // Clones share the queue, pending counter, and worker.
    let clone = extractor.clone();
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "clone_job", "content": "Clone fact."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(100)),
    );
    clone.submit(conversation(&[("user", "three")]), Some("m".to_string()));
    assert_eq!(extractor.pending(), 1, "pending is shared across clones");
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(clone.pending(), 0);
    assert_eq!(mock.request_count(), 3);
    assert_eq!(
        fact_keys_sorted(&store),
        vec![
            "clone_job".to_string(),
            "start_1".to_string(),
            "start_2".to_string()
        ]
    );

    extractor.close().await;
}

#[tokio::test]
async fn wait_idle_times_out_and_wakes_all_waiters() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    let mut config = config_for(&mock.url);
    config.extract_wait_seconds = 2.0;
    let extractor = extractor_for(config, &store, &mock.url);

    // A short explicit timeout returns before a slow job finishes.
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "slow_job", "content": "Slow fact."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(300)),
    );
    extractor.submit(conversation(&[("user", "slow")]), Some("m".to_string()));
    let started = Instant::now();
    extractor.wait_idle(Some(Duration::from_millis(20))).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(10),
        "wait should honor the ~20ms timeout, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(250),
        "wait should return before the job finishes, took {elapsed:?}"
    );
    assert_eq!(
        extractor.pending(),
        1,
        "job is still pending after timed-out wait"
    );
    assert!(
        store
            .get_fact_by_key("slow_job")
            .expect("read fact")
            .is_none()
    );

    // The default config wait (2s) waits for the pending job to finish.
    let started = Instant::now();
    extractor.wait_idle(None).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(100),
        "default wait should wait for the pending job, took {elapsed:?}"
    );
    assert_eq!(extractor.pending(), 0);
    assert!(
        store
            .get_fact_by_key("slow_job")
            .expect("read fact")
            .is_some()
    );

    // A zero timeout returns immediately even while work is pending.
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "zero_wait", "content": "Zero wait fact."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(150)),
    );
    extractor.submit(conversation(&[("user", "zero")]), Some("m".to_string()));
    let started = Instant::now();
    extractor.wait_idle(Some(Duration::ZERO)).await;
    assert!(started.elapsed() < Duration::from_millis(100));
    assert_eq!(extractor.pending(), 1);

    // Two concurrent waiters are both woken when pending reaches zero.
    let waiter_a = extractor.clone();
    let waiter_b = extractor.clone();
    let started = Instant::now();
    tokio::join!(
        waiter_a.wait_idle(Some(Duration::from_secs(5))),
        waiter_b.wait_idle(Some(Duration::from_secs(5))),
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "both waiters should wake when idle, took {elapsed:?}"
    );
    assert_eq!(extractor.pending(), 0);
    assert!(
        store
            .get_fact_by_key("zero_wait")
            .expect("read fact")
            .is_some()
    );

    // Waiting on an idle extractor returns immediately.
    let started = Instant::now();
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert!(started.elapsed() < Duration::from_millis(100));

    extractor.close().await;
}

#[tokio::test]
async fn wait_idle_does_not_miss_fast_completion_wakeup() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    let extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    for index in 0..12 {
        let key = format!("fast_{index}");
        mock.queue(Spec::ok_update(json!({
            "remember": [{"key": key.clone(), "content": format!("Fast fact {index}.")}],
            "forget": [],
        })));
        let turn = format!("turn {index}");
        extractor.submit(
            conversation(&[("user", turn.as_str())]),
            Some("m".to_string()),
        );
        extractor.wait_idle(Some(Duration::from_secs(3))).await;
        assert_eq!(extractor.pending(), 0, "iteration {index}");
        assert!(
            store.get_fact_by_key(&key).expect("read fact").is_some(),
            "iteration {index}: wait_idle returned before the extracted fact was stored"
        );
    }
    assert_eq!(mock.request_count(), 12);
    extractor.close().await;
}

#[tokio::test]
async fn submit_gating_and_close_without_worker() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;

    // auto_extract = false: submit is a no-op and no request is sent.
    let mut disabled_config = config_for(&mock.url);
    disabled_config.auto_extract = false;
    let disabled = extractor_for(disabled_config, &store, &mock.url);
    disabled.submit(conversation(&[("user", "ignored")]), Some("m".to_string()));
    assert_eq!(disabled.pending(), 0);
    disabled.wait_idle(Some(Duration::from_secs(1))).await;
    disabled.start();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(mock.request_count(), 0);
    assert_eq!(disabled.pending(), 0);
    disabled.close().await;

    // Empty conversations are a no-op even when auto extraction is enabled.
    let enabled = extractor_for(config_for(&mock.url), &store, &mock.url);
    enabled.submit(vec![], Some("m".to_string()));
    assert_eq!(enabled.pending(), 0);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(mock.request_count(), 0);

    // close() without a running worker returns promptly and prevents later work.
    let started = Instant::now();
    enabled.close().await;
    assert!(started.elapsed() < Duration::from_millis(500));
    enabled.submit(
        conversation(&[("user", "after close")]),
        Some("m".to_string()),
    );
    assert_eq!(enabled.pending(), 0);
    enabled.start();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(mock.request_count(), 0);
    // A second close is a no-op.
    let started = Instant::now();
    enabled.close().await;
    assert!(started.elapsed() < Duration::from_millis(500));

    // Jobs submitted after a close that had a worker are ignored too.
    let worker_extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    worker_extractor.submit(
        conversation(&[("user", "before close")]),
        Some("m".to_string()),
    );
    worker_extractor
        .wait_idle(Some(Duration::from_secs(5)))
        .await;
    assert_eq!(mock.request_count(), 1);
    worker_extractor.close().await;
    worker_extractor.submit(
        conversation(&[("user", "after close")]),
        Some("m".to_string()),
    );
    assert_eq!(worker_extractor.pending(), 0);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        mock.request_count(),
        1,
        "submit after close must be ignored"
    );
    assert!(facts(&store).is_empty());
}

#[tokio::test]
async fn close_drains_queued_jobs() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    for index in 1..=2 {
        mock.queue(
            Spec::ok_update(json!({
                "remember": [{
                    "key": format!("drained_{index}"),
                    "content": format!("Drained fact {index}."),
                }],
                "forget": [],
            }))
            .with_delay(Duration::from_millis(120)),
        );
    }
    let extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    extractor.submit(
        conversation(&[("user", "drain one")]),
        Some("m".to_string()),
    );
    extractor.submit(
        conversation(&[("user", "drain two")]),
        Some("m".to_string()),
    );
    assert_eq!(extractor.pending(), 2);

    let started = Instant::now();
    extractor.close().await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(200),
        "close must wait for both queued jobs, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(4),
        "close should drain well before the 5s abort, took {elapsed:?}"
    );

    assert_eq!(extractor.pending(), 0);
    assert_eq!(mock.request_count(), 2);
    assert_eq!(mock.max_in_flight(), 1);
    assert_eq!(
        fact_keys_sorted(&store),
        vec!["drained_1".to_string(), "drained_2".to_string()]
    );
    let second = store
        .get_fact_by_key("drained_2")
        .expect("read fact")
        .expect("drained_2 fact");
    assert_eq!(second.content, "Drained fact 2.");
}

#[tokio::test]
async fn close_aborts_worker_after_five_seconds() {
    let (_dir, store) = temp_store();
    let mut mock = Mock::start().await;
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "never", "content": "Never stored."}],
            "forget": [],
        }))
        .with_delay(Duration::from_secs(20)),
    );
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "queued", "content": "Queued never stored."}],
            "forget": [],
        }))
        .with_delay(Duration::from_secs(20)),
    );
    let extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    extractor.submit(conversation(&[("user", "slow one")]), Some("m".to_string()));
    extractor.submit(conversation(&[("user", "slow two")]), Some("m".to_string()));

    // Wait until the first request is in flight, so the second job sits behind it.
    mock.wait_request().await;
    assert_eq!(extractor.pending(), 2);
    assert_eq!(mock.request_count(), 1);

    // A waiter registered before close must be released when close clears pending.
    let waiter_extractor = extractor.clone();
    let waiter = tokio::spawn(async move {
        waiter_extractor
            .wait_idle(Some(Duration::from_secs(30)))
            .await;
    });
    tokio::time::sleep(Duration::from_millis(50)).await;

    let started = Instant::now();
    extractor.close().await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(4900),
        "close should wait ~5s before aborting, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "close should abort after ~5s, took {elapsed:?}"
    );

    // The in-flight job was aborted and the queued job never reached upstream.
    assert_eq!(mock.request_count(), 1);
    assert_eq!(extractor.pending(), 0, "aborted pending jobs are cleared");
    assert!(
        facts(&store).is_empty(),
        "aborted extraction must not be applied"
    );

    tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter should be released after close clears pending")
        .expect("waiter task should not panic");

    // Post-close waiting and submitting are immediate no-ops.
    let started = Instant::now();
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    extractor.submit(
        conversation(&[("user", "after abort")]),
        Some("m".to_string()),
    );
    assert_eq!(extractor.pending(), 0);
    assert!(started.elapsed() < Duration::from_millis(500));
    assert_eq!(mock.request_count(), 1);
}

#[tokio::test]
async fn only_http_200_is_accepted_and_list_content_works() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    store
        .upsert_fact("Old fact to forget.", Some("old_key"), None, Some("auto"))
        .expect("seed old fact");
    let rejected_update = json!({
        "remember": [{"key": "status_key", "content": "Must not be stored."}],
        "forget": [],
    })
    .to_string();
    mock.queue(Spec::status(201, &rejected_update));
    mock.queue(Spec::status(202, &rejected_update));
    mock.queue(Spec::status(
        400,
        "{\"error\": {\"message\": \"bad request\"}}",
    ));
    mock.queue(Spec::status(500, &rejected_update));
    mock.queue(Spec::raw_body(200, b"not json"));
    mock.queue(Spec::ok_content("no json in this content"));
    mock.queue(Spec::ok_content(
        "Here:\n```json\n{\"remember\":[{\"key\":\"fenced_key\",\"content\":\"Fenced fact.\"}],\"forget\":[\"old_key\"]}\n```\nDone.",
    ));
    mock.queue(Spec::ok_parts(&[
        "{\"remember\":[{\"key\":\"parts_key\",\"content\":\"Parts fact.\"}],",
        "\"forget\":[]}",
    ]));
    mock.queue(Spec::ok_update(json!({
        "remember": [{"key": "normal_key", "content": "Normal fact."}],
        "forget": [],
    })));

    let extractor = extractor_for(config_for(&mock.url), &store, &mock.url);
    for index in 0..9 {
        let turn = format!("turn {index}");
        extractor.submit(
            conversation(&[("user", turn.as_str())]),
            Some("extract-model".to_string()),
        );
        extractor.wait_idle(Some(Duration::from_secs(5))).await;
        assert_eq!(extractor.pending(), 0, "job {index}");
    }
    assert_eq!(mock.request_count(), 9);

    // Only the HTTP 200 responses with valid updates were applied.
    assert_eq!(
        fact_keys_sorted(&store),
        vec![
            "fenced_key".to_string(),
            "normal_key".to_string(),
            "parts_key".to_string()
        ]
    );
    let fenced = store
        .get_fact_by_key("fenced_key")
        .expect("read fact")
        .expect("fenced fact");
    assert_eq!(fenced.content, "Fenced fact.");
    let parts = store
        .get_fact_by_key("parts_key")
        .expect("read fact")
        .expect("parts fact");
    assert_eq!(parts.content, "Parts fact.");
    let normal = store
        .get_fact_by_key("normal_key")
        .expect("read fact")
        .expect("normal fact");
    assert_eq!(normal.content, "Normal fact.");
    assert!(
        store
            .get_fact_by_key("old_key")
            .expect("read fact")
            .is_none()
    );
    assert!(
        store
            .get_fact_by_key("status_key")
            .expect("read fact")
            .is_none()
    );

    extractor.close().await;
}

#[tokio::test]
async fn extraction_request_timeout_is_applied() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "too_late", "content": "Too late."}],
            "forget": [],
        }))
        .with_delay(Duration::from_secs(1)),
    );
    let mut config = config_for(&mock.url);
    config.extract_timeout_seconds = 0.15;
    let extractor = extractor_for(config, &store, &mock.url);
    extractor.submit(
        conversation(&[("user", "slow")]),
        Some("extract-model".to_string()),
    );
    let started = Instant::now();
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    let elapsed = started.elapsed();
    assert_eq!(extractor.pending(), 0);
    assert!(
        elapsed >= Duration::from_millis(100),
        "request timeout should be ~150ms, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(800),
        "request should time out before the 1s mock delay, took {elapsed:?}"
    );
    assert_eq!(mock.request_count(), 1);
    assert!(
        facts(&store).is_empty(),
        "timed-out extraction must not be applied"
    );
    extractor.close().await;
}

#[tokio::test]
async fn worker_applies_auto_keys_max_items_clips_and_forgets() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    store
        .upsert_fact("Old fact to forget.", Some("old_key"), None, Some("auto"))
        .expect("seed old fact");

    let clipped_y = format!("{}...", "y".repeat(17));
    let clipped_z = format!("{}...", "z".repeat(17));
    let key_y = auto_key(&clipped_y);
    let key_z = auto_key(&clipped_z);
    assert_ne!(
        key_y,
        auto_key(&"y".repeat(100)),
        "auto key must hash clipped content"
    );

    mock.queue(Spec::ok_update(json!({
        "remember": [
            {"content": format!("  {}  ", "y".repeat(100))},
            {"key": "x", "content": "z".repeat(100)},
            {"key": "third", "content": "Third item is past the limit."},
        ],
        "forget": [key_y.clone(), "Old Key!"],
    })));

    let mut config = config_for(&mock.url);
    config.extract_max_items = 2;
    config.extract_fact_max_chars = 20;
    let extractor = extractor_for(config, &store, &mock.url);
    extractor.submit(
        conversation(&[("user", "remember things")]),
        Some("extract-model".to_string()),
    );
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(mock.request_count(), 1);

    // The first two items are applied with stripped/clipped content and auto
    // keys; the third is past the item limit; a remembered auto key survives the
    // forget list; "Old Key!" is normalized and deleted.
    let mut expected = vec![key_y.clone(), key_z.clone()];
    expected.sort();
    assert_eq!(fact_keys_sorted(&store), expected);
    let y = store
        .get_fact_by_key(&key_y)
        .expect("read fact")
        .expect("auto key y");
    assert_eq!(y.content, clipped_y);
    assert_eq!(y.source.as_deref(), Some("auto"));
    assert!(!y.pinned);
    let z = store
        .get_fact_by_key(&key_z)
        .expect("read fact")
        .expect("auto key z");
    assert_eq!(z.content, clipped_z);
    assert!(
        store
            .get_fact_by_key("old_key")
            .expect("read fact")
            .is_none()
    );
    assert!(store.get_fact_by_key("third").expect("read fact").is_none());

    extractor.close().await;
}

#[tokio::test]
async fn worker_honors_existing_fact_limit_and_chars() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;
    for (key, content) in [
        ("fact_one", "Content for fact one that is long."),
        ("fact_two", "Content for fact two that is long."),
        ("fact_three", "Content for fact three that is long."),
    ] {
        store
            .upsert_fact(content, Some(key), None, Some("auto"))
            .expect("seed fact");
    }
    let mut config = config_for(&mock.url);
    config.extract_existing_fact_limit = 2;
    config.extract_existing_fact_chars = 15;
    let extractor = extractor_for(config, &store, &mock.url);
    extractor.submit(
        conversation(&[("user", "Hello"), ("assistant", "Hi")]),
        Some("extract-model".to_string()),
    );
    extractor.wait_idle(Some(Duration::from_secs(10))).await;
    assert_eq!(extractor.pending(), 0);
    assert_eq!(mock.request_count(), 1);

    let prompt = mock
        .requests()
        .iter()
        .map(|request| {
            request.json.as_ref().expect("json body")["messages"][1]["content"]
                .as_str()
                .expect("user prompt")
                .to_string()
        })
        .next()
        .expect("one request");
    let mut lines = prompt.lines();
    assert_eq!(lines.next(), Some("Existing memories (key -> content):"));
    let mut memory_lines: Vec<&str> = Vec::new();
    for line in lines.by_ref() {
        if line.is_empty() {
            break;
        }
        memory_lines.push(line);
    }
    assert_eq!(
        memory_lines.len(),
        2,
        "existing fact limit caps the listed memories: {prompt}"
    );
    for line in &memory_lines {
        let body = line
            .strip_prefix("- ")
            .unwrap_or_else(|| panic!("memory line format: {line}"));
        let (key, content) = body
            .split_once(": ")
            .unwrap_or_else(|| panic!("key separator: {line}"));
        assert!(key.starts_with("fact_"), "unexpected memory key: {key}");
        // 12-char prefix "Content for " rstrips to "Content for", then "...".
        assert_eq!(content, "Content for...", "existing fact chars cap: {line}");
        assert!(content.chars().count() <= 15);
    }
    let rest: Vec<&str> = lines.collect();
    assert_eq!(
        rest,
        [
            "Recent conversation:",
            "USER: Hello",
            "ASSISTANT: Hi",
            "",
            "Return the memory update JSON now."
        ],
        "prompt tail: {prompt}"
    );

    extractor.close().await;
}

// ----- Logging/error behavior -----

struct CapturedEvent {
    thread: std::thread::ThreadId,
    bytes: Vec<u8>,
}

struct GlobalCapture {
    events: Mutex<Vec<CapturedEvent>>,
}

impl GlobalCapture {
    fn snapshot(&self) -> usize {
        self.events.lock().expect("capture lock").len()
    }

    fn logs_since(&self, snapshot: usize, thread: std::thread::ThreadId) -> String {
        let events = self.events.lock().expect("capture lock");
        let mut bytes = Vec::new();
        for event in events.iter().skip(snapshot) {
            if event.thread == thread {
                bytes.extend_from_slice(&event.bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Clone)]
struct CaptureWriter(Arc<GlobalCapture>);

impl std::io::Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .events
            .lock()
            .expect("capture lock")
            .push(CapturedEvent {
                thread: std::thread::current().id(),
                bytes: buf.to_vec(),
            });
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CaptureWriter {
    type Writer = CaptureWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Install one process-wide capturing subscriber and return its buffer.
///
/// The subscriber is global rather than thread-local because `tracing` caches
/// callsite interest globally: a thread-local subscriber installed late can
/// miss callsites that another test thread already registered as disabled.
/// `logs_since` filters by snapshot and thread id, so each test only sees the
/// lines emitted on its own thread after it started.
fn global_capture() -> &'static Arc<GlobalCapture> {
    static CAPTURE: OnceLock<Arc<GlobalCapture>> = OnceLock::new();
    CAPTURE.get_or_init(|| {
        let capture = Arc::new(GlobalCapture {
            events: Mutex::new(Vec::new()),
        });
        let subscriber = tracing_subscriber::fmt()
            .with_writer(CaptureWriter(capture.clone()))
            .with_ansi(false)
            .with_target(false)
            .without_time()
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
        capture
    })
}

#[tokio::test(flavor = "current_thread")]
async fn worker_logs_errors_and_continues() {
    let (_dir, store) = temp_store();
    let mock = Mock::start().await;

    // A current-thread runtime keeps the worker on this thread, so its log
    // lines carry this thread's id and are selected by `logs_since`.
    let capture = global_capture();
    let snapshot = capture.snapshot();
    let test_thread = std::thread::current().id();

    let mut config = config_for(&mock.url);
    config.extract_timeout_seconds = 0.2;
    let extractor = extractor_for(config, &store, &mock.url);

    // 1. HTTP 500, 2. non-JSON body, 3. non-JSON content, 4. bad update shape,
    // 5. request timeout, 6. a valid update after all of the errors.
    mock.queue(Spec::status(500, "{\"error\":{\"message\":\"boom\"}}"));
    mock.queue(Spec::raw_body(200, b"<html>not json</html>"));
    mock.queue(Spec::ok_content("I could not decide."));
    mock.queue(Spec::ok_content("{\"remember\":\"bad\",\"forget\":[]}"));
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "timed_out", "content": "Too late."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(900)),
    );
    mock.queue(Spec::ok_update(json!({
        "remember": [{"key": "after_errors", "content": "Worker continues."}],
        "forget": [],
    })));

    for index in 0..6 {
        let turn = format!("turn {index}");
        extractor.submit(
            conversation(&[("user", turn.as_str())]),
            Some("extract-model".to_string()),
        );
        extractor.wait_idle(Some(Duration::from_secs(5))).await;
        assert_eq!(extractor.pending(), 0, "job {index}");
    }
    assert_eq!(mock.request_count(), 6);
    assert_eq!(
        fact_keys_sorted(&store),
        vec!["after_errors".to_string()],
        "only the valid update after the errors is applied"
    );

    let logs_text = capture.logs_since(snapshot, test_thread);
    assert!(
        logs_text.contains("memory extraction returned HTTP 500"),
        "logs:\n{logs_text}"
    );
    assert_eq!(
        logs_text
            .matches("memory extraction returned invalid JSON")
            .count(),
        3,
        "non-JSON body, non-JSON content, and bad update shape: logs:\n{logs_text}"
    );
    assert!(
        logs_text.contains("memory extraction request failed"),
        "timeout is logged: logs:\n{logs_text}"
    );
    assert!(
        logs_text.contains("auto memory update: remembered=1 forgotten=0"),
        "successful update is logged at info: logs:\n{logs_text}"
    );

    // Missing model is logged and skipped without contacting upstream.
    let mut no_model_config = config_for(&mock.url);
    no_model_config.extract_model = String::new();
    let no_model = extractor_for(no_model_config, &store, &mock.url);
    no_model.submit(conversation(&[("user", "no model")]), None);
    no_model.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(no_model.pending(), 0);
    assert_eq!(mock.request_count(), 6);
    let logs_text = capture.logs_since(snapshot, test_thread);
    assert!(
        logs_text.contains("memory extraction skipped: no model available"),
        "logs:\n{logs_text}"
    );
    no_model.close().await;

    // A timed-out wait_idle logs a warning; the job still completes later.
    mock.queue(
        Spec::ok_update(json!({
            "remember": [{"key": "late_but_ok", "content": "Settled."}],
            "forget": [],
        }))
        .with_delay(Duration::from_millis(150)),
    );
    extractor.submit(
        conversation(&[("user", "wait timeout")]),
        Some("extract-model".to_string()),
    );
    extractor.wait_idle(Some(Duration::from_millis(20))).await;
    assert_eq!(extractor.pending(), 1);
    extractor.wait_idle(Some(Duration::from_secs(5))).await;
    assert_eq!(extractor.pending(), 0);
    assert!(
        store
            .get_fact_by_key("late_but_ok")
            .expect("read fact")
            .is_some()
    );
    let logs_text = capture.logs_since(snapshot, test_thread);
    assert!(
        logs_text.contains("timed out waiting for memory extraction"),
        "logs:\n{logs_text}"
    );

    // Connection-refused upstream is logged; the worker survives and keeps
    // processing subsequent jobs.
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener
            .local_addr()
            .expect("ephemeral port address")
            .port();
        drop(listener);
        port
    };
    let unreachable_url = format!("http://127.0.0.1:{closed_port}");
    let mut unreachable_config = config_for(&unreachable_url);
    unreachable_config.extract_timeout_seconds = 1.0;
    let unreachable = extractor_for(unreachable_config, &store, &unreachable_url);
    for _ in 0..2 {
        unreachable.submit(
            conversation(&[("user", "unreachable")]),
            Some("extract-model".to_string()),
        );
        unreachable.wait_idle(Some(Duration::from_secs(5))).await;
        assert_eq!(unreachable.pending(), 0);
    }
    let logs_text = capture.logs_since(snapshot, test_thread);
    assert!(
        logs_text
            .matches("memory extraction request failed")
            .count()
            >= 3,
        "timeout plus two connection failures are logged: logs:\n{logs_text}"
    );
    unreachable.close().await;

    extractor.close().await;
}
