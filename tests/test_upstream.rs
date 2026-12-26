//! Mock-upstream tests for `memory_gateway::upstream::UpstreamClient`.
//!
//! A small axum server on an ephemeral loopback port stands in for the real upstream.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::{CONTENT_TYPE, LOCATION};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use memory_gateway::upstream::UpstreamClient;
use serde_json::{Value, json};

const UNREACHABLE_FALLBACK: &[u8] = br#"{"status":"error","error":"upstream unreachable"}"#;

#[derive(Clone)]
struct ResponseSpec {
    status: StatusCode,
    body: String,
    /// `None` omits the content-type header entirely.
    content_type: Option<String>,
    delay: Duration,
}

impl ResponseSpec {
    fn json(status: u16, body: Value) -> Self {
        Self {
            status: StatusCode::from_u16(status).expect("valid HTTP status"),
            body: body.to_string(),
            content_type: Some("application/json".to_owned()),
            delay: Duration::ZERO,
        }
    }

    fn raw(status: u16, body: impl Into<String>, content_type: Option<&str>) -> Self {
        Self {
            status: StatusCode::from_u16(status).expect("valid HTTP status"),
            body: body.into(),
            content_type: content_type.map(str::to_owned),
            delay: Duration::ZERO,
        }
    }

    fn delayed(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
}

#[derive(Clone)]
struct TokenizeRequest {
    json: Option<Value>,
    content_type: Option<String>,
}

struct MockState {
    health: Mutex<ResponseSpec>,
    props: Mutex<ResponseSpec>,
    tokenize: Mutex<ResponseSpec>,
    slow_delay: Mutex<Duration>,
    health_hits: AtomicUsize,
    props_hits: AtomicUsize,
    props_in_flight: AtomicUsize,
    props_max_in_flight: AtomicUsize,
    tokenize_hits: AtomicUsize,
    tokenize_requests: Mutex<Vec<TokenizeRequest>>,
}

impl MockState {
    fn new() -> Self {
        Self {
            health: Mutex::new(ResponseSpec::json(200, json!({"status": "ok"}))),
            props: Mutex::new(ResponseSpec::json(
                200,
                json!({"default_generation_settings": {"n_ctx": 8192}}),
            )),
            tokenize: Mutex::new(ResponseSpec::json(200, json!({"tokens": ["a", "b", "c"]}))),
            slow_delay: Mutex::new(Duration::from_millis(400)),
            health_hits: AtomicUsize::new(0),
            props_hits: AtomicUsize::new(0),
            props_in_flight: AtomicUsize::new(0),
            props_max_in_flight: AtomicUsize::new(0),
            tokenize_hits: AtomicUsize::new(0),
            tokenize_requests: Mutex::new(Vec::new()),
        }
    }

    fn health_spec(&self) -> ResponseSpec {
        self.health
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn props_spec(&self) -> ResponseSpec {
        self.props
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn tokenize_spec(&self) -> ResponseSpec {
        self.tokenize
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn slow_delay(&self) -> Duration {
        *self
            .slow_delay
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    fn set_health(&self, spec: ResponseSpec) {
        *self
            .health
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = spec;
    }

    fn set_props(&self, spec: ResponseSpec) {
        *self.props.lock().unwrap_or_else(|error| error.into_inner()) = spec;
    }

    fn set_tokenize(&self, spec: ResponseSpec) {
        *self
            .tokenize
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = spec;
    }

    fn set_slow_delay(&self, delay: Duration) {
        *self
            .slow_delay
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = delay;
    }

    fn health_hits(&self) -> usize {
        self.health_hits.load(Ordering::SeqCst)
    }

    fn props_hits(&self) -> usize {
        self.props_hits.load(Ordering::SeqCst)
    }

    fn props_max_in_flight(&self) -> usize {
        self.props_max_in_flight.load(Ordering::SeqCst)
    }

    fn tokenize_hits(&self) -> usize {
        self.tokenize_hits.load(Ordering::SeqCst)
    }

    fn tokenize_requests(&self) -> Vec<TokenizeRequest> {
        self.tokenize_requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }
}

async fn respond(spec: ResponseSpec) -> Response {
    if !spec.delay.is_zero() {
        tokio::time::sleep(spec.delay).await;
    }
    let mut builder = Response::builder().status(spec.status);
    if let Some(content_type) = spec.content_type {
        builder = builder.header(CONTENT_TYPE, content_type);
    }
    builder
        .body(Body::from(spec.body))
        .expect("build mock response")
}

async fn health_handler(State(state): State<Arc<MockState>>) -> Response {
    state.health_hits.fetch_add(1, Ordering::SeqCst);
    let spec = state.health_spec();
    respond(spec).await
}

async fn props_handler(State(state): State<Arc<MockState>>) -> Response {
    state.props_hits.fetch_add(1, Ordering::SeqCst);
    let in_flight = state.props_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    state
        .props_max_in_flight
        .fetch_max(in_flight, Ordering::SeqCst);
    let spec = state.props_spec();
    let response = respond(spec).await;
    state.props_in_flight.fetch_sub(1, Ordering::SeqCst);
    response
}

async fn tokenize_handler(
    State(state): State<Arc<MockState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    state.tokenize_hits.fetch_add(1, Ordering::SeqCst);
    let json = serde_json::from_slice::<Value>(body.as_ref()).ok();
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    state
        .tokenize_requests
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push(TokenizeRequest { json, content_type });
    let spec = state.tokenize_spec();
    respond(spec).await
}

async fn slow_handler(State(state): State<Arc<MockState>>) -> Response {
    let delay = state.slow_delay();
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"ok":true}"#))
        .expect("build slow response")
}

async fn redirect_health_handler() -> Response {
    Response::builder()
        .status(StatusCode::FOUND)
        .header(LOCATION, "/health")
        .body(Body::empty())
        .expect("build redirect response")
}

fn mock_router(state: Arc<MockState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/props", get(props_handler))
        .route("/tokenize", post(tokenize_handler))
        .route("/slow", get(slow_handler))
        .route("/redirect/health", get(redirect_health_handler))
        .with_state(state)
}

struct MockUpstream {
    state: Arc<MockState>,
    url: String,
    server: tokio::task::JoinHandle<()>,
}

impl MockUpstream {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock upstream");
        let address = listener.local_addr().expect("mock upstream address");
        let state = Arc::new(MockState::new());
        let router = mock_router(state.clone());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            state,
            url: format!("http://127.0.0.1:{}", address.port()),
            server,
        }
    }

    fn url(&self) -> &str {
        &self.url
    }

    fn client(&self) -> UpstreamClient {
        self.client_with(
            Duration::from_secs(1),
            Duration::from_secs(2),
            // Long enough that a freshly cached value stays fresh for the whole test even
            // if the machine is briefly loaded. TTL expiry tests pass a short TTL explicitly.
            Duration::from_secs(60),
        )
    }

    fn client_with(
        &self,
        probe_timeout: Duration,
        connect_timeout: Duration,
        props_ttl: Duration,
    ) -> UpstreamClient {
        UpstreamClient::new(&self.url, probe_timeout, connect_timeout, props_ttl)
            .expect("build upstream client")
    }

    fn set_health(&self, spec: ResponseSpec) {
        self.state.set_health(spec);
    }

    fn set_props(&self, spec: ResponseSpec) {
        self.state.set_props(spec);
    }

    fn set_tokenize(&self, spec: ResponseSpec) {
        self.state.set_tokenize(spec);
    }

    fn set_slow_delay(&self, delay: Duration) {
        self.state.set_slow_delay(delay);
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn unused_port() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral listener");
    let port = listener
        .local_addr()
        .expect("ephemeral listener address")
        .port();
    drop(listener);
    port
}

async fn n_ctx_for_props(mock: &MockUpstream, props: Value) -> Option<i64> {
    mock.set_props(ResponseSpec::json(200, props));
    let client = mock.client();
    client.get_n_ctx(false).await
}

#[tokio::test]
async fn health_returns_reachable_status_body_and_content_type() {
    let mock = MockUpstream::start().await;
    let client = mock.client();

    let (reachable, status, body, content_type) = client.health().await;
    assert!(reachable);
    assert_eq!(status, 200);
    assert_eq!(&body[..], br#"{"status":"ok"}"#);
    assert_eq!(content_type, "application/json");
    assert_eq!(mock.state.health_hits(), 1);
}

#[tokio::test]
async fn health_non_2xx_is_reachable_and_preserves_raw_response() {
    let mock = MockUpstream::start().await;
    mock.set_health(ResponseSpec::raw(
        503,
        r#"{"status":"error","detail":"mock"}"#,
        Some("application/problem+json"),
    ));
    let client = mock.client();

    let (reachable, status, body, content_type) = client.health().await;
    assert!(reachable, "a non-2xx response still proves reachability");
    assert_eq!(status, 503);
    assert_eq!(&body[..], br#"{"status":"error","detail":"mock"}"#);
    assert_eq!(content_type, "application/problem+json");
}

#[tokio::test]
async fn health_missing_content_type_falls_back_to_application_json() {
    let mock = MockUpstream::start().await;
    mock.set_health(ResponseSpec::raw(200, "plain", None));
    let client = mock.client();

    let (reachable, status, body, content_type) = client.health().await;
    assert!(reachable);
    assert_eq!(status, 200);
    assert_eq!(&body[..], b"plain");
    assert_eq!(content_type, "application/json");

    mock.set_health(ResponseSpec::raw(500, "oops", None));
    let (reachable, status, body, content_type) = client.health().await;
    assert!(reachable);
    assert_eq!(status, 500);
    assert_eq!(&body[..], b"oops");
    assert_eq!(
        content_type, "application/json",
        "non-2xx without content-type also uses the fallback"
    );
}

#[tokio::test]
async fn health_unreachable_returns_503_fallback() {
    let port = unused_port().await;
    let client = UpstreamClient::new(
        &format!("http://127.0.0.1:{port}"),
        Duration::from_millis(500),
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
    .expect("build upstream client");

    let (reachable, status, body, content_type) = client.health().await;
    assert!(!reachable);
    assert_eq!(status, 503);
    assert_eq!(&body[..], UNREACHABLE_FALLBACK);
    assert_eq!(content_type, "application/json");
}

#[tokio::test]
async fn health_timeout_returns_503_fallback() {
    let mock = MockUpstream::start().await;
    mock.set_health(
        ResponseSpec::json(200, json!({"status": "ok"})).delayed(Duration::from_millis(1000)),
    );
    let client = mock.client_with(
        Duration::from_millis(150),
        Duration::from_secs(2),
        Duration::from_secs(5),
    );

    let (reachable, status, body, content_type) = client.health().await;
    assert!(!reachable, "a probe timeout counts as unreachable");
    assert_eq!(status, 503);
    assert_eq!(&body[..], UNREACHABLE_FALLBACK);
    assert_eq!(content_type, "application/json");
}

#[tokio::test]
async fn is_healthy_checks_reachability_and_2xx_status() {
    let mock = MockUpstream::start().await;
    let client = mock.client();
    assert!(client.is_healthy().await, "200 is healthy");

    mock.set_health(ResponseSpec::raw(204, "", None));
    assert!(client.is_healthy().await, "any 2xx is healthy");

    mock.set_health(ResponseSpec::json(503, json!({"status": "error"})));
    assert!(
        !client.is_healthy().await,
        "reachable but non-2xx is unhealthy"
    );

    let port = unused_port().await;
    let unreachable = UpstreamClient::new(
        &format!("http://127.0.0.1:{port}"),
        Duration::from_millis(500),
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
    .expect("build upstream client");
    assert!(!unreachable.is_healthy().await, "unreachable is unhealthy");
}

#[tokio::test]
async fn props_finds_n_ctx_in_nested_default_direct_and_edge_shapes() {
    let mock = MockUpstream::start().await;
    let cases: &[(Value, Option<i64>)] = &[
        // Nested default_generation_settings n_ctx, including prioritization rules.
        (
            json!({"default_generation_settings": {"n_ctx": 8192}}),
            Some(8192),
        ),
        (
            json!({"default_generation_settings": {"n_ctx": 4096}, "n_ctx": 1111}),
            Some(4096),
        ),
        (
            json!({"default_generation_settings": {"n_ctx": 2048.0}}),
            Some(2048),
        ),
        (
            json!({"default_generation_settings": {"default_generation_settings": {"n_ctx": 512}}}),
            Some(512),
        ),
        (
            json!({"default_generation_settings": {"n_ctx": -7}, "n_ctx": 2000}),
            Some(2000),
        ),
        (
            json!({"default_generation_settings": {"n_ctx": false}, "n_ctx": 2048}),
            Some(2048),
        ),
        (
            json!({"default_generation_settings": {"n_ctx": true, "other": {"n_ctx": 3000}}, "n_ctx": 2000}),
            Some(3000),
        ),
        // Direct n_ctx and recursion through other object values.
        (json!({"n_ctx": 4096}), Some(4096)),
        (json!({"n_ctx": true, "child": {"n_ctx": 1024}}), Some(1024)),
        (json!({"a": {"b": {"n_ctx": 77}}}), Some(77)),
        (
            json!({"first": {"n_ctx": 100}, "second": {"n_ctx": 200}}),
            Some(100),
        ),
        (json!({"list": [{"n_ctx": 4096}]}), None),
        // Positive integral floats are accepted; fractional, negative, zero, bool, and
        // non-numeric values are rejected.
        (json!({"n_ctx": 4096.0}), Some(4096)),
        (json!({"n_ctx": 1e3}), Some(1000)),
        (json!({"n_ctx": 4096.5}), None),
        (json!({"n_ctx": -4096}), None),
        (json!({"n_ctx": -4096.0}), None),
        (json!({"n_ctx": 0}), None),
        (json!({"n_ctx": 0.0}), None),
        (json!({"n_ctx": "4096"}), None),
        (json!({"n_ctx": null}), None),
        (
            json!({"default_generation_settings": "not an object", "n_ctx": 123}),
            Some(123),
        ),
        (json!({}), None),
    ];

    for (index, (body, expected)) in cases.iter().enumerate() {
        let actual = n_ctx_for_props(&mock, body.clone()).await;
        assert_eq!(actual, *expected, "case {index}: {body}");
    }
}

#[tokio::test]
async fn props_cache_hit_and_force_refresh() {
    let mock = MockUpstream::start().await;
    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 8192}}),
    ));
    let client = mock.client();

    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 1);

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 16384}}),
    ));
    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 1, "fresh cache must not probe");

    assert_eq!(client.get_n_ctx(true).await, Some(16384));
    assert_eq!(mock.state.props_hits(), 2, "force must probe");

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 32768}}),
    ));
    assert_eq!(
        client.get_n_ctx(false).await,
        Some(16384),
        "a forced probe refreshes the cache timestamp"
    );
    assert_eq!(mock.state.props_hits(), 2);
}

#[tokio::test]
async fn props_cache_expires_after_ttl() {
    let mock = MockUpstream::start().await;
    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 8192}}),
    ));
    let client = mock.client_with(
        Duration::from_secs(1),
        Duration::from_secs(2),
        Duration::from_millis(100),
    );

    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 1);

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 16384}}),
    ));
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(client.get_n_ctx(false).await, Some(16384));
    assert_eq!(mock.state.props_hits(), 2, "expired cache must probe");

    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(client.get_n_ctx(false).await, Some(16384));
    assert_eq!(mock.state.props_hits(), 3, "each expiry triggers a probe");
}

#[tokio::test]
async fn props_failure_returns_stale_cache() {
    let mock = MockUpstream::start().await;
    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 8192}}),
    ));
    let client = mock.client();
    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 1);

    mock.set_props(ResponseSpec::raw(
        500,
        r#"{"error":"props unavailable"}"#,
        Some("application/json"),
    ));
    assert_eq!(
        client.get_n_ctx(true).await,
        Some(8192),
        "an HTTP error keeps the stale cache"
    );
    assert_eq!(mock.state.props_hits(), 2);

    mock.set_props(ResponseSpec::raw(200, "not json", Some("application/json")));
    assert_eq!(
        client.get_n_ctx(true).await,
        Some(8192),
        "invalid JSON keeps the stale cache"
    );
    assert_eq!(mock.state.props_hits(), 3);

    mock.set_props(ResponseSpec::json(200, json!({"foo": 1})));
    assert_eq!(
        client.get_n_ctx(true).await,
        Some(8192),
        "a missing n_ctx keeps the stale cache"
    );
    assert_eq!(mock.state.props_hits(), 4);

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": true}}),
    ));
    assert_eq!(client.get_n_ctx(true).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 5);

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 16384}}),
    ));
    assert_eq!(
        client.get_n_ctx(true).await,
        Some(16384),
        "a successful probe updates the cache"
    );
    assert_eq!(mock.state.props_hits(), 6);
}

#[tokio::test]
async fn props_expired_cache_probes_and_falls_back_to_stale_on_failure() {
    let mock = MockUpstream::start().await;
    mock.set_props(ResponseSpec::json(200, json!({"n_ctx": 8192})));
    let client = mock.client_with(
        Duration::from_secs(1),
        Duration::from_secs(2),
        Duration::from_millis(100),
    );
    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(mock.state.props_hits(), 1);

    mock.set_props(ResponseSpec::raw(500, "boom", Some("text/plain")));
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(client.get_n_ctx(false).await, Some(8192));
    assert_eq!(
        mock.state.props_hits(),
        2,
        "expired cache must trigger a probe"
    );
}

#[tokio::test]
async fn props_failure_without_cache_returns_none_then_recovers() {
    let mock = MockUpstream::start().await;
    mock.set_props(ResponseSpec::raw(
        500,
        r#"{"error":"props unavailable"}"#,
        Some("application/json"),
    ));
    let client = mock.client();
    assert_eq!(client.get_n_ctx(false).await, None);
    assert_eq!(mock.state.props_hits(), 1);

    // Failures without a cached value are never remembered, so non-forced callers probe again.
    mock.set_props(ResponseSpec::raw(200, "{broken", Some("application/json")));
    assert_eq!(client.get_n_ctx(false).await, None);
    assert_eq!(mock.state.props_hits(), 2);

    mock.set_props(ResponseSpec::json(200, json!({})));
    assert_eq!(client.get_n_ctx(false).await, None);
    assert_eq!(mock.state.props_hits(), 3);

    mock.set_props(ResponseSpec::json(200, json!({"n_ctx": -1})));
    assert_eq!(client.get_n_ctx(false).await, None);
    assert_eq!(mock.state.props_hits(), 4);

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 4096}}),
    ));
    assert_eq!(client.get_n_ctx(false).await, Some(4096));
    assert_eq!(mock.state.props_hits(), 5);
}

#[tokio::test]
async fn props_timeout_returns_none_without_cache_and_stale_cache_otherwise() {
    let mock = MockUpstream::start().await;
    mock.set_props(
        ResponseSpec::json(200, json!({"default_generation_settings": {"n_ctx": 8192}}))
            .delayed(Duration::from_millis(1000)),
    );
    let client = mock.client_with(
        Duration::from_millis(150),
        Duration::from_secs(2),
        Duration::from_secs(5),
    );
    assert_eq!(
        client.get_n_ctx(false).await,
        None,
        "a timed-out probe with no cache yields None"
    );

    mock.set_props(ResponseSpec::json(
        200,
        json!({"default_generation_settings": {"n_ctx": 8192}}),
    ));
    assert_eq!(client.get_n_ctx(true).await, Some(8192));

    mock.set_props(
        ResponseSpec::json(
            200,
            json!({"default_generation_settings": {"n_ctx": 16384}}),
        )
        .delayed(Duration::from_millis(1000)),
    );
    assert_eq!(
        client.get_n_ctx(true).await,
        Some(8192),
        "a timed-out probe keeps the stale cache"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_get_n_ctx_probes_once() {
    let mock = MockUpstream::start().await;
    mock.set_props(
        ResponseSpec::json(200, json!({"default_generation_settings": {"n_ctx": 8192}}))
            .delayed(Duration::from_millis(150)),
    );
    let client = mock.client();

    let mut handles = Vec::new();
    for _ in 0..8 {
        let client = client.clone();
        handles.push(tokio::spawn(async move { client.get_n_ctx(false).await }));
    }
    for handle in handles {
        assert_eq!(handle.await.expect("join probe task"), Some(8192));
    }
    assert_eq!(
        mock.state.props_hits(),
        1,
        "concurrent callers should share one probe"
    );
    assert_eq!(mock.state.props_max_in_flight(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_forced_probes_are_serialized_and_each_caller_probes() {
    let mock = MockUpstream::start().await;
    mock.set_props(
        ResponseSpec::json(200, json!({"default_generation_settings": {"n_ctx": 4096}}))
            .delayed(Duration::from_millis(80)),
    );
    let client = mock.client();

    let mut handles = Vec::new();
    for _ in 0..4 {
        let client = client.clone();
        handles.push(tokio::spawn(async move { client.get_n_ctx(true).await }));
    }
    for handle in handles {
        assert_eq!(handle.await.expect("join probe task"), Some(4096));
    }
    assert_eq!(
        mock.state.props_hits(),
        4,
        "forced calls each probe, matching Python's force bypass of the re-check"
    );
    assert_eq!(
        mock.state.props_max_in_flight(),
        1,
        "the probe lock serializes upstream probes"
    );
}

#[tokio::test]
async fn tokenize_posts_content_and_counts_tokens() {
    let mock = MockUpstream::start().await;
    let client = mock.client();

    assert_eq!(client.count_tokens("hello world").await, Some(3));
    assert_eq!(mock.state.tokenize_hits(), 1);
    {
        let requests = mock.state.tokenize_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].json, Some(json!({"content": "hello world"})));
        let content_type = requests[0].content_type.as_deref().unwrap_or("");
        assert!(
            content_type.starts_with("application/json"),
            "unexpected content-type {content_type:?}"
        );
    }

    mock.set_tokenize(ResponseSpec::json(200, json!({"tokens": []})));
    assert_eq!(client.count_tokens("héllo 世界 😀").await, Some(0));
    assert_eq!(mock.state.tokenize_hits(), 2);
    let requests = mock.state.tokenize_requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].json,
        Some(json!({"content": "héllo 世界 😀"})),
        "content is posted as JSON without lossy encoding"
    );
}

#[tokio::test]
async fn tokenize_non_200_returns_none() {
    let mock = MockUpstream::start().await;
    mock.set_tokenize(ResponseSpec::raw(
        404,
        r#"{"error":"not found"}"#,
        Some("application/json"),
    ));
    let client = mock.client();

    assert_eq!(client.count_tokens("hello").await, None);
    assert_eq!(mock.state.tokenize_hits(), 1);
    let requests = mock.state.tokenize_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].json, Some(json!({"content": "hello"})));

    mock.set_tokenize(ResponseSpec::raw(500, "server error", Some("text/plain")));
    assert_eq!(client.count_tokens("again").await, None);
    assert_eq!(mock.state.tokenize_hits(), 2);
}

#[tokio::test]
async fn tokenize_bad_or_unexpected_json_returns_none() {
    let mock = MockUpstream::start().await;
    let client = mock.client();

    let cases: [(ResponseSpec, Option<usize>); 7] = [
        (
            ResponseSpec::raw(200, "not json", Some("application/json")),
            None,
        ),
        (ResponseSpec::raw(200, "[]", Some("application/json")), None),
        (ResponseSpec::json(200, json!({"tokens": "abc"})), None),
        (ResponseSpec::json(200, json!({"tokens": {"a": 1}})), None),
        (ResponseSpec::json(200, json!({"tokens": null})), None),
        (ResponseSpec::json(200, json!({})), None),
        (
            ResponseSpec::json(200, json!({"tokens": [1, 2, 3, 4]})),
            Some(4),
        ),
    ];
    for (index, (spec, expected)) in cases.into_iter().enumerate() {
        mock.set_tokenize(spec);
        assert_eq!(client.count_tokens("hello").await, expected, "case {index}");
    }
    assert_eq!(mock.state.tokenize_hits(), 7);
}

#[tokio::test]
async fn tokenize_timeout_returns_none() {
    let mock = MockUpstream::start().await;
    mock.set_tokenize(
        ResponseSpec::json(200, json!({"tokens": [1, 2, 3]})).delayed(Duration::from_millis(1000)),
    );
    let client = mock.client_with(
        Duration::from_millis(150),
        Duration::from_secs(2),
        Duration::from_secs(5),
    );

    assert_eq!(client.count_tokens("slow").await, None);
}

#[tokio::test]
async fn client_has_no_default_total_timeout() {
    let mock = MockUpstream::start().await;
    mock.set_slow_delay(Duration::from_millis(400));
    let client = mock.client_with(
        Duration::from_millis(100),
        Duration::from_millis(100),
        Duration::from_secs(5),
    );

    // Bypass the probe helpers: a plain client request must wait out a response that is far
    // slower than both configured timeouts. A default total/read timeout would abort it.
    let response = client
        .client()
        .get(format!("{}/slow", mock.url()))
        .send()
        .await
        .expect("slow request should not time out");
    assert_eq!(response.status(), 200);
    let body = response.bytes().await.expect("read slow response body");
    assert_eq!(&body[..], br#"{"ok":true}"#);
}

#[tokio::test]
async fn base_url_is_normalized_and_redirects_are_not_followed() {
    let mock = MockUpstream::start().await;

    let normalized = UpstreamClient::new(
        &format!("{}/redirect///", mock.url()),
        Duration::from_secs(1),
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
    .expect("build upstream client");
    assert_eq!(normalized.base_url(), format!("{}/redirect", mock.url()));

    let (reachable, status, body, content_type) = normalized.health().await;
    assert!(
        reachable,
        "a redirect response is still a reachable upstream"
    );
    assert_eq!(status, 302, "redirects must not be followed");
    assert!(body.is_empty());
    assert_eq!(
        content_type, "application/json",
        "a redirect without content-type uses the fallback"
    );
    assert_eq!(
        mock.state.health_hits(),
        0,
        "the redirect target must not be requested"
    );

    let plain = UpstreamClient::new(
        &format!("{}/", mock.url()),
        Duration::from_secs(1),
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
    .expect("build upstream client");
    assert_eq!(plain.base_url(), mock.url());
    assert_eq!(plain.health().await.1, 200);
    assert_eq!(mock.state.health_hits(), 1);

    for (raw, expected) in [
        ("http://example.test///", "http://example.test"),
        ("http://example.test/path/", "http://example.test/path"),
        ("///", ""),
        ("", ""),
    ] {
        let client = UpstreamClient::new(
            raw,
            Duration::from_secs(1),
            Duration::from_secs(2),
            Duration::from_secs(5),
        )
        .expect("build upstream client");
        assert_eq!(client.base_url(), expected, "raw base URL {raw:?}");
    }
}

#[tokio::test]
async fn close_is_a_no_op() {
    let mock = MockUpstream::start().await;
    let client = mock.client();

    client.close().await;
    assert!(
        client.is_healthy().await,
        "close is a no-op; the client remains usable"
    );
}
