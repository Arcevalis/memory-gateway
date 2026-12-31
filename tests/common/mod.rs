#![allow(dead_code)]

//! Rust-only mock llama-server upstream and real-listener gateway harness.
//! No Python/uv and no live data are involved.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::header::{CONTENT_ENCODING, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use axum::http::{Method, Request, StatusCode};
use axum::response::Response;
use axum::routing::any;
use bytes::Bytes;
use flate2::Compression;
use flate2::write::{GzEncoder, ZlibEncoder};
use futures_util::stream;
use sensen::app::{AppState, GatewayApp, create_app};
use sensen::config::Config;
use sensen::consolidation::{CONSOLIDATION_MARKER, MERGE_CONFIRM_MARKER};
use sensen::extractor::EXTRACTION_MARKER;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

pub const TOKEN: &str = "test-token";

#[derive(Clone, Debug)]
pub struct RecordedRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub raw: Bytes,
    pub json: Option<Value>,
}

impl RecordedRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(key, _)| *key == lower)
            .map(|(_, value)| value.as_str())
    }

    pub fn headers_all(&self, name: &str) -> Vec<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .filter(|(key, _)| *key == lower)
            .map(|(_, value)| value.as_str())
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatKind {
    Json,
    Error,
    Sse,
    SseRaw,
    JsonRaw,
}

#[derive(Clone, Debug)]
pub struct ChatSpec {
    pub kind: ChatKind,
    /// Content fragments. For JSON, joined into the message content.
    pub content: Vec<String>,
    pub finish_reason: Option<String>,
    pub reasoning: Vec<String>,
    pub tool_calls: bool,
    pub status: u16,
    pub done: bool,
    pub role_chunk: bool,
    pub usage: Option<Value>,
    pub chunk_size: usize,
    pub chunk_delay_ms: u64,
    pub response_delay_ms: u64,
    pub abort_after: Option<usize>,
    pub body: Option<Bytes>,
    pub content_type: Option<String>,
    pub json: Option<Value>,
    /// If set, compress JSON/raw-JSON response bodies with gzip or deflate.
    pub encoding: Option<String>,
    /// If true with `encoding`, send the uncompressed body but claim the encoding
    /// (to exercise malformed compressed responses).
    pub corrupt_encoding: bool,
    /// If true, JSON message content is null instead of the joined content.
    pub json_content_null: bool,
}

impl Default for ChatSpec {
    fn default() -> Self {
        Self {
            kind: ChatKind::Json,
            content: vec!["Default answer.".to_owned()],
            finish_reason: Some("stop".to_owned()),
            reasoning: Vec::new(),
            tool_calls: false,
            status: 200,
            done: true,
            role_chunk: true,
            usage: None,
            chunk_size: 23,
            chunk_delay_ms: 0,
            response_delay_ms: 0,
            abort_after: None,
            body: None,
            content_type: None,
            json: None,
            encoding: None,
            corrupt_encoding: false,
            json_content_null: false,
        }
    }
}

impl ChatSpec {
    pub fn json(content: impl Into<String>) -> Self {
        Self {
            content: vec![content.into()],
            ..Self::default()
        }
    }

    pub fn sse(content: &[&str]) -> Self {
        Self {
            kind: ChatKind::Sse,
            content: content.iter().map(|item| (*item).to_owned()).collect(),
            ..Self::default()
        }
    }

    pub fn error(status: u16) -> Self {
        Self {
            kind: ChatKind::Error,
            status,
            ..Self::default()
        }
    }

    pub fn raw_json(body: impl Into<Bytes>, content_type: &str) -> Self {
        Self {
            kind: ChatKind::JsonRaw,
            body: Some(body.into()),
            content_type: Some(content_type.to_owned()),
            ..Self::default()
        }
    }

    pub fn raw_sse(body: impl Into<Bytes>) -> Self {
        Self {
            kind: ChatKind::SseRaw,
            body: Some(body.into()),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExtractionSpec {
    pub content: Value,
    pub delay_ms: u64,
    pub status: u16,
}

impl Default for ExtractionSpec {
    fn default() -> Self {
        Self {
            content: Value::String(r#"{"remember": [], "forget": []}"#.to_owned()),
            delay_ms: 0,
            status: 200,
        }
    }
}

struct MockInner {
    n_ctx: i64,
    tokenize_fail: bool,
    props_fail: bool,
    health_ok: bool,
    chat_specs: VecDeque<ChatSpec>,
    default_chat: ChatSpec,
    chat_requests: Vec<RecordedRequest>,
    extraction_requests: Vec<RecordedRequest>,
    extraction_specs: VecDeque<ExtractionSpec>,
    consolidation_requests: Vec<RecordedRequest>,
    consolidation_specs: VecDeque<ExtractionSpec>,
    merge_requests: Vec<RecordedRequest>,
    merge_specs: VecDeque<ExtractionSpec>,
    proxy_requests: Vec<RecordedRequest>,
    sse_bodies: Vec<Bytes>,
    streams_dropped: usize,
    chat_in_flight: usize,
    max_chat_in_flight: usize,
    health_encoding: Option<String>,
    health_encoding_corrupt: bool,
    props_encoding: Option<String>,
    tokenize_encoding: Option<String>,
    extraction_encoding: Option<String>,
    health_requests: usize,
    props_requests: usize,
}

impl MockInner {
    fn new() -> Self {
        Self {
            n_ctx: 32768,
            tokenize_fail: false,
            props_fail: false,
            health_ok: true,
            chat_specs: VecDeque::new(),
            default_chat: ChatSpec::default(),
            chat_requests: Vec::new(),
            extraction_requests: Vec::new(),
            extraction_specs: VecDeque::new(),
            consolidation_requests: Vec::new(),
            consolidation_specs: VecDeque::new(),
            merge_requests: Vec::new(),
            merge_specs: VecDeque::new(),
            proxy_requests: Vec::new(),
            sse_bodies: Vec::new(),
            streams_dropped: 0,
            chat_in_flight: 0,
            max_chat_in_flight: 0,
            health_encoding: None,
            health_encoding_corrupt: false,
            props_encoding: None,
            tokenize_encoding: None,
            extraction_encoding: None,
            health_requests: 0,
            props_requests: 0,
        }
    }
}

#[derive(Clone)]
pub struct MockState {
    inner: Arc<Mutex<MockInner>>,
}

impl MockState {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockInner::new())),
        }
    }

    pub fn set_n_ctx(&self, n_ctx: i64) {
        self.inner.lock().unwrap().n_ctx = n_ctx;
    }

    pub fn set_tokenize_fail(&self, fail: bool) {
        self.inner.lock().unwrap().tokenize_fail = fail;
    }

    pub fn set_props_fail(&self, fail: bool) {
        self.inner.lock().unwrap().props_fail = fail;
    }

    pub fn set_health_ok(&self, ok: bool) {
        self.inner.lock().unwrap().health_ok = ok;
    }

    pub fn queue_chat(&self, spec: ChatSpec) {
        self.inner.lock().unwrap().chat_specs.push_back(spec);
    }

    pub fn queue_extraction(&self, content: Value, delay: Duration) {
        self.inner
            .lock()
            .unwrap()
            .extraction_specs
            .push_back(ExtractionSpec {
                content,
                delay_ms: delay.as_millis() as u64,
                status: 200,
            });
    }

    pub fn queue_extraction_status(&self, content: Value, status: u16) {
        self.inner
            .lock()
            .unwrap()
            .extraction_specs
            .push_back(ExtractionSpec {
                content,
                delay_ms: 0,
                status,
            });
    }

    pub fn queue_consolidation(&self, content: Value, delay: Duration) {
        self.inner
            .lock()
            .unwrap()
            .consolidation_specs
            .push_back(ExtractionSpec {
                content,
                delay_ms: delay.as_millis() as u64,
                status: 200,
            });
    }

    pub fn queue_consolidation_status(&self, content: Value, status: u16) {
        self.inner
            .lock()
            .unwrap()
            .consolidation_specs
            .push_back(ExtractionSpec {
                content,
                delay_ms: 0,
                status,
            });
    }

    pub fn queue_merge(&self, content: Value) {
        self.inner
            .lock()
            .unwrap()
            .merge_specs
            .push_back(ExtractionSpec {
                content,
                delay_ms: 0,
                status: 200,
            });
    }

    pub fn chat_requests(&self) -> Vec<RecordedRequest> {
        self.inner.lock().unwrap().chat_requests.clone()
    }

    pub fn extraction_requests(&self) -> Vec<RecordedRequest> {
        self.inner.lock().unwrap().extraction_requests.clone()
    }

    pub fn consolidation_requests(&self) -> Vec<RecordedRequest> {
        self.inner.lock().unwrap().consolidation_requests.clone()
    }

    pub fn merge_requests(&self) -> Vec<RecordedRequest> {
        self.inner.lock().unwrap().merge_requests.clone()
    }

    pub fn proxy_requests(&self) -> Vec<RecordedRequest> {
        self.inner.lock().unwrap().proxy_requests.clone()
    }

    pub fn sse_bodies(&self) -> Vec<Bytes> {
        self.inner.lock().unwrap().sse_bodies.clone()
    }

    pub fn streams_dropped(&self) -> usize {
        self.inner.lock().unwrap().streams_dropped
    }

    pub fn health_requests(&self) -> usize {
        self.inner.lock().unwrap().health_requests
    }

    pub fn props_requests(&self) -> usize {
        self.inner.lock().unwrap().props_requests
    }

    pub fn max_chat_in_flight(&self) -> usize {
        self.inner.lock().unwrap().max_chat_in_flight
    }

    pub fn reset_max_chat_in_flight(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.chat_in_flight = 0;
        inner.max_chat_in_flight = 0;
    }

    pub fn set_health_encoding(&self, encoding: Option<&str>) {
        self.inner.lock().unwrap().health_encoding = encoding.map(str::to_owned);
    }

    pub fn set_health_encoding_corrupt(&self, corrupt: bool) {
        self.inner.lock().unwrap().health_encoding_corrupt = corrupt;
    }

    pub fn set_props_encoding(&self, encoding: Option<&str>) {
        self.inner.lock().unwrap().props_encoding = encoding.map(str::to_owned);
    }

    pub fn set_tokenize_encoding(&self, encoding: Option<&str>) {
        self.inner.lock().unwrap().tokenize_encoding = encoding.map(str::to_owned);
    }

    pub fn set_extraction_encoding(&self, encoding: Option<&str>) {
        self.inner.lock().unwrap().extraction_encoding = encoding.map(str::to_owned);
    }
}

impl Default for MockState {
    fn default() -> Self {
        Self::new()
    }
}

fn record_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_ascii_lowercase(),
                value.to_str().unwrap_or("").to_owned(),
            )
        })
        .collect()
}

fn request_meta(request: &Request<Body>) -> (String, String, String, Vec<(String, String)>) {
    (
        request.method().as_str().to_owned(),
        request.uri().path().to_owned(),
        request.uri().query().unwrap_or("").to_owned(),
        record_headers(request.headers()),
    )
}

async fn capture_request(request: Request<Body>) -> (RecordedRequest, Option<Value>) {
    let (method, path, query, headers) = request_meta(&request);
    let raw = to_bytes(request.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    let parsed: Option<Value> = if raw.is_empty() {
        None
    } else {
        serde_json::from_slice(&raw).ok()
    };
    (
        RecordedRequest {
            method,
            path,
            query,
            headers,
            raw,
            json: parsed.clone(),
        },
        parsed,
    )
}

fn hidden_kind(payload: &Value) -> Option<&'static str> {
    let system = payload
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| {
            messages.iter().find_map(|message| {
                (message.get("role").and_then(Value::as_str) == Some("system"))
                    .then(|| message.get("content").and_then(Value::as_str))
                    .flatten()
            })
        })?;
    if system.contains(EXTRACTION_MARKER) {
        Some("extraction")
    } else if system.contains(CONSOLIDATION_MARKER) {
        Some("consolidation")
    } else if system.contains(MERGE_CONFIRM_MARKER) {
        Some("merge")
    } else {
        None
    }
}

fn sse_body(inner: &mut MockInner, spec: &ChatSpec) -> Bytes {
    if spec.kind == ChatKind::SseRaw {
        let body = spec.body.clone().unwrap_or_default();
        inner.sse_bodies.push(body.clone());
        return body;
    }
    let mut events: Vec<Value> = Vec::new();
    if spec.role_chunk {
        events.push(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {"role": "assistant", "content": null},
            }],
        }));
    }
    for fragment in &spec.reasoning {
        events.push(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {"reasoning_content": fragment},
            }],
        }));
    }
    if spec.tool_calls {
        events.push(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }],
                },
            }],
        }));
    }
    for fragment in &spec.content {
        events.push(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "finish_reason": null,
                "delta": {"content": fragment},
            }],
        }));
    }
    events.push(json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "finish_reason": spec.finish_reason,
            "delta": {},
        }],
    }));
    if let Some(usage) = &spec.usage {
        events.push(json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "mock-model",
            "choices": [],
            "usage": usage,
        }));
    }
    let mut body: Vec<u8> = Vec::new();
    for event in events {
        body.extend_from_slice(b"data: ");
        body.extend_from_slice(&serde_json::to_vec(&event).unwrap_or_default());
        body.extend_from_slice(b"\n\n");
    }
    if spec.done {
        body.extend_from_slice(b"data: [DONE]\n\n");
    }
    let body = Bytes::from(body);
    inner.sse_bodies.push(body.clone());
    body
}

async fn mock_health(State(state): State<MockState>) -> Response {
    let mut inner = state.inner.lock().unwrap();
    inner.health_requests += 1;
    let ok = inner.health_ok;
    let encoding = inner.health_encoding.clone();
    let corrupt = inner.health_encoding_corrupt;
    drop(inner);
    if ok {
        encoded_json_response(
            StatusCode::OK,
            &json!({"status": "ok"}),
            encoding.as_deref(),
            corrupt,
        )
    } else {
        encoded_json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"status": "error"}),
            encoding.as_deref(),
            corrupt,
        )
    }
}

async fn mock_props(State(state): State<MockState>) -> Response {
    let mut inner = state.inner.lock().unwrap();
    inner.props_requests += 1;
    let fail = inner.props_fail;
    let n_ctx = inner.n_ctx;
    let encoding = inner.props_encoding.clone();
    drop(inner);
    if fail {
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({"error": "props unavailable"}),
        );
    }
    encoded_json_response(
        StatusCode::OK,
        &json!({
            "default_generation_settings": {"n_ctx": n_ctx},
            "chat_template_caps": {
                "supports_reasoning_effort": true,
                "reasoning_effort_levels": ["low", "high", "xhigh"],
            },
        }),
        encoding.as_deref(),
        false,
    )
}

async fn mock_tokenize(State(state): State<MockState>, request: Request<Body>) -> Response {
    let (_recorded, parsed) = capture_request(request).await;
    let (fail, encoding) = {
        let inner = state.inner.lock().unwrap();
        (inner.tokenize_fail, inner.tokenize_encoding.clone())
    };
    if fail {
        return json_response(StatusCode::NOT_FOUND, &json!({"error": "not found"}));
    }
    if parsed.is_none() {
        return json_response(StatusCode::BAD_REQUEST, &json!({"error": "bad json"}));
    }
    let content = parsed
        .as_ref()
        .and_then(|value| value.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let count = if content.is_empty() {
        0
    } else {
        (content.chars().count() / 4).max(1)
    };
    encoded_json_response(
        StatusCode::OK,
        &json!({"tokens": (0..count).collect::<Vec<_>>()}),
        encoding.as_deref(),
        false,
    )
}

struct DropGuard {
    state: MockState,
    completed: bool,
}

struct ChatInFlightGuard {
    state: MockState,
}

impl Drop for ChatInFlightGuard {
    fn drop(&mut self) {
        let mut inner = self.state.inner.lock().unwrap();
        inner.chat_in_flight = inner.chat_in_flight.saturating_sub(1);
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        if !self.completed {
            let mut inner = self.state.inner.lock().unwrap();
            inner.streams_dropped += 1;
        }
    }
}

struct MockSseState {
    chunks: Vec<Bytes>,
    index: usize,
    delay: Duration,
    abort_after: Option<usize>,
    guard: DropGuard,
}

#[allow(unused_assignments)]
async fn mock_chat(State(state): State<MockState>, request: Request<Body>) -> Response {
    let (recorded, parsed) = capture_request(request).await;
    if let Some(kind) = parsed.as_ref().and_then(hidden_kind) {
        let (spec, encoding) = {
            let mut inner = state.inner.lock().unwrap();
            match kind {
                "extraction" => {
                    inner.extraction_requests.push(recorded);
                    (
                        inner.extraction_specs.pop_front().unwrap_or_default(),
                        inner.extraction_encoding.clone(),
                    )
                }
                "consolidation" => {
                    inner.consolidation_requests.push(recorded);
                    (
                        inner.consolidation_specs.pop_front().unwrap_or_default(),
                        inner.extraction_encoding.clone(),
                    )
                }
                _ => {
                    inner.merge_requests.push(recorded);
                    (
                        inner.merge_specs.pop_front().unwrap_or_default(),
                        inner.extraction_encoding.clone(),
                    )
                }
            }
        };
        if spec.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(spec.delay_ms)).await;
        }
        if spec.status != 200 {
            return json_response(
                StatusCode::from_u16(spec.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                &json!({"error": {"message": "mock extraction error"}}),
            );
        }
        let content = match spec.content {
            Value::String(text) => text,
            other => serde_json::to_string(&other).unwrap_or_default(),
        };
        return encoded_json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }]
            }),
            encoding.as_deref(),
            false,
        );
    }
    if parsed.is_none() {
        state.inner.lock().unwrap().chat_requests.push(recorded);
        return json_response(StatusCode::BAD_REQUEST, &json!({"error": "bad request"}));
    }

    let spec = {
        let mut inner = state.inner.lock().unwrap();
        inner.chat_requests.push(recorded);
        inner
            .chat_specs
            .pop_front()
            .unwrap_or_else(|| inner.default_chat.clone())
    };
    let _in_flight = {
        let mut inner = state.inner.lock().unwrap();
        inner.chat_in_flight += 1;
        inner.max_chat_in_flight = inner.max_chat_in_flight.max(inner.chat_in_flight);
        ChatInFlightGuard {
            state: state.clone(),
        }
    };
    let status = StatusCode::from_u16(spec.status).unwrap_or(StatusCode::OK);
    if spec.response_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(spec.response_delay_ms)).await;
    }
    match spec.kind {
        ChatKind::Error => {
            let payload = spec
                .json
                .clone()
                .unwrap_or_else(|| json!({"error": {"message": "mock upstream error"}}));
            json_response(status, &payload)
        }
        ChatKind::Sse | ChatKind::SseRaw => {
            let body = {
                let mut inner = state.inner.lock().unwrap();
                sse_body(&mut inner, &spec)
            };
            let chunk_size = spec.chunk_size.max(1);
            let mut chunks: Vec<Bytes> = Vec::new();
            if spec.kind == ChatKind::SseRaw && spec.chunk_size == 0 {
                chunks.push(body);
            } else {
                let mut index = 0usize;
                while index < body.len() {
                    let end = (index + chunk_size).min(body.len());
                    chunks.push(body.slice(index..end));
                    index = end;
                }
            }
            let delay = Duration::from_millis(spec.chunk_delay_ms);
            let stream_state = MockSseState {
                chunks,
                index: 0,
                delay,
                abort_after: spec.abort_after,
                guard: DropGuard {
                    state: state.clone(),
                    completed: false,
                },
            };
            let relay = stream::unfold(stream_state, |mut stream_state| async move {
                if stream_state.index >= stream_state.chunks.len() {
                    stream_state.guard.completed = true;
                    return None;
                }
                if stream_state
                    .abort_after
                    .is_some_and(|limit| stream_state.index >= limit)
                {
                    stream_state.index = stream_state.chunks.len();
                    return Some((
                        Err(std::io::Error::other("mock upstream stream aborted")),
                        stream_state,
                    ));
                }
                if stream_state.index > 0 && !stream_state.delay.is_zero() {
                    tokio::time::sleep(stream_state.delay).await;
                }
                let chunk = stream_state.chunks[stream_state.index].clone();
                stream_state.index += 1;
                Some((Ok::<Bytes, std::io::Error>(chunk), stream_state))
            });
            let mut response = Response::new(Body::from_stream(relay));
            *response.status_mut() = status;
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            response
        }
        ChatKind::JsonRaw => {
            let mut body = spec.body.clone().unwrap_or_default();
            if let Some(encoding) = spec.encoding.as_deref()
                && let Some(compressed) = compress_body(&body, encoding)
                && !spec.corrupt_encoding
            {
                body = compressed;
            }
            let content_type = spec
                .content_type
                .clone()
                .unwrap_or_else(|| "application/json".to_owned());
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = status;
            if let Ok(value) = HeaderValue::from_str(&content_type) {
                response.headers_mut().insert(CONTENT_TYPE, value);
            }
            if let Some(encoding) = spec.encoding.as_deref()
                && let Ok(value) = HeaderValue::from_str(encoding)
            {
                response.headers_mut().insert(CONTENT_ENCODING, value);
            }
            response
        }
        ChatKind::Json => {
            let content = if spec.json_content_null {
                Value::Null
            } else {
                Value::String(spec.content.join(""))
            };
            let mut message = serde_json::Map::new();
            message.insert("role".to_owned(), Value::String("assistant".to_owned()));
            message.insert("content".to_owned(), content);
            if !spec.reasoning.is_empty() {
                message.insert(
                    "reasoning_content".to_owned(),
                    Value::String(spec.reasoning.join("")),
                );
            }
            if spec.tool_calls {
                message.insert(
                    "tool_calls".to_owned(),
                    json!([{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }]),
                );
            }
            let payload = json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 1,
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "finish_reason": spec.finish_reason,
                    "message": Value::Object(message),
                }],
                "usage": spec.usage.clone().unwrap_or_else(|| {
                    json!({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
                }),
            });
            encoded_json_response(
                status,
                &payload,
                spec.encoding.as_deref(),
                spec.corrupt_encoding,
            )
        }
    }
}

async fn mock_catchall(State(state): State<MockState>, request: Request<Body>) -> Response {
    let (recorded, parsed) = capture_request(request).await;
    let path = recorded.path.clone();
    let query = recorded.query.clone();
    let method = recorded.method.clone();
    state.inner.lock().unwrap().proxy_requests.push(recorded);

    match (method.as_str(), path.as_str()) {
        (_, "/proxy/multi") => {
            let body = Bytes::from_static(b"multi-body");
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = StatusCode::OK;
            response
                .headers_mut()
                .append("set-cookie", HeaderValue::from_static("a=1"));
            response
                .headers_mut()
                .append("set-cookie", HeaderValue::from_static("b=2"));
            response
                .headers_mut()
                .append("x-multi", HeaderValue::from_static("one"));
            response
                .headers_mut()
                .append("x-multi", HeaderValue::from_static("two"));
            response.headers_mut().insert(
                CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            response
                .headers_mut()
                .insert("content-encoding", HeaderValue::from_static("gzip"));
            response
        }
        (_, "/proxy/stream") => {
            let chunks = vec![
                Bytes::from_static(b"first-"),
                Bytes::from_static(b"second-"),
                Bytes::from_static(b"third"),
            ];
            let relay = stream::unfold((chunks, 0usize), |(chunks, index)| async move {
                if index >= chunks.len() {
                    return None;
                }
                if index > 0 {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                }
                Some((
                    Ok::<Bytes, std::io::Error>(chunks[index].clone()),
                    (chunks, index + 1),
                ))
            });
            let mut response = Response::new(Body::from_stream(relay));
            *response.status_mut() = StatusCode::OK;
            response.headers_mut().insert(
                CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            response
        }
        (_, "/v1/models") => json_response(
            StatusCode::OK,
            &json!({"object": "list", "data": [{"id": "mock-model", "object": "model"}]}),
        ),
        (_, "/v1/completions") => {
            json_response(StatusCode::OK, &json!({"ok": true, "echo": parsed}))
        }
        (_, "/api/v0/models") | (_, "/v1/responses") | (_, "/v1/props") => {
            let _ = query;
            json_response(StatusCode::NOT_FOUND, &json!({"error": "not found"}))
        }
        _ => json_response(
            StatusCode::NOT_FOUND,
            &json!({"error": "not found", "path": path}),
        ),
    }
}

fn json_response(status: StatusCode, value: &Value) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn encoded_json_response(
    status: StatusCode,
    value: &Value,
    encoding: Option<&str>,
    corrupt: bool,
) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let mut response = Response::new(Body::from(body.clone()));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Some(encoding) = encoding {
        if !corrupt && let Some(compressed) = compress_body(&body, encoding) {
            *response.body_mut() = Body::from(compressed);
        }
        if let Ok(value) = HeaderValue::from_str(encoding) {
            response.headers_mut().insert(CONTENT_ENCODING, value);
        }
    }
    response
}

fn compress_body(body: &[u8], encoding: &str) -> Option<Bytes> {
    match encoding.to_ascii_lowercase().as_str() {
        "gzip" => {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(body).ok()?;
            encoder.finish().ok().map(Bytes::from)
        }
        "deflate" => {
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(body).ok()?;
            encoder.finish().ok().map(Bytes::from)
        }
        _ => None,
    }
}

pub fn mock_router(state: MockState) -> Router {
    Router::new()
        .route("/health", any(route_health))
        .route("/props", any(route_props))
        .route("/tokenize", any(route_tokenize))
        .route("/v1/chat/completions", any(route_chat))
        .fallback(mock_catchall)
        .with_state(state)
}

async fn route_health(State(state): State<MockState>, request: Request<Body>) -> Response {
    if matches!(*request.method(), Method::GET | Method::HEAD) {
        mock_health(State(state)).await
    } else {
        mock_catchall(State(state), request).await
    }
}

async fn route_props(State(state): State<MockState>, request: Request<Body>) -> Response {
    if matches!(*request.method(), Method::GET | Method::HEAD) {
        mock_props(State(state)).await
    } else {
        mock_catchall(State(state), request).await
    }
}

async fn route_tokenize(State(state): State<MockState>, request: Request<Body>) -> Response {
    if *request.method() == Method::POST {
        mock_tokenize(State(state), request).await
    } else {
        mock_catchall(State(state), request).await
    }
}

async fn route_chat(State(state): State<MockState>, request: Request<Body>) -> Response {
    if *request.method() == Method::POST {
        mock_chat(State(state), request).await
    } else {
        mock_catchall(State(state), request).await
    }
}

pub struct MockUpstream {
    pub state: MockState,
    pub url: String,
    handle: Option<JoinHandle<()>>,
}

impl MockUpstream {
    pub async fn start() -> Self {
        let state = MockState::new();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock upstream");
        let addr = listener.local_addr().expect("mock upstream addr");
        let router = mock_router(state.clone());
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            state,
            url: format!("http://127.0.0.1:{}", addr.port()),
            handle: Some(handle),
        }
    }

    pub async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

pub fn test_config(upstream_url: &str, db_path: std::path::PathBuf) -> Config {
    Config {
        upstream: upstream_url.to_owned(),
        db_path,
        token: TOKEN.to_owned(),
        auto_extract: false,
        silent_memory: false,
        inject_exchanges: true,
        consolidate: false,
        session_summary: false,
        recall_turns: 0,
        ..Config::default()
    }
}

pub struct GatewayServer {
    pub state: AppState,
    pub url: String,
    pub client: reqwest::Client,
    handle: Option<JoinHandle<()>>,
}

impl GatewayServer {
    pub async fn start(config: Config) -> Self {
        let GatewayApp { router, state } = create_app(config).expect("create gateway app");
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind gateway");
        let addr = listener.local_addr().expect("gateway addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("test http client");
        Self {
            state,
            url: format!("http://127.0.0.1:{}", addr.port()),
            client,
            handle: Some(handle),
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.url, path)
    }

    pub async fn stop(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
            let _ = handle.await;
        }
        self.state.shutdown().await;
    }
}

impl Drop for GatewayServer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

/// Build a header map from pairs, for tests that need repeated or unusual
/// header names.
pub fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in pairs {
        map.append(
            HeaderName::from_bytes(name.as_bytes()).expect("header name"),
            HeaderValue::from_str(value).expect("header value"),
        );
    }
    map
}

pub fn bearer() -> (&'static str, &'static str) {
    ("Authorization", "Bearer test-token")
}

pub fn sleep_ms(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}
