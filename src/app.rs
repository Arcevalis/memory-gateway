//! HTTP application: authentication, admin API, chat memory injection/archive,
//! and transparent streaming proxy.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::header::{
    ACCEPT_ENCODING, ALLOW, AUTHORIZATION, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE,
    TRANSFER_ENCODING, WWW_AUTHENTICATE,
};
use axum::http::request::Parts;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::any;
use bytes::Bytes;
use futures_util::stream::{self, BoxStream};
use futures_util::{StreamExt, TryStreamExt};
use serde::Serialize;
use serde_json::{Map, Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::{Notify, Semaphore};
use tokio::task::JoinHandle;
use tracing::{debug, error, warn};

use crate::config::Config;
use crate::extractor::{MemoryExtractor, build_visible_conversation};
use crate::question_guard::question_guard_for_history;
use crate::retrieval::{
    CollectOptions, RenderedBlock, SILENT_SENSEN_POLICY, build_fts_match, collect_candidates,
    estimate_request_tokens, estimate_tokens, message_text_parts, render_block,
    tokenize_for_search, user_query_text, user_text_from_message,
};
use crate::sse::{AssistantCapture, extract_nonstream};
use crate::store::{MemoryStore, StoreError, pair_hash};
use crate::upstream::{UpstreamClient, decode_content_encoding};

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];
const FALLBACK_ALLOW: &str = "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT";
const MAX_CONVERSATION_HINT: usize = 256;

#[derive(Debug)]
pub enum AppError {
    Config(String),
    Store(StoreError),
    Upstream(reqwest::Error),
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Config(message) => f.write_str(message),
            AppError::Store(err) => write!(f, "{err}"),
            AppError::Upstream(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for AppError {}

impl From<StoreError> for AppError {
    fn from(value: StoreError) -> Self {
        AppError::Store(value)
    }
}

impl From<reqwest::Error> for AppError {
    fn from(value: reqwest::Error) -> Self {
        AppError::Upstream(value)
    }
}

fn seconds(value: f64) -> Duration {
    if !value.is_finite() || value <= 0.0 {
        Duration::ZERO
    } else {
        Duration::try_from_secs_f64(value).unwrap_or(Duration::MAX)
    }
}

/// Handle to the running application state. Cloning is cheap: the store,
/// extractor, and upstream client are all reference-counted internally.
#[derive(Clone)]
pub struct AppState {
    pub config: Config,
    pub store: MemoryStore,
    pub upstream: UpstreamClient,
    pub extractor: MemoryExtractor,
    pub large_body_gate: Arc<Semaphore>,
    pub archive_pending: Arc<AtomicUsize>,
    pub archive_idle: Arc<Notify>,
}

impl AppState {
    /// Wait for in-flight archive finalization and queued extraction, bounded
    /// by `timeout`. A new chat calls this before retrieval so a fact extracted
    /// from the previous turn is available.
    pub async fn wait_for_memory_idle(&self, timeout: Duration) {
        let start = Instant::now();
        if !wait_counter_zero(&self.archive_pending, &self.archive_idle, timeout).await {
            warn!("timed out waiting for memory extraction");
        }
        let remaining = timeout.saturating_sub(start.elapsed());
        self.extractor.wait_idle(Some(remaining)).await;
    }

    /// Wait for pending archiving only; used by graceful shutdown.
    pub async fn wait_for_archives(&self, timeout: Duration) -> bool {
        wait_counter_zero(&self.archive_pending, &self.archive_idle, timeout).await
    }

    pub fn archive_pending_count(&self) -> usize {
        self.archive_pending.load(Ordering::Acquire)
    }

    pub async fn shutdown(&self) {
        // Let an already-started archive finalizer finish briefly, then close
        // the extraction worker (it drains queued jobs for up to five seconds).
        let _ = self.wait_for_archives(Duration::from_secs(2)).await;
        self.extractor.close().await;
        self.upstream.close().await;
    }
}

pub struct GatewayApp {
    pub router: Router,
    pub state: AppState,
}

/// Build the gateway application. This validates auth, opens/migrates the
/// SQLite store, and constructs the upstream client and extraction worker.
/// The caller is responsible for binding and serving `router`.
pub fn create_app(config: Config) -> Result<GatewayApp, AppError> {
    config.validate_auth().map_err(AppError::Config)?;
    let store = MemoryStore::open(&config.db_path)?;
    let upstream = UpstreamClient::new(
        &config.upstream,
        seconds(config.upstream_probe_timeout),
        seconds(config.stream_connect_timeout),
        Duration::from_secs(config.props_refresh_seconds),
    )?;
    if config.allow_no_auth {
        warn!("gateway authentication disabled by configuration");
    }
    let extractor = MemoryExtractor::new(config.clone(), store.clone(), upstream.clone());
    let state = AppState {
        config,
        store,
        upstream,
        extractor,
        large_body_gate: Arc::new(Semaphore::new(1)),
        archive_pending: Arc::new(AtomicUsize::new(0)),
        archive_idle: Arc::new(Notify::new()),
    };
    let router = Router::new()
        .route("/health", any(health_route))
        .route("/memory/healthz", any(memory_healthz_route))
        .route("/memory/facts", any(facts_collection_route))
        .route("/memory/facts/{fact_id}", any(fact_item_route))
        .route("/memory/facts/{fact_id}/history", any(fact_history_route))
        .route("/memory/exchanges", any(exchanges_collection_route))
        .route("/memory/exchanges/{exchange_id}", any(exchange_item_route))
        .route("/memory/conversations", any(conversations_collection_route))
        .route(
            "/memory/conversations/{conversation_id}",
            any(conversation_item_route),
        )
        .route("/memory/consolidate", any(memory_consolidate_route))
        .route("/memory/search", any(memory_search_route))
        .route("/memory/stats", any(memory_stats_route))
        .route("/memory/export", any(memory_export_route))
        .route("/memory/import", any(memory_import_route))
        .route("/v1/chat/completions", any(chat_route))
        .fallback(proxy_fallback)
        .layer(middleware::from_fn(access_log))
        .with_state(state.clone());
    Ok(GatewayApp { router, state })
}

// ---------------------------------------------------------------------------
// Generic helpers
// ---------------------------------------------------------------------------

async fn access_log(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let started = Instant::now();
    let response = next.run(request).await;
    debug!(
        method = %method,
        path = %path,
        status = response.status().as_u16(),
        latency_ms = started.elapsed().as_secs_f64() * 1000.0,
        "request"
    );
    response
}

fn status_from_u16(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

fn bytes_response(status: StatusCode, body: Bytes, content_type: Option<&str>) -> Response {
    let content_length = body.len();
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    if let Some(value) = content_type
        && let Ok(value) = HeaderValue::from_str(value)
    {
        response.headers_mut().insert(CONTENT_TYPE, value);
    }
    response
        .headers_mut()
        .insert(CONTENT_LENGTH, HeaderValue::from(content_length));
    response
}

fn json_response<T: Serialize + ?Sized>(status: StatusCode, value: &T) -> Response {
    match serde_json::to_vec(value) {
        Ok(body) => bytes_response(status, Bytes::from(body), Some("application/json")),
        Err(err) => {
            error!(error = %err, "could not serialize JSON response");
            plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error")
        }
    }
}

fn plain_text_response(status: StatusCode, body: &'static str) -> Response {
    bytes_response(
        status,
        Bytes::from_static(body.as_bytes()),
        Some("text/plain; charset=utf-8"),
    )
}

fn json_error(status: StatusCode, message: &str, error_type: &str) -> Response {
    json_response(
        status,
        &json!({"error": {"message": message, "type": error_type}}),
    )
}

fn internal_error(error: impl fmt::Display) -> Response {
    error!(error = %error, "database operation failed");
    plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error")
}

fn method_not_allowed(allow: &'static str) -> Response {
    let mut response = plain_text_response(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed");
    response
        .headers_mut()
        .insert(ALLOW, HeaderValue::from_static(allow));
    response
}

/// Local HEAD responses keep the headers (including Content-Length) of the
/// would-be body but send no body, matching Starlette/uvicorn behavior.
fn maybe_head(response: Response, method: &Method) -> Response {
    if *method != Method::HEAD {
        return response;
    }
    let (parts, _body) = response.into_parts();
    Response::from_parts(parts, Body::empty())
}

fn is_trace_or_connect(method: &Method) -> bool {
    method == Method::TRACE || method == Method::CONNECT
}

fn query_params(uri: &Uri) -> HashMap<String, String> {
    Query::<HashMap<String, String>>::try_from_uri(uri)
        .map(|query| query.0)
        .unwrap_or_default()
}

fn int_query(
    params: &HashMap<String, String>,
    name: &str,
    default: i64,
    minimum: i64,
    maximum: i64,
) -> i64 {
    let Some(raw) = params.get(name) else {
        return default;
    };
    let Some(value) = parse_python_int(raw) else {
        return default;
    };
    let clamped = value.clamp(minimum as i128, maximum as i128);
    clamped as i64
}

fn parse_python_int(value: &str) -> Option<i128> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    let (negative, digits) = if let Some(rest) = value.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = value.strip_prefix('+') {
        (false, rest)
    } else {
        (false, value)
    };
    if digits.is_empty() {
        return None;
    }
    let bytes = digits.as_bytes();
    let mut total: i128 = 0;
    let mut saw_digit = false;
    let mut previous_digit = false;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_digit() {
            total = total.checked_mul(10)?;
            total = total.checked_add(i128::from(byte - b'0'))?;
            saw_digit = true;
            previous_digit = true;
            index += 1;
        } else if byte == b'_' {
            if !previous_digit || index + 1 >= bytes.len() || !bytes[index + 1].is_ascii_digit() {
                return None;
            }
            previous_digit = false;
            index += 1;
        } else {
            return None;
        }
    }
    if !saw_digit {
        return None;
    }
    Some(if negative { -total } else { total })
}

fn declared_length(headers: &HeaderMap) -> Option<i64> {
    let raw = headers.get(CONTENT_LENGTH)?.to_str().ok()?;
    let value = parse_python_int(raw)?;
    if value < 0 {
        return None;
    }
    if value > i128::from(i64::MAX) {
        Some(i64::MAX)
    } else {
        Some(value as i64)
    }
}

fn conversation_hint(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get("x-memory-conversation")?.to_str().ok()?;
    let value = raw.trim();
    if value.is_empty() {
        return None;
    }
    let clipped: String = value.chars().take(MAX_CONVERSATION_HINT).collect();
    if clipped.is_empty() {
        None
    } else {
        Some(clipped)
    }
}

// ---------------------------------------------------------------------------
// Auth, headers, and body helpers
// ---------------------------------------------------------------------------

fn authorize(state: &AppState, headers: &HeaderMap) -> Option<Response> {
    if state.config.allow_no_auth {
        return None;
    }
    let header = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let (scheme, separator, token) = match header.split_once(' ') {
        Some((scheme, rest)) => (scheme, " ", rest),
        None => (header, "", ""),
    };
    let token_ok = !separator.is_empty()
        && scheme.eq_ignore_ascii_case("bearer")
        && !state.config.token.is_empty()
        && bool::from(token.trim().as_bytes().ct_eq(state.config.token.as_bytes()));
    if token_ok {
        return None;
    }
    let mut response = json_error(
        StatusCode::UNAUTHORIZED,
        "Invalid or missing gateway token",
        "authentication_error",
    );
    response
        .headers_mut()
        .insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    Some(response)
}

fn connection_tokens(headers: &HeaderMap) -> HashSet<String> {
    headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|token| token.trim().to_ascii_lowercase())
        .filter(|token| !token.is_empty())
        .collect()
}

fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP.contains(&name)
}

fn filter_request_headers(headers: &HeaderMap, strip_content_length: bool) -> HeaderMap {
    let tokens = connection_tokens(headers);
    let mut filtered = HeaderMap::new();
    for (name, value) in headers.iter() {
        let lower = name.as_str();
        if is_hop_by_hop(lower) || tokens.contains(lower) {
            continue;
        }
        if matches!(lower, "host" | "authorization" | "accept-encoding") {
            continue;
        }
        if strip_content_length && lower == "content-length" {
            continue;
        }
        filtered.append(name.clone(), value.clone());
    }
    filtered.insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    filtered
}

fn filter_response_headers(headers: &HeaderMap) -> HeaderMap {
    let tokens = connection_tokens(headers);
    let mut filtered = HeaderMap::new();
    for (name, value) in headers.iter() {
        let lower = name.as_str();
        if is_hop_by_hop(lower) || tokens.contains(lower) {
            continue;
        }
        if matches!(lower, "content-length" | "content-encoding") {
            continue;
        }
        filtered.append(name.clone(), value.clone());
    }
    filtered
}

fn upstream_url(state: &AppState, uri: &Uri) -> String {
    let mut url = format!("{}{}", state.upstream.base_url(), uri.path());
    if let Some(query) = uri.query()
        && !query.is_empty()
    {
        url.push('?');
        url.push_str(query);
    }
    url
}

enum BodyReadError {
    TooLarge,
    Other(String),
}

async fn read_limited_body(body: Body, limit: usize) -> Result<Bytes, BodyReadError> {
    let mut stream = body.into_data_stream();
    let mut chunks: Vec<Bytes> = Vec::new();
    let mut total = 0usize;
    while let Some(item) = stream.next().await {
        match item {
            Ok(chunk) => {
                total = total.saturating_add(chunk.len());
                if total > limit {
                    return Err(BodyReadError::TooLarge);
                }
                chunks.push(chunk);
            }
            Err(err) => return Err(BodyReadError::Other(err.to_string())),
        }
    }
    let mut bytes = Vec::with_capacity(total);
    for chunk in chunks {
        bytes.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(bytes))
}

async fn read_all_body(body: Body) -> Result<Bytes, String> {
    let mut stream = body.into_data_stream();
    let mut chunks: Vec<Bytes> = Vec::new();
    let mut total = 0usize;
    while let Some(item) = stream.next().await {
        match item {
            Ok(chunk) => {
                total = total.saturating_add(chunk.len());
                chunks.push(chunk);
            }
            Err(err) => return Err(err.to_string()),
        }
    }
    let mut bytes = Vec::with_capacity(total);
    for chunk in chunks {
        bytes.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(bytes))
}

async fn read_json_object(body: Body) -> Result<Option<Map<String, Value>>, String> {
    let raw = read_all_body(body).await?;
    let value: Value = match serde_json::from_slice(&raw) {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };
    match value {
        Value::Object(map) => Ok(Some(map)),
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Health routes (unauthenticated for GET/HEAD only)
// ---------------------------------------------------------------------------

async fn health_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    if method == Method::GET || method == Method::HEAD {
        let (reachable, status, body, content_type) = state.upstream.health().await;
        let code = if reachable {
            status_from_u16(status)
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        let response = bytes_response(code, body, Some(content_type.as_str()));
        return maybe_head(response, &method);
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_healthz_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    if method == Method::GET || method == Method::HEAD {
        let db_ok = match state.store.health_async().await {
            Ok(ok) => ok,
            Err(err) => {
                error!(error = %err, "memory database health check failed");
                false
            }
        };
        let upstream_ok = state.upstream.is_healthy().await;
        let payload = json!({
            "gateway": "ok",
            "db": if db_ok { "ok" } else { "error" },
            "upstream": if upstream_ok { "ok" } else { "down" },
        });
        let code = if db_ok && upstream_ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        let response = json_response(code, &payload);
        return maybe_head(response, &method);
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

// ---------------------------------------------------------------------------
// Admin API
// ---------------------------------------------------------------------------

async fn facts_collection_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD, POST");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET {
        let params = query_params(&parts.uri);
        let limit = int_query(&params, "limit", 100, 1, 1000);
        let offset = int_query(&params, "offset", 0, 0, 1_000_000);
        let response = match state
            .store
            .list_facts_async(limit as usize, offset as usize)
            .await
        {
            Ok(facts) => json_response(StatusCode::OK, &json!({"facts": facts})),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    // Starlette auto-adds HEAD to the GET route, and the Python handler only
    // special-cases GET, so HEAD falls through to the create-fact branch.
    if method == Method::POST || method == Method::HEAD {
        let data = match read_json_object(body).await {
            Ok(Some(data)) => data,
            Ok(None) => {
                return maybe_head(
                    json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid JSON object",
                        "gateway_error",
                    ),
                    &method,
                );
            }
            Err(err) => {
                error!(error = %err, "failed reading request body");
                return maybe_head(internal_error(err), &method);
            }
        };
        let content = match data.get("content") {
            Some(Value::String(content)) if !content.trim().is_empty() => content.clone(),
            _ => {
                return maybe_head(
                    json_error(
                        StatusCode::BAD_REQUEST,
                        "content must be a non-empty string",
                        "gateway_error",
                    ),
                    &method,
                );
            }
        };
        let key = match data.get("key") {
            None | Some(Value::Null) => None,
            Some(Value::String(key)) => Some(key.clone()),
            Some(_) => {
                return maybe_head(
                    json_error(
                        StatusCode::BAD_REQUEST,
                        "key must be a string or null",
                        "gateway_error",
                    ),
                    &method,
                );
            }
        };
        let pinned = match data.get("pinned") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(value)) => Some(*value),
            Some(_) => {
                return maybe_head(
                    json_error(
                        StatusCode::BAD_REQUEST,
                        "pinned must be a boolean or null",
                        "gateway_error",
                    ),
                    &method,
                );
            }
        };
        let source = match data.get("source") {
            None | Some(Value::Null) => None,
            Some(Value::String(source)) => Some(source.clone()),
            Some(_) => {
                return maybe_head(
                    json_error(
                        StatusCode::BAD_REQUEST,
                        "source must be a string or null",
                        "gateway_error",
                    ),
                    &method,
                );
            }
        };
        let response = match state
            .store
            .upsert_fact_async(&content, key.as_deref(), pinned, source.as_deref())
            .await
        {
            Ok(fact) => json_response(StatusCode::OK, &json!({"fact": fact})),
            Err(StoreError::ValueError(message)) => {
                json_error(StatusCode::BAD_REQUEST, &message, "gateway_error")
            }
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

fn numeric_path_id(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|byte| byte.is_ascii_digit())
}

async fn fact_item_route(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    request: Request,
) -> Response {
    let method = request.method().clone();
    let numeric = numeric_path_id(&raw_id);
    if is_trace_or_connect(&method) {
        return method_not_allowed(if numeric { "DELETE" } else { FALLBACK_ALLOW });
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::DELETE && numeric {
        let fact_id = match raw_id.parse::<i64>() {
            Ok(value) => value,
            Err(_) => {
                error!(fact_id = %raw_id, "fact id out of range");
                return maybe_head(
                    plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error"),
                    &method,
                );
            }
        };
        let response = match state.store.delete_fact_async(fact_id).await {
            Ok(true) => json_response(StatusCode::OK, &json!({"deleted": true, "id": fact_id})),
            Ok(false) => json_error(StatusCode::NOT_FOUND, "fact not found", "gateway_error"),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn fact_history_route(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    request: Request,
) -> Response {
    let method = request.method().clone();
    let numeric = numeric_path_id(&raw_id);
    if is_trace_or_connect(&method) {
        return method_not_allowed(if numeric { "GET, HEAD" } else { FALLBACK_ALLOW });
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if numeric && (method == Method::GET || method == Method::HEAD) {
        let fact_id = match raw_id.parse::<i64>() {
            Ok(value) => value,
            Err(_) => {
                error!(fact_id = %raw_id, "fact id out of range");
                return maybe_head(
                    plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error"),
                    &method,
                );
            }
        };
        let response = match async {
            let fact = state.store.get_fact_async(fact_id).await?;
            if fact.is_none() {
                return Ok::<_, StoreError>(None);
            }
            let history = state.store.history_for_fact_async(fact_id).await?;
            let evidence = state.store.evidence_for_fact_async(fact_id).await?;
            Ok(Some((fact, history, evidence)))
        }
        .await
        {
            Ok(Some((fact, history, evidence))) => json_response(
                StatusCode::OK,
                &json!({
                    "fact": fact,
                    "history": history,
                    "evidence_count": evidence.len(),
                    "evidence": evidence,
                }),
            ),
            Ok(None) => json_error(StatusCode::NOT_FOUND, "fact not found", "gateway_error"),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn conversations_collection_route(
    State(state): State<AppState>,
    request: Request,
) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET || method == Method::HEAD {
        let params = query_params(&parts.uri);
        let limit = int_query(&params, "limit", 100, 1, 1000);
        let offset = int_query(&params, "offset", 0, 0, 1_000_000);
        let response = match state
            .store
            .list_conversations_async(limit as usize, offset as usize)
            .await
        {
            Ok(conversations) => {
                json_response(StatusCode::OK, &json!({"conversations": conversations}))
            }
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn conversation_item_route(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    request: Request,
) -> Response {
    let method = request.method().clone();
    let numeric = numeric_path_id(&raw_id);
    if is_trace_or_connect(&method) {
        return method_not_allowed(if numeric { "DELETE" } else { FALLBACK_ALLOW });
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::DELETE && numeric {
        let conversation_id = match raw_id.parse::<i64>() {
            Ok(value) => value,
            Err(_) => {
                error!(conversation_id = %raw_id, "conversation id out of range");
                return maybe_head(
                    plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error"),
                    &method,
                );
            }
        };
        let response = match state.store.delete_conversation_async(conversation_id).await {
            Ok(true) => json_response(
                StatusCode::OK,
                &json!({"deleted": true, "id": conversation_id}),
            ),
            Ok(false) => json_error(
                StatusCode::NOT_FOUND,
                "conversation not found",
                "gateway_error",
            ),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_consolidate_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("POST");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::POST {
        let response = match state.store.requeue_failed_evidence_async().await {
            Ok(failed_reset) => {
                let queued = state.extractor.request_drain();
                json_response(
                    StatusCode::OK,
                    &json!({"failed_reset": failed_reset, "queued": queued}),
                )
            }
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn exchanges_collection_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET || method == Method::HEAD {
        let params = query_params(&parts.uri);
        let limit = int_query(&params, "limit", 100, 1, 1000);
        let offset = int_query(&params, "offset", 0, 0, 1_000_000);
        let response = match state
            .store
            .list_exchanges_async(limit as usize, offset as usize)
            .await
        {
            Ok(exchanges) => json_response(StatusCode::OK, &json!({"exchanges": exchanges})),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn exchange_item_route(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    request: Request,
) -> Response {
    let method = request.method().clone();
    let numeric = numeric_path_id(&raw_id);
    if is_trace_or_connect(&method) {
        return method_not_allowed(if numeric { "DELETE" } else { FALLBACK_ALLOW });
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::DELETE && numeric {
        let exchange_id = match raw_id.parse::<i64>() {
            Ok(value) => value,
            Err(_) => {
                error!(exchange_id = %raw_id, "exchange id out of range");
                return maybe_head(
                    plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error"),
                    &method,
                );
            }
        };
        let response = match state.store.delete_exchange_async(exchange_id).await {
            Ok(true) => json_response(StatusCode::OK, &json!({"deleted": true, "id": exchange_id})),
            Ok(false) => json_error(StatusCode::NOT_FOUND, "exchange not found", "gateway_error"),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_search_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET || method == Method::HEAD {
        let params = query_params(&parts.uri);
        let query = params.get("q").cloned().unwrap_or_default();
        let limit = int_query(&params, "limit", 8, 1, 100);
        let tokens = tokenize_for_search(&query);
        if tokens.is_empty() {
            let response = json_response(StatusCode::OK, &json!({"facts": [], "exchanges": []}));
            return maybe_head(response, &method);
        }
        let match_query = build_fts_match(tokens);
        let response = match async {
            let facts = state
                .store
                .search_facts_async(&match_query, limit as usize)
                .await?;
            let exchanges = state
                .store
                .search_exchanges_async(&match_query, limit as usize)
                .await?;
            Ok::<_, StoreError>((facts, exchanges))
        }
        .await
        {
            Ok((facts, exchanges)) => json_response(
                StatusCode::OK,
                &json!({"facts": facts, "exchanges": exchanges}),
            ),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_stats_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET || method == Method::HEAD {
        let response = match state.store.stats_async().await {
            Ok(stats) => json_response(StatusCode::OK, &stats),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_export_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("GET, HEAD");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::GET || method == Method::HEAD {
        let response = match state.store.export_data_async().await {
            Ok(data) => json_response(StatusCode::OK, &data),
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn memory_import_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("POST");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method == Method::POST {
        let data = match read_json_object(body).await {
            Ok(Some(data)) => data,
            Ok(None) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid JSON object",
                    "gateway_error",
                );
            }
            Err(err) => {
                error!(error = %err, "failed reading request body");
                return internal_error(err);
            }
        };
        let payload = Value::Object(data);
        let response = match state.store.import_data_async(&payload).await {
            Ok(result) => json_response(StatusCode::OK, &result),
            Err(StoreError::ValueError(message)) => {
                json_error(StatusCode::BAD_REQUEST, &message, "gateway_error")
            }
            Err(err) => internal_error(err),
        };
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

// ---------------------------------------------------------------------------
// Chat injection and archive
// ---------------------------------------------------------------------------

fn find_last_user_index(messages: &[Value]) -> Option<usize> {
    for (index, message) in messages.iter().enumerate().rev() {
        if message
            .as_object()
            .and_then(|object| object.get("role"))
            .and_then(Value::as_str)
            == Some("user")
        {
            return Some(index);
        }
    }
    None
}

fn insert_silent_policy(messages: &[Value], enabled: bool) -> Vec<Value> {
    let mut working = messages.to_vec();
    if !enabled {
        return working;
    }
    let mut insert_at = 0usize;
    while insert_at < working.len() {
        let role = working[insert_at]
            .as_object()
            .and_then(|object| object.get("role"))
            .and_then(Value::as_str);
        if matches!(role, Some("system" | "developer")) {
            insert_at += 1;
        } else {
            break;
        }
    }
    working.insert(
        insert_at,
        json!({"role": "system", "content": SILENT_SENSEN_POLICY}),
    );
    working
}

async fn build_memory_for_request(
    state: &AppState,
    guard_body: &Value,
    candidates: &[crate::retrieval::Candidate],
) -> Option<RenderedBlock> {
    let config = &state.config;
    let mut n_ctx = state.upstream.get_n_ctx(false).await;
    if n_ctx.is_none() {
        n_ctx = Some(config.n_ctx_fallback);
    }
    let n_ctx = n_ctx.unwrap_or(config.n_ctx_fallback);
    let prompt_tokens = estimate_request_tokens(guard_body) as i128;
    let max_tokens = guard_body.get("max_tokens");
    let reserve: i128 = match max_tokens {
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                if value > 0 {
                    i128::from(value)
                } else {
                    i128::from(config.reserve_tokens)
                }
            } else if let Some(value) = number.as_u64() {
                if value > 0 {
                    i128::from(value)
                } else {
                    i128::from(config.reserve_tokens)
                }
            } else if let Some(value) = number.as_f64() {
                // JSON integer literals above u64::MAX are parsed by serde_json
                // as integral f64. Python treats them as arbitrarily large ints
                // (an effectively unbounded reserve rather than the default).
                if value.is_finite()
                    && value > 0.0
                    && value.fract() == 0.0
                    && value >= i64::MAX as f64
                {
                    i128::from(i64::MAX)
                } else {
                    i128::from(config.reserve_tokens)
                }
            } else {
                i128::from(config.reserve_tokens)
            }
        }
        _ => i128::from(config.reserve_tokens),
    };
    // Python integers are unbounded; use i128 so a huge max_tokens or prompt
    // cannot overflow the reserve arithmetic.
    let available = i128::from(n_ctx) - prompt_tokens - reserve;
    if available < 32 {
        return None;
    }
    let candidates = Arc::new(candidates.to_vec());
    let budget = config.memory_char_budget;
    let candidates_for_first = candidates.clone();
    let block = match tokio::task::spawn_blocking(move || {
        render_block(&candidates_for_first, budget)
    })
    .await
    {
        Ok(block) => block?,
        Err(err) => {
            error!(error = %err, "memory block rendering failed");
            return None;
        }
    };
    let memory_tokens: i128 = match state.upstream.count_tokens(&block.text).await {
        Some(count) => count as i128,
        None => estimate_tokens(&block.text) as i128,
    };
    if memory_tokens > available {
        let ratio = if memory_tokens > 0 {
            available as f64 / memory_tokens as f64
        } else {
            0.0
        };
        let mut new_budget = ((block.text.chars().count() as f64) * ratio * 0.9) as i64;
        new_budget = new_budget.max(100);
        if new_budget >= block.text.chars().count() as i64 {
            new_budget = (((block.text.chars().count() as f64) * 0.8) as i64).max(100);
        }
        let candidates_for_retry = candidates.clone();
        let block = match tokio::task::spawn_blocking(move || {
            render_block(&candidates_for_retry, new_budget as usize)
        })
        .await
        {
            Ok(block) => block?,
            Err(err) => {
                error!(error = %err, "memory block rendering failed");
                return None;
            }
        };
        let counted = state.upstream.count_tokens(&block.text).await;
        let memory_tokens: i128 = match counted {
            Some(count) => count as i128,
            None => estimate_tokens(&block.text) as i128,
        };
        if memory_tokens > available {
            return None;
        }
        return Some(block);
    }
    Some(block)
}

struct ArchivePendingGuard {
    state: AppState,
}

impl Drop for ArchivePendingGuard {
    fn drop(&mut self) {
        if self.state.archive_pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.archive_idle.notify_waiters();
        }
    }
}

#[derive(Clone)]
struct ArchiveContext {
    user_text: String,
    conversation_key: Option<String>,
    source_messages: Arc<Vec<Value>>,
    source_model: Option<String>,
}

fn is_truthy_value(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn recent_conversation_pairs(messages: &[Value]) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut last_user: Option<String> = None;
    for message in messages {
        let Some(role) = message.get("role").and_then(Value::as_str) else {
            continue;
        };
        match role {
            "user" => {
                let text = user_text_from_message(message);
                last_user = (!text.is_empty()).then_some(text);
            }
            "assistant" => {
                if message.get("tool_calls").is_some_and(is_truthy_value) {
                    continue;
                }
                let Some(user_text) = last_user.take() else {
                    continue;
                };
                let assistant_text = message_text_parts(message).join("\n");
                if !assistant_text.is_empty() {
                    pairs.push((user_text, assistant_text));
                }
            }
            _ => {}
        }
    }
    pairs
}

async fn resolve_conversation_key(
    state: &AppState,
    header_hint: Option<String>,
    messages: &[Value],
) -> Option<String> {
    if header_hint.is_some() {
        return header_hint;
    }
    if !state.config.session_summary {
        return None;
    }
    let pairs = recent_conversation_pairs(messages);
    for (user_text, assistant_text) in pairs.iter().rev().take(4) {
        match state
            .store
            .conversation_key_for_pair_async(user_text, assistant_text)
            .await
        {
            Ok(Some(key)) => return Some(key),
            Ok(None) => {}
            Err(err) => {
                error!(error = %err, "failed to resolve conversation key");
                break;
            }
        }
    }
    None
}

fn spawn_archive_finalize(
    state: &AppState,
    assistant_text: String,
    archive: ArchiveContext,
) -> JoinHandle<()> {
    state.archive_pending.fetch_add(1, Ordering::AcqRel);
    let state = state.clone();
    tokio::spawn(async move {
        let _guard = ArchivePendingGuard {
            state: state.clone(),
        };
        let mut conversation_key = archive.conversation_key;
        if conversation_key.is_none() && state.config.session_summary {
            conversation_key = Some(format!(
                "auto:{}",
                pair_hash(&archive.user_text, &assistant_text)
            ));
        }
        let added = state
            .store
            .add_exchange_async(
                &archive.user_text,
                &assistant_text,
                conversation_key.as_deref(),
                None,
            )
            .await;
        let exchange_id = match added {
            Ok((_inserted, id)) => id,
            Err(err) => {
                error!(error = %err, "failed to store completed exchange");
                return;
            }
        };
        if !state.config.auto_extract {
            return;
        }
        let conversation = build_visible_conversation(
            &archive.source_messages,
            &assistant_text,
            state.config.extract_context_messages,
            state.config.extract_context_chars,
        );
        state.extractor.submit_archived(
            conversation,
            archive.source_model,
            exchange_id,
            conversation_key,
            None,
        );
    })
}

async fn chat_route(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed("POST");
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    if method != Method::POST {
        return proxy_from_request(&state, parts, body).await;
    }
    handle_chat(state, parts, body).await
}

async fn handle_chat(state: AppState, parts: Parts, body: Body) -> Response {
    let config = &state.config;
    let declared = declared_length(&parts.headers);
    if declared.is_none() || declared.unwrap_or(0) > config.max_body_bytes as i64 {
        return proxy_from_request(&state, parts, body).await;
    }
    let declared = declared.unwrap_or(0);
    let _permit = if declared > config.large_body_bytes as i64 {
        match state.large_body_gate.clone().acquire_owned().await {
            Ok(permit) => Some(permit),
            Err(err) => {
                error!(error = %err, "large-body gate closed");
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal Server Error",
                    "gateway_error",
                );
            }
        }
    } else {
        None
    };

    let raw_body = match read_limited_body(body, config.max_body_bytes).await {
        Ok(body) => body,
        Err(BodyReadError::TooLarge) => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large",
                "gateway_error",
            );
        }
        Err(BodyReadError::Other(err)) => {
            error!(error = %err, "failed reading chat request body");
            return plain_text_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error");
        }
    };

    let parsed: Value = match std::str::from_utf8(&raw_body)
        .ok()
        .and_then(|text| serde_json::from_str(text).ok())
    {
        Some(value) => value,
        None => return proxy_with_body(&state, parts, raw_body).await,
    };
    let body_map = match parsed.as_object() {
        Some(map) => map,
        None => return proxy_with_body(&state, parts, raw_body).await,
    };
    let original_messages = match body_map.get("messages").and_then(Value::as_array) {
        Some(messages) => messages,
        None => return proxy_with_body(&state, parts, raw_body).await,
    };
    let Some(original_user_index) = find_last_user_index(original_messages) else {
        return proxy_with_body(&state, parts, raw_body).await;
    };
    let last_user = &original_messages[original_user_index];
    let user_text = user_text_from_message(last_user);
    if user_text.trim().is_empty() {
        return proxy_with_body(&state, parts, raw_body).await;
    }
    let query_text = user_query_text(last_user);
    let conversation_hint = conversation_hint(&parts.headers);
    let source_model = body_map
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.trim().is_empty())
        .map(str::to_owned);

    // A new chat waits for pending extraction before retrieving facts.
    state
        .wait_for_memory_idle(seconds(config.extract_wait_seconds))
        .await;

    let conversation_key = resolve_conversation_key(
        &state,
        conversation_hint,
        &original_messages[..original_user_index],
    )
    .await;

    let question_guard = if config.question_guard {
        question_guard_for_history(&original_messages[..original_user_index])
    } else {
        None
    };
    let mut working_messages = insert_silent_policy(original_messages, config.silent_memory);
    if let Some(guard) = question_guard {
        let Some(index) = find_last_user_index(&working_messages) else {
            return proxy_with_body(&state, parts, raw_body).await;
        };
        working_messages.insert(index, json!({"role": "system", "content": guard}));
    }
    let Some(working_user_index) = find_last_user_index(&working_messages) else {
        return proxy_with_body(&state, parts, raw_body).await;
    };

    let source_messages = Arc::new(original_messages.to_vec());
    let mut block: Option<RenderedBlock> = None;
    let collection = {
        let store = state.store.clone();
        let messages = source_messages.clone();
        let query = query_text.clone();
        let options = CollectOptions {
            top_facts: config.top_facts,
            top_exchanges: config.top_exchanges,
            recent_auto_facts: config.recent_auto_facts,
            include_exchanges: config.inject_exchanges,
            session_summary: config.session_summary,
            session_chars: config.session_chars,
            recall_turns: config.recall_turns,
            conversation_key: conversation_key.clone(),
        };
        tokio::task::spawn_blocking(move || collect_candidates(&store, &messages, &query, &options))
            .await
    };
    match collection {
        Ok(Ok(candidates)) => {
            if !candidates.is_empty() {
                let mut guard_body = body_map.clone();
                guard_body.insert(
                    "messages".to_owned(),
                    Value::Array(working_messages.clone()),
                );
                block =
                    build_memory_for_request(&state, &Value::Object(guard_body), &candidates).await;
            }
        }
        Ok(Err(err)) => {
            error!(error = %err, "memory retrieval or injection failed");
        }
        Err(err) => {
            error!(error = %err, "memory retrieval or injection failed");
        }
    }

    let mut final_messages = working_messages;
    if let Some(block) = &block {
        final_messages.insert(
            working_user_index,
            json!({"role": "system", "content": block.text.clone()}),
        );
    }
    let out_bytes: Bytes = if block.is_some() || config.silent_memory || question_guard.is_some() {
        let mut injected_body = body_map.clone();
        injected_body.insert("messages".to_owned(), Value::Array(final_messages));
        match serde_json::to_vec(&Value::Object(injected_body)) {
            Ok(encoded) => Bytes::from(encoded),
            Err(err) => {
                error!(error = %err, "could not serialize memory-injected request");
                raw_body
            }
        }
    } else {
        raw_body
    };
    let archive = ArchiveContext {
        user_text,
        conversation_key,
        source_messages,
        source_model,
    };

    send_chat_upstream(&state, &parts.uri, &parts.headers, out_bytes, archive).await
}

async fn send_chat_upstream(
    state: &AppState,
    uri: &Uri,
    request_headers: &HeaderMap,
    out_bytes: Bytes,
    archive: ArchiveContext,
) -> Response {
    let url = upstream_url(state, uri);
    let mut headers = filter_request_headers(request_headers, true);
    if !headers.contains_key(CONTENT_TYPE) {
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    let response = match state
        .upstream
        .client()
        .post(url)
        .headers(headers)
        .body(out_bytes)
        .send()
        .await
    {
        Ok(response) => response,
        Err(err) => {
            warn!(error = %err, "upstream chat request failed");
            return json_error(
                StatusCode::BAD_GATEWAY,
                "upstream unavailable",
                "upstream_error",
            );
        }
    };

    let status = response.status();
    let response_headers = filter_response_headers(response.headers());
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ok_status = status.is_success();

    if content_type.contains("text/event-stream") {
        let capture = AssistantCapture::new(state.config.max_archive_chars);
        let upstream_stream: BoxStream<'static, Result<Bytes, reqwest::Error>> =
            response.bytes_stream().boxed();
        let stream_state = SseStreamState {
            stream: upstream_stream,
            capture,
            state: state.clone(),
            archive,
            ok_status,
            done: false,
        };
        let relay = stream::unfold(stream_state, |mut stream_state| async move {
            if stream_state.done {
                return None;
            }
            match stream_state.stream.next().await {
                Some(Ok(chunk)) => {
                    stream_state.capture.feed_bytes(&chunk);
                    Some((Ok(chunk), stream_state))
                }
                Some(Err(err)) => {
                    warn!(error = %err, "chat SSE relay interrupted");
                    stream_state.done = true;
                    let io_error = std::io::Error::other(err.to_string());
                    Some((Err(io_error), stream_state))
                }
                None => {
                    stream_state.done = true;
                    stream_state.capture.finish();
                    if stream_state.ok_status
                        && let Some(final_text) = stream_state.capture.visible_text()
                    {
                        let handle = spawn_archive_finalize(
                            &stream_state.state,
                            final_text,
                            stream_state.archive.clone(),
                        );
                        // The finalization task is detached (tokio::spawn):
                        // dropping this relay future on client disconnect
                        // cannot cancel the DB write or extraction queue.
                        let _ = handle.await;
                    }
                    None
                }
            }
        });
        let mut response = Response::new(Body::from_stream(relay));
        *response.status_mut() = status;
        *response.headers_mut() = response_headers;
        return response;
    }

    let encoding_headers = response.headers().clone();
    let response_body = match response.bytes().await {
        Ok(body) => body,
        Err(err) => {
            warn!(error = %err, "failed reading upstream chat response");
            return json_error(
                StatusCode::BAD_GATEWAY,
                "upstream response failed",
                "upstream_error",
            );
        }
    };
    let response_body = match decode_content_encoding(&encoding_headers, response_body) {
        Ok(body) => body,
        Err(err) => {
            warn!(error = %err, "failed reading upstream chat response");
            return json_error(
                StatusCode::BAD_GATEWAY,
                "upstream response failed",
                "upstream_error",
            );
        }
    };
    if ok_status
        && content_type.contains("application/json")
        && let Some(final_text) = extract_nonstream(&response_body, state.config.max_archive_chars)
    {
        let handle = spawn_archive_finalize(state, final_text, archive);
        let _ = handle.await;
    }
    let mut response = Response::new(Body::from(response_body.clone()));
    *response.status_mut() = status;
    *response.headers_mut() = response_headers;
    response
        .headers_mut()
        .insert(CONTENT_LENGTH, HeaderValue::from(response_body.len()));
    response
}

struct SseStreamState {
    stream: BoxStream<'static, Result<Bytes, reqwest::Error>>,
    capture: AssistantCapture,
    state: AppState,
    archive: ArchiveContext,
    ok_status: bool,
    done: bool,
}

// ---------------------------------------------------------------------------
// Transparent proxy
// ---------------------------------------------------------------------------

enum ProxyBody {
    None,
    Stream(Body),
    Bytes(Bytes),
}

async fn proxy_fallback(State(state): State<AppState>, request: Request) -> Response {
    let method = request.method().clone();
    if is_trace_or_connect(&method) {
        return method_not_allowed(FALLBACK_ALLOW);
    }
    let (parts, body) = request.into_parts();
    if let Some(response) = authorize(&state, &parts.headers) {
        return maybe_head(response, &method);
    }
    proxy_from_request(&state, parts, body).await
}

async fn proxy_from_request(state: &AppState, parts: Parts, body: Body) -> Response {
    let has_body = parts.headers.get(CONTENT_LENGTH).is_some()
        || parts.headers.get(TRANSFER_ENCODING).is_some();
    let proxy_body = if has_body {
        ProxyBody::Stream(body)
    } else {
        ProxyBody::None
    };
    proxy_request(state, &parts.method, &parts.uri, &parts.headers, proxy_body).await
}

async fn proxy_with_body(state: &AppState, parts: Parts, body: Bytes) -> Response {
    proxy_request(
        state,
        &parts.method,
        &parts.uri,
        &parts.headers,
        ProxyBody::Bytes(body),
    )
    .await
}

async fn proxy_request(
    state: &AppState,
    method: &Method,
    uri: &Uri,
    request_headers: &HeaderMap,
    body: ProxyBody,
) -> Response {
    let url = upstream_url(state, uri);
    let strip_content_length = matches!(body, ProxyBody::Bytes(_));
    let headers = filter_request_headers(request_headers, strip_content_length);
    let reqwest_method =
        reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::GET);
    let mut builder = state
        .upstream
        .client()
        .request(reqwest_method, url)
        .headers(headers);
    match body {
        ProxyBody::None => {}
        ProxyBody::Stream(stream_body) => {
            let stream = stream_body
                .into_data_stream()
                .map_err(std::io::Error::other);
            builder = builder.body(reqwest::Body::wrap_stream(stream));
        }
        ProxyBody::Bytes(bytes) => {
            builder = builder.body(bytes);
        }
    }
    let response = match builder.send().await {
        Ok(response) => response,
        Err(err) => {
            warn!(error = %err, "upstream proxy request failed");
            return json_error(
                StatusCode::BAD_GATEWAY,
                "upstream unavailable",
                "upstream_error",
            );
        }
    };
    let status = response.status();
    let response_headers = filter_response_headers(response.headers());
    let relay = response
        .bytes_stream()
        .map_err(|err| std::io::Error::other(err.to_string()));
    let mut relay_response = Response::new(Body::from_stream(relay));
    *relay_response.status_mut() = status;
    *relay_response.headers_mut() = response_headers;
    relay_response
}

// ---------------------------------------------------------------------------
// Wait helper
// ---------------------------------------------------------------------------

async fn wait_counter_zero(counter: &AtomicUsize, idle: &Notify, timeout: Duration) -> bool {
    if counter.load(Ordering::Acquire) == 0 {
        return true;
    }
    if timeout.is_zero() {
        return false;
    }
    let sleep = tokio::time::sleep(timeout);
    tokio::pin!(sleep);
    loop {
        let notified = idle.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if counter.load(Ordering::Acquire) == 0 {
            return true;
        }
        tokio::select! {
            _ = &mut notified => {}
            _ = &mut sleep => return false,
        }
    }
}
