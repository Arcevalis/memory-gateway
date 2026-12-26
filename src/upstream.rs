//! HTTP client and probes for the OpenAI-compatible upstream server.
//!
//! Mirrors the Python `upstream.py`: raw `/health` forwarding, `/props` n_ctx discovery
//! with TTL caching and a probe lock, and `/tokenize` token counting.

use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use reqwest::StatusCode;
use reqwest::header::{CONTENT_ENCODING, CONTENT_TYPE, HeaderMap};
use serde_json::{Map, Value};

const UNREACHABLE_BODY: &[u8] = b"{\"status\":\"error\",\"error\":\"upstream unreachable\"}";

/// Client for the upstream chat server's probe and utility endpoints.
#[derive(Clone)]
pub struct UpstreamClient {
    inner: Arc<Inner>,
}

struct Inner {
    base_url: String,
    client: reqwest::Client,
    probe_timeout: Duration,
    props_ttl: Duration,
    cache: Mutex<Cache>,
    probe_lock: tokio::sync::Mutex<()>,
}

#[derive(Default)]
struct Cache {
    n_ctx: Option<(i64, Instant)>,
}

enum ProbeResult {
    /// The probe returned a positive n_ctx.
    Found(i64),
    /// The upstream answered but did not provide a new n_ctx.
    Missing,
    /// The probe failed (transport, timeout, or invalid JSON).
    Failed,
}

impl Inner {
    /// Returns the cached n_ctx only while it is still within the TTL.
    fn fresh_n_ctx(&self) -> Option<i64> {
        let cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
        let (value, timestamp) = cache.n_ctx?;
        (Instant::now().saturating_duration_since(timestamp) < self.props_ttl).then_some(value)
    }

    /// Returns the cached n_ctx even when it is stale.
    fn cached_n_ctx(&self) -> Option<i64> {
        self.cache
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .n_ctx
            .map(|(value, _)| value)
    }

    fn store_n_ctx(&self, value: i64) {
        let mut cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
        cache.n_ctx = Some((value, Instant::now()));
    }
}

/// Mirrors Python `_positive_int`: positive JSON integers and integral positive floats.
///
/// Booleans are excluded. Values that do not fit in `i64` cannot be represented by the
/// Rust API and are treated as absent.
fn positive_int(value: Option<&Value>) -> Option<i64> {
    let Some(Value::Number(number)) = value else {
        return None;
    };
    if let Some(integer) = number.as_i64() {
        return (integer > 0).then_some(integer);
    }
    if let Some(unsigned) = number.as_u64() {
        return i64::try_from(unsigned).ok().filter(|integer| *integer > 0);
    }
    let float = number.as_f64()?;
    // `i64::MAX as f64` rounds up to 2^63, so this excludes values that would saturate.
    if float.is_finite() && float > 0.0 && float.fract() == 0.0 && float < i64::MAX as f64 {
        let integer = float as i64;
        return (integer > 0).then_some(integer);
    }
    None
}

/// Mirrors Python `_find_n_ctx`.
fn find_n_ctx(value: &Value) -> Option<i64> {
    find_n_ctx_object(value.as_object()?)
}

fn find_n_ctx_object(object: &Map<String, Value>) -> Option<i64> {
    if let Some(default_settings) = object
        .get("default_generation_settings")
        .and_then(Value::as_object)
    {
        if let Some(nested) = positive_int(default_settings.get("n_ctx")) {
            return Some(nested);
        }
        if let Some(nested) = find_n_ctx_object(default_settings) {
            return Some(nested);
        }
    }
    if let Some(direct) = positive_int(object.get("n_ctx")) {
        return Some(direct);
    }
    for (key, value) in object {
        // The default_generation_settings subtree was already searched exhaustively above,
        // so re-walking it here would be redundant.
        if key == "default_generation_settings" {
            continue;
        }
        if let Some(nested) = value.as_object().and_then(find_n_ctx_object) {
            return Some(nested);
        }
    }
    None
}

impl UpstreamClient {
    /// Builds the client.
    ///
    /// `probe_timeout` is applied per probe request. No default total or read timeout is
    /// configured, so long-lived streaming generations are not cut off. `stream_connect_timeout`
    /// is the client-wide connect timeout.
    pub fn new(
        base_url: &str,
        probe_timeout: Duration,
        stream_connect_timeout: Duration,
        props_ttl: Duration,
    ) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(stream_connect_timeout)
            // Mirrors httpx Limits(max_connections=100, max_keepalive_connections=20) and
            // its default 5 second keepalive expiry.
            .pool_max_idle_per_host(20)
            .pool_idle_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            inner: Arc::new(Inner {
                base_url: base_url.trim_end_matches('/').to_owned(),
                client,
                probe_timeout,
                props_ttl,
                cache: Mutex::new(Cache::default()),
                probe_lock: tokio::sync::Mutex::new(()),
            }),
        })
    }

    /// Base URL with trailing slashes stripped, mirroring Python `rstrip("/")`.
    pub fn base_url(&self) -> &str {
        &self.inner.base_url
    }

    /// The underlying HTTP client, shared with streaming relay and extraction.
    pub fn client(&self) -> &reqwest::Client {
        &self.inner.client
    }

    async fn probe_health(&self) -> Result<(u16, Bytes, String), String> {
        let response = self
            .inner
            .client
            .get(format!("{}/health", self.inner.base_url))
            .timeout(self.inner.probe_timeout)
            .send()
            .await
            .map_err(|err| err.to_string())?;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("application/json")
            .to_owned();
        let headers = response.headers().clone();
        let body = response.bytes().await.map_err(|err| err.to_string())?;
        let body = decode_content_encoding(&headers, body)?;
        Ok((status, body, content_type))
    }

    /// Probes `/health` and returns the raw upstream response.
    ///
    /// Returns `(true, status, body, content_type)` for any HTTP response, including non-2xx.
    /// On a transport failure or timeout, logs a warning and returns
    /// `(false, 503, {"status":"error","error":"upstream unreachable"}, "application/json")`.
    pub async fn health(&self) -> (bool, u16, Bytes, String) {
        match self.probe_health().await {
            Ok((status, body, content_type)) => (true, status, body, content_type),
            Err(_) => {
                tracing::warn!("upstream health probe failed");
                (
                    false,
                    503,
                    Bytes::from_static(UNREACHABLE_BODY),
                    "application/json".to_owned(),
                )
            }
        }
    }

    /// True when the upstream is reachable and answered with a 2xx status.
    pub async fn is_healthy(&self) -> bool {
        let (reachable, status, _, _) = self.health().await;
        reachable && (200..300).contains(&status)
    }

    async fn probe_n_ctx(&self) -> ProbeResult {
        let response = self
            .inner
            .client
            .get(format!("{}/props", self.inner.base_url))
            .timeout(self.inner.probe_timeout)
            .send()
            .await;
        let Ok(response) = response else {
            return ProbeResult::Failed;
        };
        let status = response.status();
        let headers = response.headers().clone();
        let Ok(body) = response.bytes().await else {
            return ProbeResult::Failed;
        };
        if status != StatusCode::OK {
            return ProbeResult::Missing;
        }
        let Ok(body) = decode_content_encoding(&headers, body) else {
            return ProbeResult::Failed;
        };
        let Ok(data) = serde_json::from_slice::<Value>(&body) else {
            return ProbeResult::Failed;
        };
        match find_n_ctx(&data) {
            Some(n_ctx) => ProbeResult::Found(n_ctx),
            None => ProbeResult::Missing,
        }
    }

    /// Probes `/props` for n_ctx, using a TTL cache and a probe lock.
    ///
    /// A fresh cached value is returned without probing unless `force` is true. Concurrent
    /// non-forced callers share one probe: the lock is re-checked after acquiring it. Probe
    /// failures log a warning and fall back to the cached value even when stale; `None` is
    /// returned only if no value has ever been discovered.
    pub async fn get_n_ctx(&self, force: bool) -> Option<i64> {
        if !force && let Some(n_ctx) = self.inner.fresh_n_ctx() {
            return Some(n_ctx);
        }
        let _probe_guard = self.inner.probe_lock.lock().await;
        if !force && let Some(n_ctx) = self.inner.fresh_n_ctx() {
            return Some(n_ctx);
        }
        match self.probe_n_ctx().await {
            ProbeResult::Found(n_ctx) => self.inner.store_n_ctx(n_ctx),
            ProbeResult::Missing => {}
            ProbeResult::Failed => tracing::warn!("upstream props probe failed"),
        }
        self.inner.cached_n_ctx()
    }

    /// Counts tokens by POSTing `{"content": text}` to `/tokenize`.
    ///
    /// Returns the length of the `tokens` list from a 200 JSON object response; any error,
    /// non-200 status, or unexpected shape returns `None`.
    pub async fn count_tokens(&self, text: &str) -> Option<usize> {
        let response = self
            .inner
            .client
            .post(format!("{}/tokenize", self.inner.base_url))
            .timeout(self.inner.probe_timeout)
            .json(&serde_json::json!({ "content": text }))
            .send()
            .await
            .ok()?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.bytes().await.ok()?;
        if status != StatusCode::OK {
            return None;
        }
        let body = decode_content_encoding(&headers, body).ok()?;
        let data: Value = serde_json::from_slice(&body).ok()?;
        data.get("tokens")?.as_array().map(Vec::len)
    }

    /// Mirrors Python `aclose`; the reqwest client is dropped with the last clone, so this
    /// is a no-op.
    pub async fn close(&self) {}
}

/// Decodes a buffered upstream response body according to `Content-Encoding`.
///
/// This mirrors httpx's automatic gzip/deflate decoding for buffered reads
/// (`/health`, `/props`, `/tokenize`, extraction, non-streaming chat). Raw
/// streaming relay paths do not call this helper, matching httpx `aiter_raw`.
/// Unknown encoding tokens are skipped like httpx does when a decoder is not
/// installed; malformed compressed bodies return an error so buffered callers
/// can fail the request the same way httpx raises `DecodingError`.
pub fn decode_content_encoding(headers: &HeaderMap, body: Bytes) -> Result<Bytes, String> {
    let mut encodings: Vec<String> = Vec::new();
    for value in headers.get_all(CONTENT_ENCODING).iter() {
        let raw = value
            .to_str()
            .map_err(|_| "invalid upstream content-encoding header".to_owned())?;
        for encoding in raw.split(',') {
            let encoding = encoding.trim();
            if !encoding.is_empty() {
                encodings.push(encoding.to_ascii_lowercase());
            }
        }
    }
    let mut decoders: Vec<&str> = Vec::new();
    for encoding in &encodings {
        match encoding.as_str() {
            "gzip" | "x-gzip" => decoders.push("gzip"),
            "deflate" => decoders.push("deflate"),
            "identity" => {}
            other => {
                tracing::debug!(encoding = %other, "ignoring unsupported upstream content-encoding");
            }
        }
    }
    if decoders.is_empty() {
        return Ok(body);
    }
    let mut current = body.to_vec();
    for encoding in decoders.into_iter().rev() {
        let decoded = match encoding {
            "gzip" => decode_reader(GzDecoder::new(current.as_slice())),
            "deflate" => decode_reader(ZlibDecoder::new(current.as_slice()))
                .or_else(|| decode_reader(DeflateDecoder::new(current.as_slice()))),
            _ => None,
        };
        let Some(decoded) = decoded else {
            return Err(format!(
                "failed to decode upstream content-encoding {encoding}"
            ));
        };
        current = decoded;
    }
    Ok(Bytes::from(current))
}

fn decode_reader(mut reader: impl Read) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    reader.read_to_end(&mut output).ok().map(|_| output)
}
