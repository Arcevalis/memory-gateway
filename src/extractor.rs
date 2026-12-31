//! Hidden memory extraction: prompt construction, update parsing/application,
//! and the single background worker that turns visible turns into curated facts.
//!
//! This is a behavior-preserving port of `src/sensen/extractor.py`.
//! Extraction runs in a single lazy Tokio task; its output is written to the
//! store only and is never returned to clients.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex as TokioMutex;
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;

use crate::config::Config;
use crate::consolidation::{
    CONSOLIDATION_SYSTEM_PROMPT, MERGE_CONFIRM_SYSTEM_PROMPT, build_candidate_prompt,
    build_merge_confirmation_prompt, build_plan, candidates_for_evidence, parse_merge_confirmation,
    parse_verdict,
};
use crate::retrieval::{clip_text, message_text_parts, normalize_text, user_text_from_message};
use crate::store::{
    CandidateFact, ConsolidationCounts, Evidence, Fact, MemoryStore, MergeFactPlan, NewEvidence,
    StoreError,
};
use crate::upstream::{UpstreamClient, decode_content_encoding};

/// Marker embedded in the extraction system prompt so the upstream mock/real
/// server can recognize internal extraction requests.
pub const EXTRACTION_MARKER: &str = "SENSEN_EXTRACTOR_V1";

/// Extraction system prompt (single braces).
pub const EXTRACTION_SYSTEM_PROMPT: &str = r#"[SENSEN_EXTRACTOR_V1]
You maintain long-term memory for a personal assistant. Read the existing memories, the prior conversation summary, and the recent conversation, and propose candidate memories and explicit forget requests. A separate consolidation step judges each candidate against the existing memory bank before it becomes a fact.

Return ONLY one JSON object, with no markdown fences and no prose, in this exact shape:
{"remember":[{"key":"short_snake_case_key","content":"self-contained fact in third person"}],"forget":["existing_key"],"summary":"concise current-thread state, or empty to leave unchanged"}

Rules:
- Save durable, useful information: user identity, stable preferences, relationships, projects, goals, constraints, decisions, important events, and explicit requests to remember something.
- An explicit user request to remember, save, or not forget something must be saved even if it seems small.
- Use the user's messages as evidence. Assistant messages are context only; never save the assistant's reasoning, guesses, questions, options, suggestions, assumptions, or tool output as facts about the user.
- Do not save small talk, transient questions, one-off answers, unresolved choices, or details that only appear in an assistant reply.
- Do not treat in-character roleplay, fictional, hypothetical, or game-scene statements as lasting facts or preferences. Save such a detail only when the user explicitly asks to remember it or states it as a lasting preference outside the scene.
- Write each fact as a concise, self-contained statement in the third person. Replace pronouns with who they refer to. Preserve conditions and qualifications, and never merge conflicting preferences into one unconditional statement; when uncertain, save nothing.
- Give each candidate one subject and one facet. `remember` entries are candidate observations for consolidation: you may reuse an existing key from the list below as a hint, but do not try to merge or rewrite existing memories yourself and do not emit multiple candidates for the same fact.
- Use lowercase letters, digits, and underscores for keys, 2 to 60 characters.
- `forget` is for an explicit user request to forget, remove, or delete a memory. A change, correction, or replacement ("now", "actually", "instead of", or a new value) is not a forget request: emit one `remember` entry for the current value and do not list that key in `forget`.
- Never put the same key in both `remember` and `forget`. Use `forget` only when the user explicitly asks to remove that memory; do not use it for superseded or outdated values.
- Return `summary` as a concise neutral recap of the current conversation: the user's goals, settled decisions, constraints, current step, and open items stated as facts. Do not include the assistant's replies, proposals, suggestions, questions, or speculation. Remove details the user asked to forget or that were superseded. Omit it or leave it empty when nothing changed.
- If nothing is worth remembering or forgetting, return empty remember/forget arrays and omit or leave summary empty.
"#;

/// Close waits this long for the worker to drain queued jobs before aborting.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

const EVIDENCE_MAX_ATTEMPTS: i64 = 3;

/// Upper bound for timer deadlines (Tokio's timer wheel cannot represent
/// unbounded durations; a year is effectively "never" for this worker).
const MAX_TIMER_WAIT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// One visible user/assistant turn handed to the extraction model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConversationEntry {
    pub role: String,
    pub content: String,
}

/// A queued extraction unit: the visible conversation and optional model.
#[derive(Debug, Clone)]
pub struct ExtractionJob {
    pub conversation: Vec<ConversationEntry>,
    pub model: Option<String>,
    pub exchange_id: Option<i64>,
    pub conversation_key: Option<String>,
    pub observed_at: i64,
}

/// Parsed model output: raw `remember` and `forget` arrays are validated for
/// shape here and normalized item-by-item in [`apply_extraction_update`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionUpdate {
    pub remember: Vec<Value>,
    pub forget: Vec<Value>,
    pub summary: Option<String>,
}

/// Number of remember items upserted and forget keys actually deleted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExtractionCounts {
    pub remembered: usize,
    pub forgotten: usize,
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python `str.isspace()`: Unicode whitespace plus the ASCII information
/// separators U+001C..U+001F, which Rust's `char::is_whitespace` omits.
fn py_is_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\u{0009}'..='\u{000D}'
            | '\u{001C}'..='\u{001F}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// Equivalent of Python `str.strip()` with no arguments.
fn py_strip(text: &str) -> &str {
    let start = text
        .char_indices()
        .find(|(_, ch)| !py_is_whitespace(*ch))
        .map_or(text.len(), |(index, _)| index);
    py_rstrip(&text[start..])
}

/// Equivalent of Python `str.rstrip()` with no arguments.
fn py_rstrip(text: &str) -> &str {
    match text
        .char_indices()
        .rev()
        .find(|(_, ch)| !py_is_whitespace(*ch))
    {
        Some((index, ch)) => &text[..index + ch.len_utf8()],
        None => "",
    }
}

/// Split on the same line boundaries as Python's `str.splitlines()`.
fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while index < text.len() {
        let Some(ch) = text[index..].chars().next() else {
            break;
        };
        let is_break = matches!(
            ch,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            lines.push(&text[start..index]);
            index += ch.len_utf8();
            if ch == '\r' && text[index..].starts_with('\n') {
                index += 1;
            }
            start = index;
        } else {
            index += ch.len_utf8();
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Build the visible user/assistant context for memory extraction.
///
/// Mirrors `extractor.build_visible_conversation`: system, tool, and
/// assistant tool-call messages are dropped, reasoning fields are ignored, the
/// final assistant answer is appended once, and the result is windowed by
/// message count and then by Unicode character budget (counted from the end).
pub fn build_visible_conversation(
    messages: &[Value],
    final_assistant_text: &str,
    max_messages: usize,
    max_chars: usize,
) -> Vec<ConversationEntry> {
    let mut entries: Vec<ConversationEntry> = Vec::new();
    for message in messages {
        let Some(role) = message.get("role").and_then(Value::as_str) else {
            continue;
        };
        let text = match role {
            "user" => user_text_from_message(message),
            "assistant" => {
                if message.get("tool_calls").is_some_and(is_truthy) {
                    continue;
                }
                message_text_parts(message).join("\n")
            }
            _ => continue,
        };
        let text = py_strip(&text);
        if !text.is_empty() {
            entries.push(ConversationEntry {
                role: role.to_string(),
                content: text.to_string(),
            });
        }
    }

    let final_text = py_strip(final_assistant_text);
    if !final_text.is_empty() {
        let already_last = entries
            .last()
            .is_some_and(|entry| entry.role == "assistant" && entry.content == final_text);
        if !already_last {
            entries.push(ConversationEntry {
                role: "assistant".to_string(),
                content: final_text.to_string(),
            });
        }
    }

    // Python: `entries = entries[-max_messages:]`. Note that `-0` is `0`, so a
    // zero limit means "no limit" there; preserved for behavior compatibility.
    if max_messages > 0 && entries.len() > max_messages {
        entries.drain(..entries.len() - max_messages);
    }

    let mut selected: Vec<ConversationEntry> = Vec::new();
    let mut remaining: isize = isize::try_from(max_chars).unwrap_or(isize::MAX);
    for entry in entries.iter().rev() {
        if remaining <= 0 {
            break;
        }
        let mut content = entry.content.clone();
        if content.chars().count() > remaining as usize {
            content = clip_text(&content, remaining as usize);
        }
        if content.is_empty() {
            break;
        }
        remaining -= content.chars().count() as isize + 8;
        selected.push(ConversationEntry {
            role: entry.role.clone(),
            content,
        });
    }
    selected.reverse();
    selected
}

/// Build the extraction user prompt: existing keyed memories, then the recent
/// visible conversation, then the JSON instruction.
pub fn build_extraction_user_prompt(
    conversation: &[ConversationEntry],
    existing_facts: &[Fact],
    existing_fact_chars: usize,
) -> String {
    build_extraction_user_prompt_with_summary(
        conversation,
        existing_facts,
        existing_fact_chars,
        None,
        None,
    )
}

/// Build the extraction user prompt with an optional prior session summary and
/// the configured summary length.
pub fn build_extraction_user_prompt_with_summary(
    conversation: &[ConversationEntry],
    existing_facts: &[Fact],
    existing_fact_chars: usize,
    prior_summary: Option<&str>,
    summary_chars: Option<usize>,
) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push("Existing memories (key -> content):".to_string());
    // Python checks `fact.get("key")` for truthiness, so empty keys are skipped.
    let keyed: Vec<&Fact> = existing_facts
        .iter()
        .filter(|fact| fact.key.as_deref().is_some_and(|key| !key.is_empty()))
        .collect();
    if keyed.is_empty() {
        lines.push("- (none)".to_string());
    } else {
        for fact in keyed {
            let key = fact.key.as_deref().unwrap_or("");
            let content = clip_text(&fact.content, existing_fact_chars);
            lines.push(format!("- {key}: {content}"));
        }
    }
    lines.push(String::new());
    if let Some(summary_chars) = summary_chars {
        lines.push("Prior conversation summary:".to_string());
        let summary = prior_summary.unwrap_or("").trim();
        if summary.is_empty() {
            lines.push("(none)".to_string());
        } else {
            lines.push(summary.to_string());
        }
        lines.push(format!("Summary limit: {summary_chars} characters."));
        lines.push(String::new());
    }
    lines.push("Recent conversation:".to_string());
    if conversation.is_empty() {
        lines.push("USER: (no visible conversation)".to_string());
    } else {
        for entry in conversation {
            let role = entry.role.to_uppercase();
            let content = &entry.content;
            lines.push(format!("{role}: {content}"));
        }
    }
    lines.push(String::new());
    lines.push("Return the memory update JSON now.".to_string());
    lines.join("\n")
}

/// Parse the extraction model's message content into an update.
///
/// Strips markdown fences when the content starts with one, takes the first
/// `{` through the last `}` (so prose wrappers are tolerated), and requires a
/// JSON object whose `remember`/`forget` members are arrays (missing members
/// default to empty arrays).
pub fn parse_extraction_update(content: Option<&str>) -> Option<ExtractionUpdate> {
    let content = content?;
    let mut text = py_strip(content).to_string();
    if text.is_empty() {
        return None;
    }
    if text.starts_with("```") {
        let mut lines = splitlines(&text);
        if lines
            .first()
            .is_some_and(|line| py_strip(line).starts_with("```"))
        {
            lines.remove(0);
        }
        if lines
            .last()
            .is_some_and(|line| py_strip(line).starts_with("```"))
        {
            lines.pop();
        }
        text = py_strip(&lines.join("\n")).to_string();
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end < start {
        return None;
    }
    let mut data: Value = serde_json::from_str(&text[start..=end]).ok()?;
    let Value::Object(map) = data.take() else {
        return None;
    };
    let remember = map
        .get("remember")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let forget = map
        .get("forget")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let (Value::Array(remember), Value::Array(forget)) = (remember, forget) else {
        return None;
    };
    let summary = map
        .get("summary")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|summary| !summary.is_empty())
        .map(str::to_string);
    Some(ExtractionUpdate {
        remember,
        forget,
        summary,
    })
}

/// Normalize a raw key to `[a-z0-9_]`, strip surrounding underscores, cap at
/// 60 characters, and reject keys shorter than 2 characters or non-strings.
pub fn normalize_memory_key(raw: &Value) -> Option<String> {
    let raw = raw.as_str()?;
    let lowered = py_strip(raw).to_lowercase();
    let mut replaced = String::with_capacity(lowered.len());
    let mut previous_was_replacement = false;
    for ch in lowered.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' {
            replaced.push(ch);
            previous_was_replacement = false;
        } else if !previous_was_replacement {
            replaced.push('_');
            previous_was_replacement = true;
        }
    }
    let key: String = replaced.trim_matches('_').chars().take(60).collect();
    if key.chars().count() < 2 {
        None
    } else {
        Some(key)
    }
}

fn auto_key(content: &str) -> String {
    let digest = Sha256::digest(content.as_bytes());
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    format!("auto_{}", &hex[..12])
}

/// Auto-extracted memories must be declarative statements, not questions.
///
/// A self-contained fact can end with a closing quote after its question mark
/// (for example, a quoted title or question), so ignore wrapping quotes before
/// checking the final character.
fn is_question_shaped(content: &str) -> bool {
    let trimmed = content.trim_end_matches(|ch: char| {
        ch.is_whitespace() || matches!(ch, '"' | '\'' | '\u{2019}' | '\u{201d}' | '\u{00bb}')
    });
    trimmed.ends_with('?') || trimmed.ends_with('？')
}

/// Apply a parsed update to the store.
///
/// Remember items are sliced to `extract_max_items` before validation, content
/// is stripped and clipped, missing/invalid keys become `auto_<sha256[:12]>`,
/// and remember wins over forget for the same normalized key.
pub fn apply_extraction_update(
    store: &MemoryStore,
    update: &ExtractionUpdate,
    config: &Config,
) -> Result<ExtractionCounts, StoreError> {
    let mut forget_keys: Vec<String> = Vec::new();
    for raw in &update.forget {
        if let Some(key) = normalize_memory_key(raw)
            && !forget_keys.contains(&key)
        {
            forget_keys.push(key);
        }
    }

    let mut remember_items: Vec<(String, String)> = Vec::new();
    let mut remembered_keys: Vec<String> = Vec::new();
    for item in update.remember.iter().take(config.extract_max_items) {
        let Some(object) = item.as_object() else {
            continue;
        };
        let Some(raw_content) = object.get("content").and_then(Value::as_str) else {
            continue;
        };
        let stripped = py_strip(raw_content);
        if stripped.is_empty() || is_question_shaped(stripped) {
            continue;
        }
        let content = clip_text(stripped, config.extract_fact_max_chars);
        let key = match object.get("key").and_then(normalize_memory_key) {
            Some(key) => key,
            None => auto_key(&content),
        };
        if !remembered_keys.contains(&key) {
            remembered_keys.push(key.clone());
        }
        remember_items.push((key, content));
    }

    let mut remembered = 0usize;
    for (key, content) in &remember_items {
        store.upsert_fact(content, Some(key.as_str()), None, Some("auto"))?;
        remembered += 1;
    }

    let mut forgotten = 0usize;
    for key in &forget_keys {
        if remembered_keys.contains(key) {
            continue;
        }
        if store.delete_fact_by_key(key)? {
            forgotten += 1;
        }
    }

    Ok(ExtractionCounts {
        remembered,
        forgotten,
    })
}

/// Extract message content from a chat-completions JSON body: a string, or a
/// list of content parts each carrying a string `text`, concatenated in order.
pub fn response_content(data: &Value) -> Option<String> {
    let data = data.as_object()?;
    let choices = data.get("choices")?.as_array()?;
    let choice = choices.first()?.as_object()?;
    let message = choice.get("message")?.as_object()?;
    match message.get("content")? {
        Value::String(text) => Some(text.clone()),
        Value::Array(items) => {
            let parts: Vec<&str> = items
                .iter()
                .filter_map(|item| {
                    item.as_object()
                        .and_then(|object| object.get("text"))
                        .and_then(Value::as_str)
                })
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join(""))
            }
        }
        _ => None,
    }
}

enum WorkerMessage {
    Job(ExtractionJob),
    Drain,
    Shutdown,
}

struct WorkerState {
    pending: usize,
    closed: bool,
    worker: Option<JoinHandle<()>>,
}

struct Inner {
    config: Config,
    store: MemoryStore,
    upstream: UpstreamClient,
    sender: mpsc::UnboundedSender<WorkerMessage>,
    receiver: Mutex<Option<mpsc::UnboundedReceiver<WorkerMessage>>>,
    state: Mutex<WorkerState>,
    idle_notify: Notify,
    close_gate: TokioMutex<()>,
}

/// Convert a non-negative configured number of seconds into a bounded timer
/// duration. Non-positive or non-finite values yield `None`.
fn seconds_duration(seconds: f64) -> Option<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    Some(
        Duration::try_from_secs_f64(seconds)
            .unwrap_or(MAX_TIMER_WAIT)
            .min(MAX_TIMER_WAIT),
    )
}

fn build_extraction_payload(model: &str, user_prompt: &str, config: &Config) -> Value {
    // serde_json's `preserve_order` feature keeps this insertion order, matching
    // the Python dict ordering of the original payload.
    serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": false,
        "temperature": 0,
        "max_tokens": config.extract_max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": "off",
        },
    })
}

fn build_hidden_payload(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    config: &Config,
) -> Value {
    serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": false,
        "temperature": 0,
        "max_tokens": config.extract_max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": "off",
        },
    })
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

impl Inner {
    fn lock_state(&self) -> MutexGuard<'_, WorkerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Spawn the single background worker if one is not already running.
    /// Must be called with the state lock held.
    fn spawn_worker_if_needed(inner: &Arc<Inner>, state: &mut WorkerState) {
        if state
            .worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
        {
            return;
        }
        let receiver = {
            let mut guard = inner
                .receiver
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take()
        };
        let Some(receiver) = receiver else {
            return;
        };
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                let weak = Arc::downgrade(inner);
                state.worker = Some(runtime.spawn(worker_loop(weak, receiver)));
            }
            Err(_) => {
                // No Tokio runtime on this thread: keep the queue for a later
                // start()/submit() from inside the runtime.
                let mut guard = inner
                    .receiver
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = Some(receiver);
            }
        }
    }

    fn finish_job(&self) {
        let mut state = self.lock_state();
        state.pending = state.pending.saturating_sub(1);
        let idle = state.pending == 0;
        drop(state);
        if idle {
            self.idle_notify.notify_waiters();
        }
    }

    fn reset_pending(&self) {
        let mut state = self.lock_state();
        if state.pending == 0 {
            return;
        }
        state.pending = 0;
        drop(state);
        self.idle_notify.notify_waiters();
    }

    async fn extract_update(
        &self,
        job: &ExtractionJob,
        model: &str,
    ) -> Result<Option<ExtractionUpdate>, String> {
        let store = self.store.clone();
        let limit = self.config.extract_existing_fact_limit;
        let summary_enabled = self.config.session_summary;
        let key = job.conversation_key.clone();
        let (existing_facts, prior_summary) = tokio::task::spawn_blocking(move || {
            let existing_facts = store.list_facts(limit, 0)?;
            let prior_summary = if summary_enabled {
                match key.as_deref() {
                    Some(key) => store.get_conversation_by_key(key)?.map(|item| item.summary),
                    None => None,
                }
            } else {
                None
            };
            Ok::<_, StoreError>((existing_facts, prior_summary))
        })
        .await
        .map_err(|error| format!("memory extraction fact listing task failed: {error}"))?
        .map_err(|error| format!("failed to list facts for memory extraction: {error}"))?;

        let user_prompt = build_extraction_user_prompt_with_summary(
            &job.conversation,
            &existing_facts,
            self.config.extract_existing_fact_chars,
            prior_summary.as_deref(),
            self.config
                .session_summary
                .then_some(self.config.session_chars),
        );
        let payload = build_extraction_payload(model, &user_prompt, &self.config);

        let url = format!("{}/v1/chat/completions", self.upstream.base_url());
        let mut request = self.upstream.client().post(&url).json(&payload);
        if let Some(timeout) = seconds_duration(self.config.extract_timeout_seconds) {
            request = request.timeout(timeout);
        }
        let response = match request.send().await {
            Ok(response) => response,
            Err(error) => {
                tracing::warn!(error = %error, "memory extraction request failed");
                return Ok(None);
            }
        };
        let status = response.status();
        let encoding_headers = response.headers().clone();
        let body = match response.bytes().await {
            Ok(body) => body,
            Err(error) => {
                tracing::warn!(error = %error, "memory extraction request failed");
                return Ok(None);
            }
        };
        let body = match decode_content_encoding(&encoding_headers, body) {
            Ok(body) => body,
            Err(error) => {
                tracing::warn!(error = %error, "memory extraction request failed");
                return Ok(None);
            }
        };
        if status != reqwest::StatusCode::OK {
            tracing::warn!("memory extraction returned HTTP {}", status.as_u16());
            return Ok(None);
        }

        let content = match serde_json::from_slice::<Value>(&body) {
            Ok(data) => response_content(&data),
            Err(_) => None,
        };
        let Some(update) = parse_extraction_update(content.as_deref()) else {
            tracing::warn!("memory extraction returned invalid JSON");
            return Ok(None);
        };
        Ok(Some(update))
    }

    async fn apply_extracted_update(
        &self,
        job: ExtractionJob,
        model: String,
        update: ExtractionUpdate,
    ) -> Result<(), String> {
        if self.config.session_summary
            && let Some(key) = job.conversation_key.clone()
            && let Some(summary) = update.summary.as_deref()
        {
            let summary = clip_text(summary.trim(), self.config.session_chars);
            if !summary.is_empty() {
                let store = self.store.clone();
                tokio::task::spawn_blocking(move || {
                    store.upsert_conversation_summary(&key, &summary)
                })
                .await
                .map_err(|error| format!("conversation summary task failed: {error}"))?
                .map_err(|error| format!("failed to store conversation summary: {error}"))?;
            }
        }

        if !self.config.consolidate {
            let store = self.store.clone();
            let config = self.config.clone();
            let update_for_task = update.clone();
            let counts = tokio::task::spawn_blocking(move || {
                apply_extraction_update(&store, &update_for_task, &config)
            })
            .await
            .map_err(|error| format!("memory extraction apply task failed: {error}"))?
            .map_err(|error| format!("failed to apply memory extraction update: {error}"))?;
            if counts.remembered != 0 || counts.forgotten != 0 {
                tracing::info!(
                    "auto memory update: remembered={} forgotten={}",
                    counts.remembered,
                    counts.forgotten
                );
            }
            return Ok(());
        }

        let store = self.store.clone();
        let config = self.config.clone();
        let exchange_id = job.exchange_id;
        let observed_at = job.observed_at;
        let update_for_task = update;
        let (forgotten, queued) = tokio::task::spawn_blocking(move || {
            apply_consolidation_intake(
                &store,
                &update_for_task,
                &config,
                exchange_id,
                Some(model),
                observed_at,
            )
        })
        .await
        .map_err(|error| format!("memory evidence intake task failed: {error}"))?
        .map_err(|error| format!("failed to store memory evidence: {error}"))?;
        if forgotten != 0 || queued != 0 {
            tracing::info!(
                "memory evidence queued: candidates={} forgotten={}",
                queued,
                forgotten
            );
        }
        Ok(())
    }

    async fn call_hidden(
        &self,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, String> {
        let payload = build_hidden_payload(model, system_prompt, user_prompt, &self.config);
        let url = format!("{}/v1/chat/completions", self.upstream.base_url());
        let mut request = self.upstream.client().post(&url).json(&payload);
        if let Some(timeout) = seconds_duration(self.config.extract_timeout_seconds) {
            request = request.timeout(timeout);
        }
        let response = request
            .send()
            .await
            .map_err(|error| format!("request failed: {error}"))?;
        let status = response.status();
        let encoding_headers = response.headers().clone();
        let body = response
            .bytes()
            .await
            .map_err(|error| format!("response read failed: {error}"))?;
        let body = decode_content_encoding(&encoding_headers, body)
            .map_err(|error| format!("response decode failed: {error}"))?;
        if status != reqwest::StatusCode::OK {
            return Err(format!("returned HTTP {}", status.as_u16()));
        }
        let data = serde_json::from_slice::<Value>(&body)
            .map_err(|_| "returned invalid JSON".to_string())?;
        response_content(&data)
            .filter(|content| !content.trim().is_empty())
            .ok_or_else(|| "returned invalid JSON".to_string())
    }

    async fn consolidate_one(&self, evidence: &Evidence) -> Result<ConsolidationCounts, String> {
        let store = self.store.clone();
        let evidence_for_candidates = evidence.clone();
        let candidate_limit = self.config.consolidate_facts;
        let candidates = tokio::task::spawn_blocking(move || {
            candidates_for_evidence(&store, &evidence_for_candidates, candidate_limit)
        })
        .await
        .map_err(|error| format!("consolidation candidate task failed: {error}"))?
        .map_err(|error| format!("failed to load consolidation candidates: {error}"))?;

        let model = evidence
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .or_else(|| {
                let configured = self.config.extract_model.trim();
                (!configured.is_empty()).then_some(configured)
            })
            .unwrap_or("")
            .to_string();
        if model.is_empty() {
            return Err("no model available for consolidation".to_string());
        }

        let prompt = build_candidate_prompt(evidence, &candidates);
        let content = self
            .call_hidden(&model, CONSOLIDATION_SYSTEM_PROMPT, &prompt)
            .await
            .map_err(|error| format!("memory consolidation request failed: {error}"))?;
        let verdict = parse_verdict(&content, &candidates)
            .map_err(|error| format!("memory consolidation returned invalid JSON: {error}"))?;
        let mut plan = build_plan(
            evidence,
            &candidates,
            &verdict,
            self.config.extract_fact_max_chars,
        );

        if !plan.merges.is_empty() {
            let by_id: HashMap<i64, &CandidateFact> = candidates
                .iter()
                .map(|candidate| (candidate.id, candidate))
                .collect();
            let mut confirmed = Vec::new();
            for merge in &plan.merges {
                let Some(keep) = by_id.get(&merge.keep).copied() else {
                    continue;
                };
                let mut merge_ids = Vec::new();
                for fact_id in &merge.merge {
                    let Some(remove) = by_id.get(fact_id).copied() else {
                        continue;
                    };
                    let prompt = build_merge_confirmation_prompt(keep, remove);
                    let content = self
                        .call_hidden(&model, MERGE_CONFIRM_SYSTEM_PROMPT, &prompt)
                        .await
                        .map_err(|error| format!("merge confirmation request failed: {error}"))?;
                    let decision = parse_merge_confirmation(&content)
                        .ok_or_else(|| "merge confirmation returned invalid JSON".to_string())?;
                    if decision {
                        merge_ids.push(*fact_id);
                    }
                }
                if !merge_ids.is_empty() {
                    confirmed.push(MergeFactPlan {
                        keep: merge.keep,
                        merge: merge_ids,
                    });
                }
            }
            plan.merges = confirmed;
        }

        let store = self.store.clone();
        let plan_for_task = plan;
        tokio::task::spawn_blocking(move || store.apply_consolidation_plan(&plan_for_task))
            .await
            .map_err(|error| format!("consolidation apply task failed: {error}"))?
            .map_err(|error| format!("failed to apply consolidation: {error}"))
    }

    async fn drain_pending_evidence(&self) -> Result<(), String> {
        if !self.config.consolidate {
            return Ok(());
        }
        let store = self.store.clone();
        let pending = tokio::task::spawn_blocking(move || store.pending_evidence(1000))
            .await
            .map_err(|error| format!("pending evidence task failed: {error}"))?
            .map_err(|error| format!("failed to list pending evidence: {error}"))?;
        if pending.is_empty() {
            return Ok(());
        }
        let mut totals = ConsolidationCounts::default();
        let mut failed = 0usize;
        for evidence in pending {
            match self.consolidate_one(&evidence).await {
                Ok(counts) => {
                    totals.added += counts.added;
                    totals.updated += counts.updated;
                    totals.repeated += counts.repeated;
                    totals.merged += counts.merged;
                    totals.discarded |= counts.discarded;
                }
                Err(error) => {
                    failed += 1;
                    let store = self.store.clone();
                    let id = evidence.id;
                    let error_for_attempt = error.clone();
                    let status = tokio::task::spawn_blocking(move || {
                        store.fail_evidence_attempt(id, &error_for_attempt, EVIDENCE_MAX_ATTEMPTS)
                    })
                    .await
                    .map_err(|task_error| format!("evidence failure task failed: {task_error}"))?
                    .map_err(|store_error| {
                        format!("failed to record evidence failure: {store_error}")
                    })?;
                    tracing::warn!(
                        evidence_id = evidence.id,
                        status = %status,
                        error = %error,
                        "memory consolidation failed"
                    );
                }
            }
        }
        let store = self.store.clone();
        let pending_left =
            tokio::task::spawn_blocking(move || store.stats().map(|stats| stats.evidence_pending))
                .await
                .map_err(|error| format!("evidence stats task failed: {error}"))?
                .map_err(|error| format!("failed to read evidence stats: {error}"))?;
        if totals.added + totals.updated + totals.repeated + totals.merged > 0
            || totals.discarded
            || failed > 0
        {
            tracing::info!(
                added = totals.added,
                updated = totals.updated,
                repeated = totals.repeated,
                merged = totals.merged,
                discarded = totals.discarded,
                pending = pending_left,
                failed_attempts = failed,
                "memory consolidation"
            );
        }
        Ok(())
    }

    /// Process one extraction job. Expected skip conditions (no model, HTTP or
    /// JSON failures) are logged and returned as `Ok(())`; only unexpected
    /// store/task failures become `Err` and are logged by the worker loop.
    async fn process(&self, job: ExtractionJob) -> Result<(), String> {
        let raw_model = job
            .model
            .as_deref()
            .filter(|model| !model.is_empty())
            .or_else(|| {
                (!self.config.extract_model.is_empty())
                    .then_some(self.config.extract_model.as_str())
            })
            .unwrap_or("");
        let model = py_strip(raw_model).to_string();

        let update = if job.conversation.is_empty() {
            None
        } else if model.is_empty() {
            tracing::warn!("memory extraction skipped: no model available");
            None
        } else {
            self.extract_update(&job, &model).await?
        };

        if let Some(update) = update {
            self.apply_extracted_update(job, model, update).await?;
        }

        if self.config.consolidate {
            self.drain_pending_evidence().await?;
        }
        Ok(())
    }
}

/// Apply explicit forgets and persist the new remember candidates as pending
/// evidence. In consolidation mode this replaces direct fact writes.
fn apply_consolidation_intake(
    store: &MemoryStore,
    update: &ExtractionUpdate,
    config: &Config,
    exchange_id: Option<i64>,
    model: Option<String>,
    observed_at: i64,
) -> Result<(usize, usize), StoreError> {
    let mut forget_keys: Vec<String> = Vec::new();
    for raw in &update.forget {
        if let Some(key) = normalize_memory_key(raw)
            && !forget_keys.contains(&key)
        {
            forget_keys.push(key);
        }
    }
    let mut removed_contents: HashSet<String> = HashSet::new();
    let mut forgotten = 0usize;
    for key in &forget_keys {
        if let Some(fact) = store.get_fact_by_key(key)? {
            let normalized = normalize_text(&fact.content);
            if !normalized.is_empty() {
                removed_contents.insert(normalized);
            }
        }
        if store.delete_fact_by_key(key)? {
            forgotten += 1;
        }
    }

    let mut items: Vec<NewEvidence> = Vec::new();
    for item in update.remember.iter().take(config.extract_max_items) {
        let Some(object) = item.as_object() else {
            continue;
        };
        let Some(raw_content) = object.get("content").and_then(Value::as_str) else {
            continue;
        };
        let stripped = py_strip(raw_content);
        if stripped.is_empty() || is_question_shaped(stripped) {
            continue;
        }
        let content = clip_text(stripped, config.extract_fact_max_chars);
        let key_hint = object.get("key").and_then(normalize_memory_key);
        if let Some(key) = key_hint.as_deref()
            && forget_keys.iter().any(|forget| forget == key)
        {
            continue;
        }
        if removed_contents.contains(&normalize_text(&content)) {
            continue;
        }
        items.push(NewEvidence {
            exchange_id,
            model: model.clone(),
            key_hint,
            content,
            observed_at,
        });
    }
    let ids = store.add_evidence_batch(&items)?;
    Ok((forgotten, ids.len()))
}

/// The single background worker loop. It holds only a `Weak` reference between
/// jobs so dropping the extractor lets the task exit when the queue closes.
async fn worker_loop(inner: Weak<Inner>, mut receiver: mpsc::UnboundedReceiver<WorkerMessage>) {
    while let Some(message) = receiver.recv().await {
        match message {
            WorkerMessage::Shutdown => break,
            WorkerMessage::Job(job) => {
                let Some(inner) = inner.upgrade() else {
                    break;
                };
                if let Err(error) = inner.process(job).await {
                    tracing::error!(error = %error, "auto memory extraction failed");
                }
                inner.finish_job();
            }
            WorkerMessage::Drain => {
                let Some(inner) = inner.upgrade() else {
                    break;
                };
                if let Err(error) = inner.drain_pending_evidence().await {
                    tracing::error!(error = %error, "memory consolidation drain failed");
                }
                inner.finish_job();
            }
        }
    }
}

/// Single background worker that turns visible turns into curated facts.
///
/// The worker is lazy: it starts on the first submitted job or explicit
/// [`MemoryExtractor::start`]. It never sends extraction output to a client;
/// raw exchanges remain in the audit table.
#[derive(Clone)]
pub struct MemoryExtractor {
    inner: Arc<Inner>,
}

impl MemoryExtractor {
    pub fn new(config: Config, store: MemoryStore, upstream: UpstreamClient) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            inner: Arc::new(Inner {
                config,
                store,
                upstream,
                sender,
                receiver: Mutex::new(Some(receiver)),
                state: Mutex::new(WorkerState {
                    pending: 0,
                    closed: false,
                    worker: None,
                }),
                idle_notify: Notify::new(),
                close_gate: TokioMutex::new(()),
            }),
        }
    }

    pub fn config(&self) -> &Config {
        &self.inner.config
    }

    /// Start the worker if it is not already running. Safe to call repeatedly
    /// and a no-op after `close()`.
    pub fn start(&self) {
        let mut state = self.inner.lock_state();
        if state.closed {
            return;
        }
        Inner::spawn_worker_if_needed(&self.inner, &mut state);
    }

    /// Queue a conversation for extraction. No-ops when auto extraction is
    /// disabled, the extractor is closed, or the conversation is empty.
    pub fn submit(&self, conversation: Vec<ConversationEntry>, model: Option<String>) {
        self.enqueue_job(ExtractionJob {
            conversation,
            model,
            exchange_id: None,
            conversation_key: None,
            observed_at: now_unix(),
        });
    }

    /// Queue an archived turn with its exchange provenance and session key.
    pub fn submit_archived(
        &self,
        conversation: Vec<ConversationEntry>,
        model: Option<String>,
        exchange_id: Option<i64>,
        conversation_key: Option<String>,
        observed_at: Option<i64>,
    ) {
        self.enqueue_job(ExtractionJob {
            conversation,
            model,
            exchange_id,
            conversation_key,
            observed_at: observed_at.unwrap_or_else(now_unix),
        });
    }

    fn enqueue_job(&self, job: ExtractionJob) {
        if !self.inner.config.auto_extract || job.conversation.is_empty() {
            return;
        }
        let mut state = self.inner.lock_state();
        if state.closed {
            return;
        }
        state.pending += 1;
        if self.inner.sender.send(WorkerMessage::Job(job)).is_err() {
            state.pending -= 1;
            let idle = state.pending == 0;
            drop(state);
            if idle {
                self.inner.idle_notify.notify_waiters();
            }
            return;
        }
        Inner::spawn_worker_if_needed(&self.inner, &mut state);
    }

    /// Queue a drain of pending/failed evidence without waiting for a new chat
    /// turn. Returns false when consolidation is disabled or the worker closed.
    pub fn request_drain(&self) -> bool {
        if !self.inner.config.consolidate {
            return false;
        }
        let mut state = self.inner.lock_state();
        if state.closed {
            return false;
        }
        state.pending += 1;
        if self.inner.sender.send(WorkerMessage::Drain).is_err() {
            state.pending -= 1;
            let idle = state.pending == 0;
            drop(state);
            if idle {
                self.inner.idle_notify.notify_waiters();
            }
            return false;
        }
        Inner::spawn_worker_if_needed(&self.inner, &mut state);
        true
    }

    /// Number of submitted jobs that have not finished processing yet.
    pub fn pending(&self) -> usize {
        self.inner.lock_state().pending
    }

    /// Wait until all queued jobs finish, or until `timeout` (default:
    /// `config.extract_wait_seconds`) elapses. A timeout is logged as a warning
    /// and does not fail the caller.
    pub async fn wait_idle(&self, timeout: Option<Duration>) {
        if self.pending() == 0 {
            return;
        }
        let wait_for = timeout.unwrap_or_else(|| {
            seconds_duration(self.inner.config.extract_wait_seconds).unwrap_or(Duration::ZERO)
        });
        if wait_for.is_zero() {
            return;
        }
        let wait_for = wait_for.min(MAX_TIMER_WAIT);
        // Register for the wakeup before re-checking pending so a transition to
        // idle between the first check and the await cannot be missed.
        let notified = self.inner.idle_notify.notified();
        tokio::pin!(notified);
        let _ = notified.as_mut().enable();
        if self.pending() == 0 {
            return;
        }
        if tokio::time::timeout(wait_for, notified).await.is_err() {
            tracing::warn!("timed out waiting for memory extraction");
        }
    }

    /// Stop the extractor: reject new jobs, drain already queued jobs for up to
    /// five seconds, then abort the worker and clear any remaining pending
    /// count. Safe to call more than once.
    pub async fn close(&self) {
        // Serialize concurrent close calls; the second waits for the first.
        let _close_gate = self.inner.close_gate.lock().await;
        let worker = {
            let mut state = self.inner.lock_state();
            state.closed = true;
            let worker = state.worker.take();
            if worker.is_some() {
                // Shutdown is queued after every job submitted before `closed`
                // was set, so the worker drains FIFO then exits.
                let _ = self.inner.sender.send(WorkerMessage::Shutdown);
            }
            drop(state);
            worker
        };
        if let Some(mut handle) = worker
            && tokio::time::timeout(CLOSE_TIMEOUT, &mut handle)
                .await
                .is_err()
        {
            handle.abort();
            let _ = handle.await;
        }
        // Any jobs still counted here were aborted or can never run now that the
        // extractor is closed; clear them so waiters are not left waiting.
        self.inner.reset_pending();
    }
}
