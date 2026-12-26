//! Server-Sent Events parsing and assistant content capture.
//!
//! Behavior-preserving port of the Python `sse.py` module: incremental UTF-8
//! decoding with replacement, SSE framing, visible-content capture for streaming
//! chat responses, and answer extraction for non-streaming chat responses.

use serde_json::Value;

const REPLACEMENT: char = '\u{FFFD}';
const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Whitespace classification matching Python's `str.isspace()` / bare
/// `str.strip()`: Unicode whitespace plus the ASCII file/group separators
/// U+001C..U+001F that Python also treats as whitespace.
fn is_python_space(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}')
}

/// Equivalent of Python's bare `str.strip()`.
fn python_strip(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// Equivalent of Python's `str(value)` for the scalar JSON values that can
/// appear as a `finish_reason`. Containers fall back to their compact JSON
/// text (Python would render a `repr`); they can never equal `"stop"` or
/// `"tool_calls"`, so the observable capture behavior is unchanged.
fn python_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Incremental Server-Sent Events parser.
///
/// `feed` accepts arbitrary byte chunks (including split UTF-8 sequences and
/// split lines) and returns completed data payloads. Comments and non-data
/// fields are ignored. Multi-line data fields are joined with newlines.
#[derive(Debug, Clone)]
pub struct SSEParser {
    /// Trailing bytes of an incomplete UTF-8 scalar sequence.
    pending: Vec<u8>,
    /// Decoded text for the current, not-yet-terminated line.
    buffer: String,
    /// `data` field values collected for the current event.
    data_lines: Vec<String>,
}

impl SSEParser {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
            buffer: String::new(),
            data_lines: Vec::new(),
        }
    }

    /// Decode `chunk` incrementally, appending text to the line buffer.
    ///
    /// Incomplete trailing UTF-8 sequences are held in `pending` for the next
    /// chunk (or `finish`). Invalid sequences are replaced with U+FFFD using
    /// the Unicode maximal-subpart rule, matching Python's UTF-8 decoder with
    /// `errors="replace"`.
    fn decode_chunk(&mut self, chunk: &[u8]) {
        self.pending.extend_from_slice(chunk);
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(decoded) => {
                    self.buffer.push_str(decoded);
                    self.pending.clear();
                    break;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to bounds a valid UTF-8 prefix");
                        self.buffer.push_str(valid);
                    }
                    match error.error_len() {
                        Some(invalid_len) => {
                            self.buffer.push(REPLACEMENT);
                            self.pending.drain(..valid_up_to + invalid_len);
                        }
                        None => {
                            // Keep the incomplete trailing sequence for later.
                            self.pending.drain(..valid_up_to);
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Flush an incomplete trailing UTF-8 sequence at end of input as one
    /// replacement character, matching Python's decoder finalization.
    fn flush_decoder(&mut self) {
        if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            self.buffer.push_str(&String::from_utf8_lossy(&pending));
        }
    }

    fn dispatch(&mut self, events: &mut Vec<String>) {
        if !self.data_lines.is_empty() {
            events.push(self.data_lines.join("\n"));
            self.data_lines.clear();
        }
    }

    fn consume_line(&mut self, line: &str, events: &mut Vec<String>) {
        // Only exactly one trailing CR is stripped; SSE CRLF arrives here as a
        // CR at the end of a line already split on LF.
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            self.dispatch(events);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        if field == "data" {
            self.data_lines.push(value.to_owned());
        }
    }

    fn drain_lines(&mut self, events: &mut Vec<String>) {
        while let Some(index) = self.buffer.find('\n') {
            let line = self.buffer[..index].to_owned();
            self.buffer.drain(..=index);
            self.consume_line(&line, events);
        }
    }

    /// Feed a raw byte chunk and return any data payloads completed by it.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        if !chunk.is_empty() {
            self.decode_chunk(chunk);
        }
        let mut events = Vec::new();
        self.drain_lines(&mut events);
        events
    }

    /// Finalize the stream, flushing pending UTF-8 and any trailing line without
    /// a final blank line, and return the remaining data payloads.
    pub fn finish(&mut self) -> Vec<String> {
        let mut events = Vec::new();
        self.flush_decoder();
        self.drain_lines(&mut events);
        if !self.buffer.is_empty() {
            let line = std::mem::take(&mut self.buffer);
            self.consume_line(&line, &mut events);
        }
        self.dispatch(&mut events);
        events
    }
}

impl Default for SSEParser {
    fn default() -> Self {
        Self::new()
    }
}

/// Accumulates visible assistant content from a streaming chat response.
///
/// Only `choices[0].delta.content` is collected. Reasoning fields, usage-only
/// chunks, and tool-call deltas are ignored for storage. The capture is skipped
/// for tool-call responses, non-stop finish reasons, empty answers, or answers
/// longer than `max_chars` (Unicode scalar counts).
#[derive(Debug)]
pub struct AssistantCapture {
    max_chars: usize,
    parser: SSEParser,
    parts: Vec<String>,
    length: usize,
    overflow: bool,
    saw_tool_calls: bool,
    finish_reason: Option<String>,
    saw_done: bool,
}

impl AssistantCapture {
    pub fn new(max_chars: usize) -> Self {
        Self {
            max_chars,
            parser: SSEParser::new(),
            parts: Vec::new(),
            length: 0,
            overflow: false,
            saw_tool_calls: false,
            finish_reason: None,
            saw_done: false,
        }
    }

    fn drop_answer(&mut self) {
        self.overflow = true;
        self.parts.clear();
        self.length = 0;
    }

    fn append(&mut self, text: &str) {
        if self.overflow {
            return;
        }
        // Python `len` counts Unicode code points, not UTF-8 bytes.
        let char_count = text.chars().count();
        let Some(new_length) = self.length.checked_add(char_count) else {
            self.drop_answer();
            return;
        };
        if new_length > self.max_chars {
            self.drop_answer();
            return;
        }
        self.parts.push(text.to_owned());
        self.length = new_length;
    }

    fn handle(&mut self, payload: &str) {
        let stripped = python_strip(payload);
        if stripped == "[DONE]" {
            self.saw_done = true;
            return;
        }
        if stripped.is_empty() {
            return;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(stripped) else {
            return;
        };
        let Some(chunk) = chunk.as_object() else {
            return;
        };
        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return;
        };
        let Some(choice) = choices.first().and_then(Value::as_object) else {
            return;
        };
        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array)
                && !tool_calls.is_empty()
            {
                self.saw_tool_calls = true;
            }
            if let Some(content) = delta.get("content").and_then(Value::as_str)
                && !content.is_empty()
            {
                self.append(content);
            }
        }
        // A missing or null finish_reason leaves any earlier value untouched.
        if let Some(finish) = choice.get("finish_reason")
            && !finish.is_null()
        {
            let reason = python_str(finish);
            if reason == "tool_calls" {
                self.saw_tool_calls = true;
            }
            self.finish_reason = Some(reason);
        }
    }

    /// Feed a raw byte chunk from the chat-completions stream.
    pub fn feed_bytes(&mut self, chunk: &[u8]) {
        let payloads = self.parser.feed(chunk);
        for payload in payloads {
            self.handle(&payload);
        }
    }

    /// Finalize the stream and process any trailing data without a blank line.
    pub fn finish(&mut self) {
        let payloads = self.parser.finish();
        for payload in payloads {
            self.handle(&payload);
        }
    }

    /// Return the visible answer, or `None` when the capture must be skipped:
    /// overflow, tool calls, a finish reason other than `None`/`"stop"`, or
    /// whitespace-only content. The returned text is not trimmed.
    pub fn visible_text(&self) -> Option<String> {
        if self.overflow || self.saw_tool_calls {
            return None;
        }
        if !matches!(self.finish_reason.as_deref(), None | Some("stop")) {
            return None;
        }
        let text = self.parts.join("");
        if python_strip(&text).is_empty() {
            None
        } else {
            Some(text)
        }
    }

    pub fn saw_done(&self) -> bool {
        self.saw_done
    }

    pub fn saw_tool_calls(&self) -> bool {
        self.saw_tool_calls
    }

    pub fn overflow(&self) -> bool {
        self.overflow
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }
}

/// Extract the visible assistant answer from a non-streaming chat-completions
/// JSON body. Returns `None` for invalid JSON, non-object bodies, tool-call
/// responses, finish reasons other than `None`/`"stop"`, non-string or blank
/// content, and content longer than `max_chars` Unicode scalar values.
pub fn extract_nonstream(body: &[u8], max_chars: usize) -> Option<String> {
    // Python `json.loads(bytes)` detects and strips a UTF-8 BOM (utf-8-sig).
    let body = body.strip_prefix(UTF8_BOM).unwrap_or(body);
    let Ok(data) = serde_json::from_slice::<Value>(body) else {
        return None;
    };
    let data = data.as_object()?;
    let choices = data.get("choices").and_then(Value::as_array)?;
    let choice = choices.first().and_then(Value::as_object)?;
    let finish_allowed = match choice.get("finish_reason") {
        None | Some(Value::Null) => true,
        Some(Value::String(reason)) => reason == "stop",
        Some(_) => false,
    };
    if !finish_allowed {
        return None;
    }
    let message = choice.get("message").and_then(Value::as_object)?;
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array)
        && !tool_calls.is_empty()
    {
        return None;
    }
    let content = message.get("content").and_then(Value::as_str)?;
    if python_strip(content).is_empty() {
        return None;
    }
    if content.chars().count() > max_chars {
        return None;
    }
    Some(content.to_owned())
}
