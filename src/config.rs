//! Configuration loading for SenSen.
//!
//! Values are read from the process environment first, then from an env file at
//! `SENSEN_CONFIG` (or `~/.config/sensen/sensen.env`), and finally from
//! the defaults in [`Config::default`]. This is a behavior-preserving port of
//! the original Python implementation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Default config file: `~/.config/sensen/sensen.env`.
pub fn default_config_file() -> PathBuf {
    default_config_file_for(None)
}

/// Default SQLite database path: `~/.local/share/sensen/sensen.sqlite3`.
pub fn default_db_path() -> PathBuf {
    default_db_path_for(None)
}

/// Expand a leading `~` or `~user` in a path.
///
/// `~` and `~/...` use the current home directory. `~user` and `~user/...` are
/// resolved through the system password database on Unix. Paths that do not
/// start with `~`, or whose home directory cannot be determined, are returned
/// unchanged. The Python implementation raises `RuntimeError` for an unknown
/// user; this infallible signature leaves the path untouched instead.
pub fn expand_tilde(path: &str) -> PathBuf {
    expand_tilde_inner(path, None)
}

/// Parse a `KEY=value` env file, returning an empty map when the path is
/// missing, is not a regular file, cannot be read, or is not valid UTF-8.
///
/// Syntax matches the Python parser: surrounding whitespace is trimmed, blank
/// lines and lines starting with `#` are skipped, a leading `export ` is
/// removed, the first `=` separates name and value, matching single or double
/// quotes around the value are removed, lines without `=` or with an empty name
/// are ignored, and later assignments overwrite earlier ones.
pub fn parse_env_file(path: &Path) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    if !path.is_file() {
        return values;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return values;
    };
    for raw in python_splitlines(&text) {
        let line = trim_python(raw);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = match line.strip_prefix("export ") {
            Some(rest) => lstrip_python(rest),
            None => line,
        };
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = trim_python(name);
        let value = trim_python(value);
        let value = strip_matching_quotes(value);
        if !name.is_empty() {
            values.insert(name.to_owned(), value.to_owned());
        }
    }
    values
}

/// Gateway configuration.
///
/// Values are read from the process environment first, then from the optional
/// env file at `SENSEN_CONFIG` or `~/.config/sensen/sensen.env`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub bind: String,
    pub port: i64,
    pub upstream: String,
    pub db_path: PathBuf,
    pub token: String,
    pub allow_no_auth: bool,
    pub memory_char_budget: usize,
    pub max_body_bytes: usize,
    pub large_body_bytes: usize,
    pub top_facts: usize,
    pub top_exchanges: usize,
    pub recent_auto_facts: usize,
    pub reserve_tokens: i64,
    pub n_ctx_fallback: i64,
    pub props_refresh_seconds: u64,
    pub max_archive_chars: usize,
    pub auto_extract: bool,
    pub inject_exchanges: bool,
    pub silent_memory: bool,
    pub question_guard: bool,
    pub consolidate: bool,
    pub consolidate_facts: usize,
    pub session_summary: bool,
    pub session_chars: usize,
    pub recall_turns: usize,
    pub extract_model: String,
    pub extract_max_tokens: usize,
    pub extract_context_messages: usize,
    pub extract_context_chars: usize,
    pub extract_existing_fact_limit: usize,
    pub extract_existing_fact_chars: usize,
    pub extract_max_items: usize,
    pub extract_fact_max_chars: usize,
    pub extract_timeout_seconds: f64,
    pub extract_wait_seconds: f64,
    pub upstream_probe_timeout: f64,
    pub stream_connect_timeout: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0".to_owned(),
            port: 1234,
            upstream: "http://127.0.0.1:8181".to_owned(),
            db_path: default_db_path(),
            token: String::new(),
            allow_no_auth: false,
            memory_char_budget: 3000,
            max_body_bytes: 256 * 1024 * 1024,
            large_body_bytes: 8 * 1024 * 1024,
            top_facts: 8,
            top_exchanges: 8,
            recent_auto_facts: 12,
            reserve_tokens: 1024,
            n_ctx_fallback: 32768,
            props_refresh_seconds: 60,
            max_archive_chars: 200_000,
            auto_extract: true,
            inject_exchanges: false,
            silent_memory: true,
            question_guard: true,
            consolidate: true,
            consolidate_facts: 12,
            session_summary: true,
            session_chars: 1000,
            recall_turns: 2,
            extract_model: String::new(),
            extract_max_tokens: 1024,
            extract_context_messages: 8,
            extract_context_chars: 8000,
            extract_existing_fact_limit: 30,
            extract_existing_fact_chars: 500,
            extract_max_items: 6,
            extract_fact_max_chars: 500,
            extract_timeout_seconds: 120.0,
            extract_wait_seconds: 20.0,
            upstream_probe_timeout: 5.0,
            stream_connect_timeout: 10.0,
        }
    }
}

impl Config {
    /// Load configuration from the process environment, then the env file, then
    /// defaults.
    pub fn load() -> Self {
        let env: BTreeMap<String, String> = std::env::vars_os()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
            .collect();
        Self::load_with(&env, None)
    }

    /// Load configuration from an explicit environment map and optional config
    /// path.
    ///
    /// This is the pure, test-friendly counterpart of [`Config::load`]. Values
    /// come from `env` first, then the env file, then defaults; empty values
    /// fall through to the next source. When `env` contains a non-empty `HOME`,
    /// it is used for `~` expansion and the default config/database paths, just
    /// as it would be in the process environment; otherwise the ambient home
    /// directory is used.
    ///
    /// When `config_path` is `None`, a trimmed, non-empty `SENSEN_CONFIG` from
    /// `env` selects the file; otherwise the default config file is used.
    pub fn load_with(env: &BTreeMap<String, String>, config_path: Option<&Path>) -> Self {
        let home_override = env
            .get("HOME")
            .filter(|home| !home.is_empty())
            .map(PathBuf::from);
        let home = home_override.as_deref();

        let path = match config_path {
            Some(path) => expand_tilde_path(path, home),
            None => {
                let env_path = env
                    .get("SENSEN_CONFIG")
                    .map(|value| trim_python(value))
                    .unwrap_or("");
                if env_path.is_empty() {
                    default_config_file_for(home)
                } else {
                    expand_tilde_inner(env_path, home)
                }
            }
        };
        let file_values = parse_env_file(&path);
        let values = Lookup {
            env,
            file: &file_values,
        };

        let bind = values.get("SENSEN_BIND").unwrap_or("0.0.0.0").to_owned();
        let port = as_int(values.get("SENSEN_PORT"), 1234);
        let upstream = values
            .get("SENSEN_UPSTREAM")
            .unwrap_or("http://127.0.0.1:8181")
            .trim_end_matches('/')
            .to_owned();
        let db_path = match values.get("SENSEN_DB") {
            Some(raw) => expand_tilde_inner(raw, home),
            None => default_db_path_for(home),
        };
        let token = values.get("SENSEN_TOKEN").unwrap_or("").to_owned();
        let allow_no_auth = as_bool(values.get("SENSEN_ALLOW_NO_AUTH"), false);
        let memory_char_budget = clamp_usize(as_int(values.get("SENSEN_CHAR_BUDGET"), 3000), 100);
        let max_body_bytes = clamp_usize(
            as_int(values.get("SENSEN_MAX_BODY_BYTES"), 256 * 1024 * 1024),
            1024,
        );
        let large_body_bytes = clamp_usize(
            as_int(values.get("SENSEN_LARGE_BODY_BYTES"), 8 * 1024 * 1024),
            1024,
        );
        let top_facts = clamp_usize(as_int(values.get("SENSEN_TOP_FACTS"), 8), 1);
        let top_exchanges = clamp_usize(as_int(values.get("SENSEN_TOP_EXCHANGES"), 8), 1);
        let recent_auto_facts = clamp_usize(as_int(values.get("SENSEN_RECENT_AUTO_FACTS"), 12), 0);
        let reserve_tokens = as_int(values.get("SENSEN_RESERVE_TOKENS"), 1024).max(0);
        let n_ctx_fallback = as_int(values.get("SENSEN_N_CTX_FALLBACK"), 32768).max(1024);
        let props_refresh_seconds =
            clamp_u64(as_int(values.get("SENSEN_PROPS_REFRESH_SECONDS"), 60), 5);
        let max_archive_chars = clamp_usize(
            as_int(values.get("SENSEN_MAX_ARCHIVE_CHARS"), 200_000),
            1024,
        );
        let auto_extract = as_bool(values.get("SENSEN_AUTO_EXTRACT"), true);
        let inject_exchanges = as_bool(values.get("SENSEN_INJECT_EXCHANGES"), false);
        let silent_memory = as_bool(values.get("SENSEN_SILENT"), true);
        let question_guard = as_bool(values.get("SENSEN_QUESTION_GUARD"), true);
        let consolidate = as_bool(values.get("SENSEN_CONSOLIDATE"), true);
        let consolidate_facts =
            clamp_usize(as_int(values.get("SENSEN_CONSOLIDATE_FACTS"), 12), 1).min(64);
        let session_summary = as_bool(values.get("SENSEN_SESSION_SUMMARY"), true);
        let session_chars =
            clamp_usize(as_int(values.get("SENSEN_SESSION_CHARS"), 1000), 100).min(2000);
        let recall_turns = clamp_usize(as_int(values.get("SENSEN_RECALL_TURNS"), 2), 0).min(8);
        let extract_model = values.get("SENSEN_EXTRACT_MODEL").unwrap_or("").to_owned();
        let extract_max_tokens =
            clamp_usize(as_int(values.get("SENSEN_EXTRACT_MAX_TOKENS"), 1024), 32);
        let extract_context_messages =
            clamp_usize(as_int(values.get("SENSEN_EXTRACT_CONTEXT_MESSAGES"), 8), 1);
        let extract_context_chars = clamp_usize(
            as_int(values.get("SENSEN_EXTRACT_CONTEXT_CHARS"), 8000),
            200,
        );
        let extract_existing_fact_limit =
            clamp_usize(as_int(values.get("SENSEN_EXTRACT_EXISTING_FACTS"), 30), 1);
        let extract_existing_fact_chars =
            clamp_usize(as_int(values.get("SENSEN_EXTRACT_EXISTING_CHARS"), 500), 60);
        let extract_max_items = clamp_usize(as_int(values.get("SENSEN_EXTRACT_MAX_ITEMS"), 6), 1);
        let extract_fact_max_chars =
            clamp_usize(as_int(values.get("SENSEN_EXTRACT_FACT_CHARS"), 500), 40);
        let extract_timeout_seconds = clamp_seconds(
            as_int(values.get("SENSEN_EXTRACT_TIMEOUT_MS"), 120_000),
            1.0,
        );
        let extract_wait_seconds =
            clamp_seconds(as_int(values.get("SENSEN_EXTRACT_WAIT_MS"), 20_000), 0.0);
        let upstream_probe_timeout =
            clamp_seconds(as_int(values.get("SENSEN_PROBE_TIMEOUT_MS"), 5000), 1.0);
        let stream_connect_timeout =
            clamp_seconds(as_int(values.get("SENSEN_CONNECT_TIMEOUT_MS"), 10_000), 1.0);

        Self {
            bind,
            port,
            upstream,
            db_path,
            token,
            allow_no_auth,
            memory_char_budget,
            max_body_bytes,
            large_body_bytes,
            top_facts,
            top_exchanges,
            recent_auto_facts,
            reserve_tokens,
            n_ctx_fallback,
            props_refresh_seconds,
            max_archive_chars,
            auto_extract,
            inject_exchanges,
            silent_memory,
            question_guard,
            consolidate,
            consolidate_facts,
            session_summary,
            session_chars,
            recall_turns,
            extract_model,
            extract_max_tokens,
            extract_context_messages,
            extract_context_chars,
            extract_existing_fact_limit,
            extract_existing_fact_chars,
            extract_max_items,
            extract_fact_max_chars,
            extract_timeout_seconds,
            extract_wait_seconds,
            upstream_probe_timeout,
            stream_connect_timeout,
        }
    }

    /// Validate authentication settings, matching `create_app` in `app.py`.
    pub fn validate_auth(&self) -> Result<(), String> {
        if !self.allow_no_auth && self.token.is_empty() {
            Err("SENSEN_TOKEN is required unless SENSEN_ALLOW_NO_AUTH=1 is set".to_owned())
        } else {
            Ok(())
        }
    }
}

/// Env-over-file lookup with empty-string fallthrough, matching Python's `get`.
struct Lookup<'a> {
    env: &'a BTreeMap<String, String>,
    file: &'a BTreeMap<String, String>,
}

impl Lookup<'_> {
    fn get(&self, name: &str) -> Option<&str> {
        self.env
            .get(name)
            .filter(|value| !value.is_empty())
            .or_else(|| self.file.get(name).filter(|value| !value.is_empty()))
            .map(String::as_str)
    }
}

fn default_config_file_for(home_override: Option<&Path>) -> PathBuf {
    match home_override {
        Some(home) => home.join(".config").join("sensen").join("sensen.env"),
        None => expand_tilde_inner("~/.config/sensen/sensen.env", None),
    }
}

fn default_db_path_for(home_override: Option<&Path>) -> PathBuf {
    match home_override {
        Some(home) => home
            .join(".local")
            .join("share")
            .join("sensen")
            .join("sensen.sqlite3"),
        None => expand_tilde_inner("~/.local/share/sensen/sensen.sqlite3", None),
    }
}

fn expand_tilde_path(path: &Path, home_override: Option<&Path>) -> PathBuf {
    match path.to_str() {
        Some(text) => expand_tilde_inner(text, home_override),
        None => path.to_path_buf(),
    }
}

fn expand_tilde_inner(path: &str, home_override: Option<&Path>) -> PathBuf {
    let Some(after_tilde) = path.strip_prefix('~') else {
        return PathBuf::from(path);
    };
    if after_tilde.is_empty() {
        return current_home(home_override).unwrap_or_else(|| PathBuf::from(path));
    }
    if let Some(rest) = after_tilde.strip_prefix('/') {
        let Some(home) = current_home(home_override) else {
            return PathBuf::from(path);
        };
        return join_tilde_rest(home, rest);
    }
    let (user, rest) = match after_tilde.split_once('/') {
        Some((user, rest)) => (user, rest),
        None => (after_tilde, ""),
    };
    let Some(home) = passwd_home(user) else {
        return PathBuf::from(path);
    };
    join_tilde_rest(home, rest)
}

fn current_home(home_override: Option<&Path>) -> Option<PathBuf> {
    match home_override {
        Some(home) => Some(home.to_path_buf()),
        None => ambient_home(),
    }
}

fn ambient_home() -> Option<PathBuf> {
    std::env::home_dir().filter(|home| !home.as_os_str().is_empty())
}

fn join_tilde_rest(home: PathBuf, rest: &str) -> PathBuf {
    let rest = rest.trim_start_matches('/');
    if rest.is_empty() {
        home
    } else {
        home.join(rest)
    }
}

fn passwd_home(user: &str) -> Option<PathBuf> {
    if user.is_empty() {
        return ambient_home();
    }
    #[cfg(unix)]
    {
        let contents = std::fs::read_to_string("/etc/passwd").ok()?;
        for line in contents.lines() {
            let mut fields = line.split(':');
            let Some(name) = fields.next() else {
                continue;
            };
            if name != user {
                continue;
            }
            // passwd(5): name:passwd:uid:gid:gecos:home:shell
            return fields
                .nth(4)
                .filter(|home| !home.is_empty())
                .map(PathBuf::from);
        }
        None
    }
    #[cfg(not(unix))]
    {
        None
    }
}

fn strip_matching_quotes(value: &str) -> &str {
    if value.len() < 2 {
        return value;
    }
    let first = value.as_bytes()[0];
    let last = value.as_bytes()[value.len() - 1];
    if (first == b'\'' || first == b'"') && first == last {
        // Both ends are ASCII quote bytes, so these are valid UTF-8 boundaries.
        return &value[1..value.len() - 1];
    }
    value
}

/// Split lines like Python's `str.splitlines()`, which also recognizes `\r`,
/// `\v`, `\f`, file/group/record/unit separators, `\x85`, and Unicode line
/// separators in addition to `\n` and `\r\n`.
fn python_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        let is_break = matches!(
            ch,
            '\n' | '\r'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{001c}'
                | '\u{001d}'
                | '\u{001e}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        lines.push(&text[start..index]);
        let mut next_start = index + ch.len_utf8();
        if ch == '\r'
            && let Some(&(next_index, '\n')) = chars.peek()
        {
            chars.next();
            next_start = next_index + 1;
        }
        start = next_start;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Characters removed by Python's `str.strip()`/`str.lstrip()`: Unicode
/// whitespace plus the four ASCII information separators.
fn is_python_space(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{001c}'..='\u{001f}')
}

fn trim_python(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

fn lstrip_python(text: &str) -> &str {
    text.trim_start_matches(is_python_space)
}

fn as_bool(value: Option<&str>, default: bool) -> bool {
    let Some(value) = value else {
        return default;
    };
    if value.is_empty() {
        return default;
    }
    let lowered = trim_python(value).to_lowercase();
    match lowered.as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

fn as_int(value: Option<&str>, default: i64) -> i64 {
    match value {
        None | Some("") => default,
        Some(raw) => parse_python_int(raw).unwrap_or(default),
    }
}

const I64_MAX_MAGNITUDE: u64 = 0x7fff_ffff_ffff_ffff;
const I64_MIN_MAGNITUDE: u64 = 0x8000_0000_0000_0000;

/// Parse an integer like Python's `int(value, 10)`: surrounding Unicode
/// whitespace, an optional `+`/`-`, Unicode decimal digits, and single
/// underscores between digits are accepted. Values outside `i64` fall back to
/// the caller's default (Python integers are arbitrary precision).
fn parse_python_int(raw: &str) -> Option<i64> {
    // Python's int() accepts Unicode White_Space (which, unlike str.strip(),
    // excludes U+001C..U+001F), matching Rust's `str::trim`.
    let text = raw.trim();
    let mut chars = text.chars().peekable();
    let negative = match chars.peek() {
        Some('+') => {
            chars.next();
            false
        }
        Some('-') => {
            chars.next();
            true
        }
        _ => false,
    };
    let limit = if negative {
        I64_MIN_MAGNITUDE
    } else {
        I64_MAX_MAGNITUDE
    };
    let mut magnitude: u64 = 0;
    let mut saw_digit = false;
    let mut previous_was_digit = false;
    for ch in chars {
        if let Some(digit) = decimal_digit(ch) {
            saw_digit = true;
            previous_was_digit = true;
            magnitude = magnitude.checked_mul(10)?.checked_add(u64::from(digit))?;
            if magnitude > limit {
                return None;
            }
        } else if ch == '_' {
            if !previous_was_digit {
                return None;
            }
            previous_was_digit = false;
        } else {
            return None;
        }
    }
    if !saw_digit || !previous_was_digit {
        return None;
    }
    if negative {
        if magnitude == I64_MIN_MAGNITUDE {
            Some(i64::MIN)
        } else {
            Some(-(magnitude as i64))
        }
    } else {
        Some(magnitude as i64)
    }
}

/// Unicode decimal digits (Nd) accepted by Python's `int(value, 10)`. Every
/// range starts at digit 0 and advances in order, so the offset modulo 10 gives
/// the digit value.
fn decimal_digit(ch: char) -> Option<u32> {
    let code = ch as u32;
    let range_start = match code {
        0x0030..=0x0039 => 0x0030,
        0x0660..=0x0669 => 0x0660,
        0x06F0..=0x06F9 => 0x06F0,
        0x07C0..=0x07C9 => 0x07C0,
        0x0966..=0x096F => 0x0966,
        0x09E6..=0x09EF => 0x09E6,
        0x0A66..=0x0A6F => 0x0A66,
        0x0AE6..=0x0AEF => 0x0AE6,
        0x0B66..=0x0B6F => 0x0B66,
        0x0BE6..=0x0BEF => 0x0BE6,
        0x0C66..=0x0C6F => 0x0C66,
        0x0CE6..=0x0CEF => 0x0CE6,
        0x0D66..=0x0D6F => 0x0D66,
        0x0DE6..=0x0DEF => 0x0DE6,
        0x0E50..=0x0E59 => 0x0E50,
        0x0ED0..=0x0ED9 => 0x0ED0,
        0x0F20..=0x0F29 => 0x0F20,
        0x1040..=0x1049 => 0x1040,
        0x1090..=0x1099 => 0x1090,
        0x17E0..=0x17E9 => 0x17E0,
        0x1810..=0x1819 => 0x1810,
        0x1946..=0x194F => 0x1946,
        0x19D0..=0x19D9 => 0x19D0,
        0x1A80..=0x1A89 => 0x1A80,
        0x1A90..=0x1A99 => 0x1A90,
        0x1B50..=0x1B59 => 0x1B50,
        0x1BB0..=0x1BB9 => 0x1BB0,
        0x1C40..=0x1C49 => 0x1C40,
        0x1C50..=0x1C59 => 0x1C50,
        0xA620..=0xA629 => 0xA620,
        0xA8D0..=0xA8D9 => 0xA8D0,
        0xA900..=0xA909 => 0xA900,
        0xA9D0..=0xA9D9 => 0xA9D0,
        0xA9F0..=0xA9F9 => 0xA9F0,
        0xAA50..=0xAA59 => 0xAA50,
        0xABF0..=0xABF9 => 0xABF0,
        0xFF10..=0xFF19 => 0xFF10,
        0x104A0..=0x104A9 => 0x104A0,
        0x10D30..=0x10D39 => 0x10D30,
        0x10D40..=0x10D49 => 0x10D40,
        0x11066..=0x1106F => 0x11066,
        0x110F0..=0x110F9 => 0x110F0,
        0x11136..=0x1113F => 0x11136,
        0x111D0..=0x111D9 => 0x111D0,
        0x112F0..=0x112F9 => 0x112F0,
        0x11450..=0x11459 => 0x11450,
        0x114D0..=0x114D9 => 0x114D0,
        0x11650..=0x11659 => 0x11650,
        0x116C0..=0x116C9 => 0x116C0,
        0x116D0..=0x116E3 => 0x116D0,
        0x11730..=0x11739 => 0x11730,
        0x118E0..=0x118E9 => 0x118E0,
        0x11950..=0x11959 => 0x11950,
        0x11BF0..=0x11BF9 => 0x11BF0,
        0x11C50..=0x11C59 => 0x11C50,
        0x11D50..=0x11D59 => 0x11D50,
        0x11DA0..=0x11DA9 => 0x11DA0,
        0x11DE0..=0x11DE9 => 0x11DE0,
        0x11F50..=0x11F59 => 0x11F50,
        0x16130..=0x16139 => 0x16130,
        0x16A60..=0x16A69 => 0x16A60,
        0x16AC0..=0x16AC9 => 0x16AC0,
        0x16B50..=0x16B59 => 0x16B50,
        0x16D70..=0x16D79 => 0x16D70,
        0x1CCF0..=0x1CCF9 => 0x1CCF0,
        0x1D7CE..=0x1D7FF => 0x1D7CE,
        0x1E140..=0x1E149 => 0x1E140,
        0x1E2F0..=0x1E2F9 => 0x1E2F0,
        0x1E4F0..=0x1E4F9 => 0x1E4F0,
        0x1E5F1..=0x1E5FA => 0x1E5F1,
        0x1E950..=0x1E959 => 0x1E950,
        0x1FBF0..=0x1FBF9 => 0x1FBF0,
        _ => return None,
    };
    Some((code - range_start) % 10)
}

fn clamp_usize(value: i64, minimum: i64) -> usize {
    usize::try_from(value.max(minimum)).unwrap_or(usize::MAX)
}

fn clamp_u64(value: i64, minimum: i64) -> u64 {
    u64::try_from(value.max(minimum)).unwrap_or(u64::MAX)
}

fn clamp_seconds(millis: i64, minimum: f64) -> f64 {
    let seconds = millis as f64 / 1000.0;
    if seconds > minimum { seconds } else { minimum }
}
