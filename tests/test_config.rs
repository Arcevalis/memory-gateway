//! Integration tests for `memory_gateway::config`.
//!
//! Most behavior is tested through the pure `Config::load_with` entry point
//! with temporary env files. Tests never read the real production config file.
//! Tests that inspect or override process-global environment variables take a
//! process-wide lock for their entire body, so no environment mutation overlaps
//! with another test in this binary.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use memory_gateway::config::{
    Config, default_config_file, default_db_path, expand_tilde, parse_env_file,
};
use tempfile::tempdir;

const AUTH_ERROR: &str = "MEMORY_GATEWAY_TOKEN is required unless MEMORY_ALLOW_NO_AUTH=1 is set";

const MEMORY_ENV_KEYS: [&str; 33] = [
    "MEMORY_CONFIG",
    "MEMORY_DB",
    "MEMORY_BIND",
    "MEMORY_PORT",
    "MEMORY_UPSTREAM",
    "MEMORY_GATEWAY_TOKEN",
    "MEMORY_ALLOW_NO_AUTH",
    "MEMORY_CHAR_BUDGET",
    "MEMORY_MAX_BODY_BYTES",
    "MEMORY_LARGE_BODY_BYTES",
    "MEMORY_TOP_FACTS",
    "MEMORY_TOP_EXCHANGES",
    "MEMORY_RECENT_AUTO_FACTS",
    "MEMORY_RESERVE_TOKENS",
    "MEMORY_N_CTX_FALLBACK",
    "MEMORY_PROPS_REFRESH_SECONDS",
    "MEMORY_MAX_ARCHIVE_CHARS",
    "MEMORY_AUTO_EXTRACT",
    "MEMORY_INJECT_EXCHANGES",
    "MEMORY_SILENT",
    "MEMORY_QUESTION_GUARD",
    "MEMORY_EXTRACT_MODEL",
    "MEMORY_EXTRACT_MAX_TOKENS",
    "MEMORY_EXTRACT_CONTEXT_MESSAGES",
    "MEMORY_EXTRACT_CONTEXT_CHARS",
    "MEMORY_EXTRACT_EXISTING_FACTS",
    "MEMORY_EXTRACT_EXISTING_CHARS",
    "MEMORY_EXTRACT_MAX_ITEMS",
    "MEMORY_EXTRACT_FACT_CHARS",
    "MEMORY_EXTRACT_TIMEOUT_MS",
    "MEMORY_EXTRACT_WAIT_MS",
    "MEMORY_PROBE_TIMEOUT_MS",
    "MEMORY_CONNECT_TIMEOUT_MS",
];

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect()
}

fn env_map(pairs: &[(&'static str, String)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect()
}

fn write_file(dir: &Path, name: &str, content: &str) -> PathBuf {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&path, content).unwrap();
    path
}

fn missing_config(dir: &Path) -> PathBuf {
    dir.join("missing.env")
}

fn current_home() -> Option<PathBuf> {
    std::env::home_dir().filter(|home| !home.as_os_str().is_empty())
}

/// Saves process environment values and restores them on drop.
struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn new() -> Self {
        Self { saved: Vec::new() }
    }

    fn set(&mut self, key: &'static str, value: impl AsRef<OsStr>) {
        self.save(key);
        // SAFETY: every test in this binary holds TEST_LOCK for its entire
        // body, so no other test reads or writes the process environment
        // concurrently. Values are restored by Drop.
        unsafe { std::env::set_var(key, value) };
    }

    fn unset(&mut self, key: &'static str) {
        self.save(key);
        // SAFETY: see `set`.
        unsafe { std::env::remove_var(key) };
    }

    fn save(&mut self, key: &'static str) {
        if !self.saved.iter().any(|(saved, _)| *saved == key) {
            self.saved.push((key, std::env::var_os(key)));
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: see `EnvGuard::set`.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn clear_memory_env(guard: &mut EnvGuard) {
    for key in MEMORY_ENV_KEYS {
        guard.unset(key);
    }
}

fn all_settings_file_content(db_path: &Path) -> String {
    format!(
        "\
MEMORY_BIND=127.0.0.2
MEMORY_PORT=2101
MEMORY_UPSTREAM=http://127.0.0.2:8101/
MEMORY_DB={}
MEMORY_GATEWAY_TOKEN=file-token
MEMORY_ALLOW_NO_AUTH=true
MEMORY_CHAR_BUDGET=3100
MEMORY_MAX_BODY_BYTES=2097152
MEMORY_LARGE_BODY_BYTES=1048576
MEMORY_TOP_FACTS=3
MEMORY_TOP_EXCHANGES=4
MEMORY_RECENT_AUTO_FACTS=5
MEMORY_RESERVE_TOKENS=300
MEMORY_N_CTX_FALLBACK=8192
MEMORY_PROPS_REFRESH_SECONDS=25
MEMORY_MAX_ARCHIVE_CHARS=150000
MEMORY_AUTO_EXTRACT=false
MEMORY_INJECT_EXCHANGES=yes
MEMORY_SILENT=0
MEMORY_QUESTION_GUARD=0
MEMORY_EXTRACT_MODEL=model-file
MEMORY_EXTRACT_MAX_TOKENS=256
MEMORY_EXTRACT_CONTEXT_MESSAGES=6
MEMORY_EXTRACT_CONTEXT_CHARS=4500
MEMORY_EXTRACT_EXISTING_FACTS=25
MEMORY_EXTRACT_EXISTING_CHARS=180
MEMORY_EXTRACT_MAX_ITEMS=4
MEMORY_EXTRACT_FACT_CHARS=350
MEMORY_EXTRACT_TIMEOUT_MS=30000
MEMORY_EXTRACT_WAIT_MS=5000
MEMORY_PROBE_TIMEOUT_MS=2000
MEMORY_CONNECT_TIMEOUT_MS=4000
",
        db_path.display()
    )
}

fn all_settings_env_pairs(db_path: &Path) -> Vec<(&'static str, String)> {
    vec![
        ("MEMORY_BIND", "10.9.8.7".to_owned()),
        ("MEMORY_PORT", "2102".to_owned()),
        ("MEMORY_UPSTREAM", "http://127.0.0.3:8102///".to_owned()),
        ("MEMORY_DB", db_path.display().to_string()),
        ("MEMORY_GATEWAY_TOKEN", "env-token".to_owned()),
        ("MEMORY_ALLOW_NO_AUTH", "0".to_owned()),
        ("MEMORY_CHAR_BUDGET", "3200".to_owned()),
        ("MEMORY_MAX_BODY_BYTES", "4194304".to_owned()),
        ("MEMORY_LARGE_BODY_BYTES", "2097152".to_owned()),
        ("MEMORY_TOP_FACTS", "6".to_owned()),
        ("MEMORY_TOP_EXCHANGES", "7".to_owned()),
        ("MEMORY_RECENT_AUTO_FACTS", "8".to_owned()),
        ("MEMORY_RESERVE_TOKENS", "400".to_owned()),
        ("MEMORY_N_CTX_FALLBACK", "16384".to_owned()),
        ("MEMORY_PROPS_REFRESH_SECONDS", "35".to_owned()),
        ("MEMORY_MAX_ARCHIVE_CHARS", "160000".to_owned()),
        ("MEMORY_AUTO_EXTRACT", "1".to_owned()),
        ("MEMORY_INJECT_EXCHANGES", "off".to_owned()),
        ("MEMORY_SILENT", "on".to_owned()),
        ("MEMORY_QUESTION_GUARD", "1".to_owned()),
        ("MEMORY_EXTRACT_MODEL", "model-env".to_owned()),
        ("MEMORY_EXTRACT_MAX_TOKENS", "300".to_owned()),
        ("MEMORY_EXTRACT_CONTEXT_MESSAGES", "7".to_owned()),
        ("MEMORY_EXTRACT_CONTEXT_CHARS", "4600".to_owned()),
        ("MEMORY_EXTRACT_EXISTING_FACTS", "26".to_owned()),
        ("MEMORY_EXTRACT_EXISTING_CHARS", "190".to_owned()),
        ("MEMORY_EXTRACT_MAX_ITEMS", "5".to_owned()),
        ("MEMORY_EXTRACT_FACT_CHARS", "360".to_owned()),
        ("MEMORY_EXTRACT_TIMEOUT_MS", "31000".to_owned()),
        ("MEMORY_EXTRACT_WAIT_MS", "6000".to_owned()),
        ("MEMORY_PROBE_TIMEOUT_MS", "3000".to_owned()),
        ("MEMORY_CONNECT_TIMEOUT_MS", "5000".to_owned()),
    ]
}

fn expected_from_file(db_path: PathBuf) -> Config {
    Config {
        bind: "127.0.0.2".to_owned(),
        port: 2101,
        upstream: "http://127.0.0.2:8101".to_owned(),
        db_path,
        token: "file-token".to_owned(),
        allow_no_auth: true,
        memory_char_budget: 3100,
        max_body_bytes: 2_097_152,
        large_body_bytes: 1_048_576,
        top_facts: 3,
        top_exchanges: 4,
        recent_auto_facts: 5,
        reserve_tokens: 300,
        n_ctx_fallback: 8192,
        props_refresh_seconds: 25,
        max_archive_chars: 150_000,
        auto_extract: false,
        inject_exchanges: true,
        silent_memory: false,
        question_guard: false,
        extract_model: "model-file".to_owned(),
        extract_max_tokens: 256,
        extract_context_messages: 6,
        extract_context_chars: 4500,
        extract_existing_fact_limit: 25,
        extract_existing_fact_chars: 180,
        extract_max_items: 4,
        extract_fact_max_chars: 350,
        extract_timeout_seconds: 30.0,
        extract_wait_seconds: 5.0,
        upstream_probe_timeout: 2.0,
        stream_connect_timeout: 4.0,
    }
}

fn expected_from_env(db_path: PathBuf) -> Config {
    Config {
        bind: "10.9.8.7".to_owned(),
        port: 2102,
        upstream: "http://127.0.0.3:8102".to_owned(),
        db_path,
        token: "env-token".to_owned(),
        allow_no_auth: false,
        memory_char_budget: 3200,
        max_body_bytes: 4_194_304,
        large_body_bytes: 2_097_152,
        top_facts: 6,
        top_exchanges: 7,
        recent_auto_facts: 8,
        reserve_tokens: 400,
        n_ctx_fallback: 16384,
        props_refresh_seconds: 35,
        max_archive_chars: 160_000,
        auto_extract: true,
        inject_exchanges: false,
        silent_memory: true,
        question_guard: true,
        extract_model: "model-env".to_owned(),
        extract_max_tokens: 300,
        extract_context_messages: 7,
        extract_context_chars: 4600,
        extract_existing_fact_limit: 26,
        extract_existing_fact_chars: 190,
        extract_max_items: 5,
        extract_fact_max_chars: 360,
        extract_timeout_seconds: 31.0,
        extract_wait_seconds: 6.0,
        upstream_probe_timeout: 3.0,
        stream_connect_timeout: 5.0,
    }
}

#[test]
fn defaults_match_python_dataclass() {
    let _lock = test_lock();
    let config = Config::default();

    assert_eq!(config.bind, "0.0.0.0");
    assert_eq!(config.port, 1234);
    assert_eq!(config.upstream, "http://127.0.0.1:8181");
    assert_eq!(config.db_path, default_db_path());
    assert_eq!(config.token, "");
    assert!(!config.allow_no_auth);
    assert_eq!(config.memory_char_budget, 3000);
    assert_eq!(config.max_body_bytes, 268_435_456);
    assert_eq!(config.large_body_bytes, 8_388_608);
    assert_eq!(config.top_facts, 8);
    assert_eq!(config.top_exchanges, 8);
    assert_eq!(config.recent_auto_facts, 12);
    assert_eq!(config.reserve_tokens, 1024);
    assert_eq!(config.n_ctx_fallback, 32768);
    assert_eq!(config.props_refresh_seconds, 60);
    assert_eq!(config.max_archive_chars, 200_000);
    assert!(config.auto_extract);
    assert!(!config.inject_exchanges);
    assert!(config.silent_memory);
    assert!(config.question_guard);
    assert_eq!(config.extract_model, "");
    assert_eq!(config.extract_max_tokens, 512);
    assert_eq!(config.extract_context_messages, 4);
    assert_eq!(config.extract_context_chars, 6000);
    assert_eq!(config.extract_existing_fact_limit, 30);
    assert_eq!(config.extract_existing_fact_chars, 500);
    assert_eq!(config.extract_max_items, 6);
    assert_eq!(config.extract_fact_max_chars, 500);
    assert_eq!(config.extract_timeout_seconds, 120.0);
    assert_eq!(config.extract_wait_seconds, 20.0);
    assert_eq!(config.upstream_probe_timeout, 5.0);
    assert_eq!(config.stream_connect_timeout, 10.0);

    // Loading an empty environment through an existing empty env file, a
    // missing env file, or an env map full of empty values produces the same
    // defaults.
    let dir = tempdir().unwrap();
    let empty = write_file(dir.path(), "empty.env", "");
    assert_eq!(Config::load_with(&BTreeMap::new(), Some(&empty)), config);
    assert_eq!(
        Config::load_with(&BTreeMap::new(), Some(&missing_config(dir.path()))),
        config
    );
    let empty_env = map(&[
        ("MEMORY_BIND", ""),
        ("MEMORY_PORT", ""),
        ("MEMORY_DB", ""),
        ("MEMORY_UPSTREAM", ""),
        ("MEMORY_ALLOW_NO_AUTH", ""),
        ("MEMORY_EXTRACT_TIMEOUT_MS", ""),
        ("MEMORY_EXTRACT_MODEL", ""),
    ]);
    assert_eq!(Config::load_with(&empty_env, Some(&empty)), config);
}

#[test]
fn default_paths_and_tilde_expansion_follow_home() {
    let _lock = test_lock();
    let Some(home) = current_home() else {
        return;
    };

    assert_eq!(
        default_config_file(),
        home.join(".config")
            .join("memory-gateway")
            .join("gateway.env")
    );
    assert_eq!(
        default_db_path(),
        home.join(".local")
            .join("share")
            .join("memory-gateway")
            .join("memory.sqlite3")
    );

    assert_eq!(expand_tilde("~"), home);
    assert_eq!(expand_tilde("~/"), home);
    assert_eq!(expand_tilde("~/gateway.env"), home.join("gateway.env"));
    assert_eq!(
        expand_tilde("~/nested//path/"),
        home.join("nested").join("path")
    );
    assert_eq!(
        expand_tilde("~//nested/path"),
        home.join("nested").join("path")
    );
    assert_eq!(
        expand_tilde("/absolute/path"),
        PathBuf::from("/absolute/path")
    );
    assert_eq!(
        expand_tilde("relative/path"),
        PathBuf::from("relative/path")
    );
    assert_eq!(
        expand_tilde("/~not-expanded"),
        PathBuf::from("/~not-expanded")
    );
    assert_eq!(
        expand_tilde("a/~/not-expanded"),
        PathBuf::from("a/~/not-expanded")
    );
    // Unknown ~user is left unchanged by the infallible Rust API.
    let unknown = "~memory_gateway_no_such_user_2f6c";
    assert_eq!(expand_tilde(unknown), PathBuf::from(unknown));

    // ~user resolves through the system password database when available.
    #[cfg(unix)]
    {
        if let Some(root_home) = passwd_home_for_test("root") {
            assert_eq!(expand_tilde("~root"), root_home);
            assert_eq!(expand_tilde("~root/"), root_home);
            assert_eq!(expand_tilde("~root/x"), root_home.join("x"));
            assert_eq!(expand_tilde("~root//x"), root_home.join("x"));
        }
    }
}

#[cfg(unix)]
fn passwd_home_for_test(user: &str) -> Option<PathBuf> {
    let contents = fs::read_to_string("/etc/passwd").ok()?;
    for line in contents.lines() {
        let mut fields = line.split(':');
        if fields.next() != Some(user) {
            continue;
        }
        return fields
            .nth(4)
            .filter(|home| !home.is_empty())
            .map(PathBuf::from);
    }
    None
}

#[test]
fn public_paths_follow_process_home() {
    let _lock = test_lock();
    let home = tempdir().unwrap();
    let mut guard = EnvGuard::new();
    guard.set("HOME", home.path().as_os_str());

    assert_eq!(expand_tilde("~"), home.path());
    assert_eq!(expand_tilde("~/x"), home.path().join("x"));
    assert_eq!(
        default_config_file(),
        home.path()
            .join(".config")
            .join("memory-gateway")
            .join("gateway.env")
    );
    assert_eq!(
        default_db_path(),
        home.path()
            .join(".local")
            .join("share")
            .join("memory-gateway")
            .join("memory.sqlite3")
    );
    assert_eq!(Config::default().db_path, default_db_path());
}

#[test]
fn all_settings_load_from_file_and_env_overrides_every_key() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();

    let file_db = dir.path().join("from-file.sqlite3");
    let file = write_file(
        dir.path(),
        "gateway.env",
        &all_settings_file_content(&file_db),
    );
    let from_file = Config::load_with(&BTreeMap::new(), Some(&file));
    assert_eq!(from_file, expected_from_file(file_db));

    let env_db = dir.path().join("from-env.sqlite3");
    let env = env_map(&all_settings_env_pairs(&env_db));
    let from_env = Config::load_with(&env, Some(&file));
    assert_eq!(from_env, expected_from_env(env_db));
}

#[test]
fn config_load_reads_all_process_env_vars() {
    let _lock = test_lock();
    let home = tempdir().unwrap();
    let mut guard = EnvGuard::new();
    clear_memory_env(&mut guard);
    guard.set("HOME", home.path().as_os_str());

    let db_path = home.path().join("from-env.sqlite3");
    let conflict_db = home.path().join("from-file.sqlite3");
    let conflict_file = write_file(
        home.path(),
        "conflict.env",
        &all_settings_file_content(&conflict_db),
    );
    guard.set("MEMORY_CONFIG", conflict_file.as_os_str());
    for (key, value) in all_settings_env_pairs(&db_path) {
        guard.set(key, value.as_str());
    }

    let config = Config::load();
    assert_eq!(config, expected_from_env(db_path));
    assert!(config.validate_auth().is_ok());
}

#[test]
fn config_load_file_fallback_and_config_path_resolution() {
    let _lock = test_lock();
    let home = tempdir().unwrap();
    let mut guard = EnvGuard::new();
    clear_memory_env(&mut guard);
    guard.set("HOME", home.path().as_os_str());

    let custom_file = write_file(
        home.path(),
        "configs/custom.env",
        "\
MEMORY_BIND=file-bind
MEMORY_PORT=2222
MEMORY_TOP_FACTS=7
MEMORY_TOP_EXCHANGES=9
MEMORY_CHAR_BUDGET=4000
MEMORY_EXTRACT_MODEL=file-model
MEMORY_UPSTREAM=http://file-upstream:8080/
MEMORY_GATEWAY_TOKEN=file-token
MEMORY_ALLOW_NO_AUTH=true
MEMORY_DB=~/file.sqlite3
",
    );
    guard.set("MEMORY_CONFIG", custom_file.as_os_str());
    guard.set("MEMORY_BIND", "");
    guard.set("MEMORY_PORT", "3333");
    guard.set("MEMORY_TOP_FACTS", "   ");
    guard.set("MEMORY_TOP_EXCHANGES", "");
    guard.set("MEMORY_CHAR_BUDGET", "  ");
    guard.set("MEMORY_GATEWAY_TOKEN", "  ");
    guard.set("MEMORY_ALLOW_NO_AUTH", "");

    let config = Config::load();
    assert_eq!(config.bind, "file-bind");
    assert_eq!(config.port, 3333);
    assert_eq!(config.top_facts, 8);
    assert_eq!(config.top_exchanges, 9);
    assert_eq!(config.memory_char_budget, 3000);
    assert_eq!(config.extract_model, "file-model");
    assert_eq!(config.upstream, "http://file-upstream:8080");
    assert_eq!(config.token, "  ");
    assert!(config.allow_no_auth);
    assert_eq!(config.db_path, home.path().join("file.sqlite3"));

    // With MEMORY_CONFIG absent, the default config file under HOME is used.
    clear_memory_env(&mut guard);
    write_file(
        home.path(),
        ".config/memory-gateway/gateway.env",
        "MEMORY_BIND=from-default-home\nMEMORY_PORT=4444\n",
    );
    let config = Config::load();
    assert_eq!(config.bind, "from-default-home");
    assert_eq!(config.port, 4444);
    assert_eq!(
        config.db_path,
        home.path()
            .join(".local")
            .join("share")
            .join("memory-gateway")
            .join("memory.sqlite3")
    );
    assert_eq!(config.validate_auth(), Err(AUTH_ERROR.to_owned()));

    // Whitespace-only MEMORY_CONFIG falls back to the default config file.
    guard.set("MEMORY_CONFIG", "  \u{1c} ");
    let config = Config::load();
    assert_eq!(config.bind, "from-default-home");
    assert_eq!(config.port, 4444);

    // MEMORY_CONFIG is trimmed and expands ~ against the process HOME.
    write_file(
        home.path(),
        "tilde.env",
        "MEMORY_BIND=from-tilde\nMEMORY_PORT=5555\n",
    );
    guard.set("MEMORY_CONFIG", "  ~/tilde.env  ");
    let config = Config::load();
    assert_eq!(config.bind, "from-tilde");
    assert_eq!(config.port, 5555);

    // A missing MEMORY_CONFIG file yields defaults (no production file read).
    let missing = missing_config(home.path());
    guard.set("MEMORY_CONFIG", missing.as_os_str());
    let config = Config::load();
    assert_eq!(config.bind, "0.0.0.0");
    assert_eq!(config.port, 1234);
    assert_eq!(config.db_path, default_db_path());
    assert_eq!(config.validate_auth(), Err(AUTH_ERROR.to_owned()));
}

#[test]
fn precedence_env_over_file_and_empty_values_fall_through() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let file_db = dir.path().join("from-file.sqlite3");
    let content = format!(
        "\
MEMORY_BIND=file-bind
MEMORY_PORT=2222
MEMORY_TOP_FACTS=4
MEMORY_TOP_EXCHANGES=6
MEMORY_EXTRACT_MODEL=file-model
MEMORY_GATEWAY_TOKEN=file-token
MEMORY_ALLOW_NO_AUTH=1
MEMORY_CHAR_BUDGET=4000
MEMORY_RECENT_AUTO_FACTS=10
MEMORY_LARGE_BODY_BYTES=2048
MEMORY_UPSTREAM=
MEMORY_RESERVE_TOKENS=
MEMORY_DB={}
",
        file_db.display()
    );
    let file = write_file(dir.path(), "gateway.env", &content);
    let env = map(&[
        ("MEMORY_BIND", ""),
        ("MEMORY_PORT", "3333"),
        ("MEMORY_TOP_FACTS", "  "),
        ("MEMORY_TOP_EXCHANGES", ""),
        ("MEMORY_EXTRACT_MODEL", ""),
        ("MEMORY_GATEWAY_TOKEN", "  "),
        ("MEMORY_ALLOW_NO_AUTH", ""),
        ("MEMORY_CHAR_BUDGET", "   "),
        ("MEMORY_RECENT_AUTO_FACTS", ""),
        ("MEMORY_LARGE_BODY_BYTES", ""),
        ("MEMORY_UPSTREAM", ""),
        ("MEMORY_DB", ""),
    ]);
    let config = Config::load_with(&env, Some(&file));

    assert_eq!(config.bind, "file-bind");
    assert_eq!(config.port, 3333);
    // A whitespace-only env value is non-empty raw input, so it shadows the
    // file and falls back to the field default after integer parsing fails.
    assert_eq!(config.top_facts, 8);
    assert_eq!(config.memory_char_budget, 3000);
    assert_eq!(config.top_exchanges, 6);
    assert_eq!(config.recent_auto_facts, 10);
    assert_eq!(config.large_body_bytes, 2048);
    assert_eq!(config.extract_model, "file-model");
    assert_eq!(config.token, "  ");
    assert!(config.allow_no_auth);
    assert_eq!(config.db_path, file_db);
    // Both env and file are empty: defaults apply.
    assert_eq!(config.upstream, "http://127.0.0.1:8181");
    assert_eq!(config.reserve_tokens, 1024);
}

#[test]
fn parse_env_file_syntax_matches_python() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let lines = [
        "# full-line comment",
        "   # indented comment",
        "",
        "\t# tab-indented comment",
        "export MEMORY_BIND=192.168.1.5",
        "export   MEMORY_PORT = 4321",
        "MEMORY_GATEWAY_TOKEN=\"quoted token\"",
        "MEMORY_UPSTREAM='http://example.test:8080/'",
        "export MEMORY_EXTRACT_MODEL=model-one",
        "MEMORY_EXTRACT_MODEL=model-two",
        "MEMORY_DB=/tmp/first.sqlite3",
        "MEMORY_DB=/tmp/second.sqlite3",
        "not a valid line",
        "=missing-name",
        "MEMORY_EMPTY=",
        "MEMORY_QUOTED_EMPTY=\"\"",
        "MEMORY_MISMATCHED=\"abc'",
        "MEMORY_HASH=value#with#hash",
        "MEMORY_EQ=a=b=c",
        "MEMORY_SPACES=\"  kept spaces  \"",
        "MEMORY_SINGLE_QUOTE_ONLY='",
        "MEMORY_QUOTED_INNER=\"a\"b\"",
        "MEMORY_INLINE_COMMENT=foo # not a comment",
        "export\tMEMORY_TAB_EXPORT=not-exported",
        "MEMORY_EXPORT_WORD=export VALUE",
        "export =empty-export-name",
        "export",
        "MEMORY_BIND = 10.0.0.1",
        "\tMEMORY_TOP_FACTS = 7",
        "MEMORY_DOUBLE_QUOTED=\"a b\"",
        "MEMORY_SINGLE_QUOTED='c d'",
    ];
    let path = write_file(dir.path(), "syntax.env", &format!("{}\n", lines.join("\n")));

    let expected = map(&[
        ("MEMORY_BIND", "10.0.0.1"),
        ("MEMORY_PORT", "4321"),
        ("MEMORY_GATEWAY_TOKEN", "quoted token"),
        ("MEMORY_UPSTREAM", "http://example.test:8080/"),
        ("MEMORY_EXTRACT_MODEL", "model-two"),
        ("MEMORY_DB", "/tmp/second.sqlite3"),
        ("MEMORY_EMPTY", ""),
        ("MEMORY_QUOTED_EMPTY", ""),
        ("MEMORY_MISMATCHED", "\"abc'"),
        ("MEMORY_HASH", "value#with#hash"),
        ("MEMORY_EQ", "a=b=c"),
        ("MEMORY_SPACES", "  kept spaces  "),
        ("MEMORY_SINGLE_QUOTE_ONLY", "'"),
        ("MEMORY_QUOTED_INNER", "a\"b"),
        ("MEMORY_INLINE_COMMENT", "foo # not a comment"),
        ("export\tMEMORY_TAB_EXPORT", "not-exported"),
        ("MEMORY_EXPORT_WORD", "export VALUE"),
        ("MEMORY_TOP_FACTS", "7"),
        ("MEMORY_DOUBLE_QUOTED", "a b"),
        ("MEMORY_SINGLE_QUOTED", "c d"),
    ]);
    assert_eq!(parse_env_file(&path), expected);
}

#[test]
fn parse_env_file_handles_crlf_cr_and_unicode_line_separators() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let content = "MEMORY_BIND=10.0.0.1\r\n\
MEMORY_PORT=1111\r\n\
\r\n\
# comment\r\n\
MEMORY_TOP_FACTS=3\r\
MEMORY_TOP_EXCHANGES=4\r\u{2028}\
MEMORY_RECENT_AUTO_FACTS=5\u{2029}\
MEMORY_EXTRACT_MODEL=line\u{000b}\
MEMORY_LARGE_BODY_BYTES=2048\u{000c}\
MEMORY_MAX_ARCHIVE_CHARS=4096\u{001c}\
MEMORY_PROPS_REFRESH_SECONDS=8\u{001d}\
MEMORY_CONNECT_TIMEOUT_MS=2000\u{0085}\
MEMORY_PROBE_TIMEOUT_MS=1500";
    let path = write_file(dir.path(), "line-endings.env", content);
    let expected = map(&[
        ("MEMORY_BIND", "10.0.0.1"),
        ("MEMORY_PORT", "1111"),
        ("MEMORY_TOP_FACTS", "3"),
        ("MEMORY_TOP_EXCHANGES", "4"),
        ("MEMORY_RECENT_AUTO_FACTS", "5"),
        ("MEMORY_EXTRACT_MODEL", "line"),
        ("MEMORY_LARGE_BODY_BYTES", "2048"),
        ("MEMORY_MAX_ARCHIVE_CHARS", "4096"),
        ("MEMORY_PROPS_REFRESH_SECONDS", "8"),
        ("MEMORY_CONNECT_TIMEOUT_MS", "2000"),
        ("MEMORY_PROBE_TIMEOUT_MS", "1500"),
    ]);
    assert_eq!(parse_env_file(&path), expected);
}

#[test]
fn parse_env_file_empty_for_missing_non_file_and_unreadable_paths() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();

    assert!(parse_env_file(&dir.path().join("missing.env")).is_empty());
    assert!(parse_env_file(dir.path()).is_empty());
    let empty = write_file(dir.path(), "empty.env", "");
    assert!(parse_env_file(&empty).is_empty());

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let target = write_file(dir.path(), "target.env", "MEMORY_BIND=from-symlink\n");
        let link = dir.path().join("link.env");
        symlink(&target, &link).unwrap();
        assert_eq!(
            parse_env_file(&link),
            map(&[("MEMORY_BIND", "from-symlink")])
        );

        let broken = dir.path().join("broken.env");
        symlink(dir.path().join("does-not-exist.env"), &broken).unwrap();
        assert!(parse_env_file(&broken).is_empty());

        let unreadable = write_file(dir.path(), "unreadable.env", "MEMORY_BIND=hidden\n");
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        let readable = fs::read(&unreadable).is_ok();
        let parsed_empty = parse_env_file(&unreadable).is_empty();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o600)).unwrap();
        if !readable {
            assert!(parsed_empty);
        }
    }
}

#[test]
fn bool_parsing_matches_python() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());
    let load = |pairs: &[(&str, &str)]| Config::load_with(&map(pairs), Some(&missing));

    for value in [
        "1",
        "true",
        "TRUE",
        "True",
        "yes",
        "Yes",
        "on",
        "ON",
        "  true  ",
        "\ttrue\n",
        "\u{00a0}yes\u{00a0}",
        "\u{1c}on\u{1c}",
    ] {
        let config = load(&[("MEMORY_ALLOW_NO_AUTH", value)]);
        assert!(config.allow_no_auth, "value {value:?} should be true");
    }

    for value in [
        "0",
        "false",
        "FALSE",
        "False",
        "no",
        "No",
        "off",
        "OFF",
        "  off  ",
        "\toff\n",
        "\u{00a0}false\u{00a0}",
        "\u{1c}0\u{1c}",
    ] {
        let config = load(&[
            ("MEMORY_AUTO_EXTRACT", value),
            ("MEMORY_QUESTION_GUARD", value),
        ]);
        assert!(!config.auto_extract, "value {value:?} should be false");
        assert!(!config.question_guard, "value {value:?} should be false");
    }

    for value in [
        "2",
        "enabled",
        "t",
        "truee",
        "yes!",
        "0.0",
        "truth",
        "true1",
        "offx",
        "",
        "   ",
        "\u{1c}\u{1c}",
    ] {
        let config = load(&[
            ("MEMORY_ALLOW_NO_AUTH", value),
            ("MEMORY_AUTO_EXTRACT", value),
            ("MEMORY_INJECT_EXCHANGES", value),
            ("MEMORY_SILENT", value),
            ("MEMORY_QUESTION_GUARD", value),
        ]);
        assert!(
            !config.allow_no_auth,
            "value {value:?} should keep false default"
        );
        assert!(
            config.auto_extract,
            "value {value:?} should keep true default"
        );
        assert!(
            !config.inject_exchanges,
            "value {value:?} should keep false default"
        );
        assert!(
            config.silent_memory,
            "value {value:?} should keep true default"
        );
        assert!(
            config.question_guard,
            "value {value:?} should keep true default"
        );
    }

    // Empty env values fall through to the file; whitespace-only values do not
    // fall through and parse as invalid, keeping the field default.
    let file = write_file(
        dir.path(),
        "bools.env",
        "MEMORY_ALLOW_NO_AUTH=1\nMEMORY_AUTO_EXTRACT=0\n",
    );
    let config = Config::load_with(&map(&[("MEMORY_ALLOW_NO_AUTH", "")]), Some(&file));
    assert!(config.allow_no_auth);
    let config = Config::load_with(&map(&[("MEMORY_AUTO_EXTRACT", "")]), Some(&file));
    assert!(!config.auto_extract);
    let config = Config::load_with(&map(&[("MEMORY_ALLOW_NO_AUTH", " ")]), Some(&file));
    assert!(!config.allow_no_auth);
}

#[test]
fn int_parsing_matches_python() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());
    let port =
        |value: &str| Config::load_with(&map(&[("MEMORY_PORT", value)]), Some(&missing)).port;

    let valid: &[(&str, i64)] = &[
        ("0", 0),
        ("1234", 1234),
        (" 4321 ", 4321),
        (" \t4321\n", 4321),
        ("+42", 42),
        ("-7", -7),
        ("-0", 0),
        ("+0", 0),
        ("65536", 65536),
        ("1_000", 1000),
        ("-1_234", -1234),
        ("+1_2_3", 123),
        ("000123", 123),
        ("003_0", 30),
        ("١٢٣", 123),
        ("１２３", 123),
        ("\u{1D7CF}\u{1D7D0}\u{1D7D1}", 123),
        ("١_٢", 12),
        ("\u{2003}+12\u{2003}", 12),
        ("9223372036854775807", i64::MAX),
        ("-9223372036854775808", i64::MIN),
    ];
    for &(value, expected) in valid {
        assert_eq!(port(value), expected, "value {value:?}");
    }

    let invalid: &[&str] = &[
        "",
        " ",
        "abc",
        "12.5",
        "1e3",
        "0x10",
        "0o10",
        "1_",
        "_1",
        "1__0",
        "+_1",
        "-_1",
        "+ 12",
        "1 2",
        "1\n2",
        "+",
        "-",
        "1_0_",
        "١__٢",
        "true",
        // Unlike str.strip(), Python int() does not treat U+001C..U+001F as
        // whitespace.
        "\u{1c}42\u{1c}",
        // Values outside i64 fall back to the default (Python integers are
        // arbitrary precision).
        "9223372036854775808",
        "-9223372036854775809",
        "99999999999999999999999999",
    ];
    for &value in invalid {
        assert_eq!(port(value), 1234, "value {value:?}");
    }
}

#[test]
fn integer_clamping_matches_python() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());
    let load = |pairs: &[(&str, &str)]| Config::load_with(&map(pairs), Some(&missing));

    macro_rules! check_minimum {
        ($env:literal, $field:ident, $minimum:expr, $default:expr) => {{
            let below = format!("{}", ($minimum as i64) - 1);
            assert_eq!(
                load(&[($env, below.as_str())]).$field,
                $minimum,
                "{} below minimum",
                $env
            );
            assert_eq!(
                load(&[($env, "-9999")]).$field,
                $minimum,
                "{} negative clamps to minimum",
                $env
            );
            let at_min = $minimum.to_string();
            assert_eq!(
                load(&[($env, at_min.as_str())]).$field,
                $minimum,
                "{} at minimum",
                $env
            );
            assert_eq!(
                load(&[($env, "not-an-int")]).$field,
                $default,
                "{} invalid falls back to default",
                $env
            );
        }};
    }

    check_minimum!("MEMORY_CHAR_BUDGET", memory_char_budget, 100, 3000);
    check_minimum!("MEMORY_MAX_BODY_BYTES", max_body_bytes, 1024, 268_435_456);
    check_minimum!("MEMORY_LARGE_BODY_BYTES", large_body_bytes, 1024, 8_388_608);
    check_minimum!("MEMORY_TOP_FACTS", top_facts, 1, 8);
    check_minimum!("MEMORY_TOP_EXCHANGES", top_exchanges, 1, 8);
    check_minimum!("MEMORY_RECENT_AUTO_FACTS", recent_auto_facts, 0, 12);
    check_minimum!("MEMORY_RESERVE_TOKENS", reserve_tokens, 0, 1024);
    check_minimum!("MEMORY_N_CTX_FALLBACK", n_ctx_fallback, 1024, 32768);
    check_minimum!("MEMORY_PROPS_REFRESH_SECONDS", props_refresh_seconds, 5, 60);
    check_minimum!("MEMORY_MAX_ARCHIVE_CHARS", max_archive_chars, 1024, 200_000);
    check_minimum!("MEMORY_EXTRACT_MAX_TOKENS", extract_max_tokens, 32, 512);
    check_minimum!(
        "MEMORY_EXTRACT_CONTEXT_MESSAGES",
        extract_context_messages,
        1,
        4
    );
    check_minimum!(
        "MEMORY_EXTRACT_CONTEXT_CHARS",
        extract_context_chars,
        200,
        6000
    );
    check_minimum!(
        "MEMORY_EXTRACT_EXISTING_FACTS",
        extract_existing_fact_limit,
        1,
        30
    );
    check_minimum!(
        "MEMORY_EXTRACT_EXISTING_CHARS",
        extract_existing_fact_chars,
        60,
        500
    );
    check_minimum!("MEMORY_EXTRACT_MAX_ITEMS", extract_max_items, 1, 6);
    check_minimum!("MEMORY_EXTRACT_FACT_CHARS", extract_fact_max_chars, 40, 500);

    // Port is intentionally not clamped: invalid values survive so startup can
    // reject them rather than silently listening somewhere else.
    assert_eq!(load(&[("MEMORY_PORT", "-1")]).port, -1);
    assert_eq!(load(&[("MEMORY_PORT", "0")]).port, 0);
    assert_eq!(load(&[("MEMORY_PORT", "99999")]).port, 99999);
    assert_eq!(load(&[("MEMORY_PORT", "not-an-int")]).port, 1234);
}

#[test]
fn timeout_parsing_and_clamping_match_python() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());
    let load = |pairs: &[(&str, &str)]| Config::load_with(&map(pairs), Some(&missing));

    let timeout =
        |value: &str| load(&[("MEMORY_EXTRACT_TIMEOUT_MS", value)]).extract_timeout_seconds;
    assert_eq!(timeout("120000"), 120.0);
    assert_eq!(timeout("45000"), 45.0);
    assert_eq!(timeout("1000"), 1.0);
    assert_eq!(timeout("999"), 1.0);
    assert_eq!(timeout("0"), 1.0);
    assert_eq!(timeout("-5000"), 1.0);
    assert_eq!(timeout("1_500"), 1.5);
    assert_eq!(timeout(" 2500 "), 2.5);
    assert_eq!(timeout("+2000"), 2.0);
    assert_eq!(timeout("1"), 1.0);
    assert_eq!(timeout("invalid"), 120.0);
    assert_eq!(timeout("1500.5"), 120.0);
    assert_eq!(timeout("1e3"), 120.0);
    assert_eq!(timeout(""), 120.0);

    let wait = |value: &str| load(&[("MEMORY_EXTRACT_WAIT_MS", value)]).extract_wait_seconds;
    assert_eq!(wait("0"), 0.0);
    assert_eq!(wait("1"), 1.0 / 1000.0);
    assert_eq!(wait("-1000"), 0.0);
    assert_eq!(wait("1500"), 1.5);
    assert_eq!(wait("20_000"), 20.0);
    assert_eq!(wait("invalid"), 20.0);
    assert_eq!(wait(""), 20.0);

    let probe = |value: &str| load(&[("MEMORY_PROBE_TIMEOUT_MS", value)]).upstream_probe_timeout;
    assert_eq!(probe("5000"), 5.0);
    assert_eq!(probe("1000"), 1.0);
    assert_eq!(probe("999"), 1.0);
    assert_eq!(probe("0"), 1.0);
    assert_eq!(probe("-1"), 1.0);
    assert_eq!(probe("2500"), 2.5);
    assert_eq!(probe("invalid"), 5.0);
    assert_eq!(probe(""), 5.0);

    let connect =
        |value: &str| load(&[("MEMORY_CONNECT_TIMEOUT_MS", value)]).stream_connect_timeout;
    assert_eq!(connect("10000"), 10.0);
    assert_eq!(connect("999"), 1.0);
    assert_eq!(connect("7500"), 7.5);
    assert_eq!(connect("0"), 1.0);
    assert_eq!(connect("invalid"), 10.0);
    assert_eq!(connect(""), 10.0);

    let defaults = Config::load_with(&BTreeMap::new(), Some(&missing));
    assert_eq!(defaults.extract_timeout_seconds, 120.0);
    assert_eq!(defaults.extract_wait_seconds, 20.0);
    assert_eq!(defaults.upstream_probe_timeout, 5.0);
    assert_eq!(defaults.stream_connect_timeout, 10.0);
}

#[test]
fn validate_auth_matches_create_app_message() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());

    let default = Config::default();
    assert_eq!(default.validate_auth(), Err(AUTH_ERROR.to_owned()));

    let no_auth = Config {
        allow_no_auth: true,
        ..Config::default()
    };
    assert!(no_auth.validate_auth().is_ok());

    let with_token = Config {
        token: "secret".to_owned(),
        ..Config::default()
    };
    assert!(with_token.validate_auth().is_ok());

    let both = Config {
        token: "secret".to_owned(),
        allow_no_auth: true,
        ..Config::default()
    };
    assert!(both.validate_auth().is_ok());

    // Python truthiness: a whitespace-only token is non-empty, so auth passes.
    let whitespace_token = Config {
        token: "  ".to_owned(),
        ..Config::default()
    };
    assert!(whitespace_token.validate_auth().is_ok());

    let empty = Config::load_with(&BTreeMap::new(), Some(&missing));
    assert_eq!(empty.validate_auth(), Err(AUTH_ERROR.to_owned()));

    let allow = Config::load_with(&map(&[("MEMORY_ALLOW_NO_AUTH", "1")]), Some(&missing));
    assert!(allow.validate_auth().is_ok());

    let file = write_file(dir.path(), "auth.env", "MEMORY_GATEWAY_TOKEN=file-secret\n");
    let from_file = Config::load_with(&BTreeMap::new(), Some(&file));
    assert!(from_file.validate_auth().is_ok());

    let spaced = write_file(dir.path(), "spaced.env", "MEMORY_GATEWAY_TOKEN=\"  \"\n");
    let config = Config::load_with(&BTreeMap::new(), Some(&spaced));
    assert_eq!(config.token, "  ");
    assert!(config.validate_auth().is_ok());
}

#[test]
fn string_values_are_raw_and_upstream_strips_trailing_slashes() {
    let _lock = test_lock();
    let dir = tempdir().unwrap();
    let missing = missing_config(dir.path());
    let load = |pairs: &[(&str, &str)]| Config::load_with(&map(pairs), Some(&missing));

    let config = load(&[
        ("MEMORY_BIND", "  0.0.0.0  "),
        ("MEMORY_PORT", " 4321 "),
        ("MEMORY_UPSTREAM", " http://example.test/ "),
        ("MEMORY_GATEWAY_TOKEN", "  spaced-token  "),
        ("MEMORY_EXTRACT_MODEL", "  model  "),
        ("MEMORY_DB", " /tmp/raw db.sqlite3 "),
    ]);
    assert_eq!(config.bind, "  0.0.0.0  ");
    assert_eq!(config.port, 4321);
    // Only trailing slashes are stripped; the trailing space protects the slash.
    assert_eq!(config.upstream, " http://example.test/ ");
    assert_eq!(config.token, "  spaced-token  ");
    assert_eq!(config.extract_model, "  model  ");
    assert_eq!(config.db_path, PathBuf::from(" /tmp/raw db.sqlite3 "));

    for (raw, expected) in [
        ("http://127.0.0.1:8181", "http://127.0.0.1:8181"),
        ("http://127.0.0.1:8181/", "http://127.0.0.1:8181"),
        ("http://127.0.0.1:8181///", "http://127.0.0.1:8181"),
        ("http://127.0.0.1:8181/path/", "http://127.0.0.1:8181/path"),
        ("//", ""),
        ("/", ""),
        ("   ", "   "),
    ] {
        let config = load(&[("MEMORY_UPSTREAM", raw)]);
        assert_eq!(config.upstream, expected, "raw {raw:?}");
    }
}

#[test]
fn load_with_uses_home_from_env_map_for_defaults_and_tilde() {
    let _lock = test_lock();
    let home = tempdir().unwrap();
    let home_str = home.path().to_str().expect("temp home is UTF-8");

    // With HOME in the env map and no MEMORY_DB/MEMORY_CONFIG, both the default
    // DB path and default config file follow the map's HOME.
    let env = map(&[("HOME", home_str)]);
    let config = Config::load_with(&env, None);
    assert_eq!(
        config.db_path,
        home.path()
            .join(".local")
            .join("share")
            .join("memory-gateway")
            .join("memory.sqlite3")
    );
    assert_eq!(config.bind, "0.0.0.0");
    assert_eq!(config.port, 1234);

    // ~ in MEMORY_DB expands against the env map's HOME.
    let env = map(&[("HOME", home_str), ("MEMORY_DB", "~/data/tilde.sqlite3")]);
    let config = Config::load_with(&env, Some(&missing_config(home.path())));
    assert_eq!(config.db_path, home.path().join("data/tilde.sqlite3"));

    // The default config file under HOME is read when MEMORY_CONFIG is absent.
    let default_file = write_file(
        home.path(),
        ".config/memory-gateway/gateway.env",
        "MEMORY_BIND=from-default\nMEMORY_PORT=6001\n",
    );
    assert!(default_file.exists());
    let env = map(&[("HOME", home_str)]);
    let config = Config::load_with(&env, None);
    assert_eq!(config.bind, "from-default");
    assert_eq!(config.port, 6001);

    // MEMORY_CONFIG is trimmed and expands ~ against the env map's HOME.
    write_file(
        home.path(),
        "custom.env",
        "MEMORY_BIND=from-custom\nMEMORY_PORT=6002\n",
    );
    let env = map(&[("HOME", home_str), ("MEMORY_CONFIG", "  \t~/custom.env  ")]);
    let config = Config::load_with(&env, None);
    assert_eq!(config.bind, "from-custom");
    assert_eq!(config.port, 6002);

    // Whitespace-only MEMORY_CONFIG falls back to the default path.
    let env = map(&[("HOME", home_str), ("MEMORY_CONFIG", "  \u{1c} ")]);
    let config = Config::load_with(&env, None);
    assert_eq!(config.bind, "from-default");
    assert_eq!(config.port, 6001);

    // An explicit config path expands ~ against the env map's HOME and wins
    // over MEMORY_CONFIG.
    let explicit_file = write_file(
        home.path(),
        "explicit.env",
        "MEMORY_BIND=from-explicit\nMEMORY_PORT=6003\n",
    );
    let config = Config::load_with(
        &map(&[("HOME", home_str)]),
        Some(Path::new("~/explicit.env")),
    );
    assert_eq!(config.bind, "from-explicit");
    assert_eq!(config.port, 6003);
    let env = map(&[
        ("HOME", home_str),
        ("MEMORY_CONFIG", default_file.to_str().unwrap()),
    ]);
    let config = Config::load_with(&env, Some(&explicit_file));
    assert_eq!(config.bind, "from-explicit");
    assert_eq!(config.port, 6003);

    // A MEMORY_CONFIG entry inside the env file does not select another file.
    let other = write_file(
        home.path(),
        "other.env",
        "MEMORY_BIND=from-other\nMEMORY_PORT=6009\n",
    );
    let selector = write_file(
        home.path(),
        "selector.env",
        &format!(
            "MEMORY_CONFIG={}\nMEMORY_BIND=from-selector\nMEMORY_PORT=6004\n",
            other.display()
        ),
    );
    let env = map(&[
        ("HOME", home_str),
        ("MEMORY_CONFIG", selector.to_str().unwrap()),
    ]);
    let config = Config::load_with(&env, None);
    assert_eq!(config.bind, "from-selector");
    assert_eq!(config.port, 6004);

    // An explicitly empty HOME in the env map is not treated as an override;
    // the ambient home applies for default paths.
    let env = map(&[("HOME", "")]);
    let config = Config::load_with(&env, Some(&missing_config(home.path())));
    assert_eq!(config.db_path, default_db_path());
}
