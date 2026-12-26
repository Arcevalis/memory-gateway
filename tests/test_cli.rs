mod common;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::*;
use serde_json::Value;

const MEMCTL: &str = env!("CARGO_BIN_EXE_memctl");

fn run_memctl(
    config_file: &Path,
    home: &Path,
    port: u16,
    args: &[&str],
    admin_url: Option<&str>,
) -> Output {
    let mut command = Command::new(MEMCTL);
    command
        .env_clear()
        .env("HOME", home)
        .env("MEMORY_CONFIG", config_file)
        .env("MEMORY_BIND", "127.0.0.1")
        .env("MEMORY_PORT", port.to_string())
        .env("MEMORY_GATEWAY_TOKEN", TOKEN)
        .args(args);
    if let Some(url) = admin_url {
        command.env("MEMORY_ADMIN_URL", url);
    }
    command.output().expect("run memctl")
}

fn stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "memctl failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("memctl stdout JSON")
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_memctl_commands_and_error_shapes() {
    let mock = MockUpstream::start().await;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(&mock.url, dir.path().join("memory.sqlite3"));
    let gw = GatewayServer::start(config).await;
    let port: u16 = gw
        .url
        .rsplit(':')
        .next()
        .unwrap()
        .parse()
        .expect("gateway port");
    let config_file = dir.path().join("gateway.env");
    std::fs::write(&config_file, "# test config\n").unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &[
            "add-fact",
            "User prefers metric units.",
            "--key",
            "units",
            "--pinned",
            "--source",
            "manual",
        ],
        None,
    );
    let added = stdout_json(&output);
    let fact_id = added["fact"]["id"].as_i64().expect("fact id");
    assert_eq!(added["fact"]["key"], "units");
    assert_eq!(added["fact"]["content"], "User prefers metric units.");
    assert_eq!(added["fact"]["pinned"], true);
    assert_eq!(added["fact"]["source"], "manual");

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["list-facts", "--limit", "100"],
        None,
    );
    let listed = stdout_json(&output);
    assert_eq!(listed["facts"].as_array().unwrap().len(), 1);
    assert_eq!(listed["facts"][0]["id"], fact_id);

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["search", "metric", "--limit", "8"],
        None,
    );
    let search = stdout_json(&output);
    assert_eq!(search["facts"][0]["id"], fact_id);

    // Updating a keyed fact without --pinned/--unpinned preserves its pinned
    // state (and the fact id).
    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["add-fact", "User prefers imperial units.", "--key", "units"],
        None,
    );
    let updated = stdout_json(&output);
    assert_eq!(updated["fact"]["id"], fact_id);
    assert_eq!(updated["fact"]["pinned"], true);
    assert_eq!(updated["fact"]["content"], "User prefers imperial units.");

    let output = run_memctl(&config_file, &home, port, &["stats"], None);
    let stats = stdout_json(&output);
    assert_eq!(stats["facts"], 1);
    assert_eq!(stats["exchanges"], 0);

    // Add an exchange directly through the store so list/delete-exchange and
    // export/import cover both tables.
    let (inserted, exchange_id) = gw
        .state
        .store
        .add_exchange("Question?", "Answer.", Some("chat-a"), Some(1234))
        .unwrap();
    assert!(inserted);
    let exchange_id = exchange_id.unwrap();

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["list-exchanges", "--limit", "20"],
        None,
    );
    let listed = stdout_json(&output);
    assert_eq!(listed["exchanges"].as_array().unwrap().len(), 1);
    assert_eq!(listed["exchanges"][0]["user_text"], "Question?");

    let export_path: PathBuf = dir.path().join("memory-export.json");
    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["export", export_path.to_str().unwrap()],
        None,
    );
    assert!(output.status.success(), "{}", stderr_text(&output));
    let export_stdout = String::from_utf8_lossy(&output.stdout);
    assert!(export_stdout.starts_with("wrote "));
    assert!(export_stdout.contains("memory-export.json"));
    let exported: Value =
        serde_json::from_str(&std::fs::read_to_string(&export_path).unwrap()).unwrap();
    assert_eq!(exported["facts"][0]["key"], "units");
    assert_eq!(exported["exchanges"][0]["user_text"], "Question?");
    let mode = std::fs::metadata(&export_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["import", export_path.to_str().unwrap()],
        None,
    );
    let imported = stdout_json(&output);
    assert_eq!(imported, serde_json::json!({"facts": 1, "exchanges": 0}));

    // Wildcard binds map to 127.0.0.1 for the admin URL.
    let output = Command::new(MEMCTL)
        .env_clear()
        .env("HOME", &home)
        .env("MEMORY_CONFIG", &config_file)
        .env("MEMORY_BIND", "0.0.0.0")
        .env("MEMORY_PORT", port.to_string())
        .env("MEMORY_GATEWAY_TOKEN", TOKEN)
        .args(["stats"])
        .output()
        .expect("run memctl with wildcard bind");
    let stats = stdout_json(&output);
    assert_eq!(stats["facts"], 1);

    // MEMORY_ADMIN_URL override.
    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["stats"],
        Some(&format!("{}/", gw.url)),
    );
    let stats = stdout_json(&output);
    assert_eq!(stats["facts"], 1);

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["delete-exchange", &exchange_id.to_string()],
        None,
    );
    let deleted = stdout_json(&output);
    assert_eq!(
        deleted,
        serde_json::json!({"deleted": true, "id": exchange_id})
    );

    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["delete-fact", &fact_id.to_string()],
        None,
    );
    let deleted = stdout_json(&output);
    assert_eq!(deleted, serde_json::json!({"deleted": true, "id": fact_id}));

    // HTTP error detail extraction and exit code.
    let output = run_memctl(&config_file, &home, port, &["add-fact", "   "], None);
    assert!(!output.status.success());
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr_text(&output).contains("HTTP 400: content must be a non-empty string"),
        "stderr: {}",
        stderr_text(&output)
    );

    let output = run_memctl(&config_file, &home, port, &["delete-fact", "999999"], None);
    assert!(!output.status.success());
    assert!(stderr_text(&output).contains("HTTP 404: fact not found"));

    // Unreachable admin URL -> "request failed" and exit 1.
    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["stats"],
        Some("http://127.0.0.1:1"),
    );
    assert!(!output.status.success());
    assert!(
        stderr_text(&output).contains("request failed:"),
        "stderr: {}",
        stderr_text(&output)
    );

    // Mutually exclusive pin flags are rejected by the parser (argparse exit 2).
    let output = run_memctl(
        &config_file,
        &home,
        port,
        &["add-fact", "x", "--pinned", "--unpinned"],
        None,
    );
    assert!(!output.status.success());
    assert_eq!(output.status.code(), Some(2));

    gw.stop().await;
    mock.stop().await;
}
