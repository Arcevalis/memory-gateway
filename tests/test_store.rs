//! Port of `tests/test_store.py` plus Rust-specific store requirements:
//! FTS5/Porter availability, UTF-8 handling, owner-only permissions, exact
//! JSON field order, schema-version rejection, Python import quirks, and the
//! async `spawn_blocking` wrappers. All data is synthetic and all databases
//! live in temporary directories.

use std::collections::HashSet;
use std::fs;

use memory_gateway::store::{
    Exchange, ExportData, Fact, ImportResult, MemoryStore, SCHEMA_SQL, SCHEMA_VERSION, Stats,
    StoreError, pair_hash,
};
use rusqlite::Connection;
use serde_json::json;
use tempfile::TempDir;

fn open_store(dir: &TempDir) -> MemoryStore {
    MemoryStore::open(dir.path().join("memory.sqlite3")).expect("open memory store")
}

fn ids(facts: &[Fact]) -> Vec<i64> {
    facts.iter().map(|fact| fact.id).collect()
}

fn exchange_ids(exchanges: &[Exchange]) -> Vec<i64> {
    exchanges.iter().map(|exchange| exchange.id).collect()
}

fn assert_value_error<T: std::fmt::Debug>(result: Result<T, StoreError>, expected: &str) {
    match result {
        Err(StoreError::ValueError(message)) => assert_eq!(message, expected),
        other => panic!("expected ValueError({expected:?}), got {other:?}"),
    }
}

// ----- ported from tests/test_store.py -----

#[test]
fn fact_upsert_update_delete_and_fts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    let first = store
        .upsert_fact("User likes tea.", Some("drink"), Some(true), Some("manual"))
        .expect("upsert first");
    let second = store
        .upsert_fact("User likes coffee.", Some("drink"), Some(true), None)
        .expect("upsert second");
    assert_eq!(first.id, second.id);
    assert_eq!(second.content, "User likes coffee.");
    assert_eq!(second.source.as_deref(), Some("manual"));
    assert!(second.pinned);

    let rows = store.search_facts("\"tea\"", 8).expect("search tea");
    assert!(rows.is_empty());
    let rows = store.search_facts("\"coffee\"", 8).expect("search coffee");
    assert_eq!(ids(&rows), vec![first.id]);
    assert!(rows[0].rank.expect("rank present") <= 0.0);

    assert!(store.delete_fact(first.id).expect("delete fact"));
    assert!(
        store
            .search_facts("\"coffee\"", 8)
            .expect("search")
            .is_empty()
    );
    assert!(!store.delete_fact(first.id).expect("delete again"));
}

#[test]
fn facts_without_keys_and_pinned_listing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    let one = store
        .upsert_fact("First fact.", None, None, None)
        .expect("upsert one");
    let two = store
        .upsert_fact("Second fact.", None, Some(true), None)
        .expect("upsert two");
    assert_eq!(one.key, None);
    let three = store
        .upsert_fact("Another fact.", None, None, None)
        .expect("upsert three");
    assert_ne!(three.id, one.id);
    assert_eq!(
        ids(&store.pinned_facts(1000).expect("pinned facts")),
        vec![two.id]
    );
    let listed: HashSet<i64> = store
        .list_facts(100, 0)
        .expect("list facts")
        .into_iter()
        .map(|fact| fact.id)
        .collect();
    assert_eq!(listed, HashSet::from([one.id, two.id, three.id]));
}

#[test]
fn fact_search_uses_porter_stemming() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    let fact = store
        .upsert_fact("User likes green tea.", Some("drink"), None, None)
        .expect("upsert fact");
    assert_eq!(
        ids(&store.search_facts("\"like\"", 8).expect("search like")),
        vec![fact.id]
    );
    assert_eq!(
        ids(&store.search_facts("\"likes\"", 8).expect("search likes")),
        vec![fact.id]
    );
    assert_eq!(
        store
            .get_fact_by_key("drink")
            .expect("get by key")
            .map(|row| row.id),
        Some(fact.id)
    );
    assert!(store.delete_fact_by_key("drink").expect("delete by key"));
    assert_eq!(
        store.get_fact_by_key("drink").expect("get deleted key"),
        None
    );
}

#[test]
fn exchange_dedupe_and_delete() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    let (inserted, first_id) = store
        .add_exchange(
            "My favorite color is teal.",
            "Noted.",
            Some("chat-1"),
            Some(1000),
        )
        .expect("add exchange");
    assert!(inserted);
    let first_id = first_id.expect("first exchange id");
    let (duplicate, second_id) = store
        .add_exchange(
            "My favorite color is teal.",
            "Noted.",
            Some("chat-2"),
            Some(2000),
        )
        .expect("duplicate exchange");
    assert!(!duplicate);
    assert_eq!(second_id, Some(first_id));
    assert_eq!(store.stats().expect("stats").exchanges, 1);

    let rows = store.search_exchanges("\"teal\"", 8).expect("search teal");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].conversation_hint.as_deref(), Some("chat-1"));
    assert_eq!(rows[0].created_at, 1000);
    assert!(rows[0].rank.is_some());
    assert!(store.delete_exchange(first_id).expect("delete exchange"));
    assert!(
        store
            .search_exchanges("\"teal\"", 8)
            .expect("search after delete")
            .is_empty()
    );
    assert!(!store.delete_exchange(first_id).expect("delete again"));
}

#[test]
fn exchange_pair_hash_is_stable() {
    assert_eq!(pair_hash("a", "b"), pair_hash("a", "b"));
    assert_ne!(pair_hash("a", "b"), pair_hash("a", "b "));
    assert_ne!(pair_hash("\x00", ""), pair_hash("", "\x00"));

    // Known SHA-256 vectors for 8-byte big-endian length prefixes + UTF-8 bytes.
    assert_eq!(
        pair_hash("a", "b"),
        "3c9d591045bc8876f9d0399bbfb05c6a412096e906f73278f98406cd5dca86df"
    );
    assert_eq!(
        pair_hash("", ""),
        "374708fff7719dd5979ec875d56cd2286f6d3cf7ec317a3b25632aab28ec37bb"
    );
    assert_eq!(
        pair_hash("\x00", ""),
        "225e8b0669f42feb38bc1d07704ef23ec77341427d2e8cd9403b7d381937cfae"
    );
    assert_eq!(
        pair_hash("", "\x00"),
        "942aacd38dc88cdcad270e4ca0fa2a14566f7126ae4c3a31207b4d6b3dc4d4b3"
    );
    assert_eq!(
        pair_hash("é", "🙂"),
        "7318f06badad648c90c850253f7104f2ffb87122a42720024d7dc55fec168946"
    );
    assert_eq!(
        pair_hash("User likes tea.", "Noted."),
        "d1435e437c49354672fd73de51f68d637b218fbed8a9e53f1fed6d5ed772bf80"
    );
    assert_eq!(
        pair_hash("東京", "晴れ"),
        "eca7344fcd19a4b19e930570a64b521af994b9f03504e1851513a779236e4c7f"
    );
}

#[test]
fn export_import_round_trip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = MemoryStore::open(dir.path().join("memory.sqlite3")).expect("open store");
    store
        .upsert_fact(
            "User prefers Celsius.",
            Some("units"),
            Some(true),
            Some("manual"),
        )
        .expect("upsert fact");
    store
        .add_exchange("Question?", "Answer.", Some("chat-a"), Some(1234))
        .expect("add exchange");
    let exported = store.export_data().expect("export");
    assert_eq!(exported.version, 1);
    assert_eq!(exported.facts[0].content, "User prefers Celsius.");
    assert_eq!(exported.exchanges[0].user_text, "Question?");

    let other = MemoryStore::open(dir.path().join("copy.sqlite3")).expect("open copy store");
    let payload = serde_json::to_value(&exported).expect("export to JSON value");
    let result = other.import_data(&payload).expect("import");
    assert_eq!(
        result,
        ImportResult {
            facts: 1,
            exchanges: 1
        }
    );
    assert_eq!(other.stats().expect("stats").facts, 1);
    assert_eq!(other.stats().expect("stats").exchanges, 1);
    assert!(
        !other
            .search_facts("\"Celsius\"", 8)
            .expect("search")
            .is_empty()
    );
    assert!(
        !other
            .search_exchanges("\"Question\"", 8)
            .expect("search")
            .is_empty()
    );

    // The round trip preserves record timestamps and exchange metadata.
    let imported_fact = other
        .get_fact_by_key("units")
        .expect("get imported fact")
        .expect("imported fact exists");
    assert!(imported_fact.pinned);
    assert_eq!(imported_fact.created_at, exported.facts[0].created_at);
    assert_eq!(imported_fact.updated_at, exported.facts[0].updated_at);
    let imported_exchange = other.list_exchanges(10, 0).expect("list exchanges");
    assert_eq!(imported_exchange[0].created_at, 1234);
    assert_eq!(
        imported_exchange[0].conversation_hint.as_deref(),
        Some("chat-a")
    );

    let again = other.import_data(&payload).expect("import again");
    assert_eq!(again.exchanges, 0);
    assert_eq!(again.facts, 1);
    assert_eq!(other.stats().expect("stats").exchanges, 1);
}

#[test]
fn import_rejects_bad_payloads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    assert_value_error(
        store.import_data(&json!({"facts": [{"content": ""}]})),
        "each fact needs non-empty content",
    );
    assert_value_error(
        store.import_data(&json!({"exchanges": [{"user_text": "x"}]})),
        "each exchange needs user_text and assistant_text",
    );
    assert_value_error(
        store.import_data(&json!({"facts": "not-a-list"})),
        "facts and exchanges must be lists",
    );
    assert_value_error(
        store.add_exchange("", "answer", None, None),
        "user and assistant text must not be empty",
    );
    assert_value_error(
        store.upsert_fact("   ", None, None, None),
        "fact content must not be empty",
    );
}

#[test]
fn schema_version_and_health() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);
    assert!(store.health().expect("health"));
    assert_eq!(store.stats().expect("stats").schema_version, SCHEMA_VERSION);
    assert_eq!(SCHEMA_VERSION, 2);
    let conn = Connection::open(store.path()).expect("open raw connection");
    let version: i64 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .expect("user_version");
    assert_eq!(version, SCHEMA_VERSION);
    let mut stmt = conn
        .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' \
             AND name IN ('facts', 'exchanges', 'facts_fts', 'exchanges_fts') ORDER BY name",
        )
        .expect("prepare schema query");
    let tables: Vec<String> = stmt
        .query_map([], |row| row.get(0))
        .expect("query schema")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect schema");
    assert_eq!(
        tables,
        vec!["exchanges", "exchanges_fts", "facts", "facts_fts"]
    );
}

// ----- Rust-specific store requirements -----

#[test]
fn fts5_and_porter_are_available_in_linked_build() {
    assert!(SCHEMA_SQL.contains("tokenize='porter unicode61'"));
    assert!(SCHEMA_SQL.contains("tokenize='unicode61'"));

    let dir = tempfile::tempdir().expect("tempdir");
    {
        let conn = Connection::open(dir.path().join("compile.sqlite3")).expect("open raw db");
        let mut stmt = conn
            .prepare("PRAGMA compile_options")
            .expect("prepare compile_options");
        let options: Vec<String> = stmt
            .query_map([], |row| row.get(0))
            .expect("query compile_options")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect compile_options");
        assert!(
            options.iter().any(|option| option == "ENABLE_FTS5"),
            "linked SQLite must be built with FTS5; compile_options={options:?}"
        );
    }

    // A real `porter unicode61` index matches inflections of "like".
    let store = open_store(&dir);
    let fact = store
        .upsert_fact("User likes green tea.", Some("drink"), None, None)
        .expect("upsert fact");
    assert_eq!(
        ids(&store.search_facts("\"like\"", 8).expect("search like")),
        vec![fact.id]
    );
    assert_eq!(
        ids(&store.search_facts("\"likes\"", 8).expect("search likes")),
        vec![fact.id]
    );
    assert_eq!(
        ids(&store.search_facts("\"liked\"", 8).expect("search liked")),
        vec![fact.id]
    );

    // Exchanges deliberately use plain unicode61, so "likes" does not stem.
    store
        .add_exchange("User likes tea?", "Noted.", None, Some(10))
        .expect("add exchange");
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges("\"likes\"", 8)
                .expect("search likes")
        ),
        vec![1]
    );
    assert!(
        store
            .search_exchanges("\"like\"", 8)
            .expect("search like")
            .is_empty()
    );
}

#[test]
fn search_orders_by_bm25_rank() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    // Both rows match "alpha" once; the shorter row has the better BM25 score.
    let long = store
        .upsert_fact(
            "Synthetic alpha note with many extra filler words to make this row longer than the other one",
            None,
            None,
            None,
        )
        .expect("upsert long fact");
    let short = store
        .upsert_fact("Synthetic alpha note", None, None, None)
        .expect("upsert short fact");

    let rows = store.search_facts("\"alpha\"", 8).expect("search alpha");
    assert_eq!(ids(&rows), vec![short.id, long.id]);
    assert!(rows[0].rank.expect("rank") < rows[1].rank.expect("rank"));
    assert!(rows[1].rank.expect("rank") <= 0.0);

    let limited = store.search_facts("\"alpha\"", 1).expect("limited search");
    assert_eq!(ids(&limited), vec![short.id]);
}

#[test]
fn unicode_content_and_keys_are_preserved() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    // Surrounding Unicode/C0 whitespace is stripped exactly like Python's str.strip().
    let fact = store
        .upsert_fact(
            "\u{3000}\u{1c} 東京の空は晴れです 🌤️ café \u{1f}\t",
            Some("café_日本_🗝"),
            Some(true),
            Some("manual"),
        )
        .expect("upsert unicode fact");
    assert_eq!(fact.content, "東京の空は晴れです 🌤️ café");
    assert_eq!(fact.key.as_deref(), Some("café_日本_🗝"));
    assert_eq!(
        store
            .get_fact_by_key("café_日本_🗝")
            .expect("get by unicode key")
            .map(|row| row.id),
        Some(fact.id)
    );

    // Multi-byte content is stored and read back without byte slicing.
    let long_content = "漢字".repeat(400);
    let long_fact = store
        .upsert_fact(&long_content, Some("long"), None, None)
        .expect("upsert long unicode fact");
    assert_eq!(long_fact.content, long_content);
    assert_eq!(long_fact.content.chars().count(), 800);
    assert_eq!(
        store
            .get_fact(long_fact.id)
            .expect("get long fact")
            .map(|row| row.content),
        Some(long_content)
    );

    // unicode61 tokenizes the CJK run as one token; no byte slicing is involved.
    let searched = store
        .search_facts("\"東京の空は晴れです\"", 8)
        .expect("search unicode fact");
    assert_eq!(ids(&searched), vec![fact.id]);
    assert_eq!(searched[0].content, fact.content);

    // Updating through the non-ASCII key keeps the same row and replaces content.
    let updated = store
        .upsert_fact("Über café — 日本語", Some("café_日本_🗝"), None, None)
        .expect("update unicode fact");
    assert_eq!(updated.id, fact.id);
    assert_eq!(updated.content, "Über café — 日本語");
    assert_eq!(updated.source.as_deref(), Some("manual"));

    // Exchange text and hints are stored verbatim (no strip).
    let user_text = "  東京 の 天気 は 晴れ ですか  ";
    let assistant_text = "  はい 晴れ です  ";
    let (inserted, exchange_id) = store
        .add_exchange(user_text, assistant_text, Some("会話-😀"), Some(42))
        .expect("add unicode exchange");
    assert!(inserted);
    let exchange_id = exchange_id.expect("exchange id");
    let exchanges = store
        .search_exchanges("\"東京\"", 8)
        .expect("search unicode exchange");
    assert_eq!(exchange_ids(&exchanges), vec![exchange_id]);
    assert_eq!(exchanges[0].user_text, user_text);
    assert_eq!(exchanges[0].assistant_text, assistant_text);
    assert_eq!(exchanges[0].conversation_hint.as_deref(), Some("会話-😀"));
    assert_eq!(exchanges[0].created_at, 42);
}

#[cfg(unix)]
#[test]
fn owner_only_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let parent = dir.path().join("memory");
    assert!(!parent.exists());
    let db_path = parent.join("memory.sqlite3");
    let store = MemoryStore::open(&db_path).expect("open store");
    assert_eq!(
        fs::metadata(&parent)
            .expect("parent metadata")
            .permissions()
            .mode()
            & 0o777,
        0o700,
        "newly created store directory must be owner-only"
    );
    assert_eq!(
        fs::metadata(&db_path)
            .expect("db metadata")
            .permissions()
            .mode()
            & 0o777,
        0o600,
        "store database file must be owner-only"
    );
    drop(store);

    // An existing parent directory is left as-is; only the DB file is chmod-ed.
    let existing = dir.path().join("preexisting");
    fs::create_dir(&existing).expect("create preexisting dir");
    fs::set_permissions(&existing, fs::Permissions::from_mode(0o755)).expect("chmod dir");
    let nested = existing.join("memory.sqlite3");
    let _store = MemoryStore::open(&nested).expect("open in preexisting dir");
    assert_eq!(
        fs::metadata(&existing)
            .expect("dir metadata")
            .permissions()
            .mode()
            & 0o777,
        0o755,
        "existing parent permissions must not be changed"
    );
    assert_eq!(
        fs::metadata(&nested)
            .expect("db metadata")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
}

#[test]
fn json_field_order_and_shape_match_python() {
    let fact = Fact {
        id: 7,
        key: None,
        content: "Synthetic fact".to_string(),
        pinned: true,
        source: Some("manual".to_string()),
        created_at: 111,
        updated_at: 222,
        rank: None,
    };
    assert_eq!(
        serde_json::to_string(&fact).expect("serialize fact"),
        r#"{"id":7,"key":null,"content":"Synthetic fact","pinned":true,"source":"manual","created_at":111,"updated_at":222}"#
    );
    let ranked_fact = Fact {
        rank: Some(-1.5),
        ..fact.clone()
    };
    assert_eq!(
        serde_json::to_string(&ranked_fact).expect("serialize ranked fact"),
        r#"{"id":7,"key":null,"content":"Synthetic fact","pinned":true,"source":"manual","created_at":111,"updated_at":222,"rank":-1.5}"#
    );

    let exchange = Exchange {
        id: 3,
        user_text: "Synthetic question?".to_string(),
        assistant_text: "Synthetic answer.".to_string(),
        created_at: 9,
        conversation_hint: None,
        content_hash: "feedface".to_string(),
        rank: None,
    };
    assert_eq!(
        serde_json::to_string(&exchange).expect("serialize exchange"),
        r#"{"id":3,"user_text":"Synthetic question?","assistant_text":"Synthetic answer.","created_at":9,"conversation_hint":null,"content_hash":"feedface"}"#
    );
    let ranked_exchange = Exchange {
        rank: Some(-0.25),
        ..exchange.clone()
    };
    assert_eq!(
        serde_json::to_string(&ranked_exchange).expect("serialize ranked exchange"),
        r#"{"id":3,"user_text":"Synthetic question?","assistant_text":"Synthetic answer.","created_at":9,"conversation_hint":null,"content_hash":"feedface","rank":-0.25}"#
    );

    assert_eq!(
        serde_json::to_string(&Stats {
            facts: 2,
            pinned_facts: 1,
            exchanges: 3,
            db_bytes: 4096,
            schema_version: 2,
        })
        .expect("serialize stats"),
        r#"{"facts":2,"pinned_facts":1,"exchanges":3,"db_bytes":4096,"schema_version":2}"#
    );
    assert_eq!(
        serde_json::to_string(&ImportResult {
            facts: 1,
            exchanges: 2,
        })
        .expect("serialize import result"),
        r#"{"facts":1,"exchanges":2}"#
    );
    let export = ExportData {
        version: 1,
        exported_at: 123,
        facts: vec![fact.clone()],
        exchanges: vec![exchange.clone()],
    };
    assert_eq!(
        serde_json::to_string(&export).expect("serialize export"),
        concat!(
            r#"{"version":1,"exported_at":123,"facts":["#,
            r#"{"id":7,"key":null,"content":"Synthetic fact","pinned":true,"source":"manual","created_at":111,"updated_at":222}"#,
            r#"],"exchanges":["#,
            r#"{"id":3,"user_text":"Synthetic question?","assistant_text":"Synthetic answer.","created_at":9,"conversation_hint":null,"content_hash":"feedface"}"#,
            r#"]}"#
        )
    );

    // Store results: optionals are null (not omitted); rank is appended only on search rows.
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);
    let stored = store
        .upsert_fact("Synthetic order fact", None, Some(false), None)
        .expect("upsert fact");
    let stored_json = serde_json::to_string(&stored).expect("serialize stored fact");
    assert!(stored_json.contains(r#""key":null"#), "{stored_json}");
    assert!(stored_json.contains(r#""source":null"#), "{stored_json}");
    assert!(stored_json.contains(r#""pinned":false"#), "{stored_json}");
    assert!(!stored_json.contains(r#""rank""#), "{stored_json}");
    let searched = store.search_facts("\"order\"", 8).expect("search fact");
    let searched_json = serde_json::to_string(&searched[0]).expect("serialize search fact");
    let rank_position = searched_json
        .find(r#""rank":"#)
        .expect("rank field present");
    assert!(
        rank_position
            > searched_json
                .find(r#""updated_at":"#)
                .expect("updated_at present"),
        "rank must be appended after updated_at: {searched_json}"
    );
    let exported = store.export_data().expect("export");
    let exported_json = serde_json::to_string(&exported).expect("serialize export");
    assert!(exported_json.starts_with(r#"{"version":1,"exported_at":"#));
    assert!(exported_json.contains(r#","facts":["#));
    assert!(exported_json.contains(r#"],"exchanges":["#));
}

#[test]
fn schema_version_newer_than_supported_is_rejected() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("future.sqlite3");
    {
        let conn = Connection::open(&path).expect("open raw db");
        conn.execute_batch(SCHEMA_SQL).expect("create schema");
        conn.execute(
            "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
             VALUES ('Synthetic future fact', 'future', 1, 'manual', 10, 20)",
            [],
        )
        .expect("insert future fact");
        conn.pragma_update(None, "user_version", 3)
            .expect("set newer version");
    }

    let error = MemoryStore::open(&path).expect_err("newer schema must be rejected");
    assert!(matches!(error, StoreError::SchemaVersion(3)));
    assert_eq!(
        error.to_string(),
        "memory database schema version 3 is newer than supported 2"
    );

    // The rejected database keeps version 3 and its data.
    let conn = Connection::open(&path).expect("reopen raw db");
    let version: i64 = conn
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .expect("user_version");
    assert_eq!(version, 3);
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count facts");
    assert_eq!(count, 1);
}

#[test]
fn upsert_preserves_pinned_and_source_and_strips_blank_keys() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    let first = store
        .upsert_fact(
            "  First fact.  ",
            Some("  topic  "),
            Some(true),
            Some("manual"),
        )
        .expect("first upsert");
    assert_eq!(first.content, "First fact.");
    assert_eq!(first.key.as_deref(), Some("topic"));
    assert_eq!(first.source.as_deref(), Some("manual"));
    assert!(first.pinned);

    let second = store
        .upsert_fact("Second fact.", Some("topic"), None, None)
        .expect("second upsert");
    assert_eq!(second.id, first.id);
    assert_eq!(second.content, "Second fact.");
    assert!(second.pinned, "pinned is preserved when omitted");
    assert_eq!(
        second.source.as_deref(),
        Some("manual"),
        "source is preserved when omitted"
    );
    assert_eq!(second.created_at, first.created_at);
    assert!(second.updated_at >= first.updated_at);

    let third = store
        .upsert_fact("Third fact.", Some("topic"), Some(false), Some(""))
        .expect("third upsert");
    assert_eq!(third.id, first.id);
    assert!(!third.pinned);
    assert_eq!(
        third.source.as_deref(),
        Some(""),
        "an explicit empty source clears the stored source"
    );

    // A blank key is treated as no key, so each call inserts a new row.
    let four = store
        .upsert_fact("No key fact.", Some("   "), None, None)
        .expect("blank key one");
    let five = store
        .upsert_fact("No key fact.", Some("\u{3000}"), None, None)
        .expect("blank key two");
    assert_eq!(four.key, None);
    assert_eq!(five.key, None);
    assert_ne!(four.id, five.id);
    assert_ne!(four.id, first.id);

    assert_eq!(store.get_fact(999_999).expect("missing fact"), None);
    assert_eq!(store.get_fact_by_key("missing").expect("missing key"), None);
    assert_value_error(
        store.add_exchange("question", "   ", None, None),
        "user and assistant text must not be empty",
    );
}

#[test]
fn ordering_and_limit_clamping_match_python() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    // Import controls created_at/updated_at so ordering is deterministic.
    let imported = store
        .import_data(&json!({
            "facts": [
                {"content": "Pinned oldest", "key": "pinned", "pinned": true, "source": "manual", "created_at": 100, "updated_at": 100},
                {"content": "Auto newest", "key": "auto_new", "source": "auto", "created_at": 300, "updated_at": 300},
                {"content": "Auto middle", "key": "auto_mid", "source": "auto", "created_at": 200, "updated_at": 200},
                {"content": "Base fact", "key": "base", "created_at": 50, "updated_at": 50}
            ]
        }))
        .expect("import ordering facts");
    assert_eq!(
        imported,
        ImportResult {
            facts: 4,
            exchanges: 0
        }
    );

    let pinned = store
        .get_fact_by_key("pinned")
        .expect("pinned")
        .expect("pinned row");
    let auto_new = store
        .get_fact_by_key("auto_new")
        .expect("auto_new")
        .expect("auto_new row");
    let auto_mid = store
        .get_fact_by_key("auto_mid")
        .expect("auto_mid")
        .expect("auto_mid row");
    let base = store
        .get_fact_by_key("base")
        .expect("base")
        .expect("base row");
    assert_eq!(
        ids(&store.list_facts(100, 0).expect("list facts")),
        vec![pinned.id, auto_new.id, auto_mid.id, base.id]
    );
    assert_eq!(
        ids(&store.list_facts(2, 0).expect("limited list")),
        vec![pinned.id, auto_new.id]
    );
    assert_eq!(
        ids(&store.list_facts(2, 2).expect("offset list")),
        vec![auto_mid.id, base.id]
    );
    assert_eq!(store.list_facts(0, 0).expect("zero limit").len(), 1);
    assert_eq!(
        store.list_facts(1000, 100).expect("offset past end").len(),
        0
    );
    assert_eq!(
        ids(&store.pinned_facts(0).expect("pinned zero limit")),
        vec![pinned.id]
    );
    assert_eq!(
        ids(&store.pinned_facts(1000).expect("pinned")),
        vec![pinned.id]
    );
    assert_eq!(
        ids(&store.recent_auto_facts(0).expect("recent zero limit")),
        vec![auto_new.id]
    );
    assert_eq!(
        ids(&store.recent_auto_facts(10).expect("recent")),
        vec![auto_new.id, auto_mid.id]
    );
    assert_eq!(
        store.recent_auto_facts(1000).expect("recent max"),
        vec![auto_new.clone(), auto_mid.clone()]
    );

    // Search limit clamps to at least one.
    let found = store
        .search_facts("\"auto\"", 0)
        .expect("zero search limit");
    assert_eq!(found.len(), 1);

    // Exchanges order by created_at DESC, id DESC with the same clamping.
    let (_, first) = store
        .add_exchange("Exchange one?", "Answer one.", None, Some(100))
        .expect("exchange one");
    let (_, second) = store
        .add_exchange("Exchange two?", "Answer two.", None, Some(300))
        .expect("exchange two");
    let (_, third) = store
        .add_exchange("Exchange three?", "Answer three.", None, Some(200))
        .expect("exchange three");
    let first = first.expect("first id");
    let second = second.expect("second id");
    let third = third.expect("third id");
    assert_eq!(
        exchange_ids(&store.list_exchanges(100, 0).expect("list exchanges")),
        vec![second, third, first]
    );
    assert_eq!(
        exchange_ids(&store.list_exchanges(2, 1).expect("offset exchanges")),
        vec![third, first]
    );
    assert_eq!(
        store
            .list_exchanges(0, 0)
            .expect("zero exchange limit")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_exchanges(100, 50)
            .expect("exchange offset past end")
            .len(),
        0
    );
}

#[test]
fn import_matches_python_quirks_and_partial_semantics() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = open_store(&dir);

    // Non-object payloads and non-list fields.
    assert_value_error(
        store.import_data(&json!(["not", "an", "object"])),
        "import payload must be a JSON object",
    );
    assert_value_error(
        store.import_data(&json!({"facts": "not-a-list"})),
        "facts and exchanges must be lists",
    );
    assert_value_error(
        store.import_data(&json!({"facts": {"content": "object"}})),
        "facts and exchanges must be lists",
    );
    assert_value_error(
        store.import_data(&json!({"facts": [{"content": "x"}], "exchanges": "nope"})),
        "facts and exchanges must be lists",
    );
    // Python treats falsy values as an empty list, including empty strings/objects.
    assert_eq!(
        store
            .import_data(&json!({"facts": {}, "exchanges": ""}))
            .expect("falsy lists"),
        ImportResult {
            facts: 0,
            exchanges: 0
        }
    );
    assert_eq!(
        store
            .import_data(&json!({"facts": null, "exchanges": false}))
            .expect("null lists"),
        ImportResult {
            facts: 0,
            exchanges: 0
        }
    );
    assert_eq!(
        store.import_data(&json!({})).expect("missing lists"),
        ImportResult {
            facts: 0,
            exchanges: 0
        }
    );

    // Per-item validation messages.
    assert_value_error(
        store.import_data(&json!({"facts": [42]})),
        "each fact must be an object",
    );
    assert_value_error(
        store.import_data(&json!({"facts": [{"key": "x"}]})),
        "each fact needs non-empty content",
    );
    assert_value_error(
        store.import_data(&json!({"facts": [{"content": "   "}]})),
        "each fact needs non-empty content",
    );
    assert_value_error(
        store.import_data(&json!({"exchanges": [7]})),
        "each exchange must be an object",
    );
    assert_value_error(
        store.import_data(&json!({"exchanges": [{"user_text": "x"}]})),
        "each exchange needs user_text and assistant_text",
    );
    assert_value_error(
        store.import_data(&json!({"exchanges": [{"user_text": "x", "assistant_text": "   "}]})),
        "exchange text must not be empty",
    );

    // First import: explicit pinned/source/timestamps, float timestamp truncation.
    let first = store
        .import_data(&json!({
            "facts": [{
                "content": "  Imported fact  ",
                "key": "  k1  ",
                "pinned": true,
                "source": "manual",
                "created_at": 111,
                "updated_at": 222
            }],
            "exchanges": [
                {"user_text": "First exchange?", "assistant_text": "First answer.", "conversation_hint": "chat-a", "created_at": 1234.9}
            ]
        }))
        .expect("first import");
    assert_eq!(
        first,
        ImportResult {
            facts: 1,
            exchanges: 1
        }
    );
    let k1 = store
        .get_fact_by_key("k1")
        .expect("k1 lookup")
        .expect("k1 row");
    assert_eq!(k1.content, "Imported fact");
    assert!(k1.pinned);
    assert_eq!(k1.source.as_deref(), Some("manual"));
    assert_eq!((k1.created_at, k1.updated_at), (111, 222));
    let exchanges = store.list_exchanges(10, 0).expect("list exchanges");
    assert_eq!(exchanges[0].created_at, 1234);

    // Re-importing the same key resets pinned to false, preserves source, and
    // applies Python's bool->int and float truncation rules to timestamps.
    let second = store
        .import_data(&json!({
            "facts": [{
                "content": "Re-imported fact",
                "key": "k1",
                "created_at": true,
                "updated_at": 1234.9
            }]
        }))
        .expect("second import");
    assert_eq!(
        second,
        ImportResult {
            facts: 1,
            exchanges: 0
        }
    );
    let k1 = store
        .get_fact_by_key("k1")
        .expect("k1 lookup")
        .expect("k1 row");
    assert_eq!(k1.content, "Re-imported fact");
    assert!(
        !k1.pinned,
        "missing pinned resets to false on an existing key"
    );
    assert_eq!(
        k1.source.as_deref(),
        Some("manual"),
        "missing source preserves the existing source"
    );
    assert_eq!((k1.created_at, k1.updated_at), (1, 1234));
    assert_eq!(store.stats().expect("stats").facts, 1);

    // Python truthiness: non-empty strings are truthy; empty source string is
    // kept; non-string source and blank keys are ignored.
    let third = store
        .import_data(&json!({
            "facts": [
                {"content": "Truthy pinned", "key": "k2", "pinned": "false", "source": ""},
                {"content": "Ignored source", "key": "k3", "source": 7},
                {"content": "Unkeyed", "key": "   "},
                {"content": "Bool timestamp", "key": "k4", "created_at": false, "updated_at": "999"}
            ]
        }))
        .expect("third import");
    assert_eq!(
        third,
        ImportResult {
            facts: 4,
            exchanges: 0
        }
    );
    let k2 = store
        .get_fact_by_key("k2")
        .expect("k2 lookup")
        .expect("k2 row");
    assert!(k2.pinned, "non-empty string is truthy like Python bool()");
    assert_eq!(k2.source.as_deref(), Some(""));
    let k3 = store
        .get_fact_by_key("k3")
        .expect("k3 lookup")
        .expect("k3 row");
    assert_eq!(k3.source, None);
    let unkeyed = store
        .list_facts(100, 0)
        .expect("list facts")
        .into_iter()
        .find(|fact| fact.content == "Unkeyed")
        .expect("unkeyed row");
    assert_eq!(unkeyed.key, None);
    let k4 = store
        .get_fact_by_key("k4")
        .expect("k4 lookup")
        .expect("k4 row");
    assert_eq!(k4.created_at, 0, "false is an int subclass in Python");
    assert_ne!(k4.updated_at, 999, "string timestamps are ignored");
    assert!(k4.updated_at > 0);

    // Imported exchange quirks: bool timestamp, non-string hint ignored.
    let fourth = store
        .import_data(&json!({
            "exchanges": [
                {"user_text": "Second exchange?", "assistant_text": "Second answer.", "conversation_hint": 42, "created_at": true}
            ]
        }))
        .expect("fourth import");
    assert_eq!(
        fourth,
        ImportResult {
            facts: 0,
            exchanges: 1
        }
    );
    let mut second_matches = store
        .search_exchanges("\"Second\"", 8)
        .expect("search second exchange");
    let second_exchange = second_matches.remove(0);
    assert_eq!(second_exchange.created_at, 1);
    assert_eq!(second_exchange.conversation_hint, None);

    // Re-importing the same exchange is deduplicated and not counted.
    let duplicate = store
        .import_data(&json!({
            "exchanges": [
                {"user_text": "Second exchange?", "assistant_text": "Second answer."}
            ]
        }))
        .expect("duplicate import");
    assert_eq!(
        duplicate,
        ImportResult {
            facts: 0,
            exchanges: 0
        }
    );

    // Partial import: earlier facts survive when a later fact is invalid.
    let before = store.stats().expect("stats").facts;
    let error = store
        .import_data(&json!({
            "facts": [
                {"content": "Partial survivor", "key": "partial"},
                {"content": ""}
            ]
        }))
        .expect_err("partial import must fail");
    assert!(matches!(error, StoreError::ValueError(_)));
    assert_eq!(error.to_string(), "each fact needs non-empty content");
    assert_eq!(store.stats().expect("stats").facts, before + 1);
    assert!(
        store
            .get_fact_by_key("partial")
            .expect("partial lookup")
            .is_some()
    );

    // Facts are imported before exchanges are validated, so an invalid
    // exchange leaves the already-imported fact committed.
    let before = store.stats().expect("stats").facts;
    let error = store
        .import_data(&json!({
            "facts": [{"content": "Committed before exchange error", "key": "pre_exchange"}],
            "exchanges": [{"user_text": "only user text"}]
        }))
        .expect_err("exchange error after facts");
    assert_eq!(
        error.to_string(),
        "each exchange needs user_text and assistant_text"
    );
    assert_eq!(store.stats().expect("stats").facts, before + 1);
    assert!(
        store
            .get_fact_by_key("pre_exchange")
            .expect("pre_exchange lookup")
            .is_some()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_async_writes_are_serialized() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = MemoryStore::open(dir.path().join("memory.sqlite3")).expect("open store");
    let mut handles = Vec::new();
    for index in 0..24 {
        let store = store.clone();
        handles.push(tokio::spawn(async move {
            let content = format!("Concurrent synthetic fact {index}.");
            let key = format!("concurrent-{index}");
            store
                .upsert_fact_async(&content, Some(&key), None, None)
                .await
                .expect("concurrent upsert")
        }));
    }
    let mut ids = Vec::new();
    for handle in handles {
        ids.push(handle.await.expect("join upsert task").id);
    }
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(
        ids.len(),
        24,
        "every concurrent upsert must get its own row"
    );
    assert_eq!(store.stats_async().await.expect("stats").facts, 24);
    assert_eq!(
        store.list_facts_async(100, 0).await.expect("list").len(),
        24
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_wrappers_delegate_to_sync_methods() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = MemoryStore::open(dir.path().join("memory.sqlite3")).expect("open store");
    assert!(store.health_async().await.expect("health_async"));

    let fact = store
        .upsert_fact_async(
            "Async fact about comets.",
            Some("comet"),
            Some(true),
            Some("manual"),
        )
        .await
        .expect("upsert_fact_async");
    assert_eq!(
        store
            .get_fact_async(fact.id)
            .await
            .expect("get_fact_async")
            .map(|row| row.content),
        Some("Async fact about comets.".to_string())
    );
    assert_eq!(
        store
            .get_fact_by_key_async("comet")
            .await
            .expect("get_fact_by_key_async")
            .map(|row| row.id),
        Some(fact.id)
    );
    assert_eq!(
        ids(&store
            .list_facts_async(10, 0)
            .await
            .expect("list_facts_async")),
        vec![fact.id]
    );
    assert_eq!(
        ids(&store
            .pinned_facts_async(10)
            .await
            .expect("pinned_facts_async")),
        vec![fact.id]
    );
    assert!(
        store
            .recent_auto_facts_async(10)
            .await
            .expect("recent_auto_facts_async")
            .is_empty()
    );
    assert_eq!(
        ids(&store
            .search_facts_async("\"comet\"", 8)
            .await
            .expect("search_facts_async")),
        vec![fact.id]
    );

    let (inserted, exchange_id) = store
        .add_exchange_async(
            "Async question?",
            "Async answer.",
            Some("chat-async"),
            Some(77),
        )
        .await
        .expect("add_exchange_async");
    assert!(inserted);
    let exchange_id = exchange_id.expect("exchange id");
    assert_eq!(
        exchange_ids(
            &store
                .list_exchanges_async(10, 0)
                .await
                .expect("list_exchanges_async")
        ),
        vec![exchange_id]
    );
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges_async("\"Async\"", 8)
                .await
                .expect("search_exchanges_async")
        ),
        vec![exchange_id]
    );

    let stats = store.stats_async().await.expect("stats_async");
    assert_eq!(
        (
            stats.facts,
            stats.pinned_facts,
            stats.exchanges,
            stats.schema_version
        ),
        (1, 1, 1, SCHEMA_VERSION)
    );
    let exported = store.export_data_async().await.expect("export_data_async");
    assert_eq!(exported.facts.len(), 1);
    assert_eq!(exported.exchanges.len(), 1);

    let other = MemoryStore::open(dir.path().join("other.sqlite3")).expect("open other");
    let data = serde_json::to_value(&exported).expect("serialize export");
    assert_eq!(
        other
            .import_data_async(&data)
            .await
            .expect("import_data_async"),
        ImportResult {
            facts: 1,
            exchanges: 1
        }
    );

    let second = store
        .upsert_fact_async("Async fact about meteors.", Some("meteor"), None, None)
        .await
        .expect("upsert second");
    assert!(
        store
            .delete_fact_by_key_async("meteor")
            .await
            .expect("delete_fact_by_key_async")
    );
    assert!(
        store
            .get_fact_async(second.id)
            .await
            .expect("get deleted fact")
            .is_none()
    );
    assert!(
        store
            .delete_fact_async(fact.id)
            .await
            .expect("delete_fact_async")
    );
    assert!(
        !store
            .delete_fact_async(fact.id)
            .await
            .expect("delete missing fact")
    );
    assert!(
        !store
            .delete_fact_by_key_async("comet")
            .await
            .expect("delete missing key")
    );
    assert!(
        store
            .delete_exchange_async(exchange_id)
            .await
            .expect("delete_exchange_async")
    );
    assert!(
        !store
            .delete_exchange_async(exchange_id)
            .await
            .expect("delete missing exchange")
    );
}
