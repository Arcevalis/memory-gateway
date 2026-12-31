//! Schema migration and compatibility tests for the SQLite store.
//!
//! Every database used here is created in a temporary directory from synthetic
//! data or from the schema-only production fixture. The conditional production
//! compatibility test only ever copies the production file to a tempfile and
//! opens the copy; the original is never passed to SQLite and no fact/exchange
//! text is read or logged.

use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};
use sensen::store::{Exchange, Fact, MemoryStore, SCHEMA_VERSION, StoreError, pair_hash};
use tempfile::tempdir;

/// Schema-only fixture extracted read-only from the production database.
const PRODUCTION_SCHEMA_V2_SQL: &str = include_str!("fixtures/production-schema-v2.sql");

/// Schema version 1: identical to v2 except `facts_fts` used `unicode61`
/// instead of `porter unicode61`.
const V1_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    key TEXT UNIQUE,
    content TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    source TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_pinned_updated
    ON facts(pinned, updated_at DESC);

CREATE TABLE IF NOT EXISTS exchanges (
    id INTEGER PRIMARY KEY,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    conversation_hint TEXT,
    content_hash TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_exchanges_created
    ON exchanges(created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content,
    content='facts',
    content_rowid='id',
    tokenize='unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS exchanges_fts USING fts5(
    user_text,
    assistant_text,
    content='exchanges',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content)
        VALUES('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content)
        VALUES('delete', old.id, old.content);
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS exchanges_ai AFTER INSERT ON exchanges BEGIN
    INSERT INTO exchanges_fts(rowid, user_text, assistant_text)
        VALUES (new.id, new.user_text, new.assistant_text);
END;
CREATE TRIGGER IF NOT EXISTS exchanges_ad AFTER DELETE ON exchanges BEGIN
    INSERT INTO exchanges_fts(exchanges_fts, rowid, user_text, assistant_text)
        VALUES('delete', old.id, old.user_text, old.assistant_text);
END;
CREATE TRIGGER IF NOT EXISTS exchanges_au AFTER UPDATE ON exchanges BEGIN
    INSERT INTO exchanges_fts(exchanges_fts, rowid, user_text, assistant_text)
        VALUES('delete', old.id, old.user_text, old.assistant_text);
    INSERT INTO exchanges_fts(rowid, user_text, assistant_text)
        VALUES (new.id, new.user_text, new.assistant_text);
END;
"#;

const EXPECTED_TRIGGERS: [&str; 6] = [
    "exchanges_ad",
    "exchanges_ai",
    "exchanges_au",
    "facts_ad",
    "facts_ai",
    "facts_au",
];

fn fact_ids(facts: &[Fact]) -> Vec<i64> {
    facts.iter().map(|fact| fact.id).collect()
}

fn exchange_ids(exchanges: &[Exchange]) -> Vec<i64> {
    exchanges.iter().map(|exchange| exchange.id).collect()
}

fn schema_snapshot(conn: &Connection) -> Vec<(String, String, String)> {
    let mut stmt = conn
        .prepare(
            "SELECT type, name, coalesce(sql, '') FROM sqlite_master \
             WHERE sql IS NOT NULL ORDER BY type, name",
        )
        .expect("prepare schema snapshot");
    let rows = stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .expect("query schema snapshot");
    rows.collect::<Result<Vec<_>, _>>()
        .expect("collect schema snapshot")
}

fn trigger_names(conn: &Connection) -> Vec<String> {
    let mut stmt = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'trigger' ORDER BY name")
        .expect("prepare trigger query");
    let rows = stmt
        .query_map([], |row| row.get(0))
        .expect("query triggers");
    rows.collect::<Result<Vec<_>, _>>()
        .expect("collect triggers")
}

fn user_version(conn: &Connection) -> i64 {
    conn.pragma_query_value(None, "user_version", |row| row.get(0))
        .expect("user_version")
}

fn table_sql(conn: &Connection, name: &str) -> String {
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
        params![name],
        |row| row.get(0),
    )
    .unwrap_or_else(|error| panic!("missing table {name}: {error}"))
}

fn assert_fts_consistent(conn: &Connection) {
    for table in ["facts_fts", "exchanges_fts"] {
        conn.execute(
            &format!("INSERT INTO {table}({table}) VALUES('integrity-check')"),
            [],
        )
        .unwrap_or_else(|error| panic!("{table} integrity-check failed: {error}"));
    }
}

fn create_v1_database(path: &Path) {
    let conn = Connection::open(path).expect("open v1 database");
    conn.execute_batch(V1_SCHEMA_SQL).expect("create v1 schema");
    conn.execute(
        "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params!["User likes green tea.", "drink", 1, "manual", 1000, 1001],
    )
    .expect("insert v1 fact one");
    conn.execute(
        "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
         VALUES (?1, NULL, ?2, ?3, ?4, ?5)",
        params!["User lives in a city with trams.", 0, "auto", 1002, 1003],
    )
    .expect("insert v1 fact two");
    conn.execute(
        "INSERT INTO exchanges(user_text, assistant_text, created_at, conversation_hint, content_hash) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            "Question about trams?",
            "Trams are electric.",
            1100,
            "chat-old",
            pair_hash("Question about trams?", "Trams are electric.")
        ],
    )
    .expect("insert v1 exchange one");
    conn.execute(
        "INSERT INTO exchanges(user_text, assistant_text, created_at, conversation_hint, content_hash) \
         VALUES (?1, ?2, ?3, NULL, ?4)",
        params![
            "Question about tea?",
            "Tea is warm.",
            1200,
            pair_hash("Question about tea?", "Tea is warm.")
        ],
    )
    .expect("insert v1 exchange two");
    conn.pragma_update(None, "user_version", 1)
        .expect("set user_version 1");
    conn.close().expect("close v1 database");
}

// ----- v1 -> v3 migration -----

#[test]
fn v1_database_migrates_to_v3_with_porter_fts() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("v1.sqlite3");
    create_v1_database(&path);

    // Before migration the old unicode61 fact index does not stem.
    {
        let conn = Connection::open(&path).expect("open v1 raw");
        assert_eq!(user_version(&conn), 1);
        let old_sql = table_sql(&conn, "facts_fts");
        assert!(old_sql.contains("tokenize='unicode61'"), "{old_sql}");
        assert!(!old_sql.contains("porter"), "{old_sql}");
        let raw_count = |query: &str| -> i64 {
            conn.query_row(query, [], |row| row.get(0))
                .unwrap_or_else(|error| panic!("query {query} failed: {error}"))
        };
        assert_eq!(
            raw_count("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH '\"like\"'"),
            0,
            "v1 unicode61 does not match 'like' against 'likes'"
        );
        assert_eq!(
            raw_count("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH '\"likes\"'"),
            1
        );
        assert_eq!(
            raw_count("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH '\"tram\"'"),
            0
        );
        assert_eq!(
            raw_count("SELECT COUNT(*) FROM facts_fts WHERE facts_fts MATCH '\"trams\"'"),
            1
        );
        assert_eq!(
            raw_count("SELECT COUNT(*) FROM exchanges_fts WHERE exchanges_fts MATCH '\"trams\"'"),
            1
        );
    }

    let store = MemoryStore::open(&path).expect("migrate v1 database");

    // Version, health, and preserved data.
    assert!(store.health().expect("health"));
    let stats = store.stats().expect("stats");
    assert_eq!(stats.schema_version, SCHEMA_VERSION);
    assert_eq!(stats.schema_version, 3);
    assert_eq!(
        (stats.facts, stats.pinned_facts, stats.exchanges),
        (2, 1, 2)
    );
    let listed = store.list_facts(100, 0).expect("list facts");
    assert_eq!(fact_ids(&listed), vec![1, 2]);
    let tea = store.get_fact(1).expect("get fact 1").expect("fact 1");
    assert_eq!(tea.content, "User likes green tea.");
    assert_eq!(tea.key.as_deref(), Some("drink"));
    assert!(tea.pinned);
    assert_eq!(tea.source.as_deref(), Some("manual"));
    assert_eq!((tea.created_at, tea.updated_at), (1000, 1001));
    assert_eq!(tea.rank, None);
    let trams = store.get_fact(2).expect("get fact 2").expect("fact 2");
    assert_eq!(trams.content, "User lives in a city with trams.");
    assert_eq!(trams.key, None);
    assert!(!trams.pinned);
    assert_eq!(trams.source.as_deref(), Some("auto"));
    assert_eq!((trams.created_at, trams.updated_at), (1002, 1003));
    assert_eq!(
        store
            .get_fact_by_key("drink")
            .expect("get by key")
            .map(|fact| fact.id),
        Some(1)
    );

    // Porter stemming now matches inflections for the rebuilt old rows.
    assert_eq!(
        fact_ids(&store.search_facts("\"like\"", 8).expect("search like")),
        vec![1]
    );
    assert_eq!(
        fact_ids(&store.search_facts("\"likes\"", 8).expect("search likes")),
        vec![1]
    );
    assert_eq!(
        fact_ids(&store.search_facts("\"tram\"", 8).expect("search tram")),
        vec![2]
    );
    assert_eq!(
        fact_ids(&store.search_facts("\"trams\"", 8).expect("search trams")),
        vec![2]
    );

    // Exchanges and their FTS index survived.
    let exchanges = store.list_exchanges(100, 0).expect("list exchanges");
    assert_eq!(exchange_ids(&exchanges), vec![2, 1]);
    let old_trams = store
        .search_exchanges("\"trams\"", 8)
        .expect("search old trams");
    assert_eq!(exchange_ids(&old_trams), vec![1]);
    assert_eq!(old_trams[0].conversation_hint.as_deref(), Some("chat-old"));
    assert_eq!(old_trams[0].created_at, 1100);
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges("\"tea\"", 8)
                .expect("search old tea")
        ),
        vec![2]
    );

    // Fact triggers work after migration: insert, update, delete.
    let new_fact = store
        .upsert_fact("User enjoys running.", Some("hobby"), None, Some("manual"))
        .expect("insert migrated fact");
    assert_eq!(
        fact_ids(&store.search_facts("\"run\"", 8).expect("search run")),
        vec![new_fact.id]
    );
    assert_eq!(
        fact_ids(
            &store
                .search_facts("\"running\"", 8)
                .expect("search running")
        ),
        vec![new_fact.id]
    );
    let updated = store
        .upsert_fact("User enjoys cycling.", Some("hobby"), None, None)
        .expect("update migrated fact");
    assert_eq!(updated.id, new_fact.id);
    assert!(
        store
            .search_facts("\"running\"", 8)
            .expect("search old term")
            .is_empty()
    );
    assert_eq!(
        fact_ids(
            &store
                .search_facts("\"cycling\"", 8)
                .expect("search new term")
        ),
        vec![new_fact.id]
    );
    assert!(
        store
            .delete_fact(new_fact.id)
            .expect("delete migrated fact")
    );
    assert!(
        store
            .search_facts("\"cycling\"", 8)
            .expect("search deleted")
            .is_empty()
    );

    // Exchange triggers work after migration: insert and delete.
    let (inserted, exchange_id) = store
        .add_exchange(
            "New question about bicycles?",
            "Bicycles have two wheels.",
            Some("chat-new"),
            Some(2200),
        )
        .expect("insert migrated exchange");
    assert!(inserted);
    let exchange_id = exchange_id.expect("new exchange id");
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges("\"bicycles\"", 8)
                .expect("search bicycles")
        ),
        vec![exchange_id]
    );
    assert!(
        store
            .delete_exchange(exchange_id)
            .expect("delete migrated exchange")
    );
    assert!(
        store
            .search_exchanges("\"bicycles\"", 8)
            .expect("search deleted exchange")
            .is_empty()
    );
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges("\"trams\"", 8)
                .expect("search old trams")
        ),
        vec![1]
    );

    let db_path = store.path().to_path_buf();
    drop(store);

    // Inspect the migrated database without the store connection.
    let conn = Connection::open(&db_path).expect("open migrated raw");
    assert_eq!(user_version(&conn), 3);
    let facts_fts_sql = table_sql(&conn, "facts_fts");
    assert!(
        facts_fts_sql.contains("tokenize='porter unicode61'"),
        "{facts_fts_sql}"
    );
    let exchanges_fts_sql = table_sql(&conn, "exchanges_fts");
    assert!(
        exchanges_fts_sql.contains("tokenize='unicode61'"),
        "{exchanges_fts_sql}"
    );
    assert!(!exchanges_fts_sql.contains("porter"), "{exchanges_fts_sql}");
    assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
    for prefix in ["facts_fts%", "exchanges_fts%"] {
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name LIKE ?1",
                params![prefix],
                |row| row.get(0),
            )
            .expect("count fts tables");
        assert_eq!(count, 5, "expected one FTS5 table set for {prefix}");
    }
    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count facts");
    let exchange_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))
        .expect("count exchanges");
    assert_eq!((fact_count, exchange_count), (2, 2));
    let retained: String = conn
        .query_row("SELECT content FROM facts WHERE id = 1", [], |row| {
            row.get(0)
        })
        .expect("read retained fact");
    assert_eq!(retained, "User likes green tea.");
    assert_fts_consistent(&conn);
}

// ----- fresh v0 database -----

#[test]
fn fresh_v0_database_is_created_at_v3() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("fresh.sqlite3");
    assert!(!path.exists());

    {
        let store = MemoryStore::open(&path).expect("create fresh store");
        assert!(store.health().expect("health"));
        let stats = store.stats().expect("stats");
        assert_eq!(
            (
                stats.facts,
                stats.pinned_facts,
                stats.exchanges,
                stats.schema_version
            ),
            (0, 0, 0, 3)
        );
        assert_eq!(
            stats.db_bytes,
            fs::metadata(&path).expect("db metadata").len(),
            "stats.db_bytes reports the database file size"
        );
    }

    let conn = Connection::open(&path).expect("open fresh raw");
    assert_eq!(user_version(&conn), SCHEMA_VERSION);
    let journal_mode: String = conn
        .pragma_query_value(None, "journal_mode", |row| row.get(0))
        .expect("journal_mode");
    assert_eq!(journal_mode, "wal");
    let facts_fts_sql = table_sql(&conn, "facts_fts");
    assert!(
        facts_fts_sql.contains("tokenize='porter unicode61'"),
        "{facts_fts_sql}"
    );
    let exchanges_fts_sql = table_sql(&conn, "exchanges_fts");
    assert!(
        exchanges_fts_sql.contains("tokenize='unicode61'"),
        "{exchanges_fts_sql}"
    );
    assert!(!exchanges_fts_sql.contains("porter"));
    assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
    let tables: Vec<String> = {
        let mut stmt = conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table' \
                 AND name IN ('facts', 'exchanges', 'facts_fts', 'exchanges_fts', \
                              'memory_evidence', 'fact_evidence', 'fact_history', \
                              'conversations') ORDER BY name",
            )
            .expect("prepare table query");
        let rows = stmt.query_map([], |row| row.get(0)).expect("query tables");
        rows.collect::<Result<Vec<_>, _>>().expect("collect tables")
    };
    assert_eq!(
        tables,
        vec![
            "conversations",
            "exchanges",
            "exchanges_fts",
            "fact_evidence",
            "fact_history",
            "facts",
            "facts_fts",
            "memory_evidence",
        ]
    );
    assert_fts_consistent(&conn);
}

// ----- v3 reopen is idempotent -----

#[test]
fn reopening_a_v3_database_is_idempotent() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("v3.sqlite3");
    let (fact_id, exchange_id);

    {
        let store = MemoryStore::open(&path).expect("create v3 store");
        let fact = store
            .upsert_fact(
                "Synthetic fact: user likes green tea.",
                Some("drink"),
                Some(true),
                Some("manual"),
            )
            .expect("upsert fact");
        fact_id = fact.id;
        let (inserted, id) = store
            .add_exchange(
                "Synthetic question about tea?",
                "Synthetic answer about tea.",
                Some("chat-v2"),
                Some(500),
            )
            .expect("add exchange");
        assert!(inserted);
        exchange_id = id.expect("exchange id");
    }

    let before = {
        let conn = Connection::open(&path).expect("open v3 raw");
        assert_eq!(user_version(&conn), 3);
        assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
        schema_snapshot(&conn)
    };

    // Reopening at user_version=3 runs the schema idempotently and keeps data.
    {
        let store = MemoryStore::open(&path).expect("reopen v3 store");
        assert!(store.health().expect("health"));
        let stats = store.stats().expect("stats");
        assert_eq!(
            (
                stats.facts,
                stats.pinned_facts,
                stats.exchanges,
                stats.schema_version
            ),
            (1, 1, 1, 3)
        );
        let fact = store
            .get_fact(fact_id)
            .expect("get fact")
            .expect("fact exists");
        assert_eq!(fact.content, "Synthetic fact: user likes green tea.");
        assert!(fact.pinned);
        assert_eq!(fact.source.as_deref(), Some("manual"));
        let exchanges = store.list_exchanges(10, 0).expect("list exchanges");
        assert_eq!(exchange_ids(&exchanges), vec![exchange_id]);
        assert_eq!(exchanges[0].conversation_hint.as_deref(), Some("chat-v2"));
        assert_eq!(exchanges[0].created_at, 500);

        // FTS search keeps working after the idempotent reopen.
        assert_eq!(
            fact_ids(&store.search_facts("\"like\"", 8).expect("search like")),
            vec![fact_id]
        );
        assert_eq!(
            exchange_ids(&store.search_exchanges("\"tea\"", 8).expect("search tea")),
            vec![exchange_id]
        );

        // Writes continue through the intact triggers.
        let updated = store
            .upsert_fact(
                "Synthetic fact: user likes coffee.",
                Some("drink"),
                None,
                None,
            )
            .expect("update fact");
        assert_eq!(updated.id, fact_id);
        assert!(updated.pinned);
        assert!(
            store
                .search_facts("\"tea\"", 8)
                .expect("search old term")
                .is_empty()
        );
        assert_eq!(
            fact_ids(&store.search_facts("\"coffee\"", 8).expect("search coffee")),
            vec![fact_id]
        );
    }

    let conn = Connection::open(&path).expect("open v3 raw after reopen");
    assert_eq!(user_version(&conn), 3);
    assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
    assert_eq!(
        schema_snapshot(&conn),
        before,
        "opening an existing v3 database must not alter its schema"
    );
    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count facts");
    let exchange_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))
        .expect("count exchanges");
    assert_eq!((fact_count, exchange_count), (1, 1));
    assert_fts_consistent(&conn);
}

// ----- newer schema versions are rejected -----

#[test]
fn newer_schema_version_is_rejected() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("future.sqlite3");
    {
        let conn = Connection::open(&path).expect("open future raw");
        conn.execute_batch(PRODUCTION_SCHEMA_V2_SQL)
            .expect("create v2 schema");
        conn.execute(
            "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params!["Synthetic future fact", "future", 1, "manual", 10, 20],
        )
        .expect("insert future fact");
        conn.pragma_update(None, "user_version", 4)
            .expect("set user_version 4");
    }

    let error = MemoryStore::open(&path).expect_err("newer schema must be rejected");
    assert!(matches!(error, StoreError::SchemaVersion(4)));
    assert_eq!(
        error.to_string(),
        "memory database schema version 4 is newer than supported 3"
    );

    // The rejected database is left at version 4 with its schema and data intact.
    let conn = Connection::open(&path).expect("reopen future raw");
    assert_eq!(user_version(&conn), 4);
    assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count future facts");
    assert_eq!(count, 1);
    let content: String = conn
        .query_row(
            "SELECT content FROM facts WHERE key = 'future'",
            [],
            |row| row.get(0),
        )
        .expect("read future fact");
    assert_eq!(content, "Synthetic future fact");
}

// ----- production schema-only fixture compatibility -----

#[test]
fn production_schema_fixture_is_compatible() {
    assert!(
        PRODUCTION_SCHEMA_V2_SQL.contains("tokenize='porter unicode61'"),
        "production fixture must carry the facts_fts Porter tokenizer"
    );
    assert!(
        PRODUCTION_SCHEMA_V2_SQL.contains("tokenize='unicode61'"),
        "production fixture must carry the exchanges_fts unicode61 tokenizer"
    );
    for trigger in EXPECTED_TRIGGERS {
        let marker = format!("CREATE TRIGGER {trigger} ");
        assert!(
            PRODUCTION_SCHEMA_V2_SQL.contains(&marker),
            "production fixture missing {marker}"
        );
    }

    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("production-schema.sqlite3");
    let before_schema;
    {
        let conn = Connection::open(&path).expect("open fixture db");
        conn.execute_batch(PRODUCTION_SCHEMA_V2_SQL)
            .expect("load production schema fixture");
        assert_eq!(
            user_version(&conn),
            2,
            "fixture must describe a production v2 database"
        );

        // Synthetic rows inserted through the production triggers.
        conn.execute(
            "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                "Synthetic fact: quartz clocks keep time.",
                "clocks",
                1,
                "manual",
                1500,
                1500
            ],
        )
        .expect("insert synthetic clocks fact");
        conn.execute(
            "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
             VALUES (?1, NULL, ?2, ?3, ?4, ?5)",
            params![
                "Synthetic fact: user likes herbal tea.",
                0,
                "auto",
                1501,
                1502
            ],
        )
        .expect("insert synthetic tea fact");
        conn.execute(
            "INSERT INTO exchanges(user_text, assistant_text, created_at, conversation_hint, content_hash) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                "Synthetic question about clocks?",
                "Synthetic answer about clocks.",
                1600,
                "chat-synthetic",
                pair_hash(
                    "Synthetic question about clocks?",
                    "Synthetic answer about clocks."
                )
            ],
        )
        .expect("insert synthetic exchange");
        before_schema = schema_snapshot(&conn);
    }

    let store = MemoryStore::open(&path).expect("open production-schema database");
    assert!(store.health().expect("health"));
    let stats = store.stats().expect("stats");
    assert_eq!(
        (
            stats.facts,
            stats.pinned_facts,
            stats.exchanges,
            stats.schema_version
        ),
        (2, 1, 1, 3)
    );

    // Existing rows are visible and searchable through the production schema.
    let clocks = store
        .get_fact_by_key("clocks")
        .expect("get clocks fact")
        .expect("clocks fact exists");
    assert_eq!(clocks.content, "Synthetic fact: quartz clocks keep time.");
    assert!(clocks.pinned);
    assert_eq!(clocks.source.as_deref(), Some("manual"));
    assert_eq!((clocks.created_at, clocks.updated_at), (1500, 1500));
    let like_matches = store.search_facts("\"like\"", 8).expect("search like");
    assert_eq!(fact_ids(&like_matches), vec![2]);
    assert_eq!(
        like_matches[0].content,
        "Synthetic fact: user likes herbal tea."
    );
    let exchange_matches = store
        .search_exchanges("\"clocks\"", 8)
        .expect("search clocks");
    assert_eq!(exchange_matches.len(), 1);
    assert_eq!(
        exchange_matches[0].conversation_hint.as_deref(),
        Some("chat-synthetic")
    );
    assert_eq!(exchange_matches[0].created_at, 1600);

    // Writes work through the production triggers, then are cleaned up.
    let hiking = store
        .upsert_fact(
            "Synthetic fact: user enjoys hiking.",
            Some("hiking"),
            None,
            Some("manual"),
        )
        .expect("insert hiking fact");
    assert_eq!(
        fact_ids(&store.search_facts("\"hike\"", 8).expect("search hike")),
        vec![hiking.id]
    );
    store
        .upsert_fact(
            "Synthetic fact: user enjoys swimming.",
            Some("hiking"),
            None,
            None,
        )
        .expect("update hiking fact");
    assert!(
        store
            .search_facts("\"hike\"", 8)
            .expect("search old term")
            .is_empty()
    );
    assert_eq!(
        fact_ids(
            &store
                .search_facts("\"swimming\"", 8)
                .expect("search swimming")
        ),
        vec![hiking.id]
    );
    assert!(store.delete_fact(hiking.id).expect("delete hiking fact"));

    let (inserted, exchange_id) = store
        .add_exchange(
            "Synthetic question about birds?",
            "Synthetic answer about birds.",
            Some("chat-birds"),
            Some(1700),
        )
        .expect("insert birds exchange");
    assert!(inserted);
    let exchange_id = exchange_id.expect("birds exchange id");
    assert_eq!(
        exchange_ids(
            &store
                .search_exchanges("\"birds\"", 8)
                .expect("search birds")
        ),
        vec![exchange_id]
    );
    assert!(
        store
            .delete_exchange(exchange_id)
            .expect("delete birds exchange")
    );
    assert!(
        store
            .search_exchanges("\"birds\"", 8)
            .expect("search deleted birds")
            .is_empty()
    );

    let db_path = store.path().to_path_buf();
    drop(store);

    let conn = Connection::open(&db_path).expect("open production-schema raw");
    assert_eq!(user_version(&conn), SCHEMA_VERSION);
    let after_schema = schema_snapshot(&conn);
    for object in &before_schema {
        assert!(
            after_schema.contains(object),
            "v2 schema object was lost during migration: {object:?}"
        );
    }
    for table in [
        "memory_evidence",
        "fact_evidence",
        "fact_history",
        "conversations",
    ] {
        table_sql(&conn, table);
    }
    assert_eq!(trigger_names(&conn), EXPECTED_TRIGGERS);
    let fact_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count facts");
    let exchange_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))
        .expect("count exchanges");
    assert_eq!((fact_count, exchange_count), (2, 1));
    assert_fts_consistent(&conn);
}

// ----- conditional copy of the real production database -----

struct CopySummary {
    version: i64,
    facts: i64,
    exchanges: i64,
    integrity: String,
    schema: Vec<(String, String, String)>,
}

/// Read only counts, version, integrity, and schema of a database copy.
/// Never selects fact or exchange text.
fn copy_summary(path: &Path) -> CopySummary {
    let conn = Connection::open(path).expect("open copy for summary");
    let version = user_version(&conn);
    let facts: i64 = conn
        .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))
        .expect("count facts in copy");
    let exchanges: i64 = conn
        .query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))
        .expect("count exchanges in copy");
    let integrity_rows: Vec<String> = {
        let mut stmt = conn
            .prepare("PRAGMA integrity_check")
            .expect("prepare integrity_check");
        let rows = stmt
            .query_map([], |row| row.get(0))
            .expect("run integrity_check");
        rows.collect::<Result<Vec<_>, _>>()
            .expect("collect integrity_check")
    };
    let integrity = integrity_rows.join("; ");
    let schema = schema_snapshot(&conn);
    CopySummary {
        version,
        facts,
        exchanges,
        integrity,
        schema,
    }
}

fn sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

#[test]
fn production_database_copy_is_compatible() {
    let Some(source) = std::env::var_os("SENSEN_TEST_PRODUCTION_DB").map(PathBuf::from) else {
        return;
    };
    if !source.is_file() {
        eprintln!(
            "opt-in production database not found at {}; skipping read-only copy compatibility test",
            source.display()
        );
        return;
    }

    // Copy the database bytes to a tempfile. The original path is only ever read
    // by fs::copy; it is never passed to SQLite and is never written.
    let dir = tempdir().expect("tempdir");
    let copy_path = dir.path().join("production-copy.sqlite3");
    fs::copy(&source, &copy_path).expect("copy production database to tempfile");
    let source_wal = sidecar_path(&source, "-wal");
    let copy_wal = sidecar_path(&copy_path, "-wal");
    if fs::metadata(&source_wal)
        .map(|meta| meta.len())
        .unwrap_or(0)
        > 0
    {
        fs::copy(&source_wal, &copy_wal).expect("copy production WAL to tempfile");
    }
    assert_ne!(source, copy_path);

    let before = copy_summary(&copy_path);
    assert_eq!(
        before.version, SCHEMA_VERSION,
        "opt-in production database must already be at the current schema version"
    );

    // Opening the copy with MemoryStore must not lose or add any rows and must
    // not rewrite the production schema. Only counts and integrity are checked;
    // no fact or exchange text is read or logged.
    {
        let store = MemoryStore::open(&copy_path).expect("open temp copy of production database");
        assert!(store.health().expect("health on production copy"));
        let stats = store.stats().expect("stats on production copy");
        assert_eq!(stats.schema_version, SCHEMA_VERSION);
        assert_eq!(
            (stats.facts, stats.exchanges),
            (before.facts, before.exchanges),
            "row counts changed after opening the temp copy"
        );
    }

    let after = copy_summary(&copy_path);
    assert_eq!(after.version, SCHEMA_VERSION);
    assert_eq!(
        (after.facts, after.exchanges),
        (before.facts, before.exchanges),
        "row counts changed after closing the temp copy"
    );
    assert_eq!(
        after.integrity, "ok",
        "integrity_check failed on production copy"
    );
    assert_eq!(
        after.schema, before.schema,
        "opening the production copy must not change its schema"
    );
}
