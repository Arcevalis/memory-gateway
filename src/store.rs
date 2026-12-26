//! SQLite memory store, schema migrations, and serialization types.
//!
//! This is a behavior-preserving port of `src/memory_gateway/store.py`: a single
//! connection serialized behind a mutex, the same schema and FTS5 tokenizers,
//! the v1 -> v2 Porter-stemmer migration, and the same validation, import, and
//! export semantics (including Python's truthiness and `int()` coercions).

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const SCHEMA_VERSION: i64 = 2;

pub const SCHEMA_SQL: &str = r#"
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
    tokenize='porter unicode61'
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

/// A stored fact. Field order is the JSON field order used by the Python API.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Fact {
    pub id: i64,
    pub key: Option<String>,
    pub content: String,
    pub pinned: bool,
    pub source: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<f64>,
}

/// A stored user/assistant exchange. Field order is the JSON field order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Exchange {
    pub id: i64,
    pub user_text: String,
    pub assistant_text: String,
    pub created_at: i64,
    pub conversation_hint: Option<String>,
    pub content_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<f64>,
}

/// Store statistics, in JSON field order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Stats {
    pub facts: i64,
    pub pinned_facts: i64,
    pub exchanges: i64,
    pub db_bytes: u64,
    pub schema_version: i64,
}

/// Full export payload, in JSON field order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ExportData {
    pub version: i64,
    pub exported_at: i64,
    pub facts: Vec<Fact>,
    pub exchanges: Vec<Exchange>,
}

/// Result of an import, in JSON field order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ImportResult {
    pub facts: i64,
    pub exchanges: i64,
}

#[derive(Debug)]
pub enum StoreError {
    Sqlite(rusqlite::Error),
    Io(std::io::Error),
    ValueError(String),
    SchemaVersion(i64),
    Other(String),
}

impl StoreError {
    /// Create a validation error whose message is displayed verbatim.
    pub fn value_error(message: impl Into<String>) -> Self {
        Self::ValueError(message.into())
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sqlite(error) => write!(f, "{error}"),
            Self::Io(error) => write!(f, "{error}"),
            Self::ValueError(message) => f.write_str(message),
            Self::SchemaVersion(version) => write!(
                f,
                "memory database schema version {version} is newer than supported {SCHEMA_VERSION}"
            ),
            Self::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sqlite(error) => Some(error),
            Self::Io(error) => Some(error),
            Self::ValueError(_) | Self::SchemaVersion(_) | Self::Other(_) => None,
        }
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Sqlite(error)
    }
}

impl From<std::io::Error> for StoreError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// A cloneable handle to a SQLite-backed memory store.
///
/// All database access goes through one connection protected by a mutex. Every
/// sync method acquires the lock at most once and never calls another locking
/// method; `import_data` calls the public single-item methods without holding
/// the lock, matching Python's per-item commit behavior.
#[derive(Clone, Debug)]
pub struct MemoryStore {
    conn: Arc<Mutex<Connection>>,
    path: PathBuf,
}

impl MemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path = expand_tilde(path.as_ref());
        create_parent_dir(&path)?;
        let mut conn = Connection::open(&path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\n\
             PRAGMA synchronous=NORMAL;\n\
             PRAGMA busy_timeout=5000;\n\
             PRAGMA foreign_keys=ON;",
        )?;

        let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
        if version > SCHEMA_VERSION {
            return Err(StoreError::SchemaVersion(version));
        }

        let tx = conn.transaction()?;
        if version == 1 {
            // v2 switches fact search to the English Porter stemmer so natural
            // queries such as "what do I like" match "likes".
            tx.execute_batch(
                "DROP TRIGGER IF EXISTS facts_ai;\n\
                 DROP TRIGGER IF EXISTS facts_ad;\n\
                 DROP TRIGGER IF EXISTS facts_au;\n\
                 DROP TABLE IF EXISTS facts_fts;",
            )?;
        }
        tx.execute_batch(SCHEMA_SQL)?;
        if version == 1 {
            tx.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')", [])?;
        }
        if version < SCHEMA_VERSION {
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        }
        tx.commit()?;

        set_db_file_permissions(&path);
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn health(&self) -> Result<bool, StoreError> {
        let conn = self.lock_conn()?;
        let value: i64 = conn.query_row("SELECT 1", [], |row| row.get(0))?;
        Ok(value == 1)
    }

    // ----- facts -----

    pub fn upsert_fact(
        &self,
        content: &str,
        key: Option<&str>,
        pinned: Option<bool>,
        source: Option<&str>,
    ) -> Result<Fact, StoreError> {
        let content = py_strip(content);
        if content.is_empty() {
            return Err(StoreError::value_error("fact content must not be empty"));
        }
        let key = key.map(py_strip).filter(|key| !key.is_empty());
        let now = now_unix();

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let fact_id: i64;
        if let Some(key) = key {
            let existing: Option<(i64, i64, Option<String>)> = tx
                .query_row(
                    "SELECT id, pinned, source FROM facts WHERE key = ?",
                    params![key],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            if let Some((id, existing_pinned, existing_source)) = existing {
                let new_pinned = match pinned {
                    Some(value) => int_from_bool(value),
                    None => existing_pinned,
                };
                let new_source = match source {
                    Some(value) => Some(value.to_string()),
                    None => existing_source,
                };
                tx.execute(
                    "UPDATE facts SET content = ?, pinned = ?, source = ?, updated_at = ? WHERE id = ?",
                    params![content, new_pinned, new_source, now, id],
                )?;
                fact_id = id;
            } else {
                tx.execute(
                    "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
                     VALUES (?, ?, ?, ?, ?, ?)",
                    params![
                        content,
                        key,
                        int_from_bool(pinned.unwrap_or(false)),
                        source,
                        now,
                        now
                    ],
                )?;
                fact_id = tx.last_insert_rowid();
            }
        } else {
            tx.execute(
                "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
                 VALUES (?, ?, ?, ?, ?, ?)",
                params![
                    content,
                    Option::<&str>::None,
                    int_from_bool(pinned.unwrap_or(false)),
                    source,
                    now,
                    now
                ],
            )?;
            fact_id = tx.last_insert_rowid();
        }
        let fact = tx
            .query_row(
                "SELECT * FROM facts WHERE id = ?",
                params![fact_id],
                fact_from_row,
            )
            .optional()?;
        tx.commit()?;
        fact.ok_or_else(|| StoreError::Other("fact write did not return a row".to_string()))
    }

    pub fn get_fact(&self, id: i64) -> Result<Option<Fact>, StoreError> {
        let conn = self.lock_conn()?;
        let fact = conn
            .query_row(
                "SELECT * FROM facts WHERE id = ?",
                params![id],
                fact_from_row,
            )
            .optional()?;
        Ok(fact)
    }

    pub fn get_fact_by_key(&self, key: &str) -> Result<Option<Fact>, StoreError> {
        let conn = self.lock_conn()?;
        let fact = conn
            .query_row(
                "SELECT * FROM facts WHERE key = ?",
                params![key],
                fact_from_row,
            )
            .optional()?;
        Ok(fact)
    }

    pub fn list_facts(&self, limit: usize, offset: usize) -> Result<Vec<Fact>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let offset = clamp_offset(offset);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM facts ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ? OFFSET ?",
        )?;
        let rows = stmt.query_map(params![limit, offset], fact_from_row)?;
        let mut facts = Vec::new();
        for row in rows {
            facts.push(row?);
        }
        Ok(facts)
    }

    pub fn pinned_facts(&self, limit: usize) -> Result<Vec<Fact>, StoreError> {
        let limit = clamp_limit(limit, 10_000);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM facts WHERE pinned = 1 ORDER BY updated_at DESC, id DESC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![limit], fact_from_row)?;
        let mut facts = Vec::new();
        for row in rows {
            facts.push(row?);
        }
        Ok(facts)
    }

    pub fn recent_auto_facts(&self, limit: usize) -> Result<Vec<Fact>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM facts WHERE source = 'auto' ORDER BY updated_at DESC, id DESC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![limit], fact_from_row)?;
        let mut facts = Vec::new();
        for row in rows {
            facts.push(row?);
        }
        Ok(facts)
    }

    pub fn delete_fact(&self, id: i64) -> Result<bool, StoreError> {
        let conn = self.lock_conn()?;
        let changed = conn.execute("DELETE FROM facts WHERE id = ?", params![id])?;
        Ok(changed > 0)
    }

    pub fn delete_fact_by_key(&self, key: &str) -> Result<bool, StoreError> {
        let conn = self.lock_conn()?;
        let changed = conn.execute("DELETE FROM facts WHERE key = ?", params![key])?;
        Ok(changed > 0)
    }

    pub fn search_facts(&self, match_query: &str, limit: usize) -> Result<Vec<Fact>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT f.*, bm25(facts_fts) AS rank \
             FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid \
             WHERE facts_fts MATCH ? ORDER BY bm25(facts_fts) ASC, f.updated_at DESC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![match_query, limit], |row| {
            let mut fact = fact_from_row(row)?;
            fact.rank = Some(row.get::<_, f64>("rank")?);
            Ok(fact)
        })?;
        let mut facts = Vec::new();
        for row in rows {
            facts.push(row?);
        }
        Ok(facts)
    }

    // ----- exchanges -----

    pub fn add_exchange(
        &self,
        user_text: &str,
        assistant_text: &str,
        conversation_hint: Option<&str>,
        created_at: Option<i64>,
    ) -> Result<(bool, Option<i64>), StoreError> {
        if py_strip(user_text).is_empty() || py_strip(assistant_text).is_empty() {
            return Err(StoreError::value_error(
                "user and assistant text must not be empty",
            ));
        }
        let digest = pair_hash(user_text, assistant_text);
        let now = created_at.unwrap_or_else(now_unix);

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let inserted = tx.execute(
            "INSERT OR IGNORE INTO exchanges(user_text, assistant_text, created_at, \
             conversation_hint, content_hash) VALUES (?, ?, ?, ?, ?)",
            params![user_text, assistant_text, now, conversation_hint, digest],
        )? > 0;
        let exchange_id = if inserted {
            Some(tx.last_insert_rowid())
        } else {
            tx.query_row(
                "SELECT id FROM exchanges WHERE content_hash = ?",
                params![digest],
                |row| row.get::<_, i64>(0),
            )
            .optional()?
        };
        tx.commit()?;
        Ok((inserted, exchange_id))
    }

    pub fn list_exchanges(&self, limit: usize, offset: usize) -> Result<Vec<Exchange>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let offset = clamp_offset(offset);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM exchanges ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        )?;
        let rows = stmt.query_map(params![limit, offset], exchange_from_row)?;
        let mut exchanges = Vec::new();
        for row in rows {
            exchanges.push(row?);
        }
        Ok(exchanges)
    }

    pub fn delete_exchange(&self, id: i64) -> Result<bool, StoreError> {
        let conn = self.lock_conn()?;
        let changed = conn.execute("DELETE FROM exchanges WHERE id = ?", params![id])?;
        Ok(changed > 0)
    }

    pub fn search_exchanges(
        &self,
        match_query: &str,
        limit: usize,
    ) -> Result<Vec<Exchange>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT e.*, bm25(exchanges_fts) AS rank \
             FROM exchanges_fts JOIN exchanges e ON e.id = exchanges_fts.rowid \
             WHERE exchanges_fts MATCH ? \
             ORDER BY bm25(exchanges_fts) ASC, e.created_at DESC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![match_query, limit], |row| {
            let mut exchange = exchange_from_row(row)?;
            exchange.rank = Some(row.get::<_, f64>("rank")?);
            Ok(exchange)
        })?;
        let mut exchanges = Vec::new();
        for row in rows {
            exchanges.push(row?);
        }
        Ok(exchanges)
    }

    // ----- stats / export / import -----

    pub fn stats(&self) -> Result<Stats, StoreError> {
        let (facts, exchanges, pinned_facts) = {
            let conn = self.lock_conn()?;
            let facts: i64 = conn.query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))?;
            let exchanges: i64 =
                conn.query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))?;
            let pinned_facts: i64 =
                conn.query_row("SELECT COUNT(*) FROM facts WHERE pinned = 1", [], |row| {
                    row.get(0)
                })?;
            (facts, exchanges, pinned_facts)
        };
        let db_bytes = fs::metadata(&self.path).map_or(0, |meta| meta.len());
        Ok(Stats {
            facts,
            pinned_facts,
            exchanges,
            db_bytes,
            schema_version: SCHEMA_VERSION,
        })
    }

    pub fn export_data(&self) -> Result<ExportData, StoreError> {
        let (facts, exchanges) = {
            let conn = self.lock_conn()?;
            let facts = {
                let mut stmt = conn.prepare("SELECT * FROM facts ORDER BY id ASC")?;
                let rows = stmt.query_map([], fact_from_row)?;
                let mut facts = Vec::new();
                for row in rows {
                    facts.push(row?);
                }
                facts
            };
            let exchanges = {
                let mut stmt = conn.prepare("SELECT * FROM exchanges ORDER BY id ASC")?;
                let rows = stmt.query_map([], exchange_from_row)?;
                let mut exchanges = Vec::new();
                for row in rows {
                    exchanges.push(row?);
                }
                exchanges
            };
            (facts, exchanges)
        };
        Ok(ExportData {
            version: 1,
            exported_at: now_unix(),
            facts,
            exchanges,
        })
    }

    pub fn import_data(&self, data: &Value) -> Result<ImportResult, StoreError> {
        let object = data
            .as_object()
            .ok_or_else(|| StoreError::value_error("import payload must be a JSON object"))?;
        let facts = import_list(object, "facts")?;
        let exchanges = import_list(object, "exchanges")?;

        let mut imported_facts: i64 = 0;
        let mut imported_exchanges: i64 = 0;

        for item in facts {
            let object = item
                .as_object()
                .ok_or_else(|| StoreError::value_error("each fact must be an object"))?;
            let content = object
                .get("content")
                .and_then(Value::as_str)
                .filter(|content| !py_strip(content).is_empty())
                .ok_or_else(|| StoreError::value_error("each fact needs non-empty content"))?;
            let key = object
                .get("key")
                .and_then(Value::as_str)
                .filter(|key| !py_strip(key).is_empty())
                .map(str::to_string);
            let pinned = Some(object.get("pinned").map(py_truthy).unwrap_or(false));
            let source = object
                .get("source")
                .and_then(Value::as_str)
                .map(str::to_string);
            let created_at = object.get("created_at").and_then(py_int_from_json);
            let updated_at = object.get("updated_at").and_then(py_int_from_json);

            let fact = self.upsert_fact(content, key.as_deref(), pinned, source.as_deref())?;
            if created_at.is_some() || updated_at.is_some() {
                let mut conn = self.lock_conn()?;
                let tx = conn.transaction()?;
                if let Some(value) = created_at {
                    tx.execute(
                        "UPDATE facts SET created_at = ? WHERE id = ?",
                        params![value, fact.id],
                    )?;
                }
                if let Some(value) = updated_at {
                    tx.execute(
                        "UPDATE facts SET updated_at = ? WHERE id = ?",
                        params![value, fact.id],
                    )?;
                }
                tx.commit()?;
            }
            imported_facts += 1;
        }

        for item in exchanges {
            let object = item
                .as_object()
                .ok_or_else(|| StoreError::value_error("each exchange must be an object"))?;
            let user_text = object.get("user_text").and_then(Value::as_str);
            let assistant_text = object.get("assistant_text").and_then(Value::as_str);
            let (Some(user_text), Some(assistant_text)) = (user_text, assistant_text) else {
                return Err(StoreError::value_error(
                    "each exchange needs user_text and assistant_text",
                ));
            };
            if py_strip(user_text).is_empty() || py_strip(assistant_text).is_empty() {
                return Err(StoreError::value_error("exchange text must not be empty"));
            }
            let conversation_hint = object.get("conversation_hint").and_then(Value::as_str);
            let created_at = object.get("created_at").and_then(py_int_from_json);
            let (inserted, _) =
                self.add_exchange(user_text, assistant_text, conversation_hint, created_at)?;
            if inserted {
                imported_exchanges += 1;
            }
        }

        Ok(ImportResult {
            facts: imported_facts,
            exchanges: imported_exchanges,
        })
    }

    // ----- async wrappers -----

    pub async fn health_async(&self) -> Result<bool, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.health())
            .await
            .map_err(join_error)?
    }

    pub async fn upsert_fact_async(
        &self,
        content: &str,
        key: Option<&str>,
        pinned: Option<bool>,
        source: Option<&str>,
    ) -> Result<Fact, StoreError> {
        let this = self.clone();
        let content = content.to_string();
        let key = key.map(str::to_string);
        let source = source.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            this.upsert_fact(&content, key.as_deref(), pinned, source.as_deref())
        })
        .await
        .map_err(join_error)?
    }

    pub async fn get_fact_async(&self, id: i64) -> Result<Option<Fact>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.get_fact(id))
            .await
            .map_err(join_error)?
    }

    pub async fn get_fact_by_key_async(&self, key: &str) -> Result<Option<Fact>, StoreError> {
        let this = self.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || this.get_fact_by_key(&key))
            .await
            .map_err(join_error)?
    }

    pub async fn list_facts_async(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Fact>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.list_facts(limit, offset))
            .await
            .map_err(join_error)?
    }

    pub async fn pinned_facts_async(&self, limit: usize) -> Result<Vec<Fact>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.pinned_facts(limit))
            .await
            .map_err(join_error)?
    }

    pub async fn recent_auto_facts_async(&self, limit: usize) -> Result<Vec<Fact>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.recent_auto_facts(limit))
            .await
            .map_err(join_error)?
    }

    pub async fn delete_fact_async(&self, id: i64) -> Result<bool, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.delete_fact(id))
            .await
            .map_err(join_error)?
    }

    pub async fn delete_fact_by_key_async(&self, key: &str) -> Result<bool, StoreError> {
        let this = self.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || this.delete_fact_by_key(&key))
            .await
            .map_err(join_error)?
    }

    pub async fn search_facts_async(
        &self,
        match_query: &str,
        limit: usize,
    ) -> Result<Vec<Fact>, StoreError> {
        let this = self.clone();
        let match_query = match_query.to_string();
        tokio::task::spawn_blocking(move || this.search_facts(&match_query, limit))
            .await
            .map_err(join_error)?
    }

    pub async fn add_exchange_async(
        &self,
        user_text: &str,
        assistant_text: &str,
        conversation_hint: Option<&str>,
        created_at: Option<i64>,
    ) -> Result<(bool, Option<i64>), StoreError> {
        let this = self.clone();
        let user_text = user_text.to_string();
        let assistant_text = assistant_text.to_string();
        let conversation_hint = conversation_hint.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            this.add_exchange(
                &user_text,
                &assistant_text,
                conversation_hint.as_deref(),
                created_at,
            )
        })
        .await
        .map_err(join_error)?
    }

    pub async fn list_exchanges_async(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Exchange>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.list_exchanges(limit, offset))
            .await
            .map_err(join_error)?
    }

    pub async fn delete_exchange_async(&self, id: i64) -> Result<bool, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.delete_exchange(id))
            .await
            .map_err(join_error)?
    }

    pub async fn search_exchanges_async(
        &self,
        match_query: &str,
        limit: usize,
    ) -> Result<Vec<Exchange>, StoreError> {
        let this = self.clone();
        let match_query = match_query.to_string();
        tokio::task::spawn_blocking(move || this.search_exchanges(&match_query, limit))
            .await
            .map_err(join_error)?
    }

    pub async fn stats_async(&self) -> Result<Stats, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.stats())
            .await
            .map_err(join_error)?
    }

    pub async fn export_data_async(&self) -> Result<ExportData, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.export_data())
            .await
            .map_err(join_error)?
    }

    pub async fn import_data_async(&self, data: &Value) -> Result<ImportResult, StoreError> {
        let this = self.clone();
        let data = data.clone();
        tokio::task::spawn_blocking(move || this.import_data(&data))
            .await
            .map_err(join_error)?
    }

    // ----- internal helpers -----

    fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>, StoreError> {
        self.conn
            .lock()
            .map_err(|_| StoreError::Other("memory store lock poisoned".to_string()))
    }
}

fn join_error(error: tokio::task::JoinError) -> StoreError {
    StoreError::Other(format!("blocking store task failed: {error}"))
}

/// SHA-256 over the 8-byte big-endian length plus UTF-8 bytes of each text.
pub fn pair_hash(user_text: &str, assistant_text: &str) -> String {
    let mut hasher = Sha256::new();
    let user_bytes = user_text.as_bytes();
    hasher.update((user_bytes.len() as u64).to_be_bytes());
    hasher.update(user_bytes);
    let assistant_bytes = assistant_text.as_bytes();
    hasher.update((assistant_bytes.len() as u64).to_be_bytes());
    hasher.update(assistant_bytes);
    let digest = hasher.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    output
}

fn fact_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Fact> {
    Ok(Fact {
        id: row.get::<_, i64>("id")?,
        key: row.get::<_, Option<String>>("key")?,
        content: row.get::<_, String>("content")?,
        pinned: row.get::<_, i64>("pinned")? != 0,
        source: row.get::<_, Option<String>>("source")?,
        created_at: row.get::<_, i64>("created_at")?,
        updated_at: row.get::<_, i64>("updated_at")?,
        rank: None,
    })
}

fn exchange_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Exchange> {
    Ok(Exchange {
        id: row.get::<_, i64>("id")?,
        user_text: row.get::<_, String>("user_text")?,
        assistant_text: row.get::<_, String>("assistant_text")?,
        created_at: row.get::<_, i64>("created_at")?,
        conversation_hint: row.get::<_, Option<String>>("conversation_hint")?,
        content_hash: row.get::<_, String>("content_hash")?,
        rank: None,
    })
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    let home = std::env::var_os("HOME").filter(|home| !home.is_empty());
    if text == "~" {
        if let Some(home) = home {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = text.strip_prefix("~/")
        && let Some(home) = home
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}

fn create_parent_dir(path: &Path) -> Result<(), StoreError> {
    let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    else {
        return Ok(());
    };
    if parent.exists() {
        return Ok(());
    }
    fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Python calls mkdir(mode=0o700) only when the directory does not exist.
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn set_db_file_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Best effort, matching Python's `except OSError: pass`.
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn now_unix() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs() as i64,
        Err(_) => 0,
    }
}

fn clamp_limit(limit: usize, max: usize) -> i64 {
    limit.clamp(1, max) as i64
}

fn clamp_offset(offset: usize) -> i64 {
    i64::try_from(offset).unwrap_or(i64::MAX)
}

fn int_from_bool(value: bool) -> i64 {
    if value { 1 } else { 0 }
}

/// Python's `str.isspace()` set: Unicode White_Space plus the four C0
/// information separators that Rust's `char::is_whitespace` excludes.
fn py_isspace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

/// Python's `str.strip()`.
fn py_strip(text: &str) -> &str {
    text.trim_matches(py_isspace)
}

/// Python truthiness for a JSON value (`data.get(key) or []` and `bool(pinned)`).
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `int(value)` for values accepted by `isinstance(value, (int, float))`,
/// where `bool` is an `int` subclass and floats truncate toward zero.
fn py_int_from_json(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(flag) => Some(int_from_bool(*flag)),
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                Some(int)
            } else if let Some(uint) = number.as_u64() {
                Some(i64::try_from(uint).unwrap_or(i64::MAX))
            } else {
                number.as_f64().map(|float| float as i64)
            }
        }
        _ => None,
    }
}

fn import_list<'a>(
    object: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Result<&'a [Value], StoreError> {
    let value = match object.get(key) {
        Some(value) if py_truthy(value) => value,
        _ => return Ok(&[]),
    };
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| StoreError::value_error("facts and exchanges must be lists"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connection_pragmas_and_schema_version_match_python_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("memory.sqlite3");
        let store = MemoryStore::open(&path).expect("open store");
        let conn = store.lock_conn().expect("lock connection");

        let journal_mode: String = conn
            .pragma_query_value(None, "journal_mode", |row| row.get(0))
            .expect("journal_mode");
        assert_eq!(journal_mode, "wal");
        let synchronous: i64 = conn
            .pragma_query_value(None, "synchronous", |row| row.get(0))
            .expect("synchronous");
        assert_eq!(synchronous, 1, "synchronous=NORMAL");
        let busy_timeout: i64 = conn
            .pragma_query_value(None, "busy_timeout", |row| row.get(0))
            .expect("busy_timeout");
        assert_eq!(busy_timeout, 5000);
        let foreign_keys: i64 = conn
            .pragma_query_value(None, "foreign_keys", |row| row.get(0))
            .expect("foreign_keys");
        assert_eq!(foreign_keys, 1);
        let user_version: i64 = conn
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .expect("user_version");
        assert_eq!(user_version, SCHEMA_VERSION);
    }

    #[test]
    fn tilde_expansion_handles_home_paths_only() {
        if let Some(home) = std::env::var_os("HOME").filter(|home| !home.is_empty()) {
            let home = PathBuf::from(home);
            assert_eq!(
                expand_tilde(Path::new("~/memory.sqlite3")),
                home.join("memory.sqlite3")
            );
            assert_eq!(expand_tilde(Path::new("~")), home);
        }
        assert_eq!(
            expand_tilde(Path::new("~other/memory.sqlite3")),
            PathBuf::from("~other/memory.sqlite3")
        );
        assert_eq!(
            expand_tilde(Path::new("relative/memory.sqlite3")),
            PathBuf::from("relative/memory.sqlite3")
        );
    }

    #[test]
    fn python_strip_truthiness_and_int_coercions_match() {
        assert_eq!(py_strip(" \t\u{1c}hello\u{3000}\n"), "hello");
        assert_eq!(py_strip("\u{1f}\u{85}"), "");

        assert!(!py_truthy(&Value::Null));
        assert!(!py_truthy(&serde_json::json!(false)));
        assert!(!py_truthy(&serde_json::json!(0)));
        assert!(!py_truthy(&serde_json::json!("")));
        assert!(!py_truthy(&serde_json::json!([])));
        assert!(!py_truthy(&serde_json::json!({})));
        assert!(py_truthy(&serde_json::json!("false")));
        assert!(py_truthy(&serde_json::json!(0.5)));
        assert!(py_truthy(&serde_json::json!([0])));
        assert!(py_truthy(&serde_json::json!({"a": 1})));

        assert_eq!(py_int_from_json(&serde_json::json!(true)), Some(1));
        assert_eq!(py_int_from_json(&serde_json::json!(false)), Some(0));
        assert_eq!(py_int_from_json(&serde_json::json!(7)), Some(7));
        assert_eq!(py_int_from_json(&serde_json::json!(-2.9)), Some(-2));
        assert_eq!(py_int_from_json(&serde_json::json!(1234.9)), Some(1234));
        assert_eq!(py_int_from_json(&serde_json::json!("5")), None);
        assert_eq!(py_int_from_json(&Value::Null), None);
    }
}
