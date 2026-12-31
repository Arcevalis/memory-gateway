//! SQLite memory store, schema migrations, and serialization types.
//!
//! This is a behavior-preserving port of the original Python store: a single
//! connection serialized behind a mutex, the same schema and FTS5 tokenizers,
//! the v1 -> v2 Porter-stemmer migration, and the same validation, import, and
//! export semantics (including Python's truthiness and `int()` coercions).

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const SCHEMA_VERSION: i64 = 3;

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

CREATE TABLE IF NOT EXISTS memory_evidence (
    id INTEGER PRIMARY KEY,
    exchange_id INTEGER,
    model TEXT,
    key_hint TEXT,
    content TEXT NOT NULL,
    observed_at INTEGER NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at INTEGER NOT NULL,
    processed_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_memory_evidence_status
    ON memory_evidence(status, id);
CREATE INDEX IF NOT EXISTS idx_memory_evidence_exchange
    ON memory_evidence(exchange_id);

CREATE TABLE IF NOT EXISTS fact_evidence (
    fact_id INTEGER NOT NULL,
    evidence_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (fact_id, evidence_id)
);
CREATE INDEX IF NOT EXISTS idx_fact_evidence_evidence
    ON fact_evidence(evidence_id);

CREATE TABLE IF NOT EXISTS fact_history (
    id INTEGER PRIMARY KEY,
    fact_id INTEGER NOT NULL,
    previous_content TEXT,
    new_content TEXT NOT NULL,
    operation TEXT NOT NULL,
    evidence_id INTEGER,
    reason TEXT,
    changed_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fact_history_fact
    ON fact_history(fact_id, id);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY,
    conversation_key TEXT NOT NULL UNIQUE,
    summary TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_updated
    ON conversations(updated_at DESC, id DESC);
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

/// A raw extracted memory candidate and its consolidation status.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Evidence {
    pub id: i64,
    pub exchange_id: Option<i64>,
    pub model: Option<String>,
    pub key_hint: Option<String>,
    pub content: String,
    pub observed_at: i64,
    pub status: String,
    pub attempts: i64,
    pub last_error: Option<String>,
    pub created_at: i64,
    pub processed_at: Option<i64>,
}

/// A proof link between a fact and an evidence row.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct FactEvidence {
    pub fact_id: i64,
    pub evidence_id: i64,
    pub role: String,
    pub content: String,
    pub observed_at: i64,
    pub exchange_id: Option<i64>,
    pub status: String,
    pub created_at: i64,
}

/// A recorded change to a fact's current content.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct FactHistory {
    pub id: i64,
    pub fact_id: i64,
    pub previous_content: Option<String>,
    pub new_content: String,
    pub operation: String,
    pub evidence_id: Option<i64>,
    pub reason: Option<String>,
    pub changed_at: i64,
}

/// A per-conversation rolling summary.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Conversation {
    pub id: i64,
    pub conversation_key: String,
    pub summary: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// A candidate memory queued for consolidation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewEvidence {
    pub exchange_id: Option<i64>,
    pub model: Option<String>,
    pub key_hint: Option<String>,
    pub content: String,
    pub observed_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewFactPlan {
    pub key: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateFactPlan {
    pub fact_id: i64,
    pub content: String,
    /// `update` or `end`.
    pub operation: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeFactPlan {
    pub keep: i64,
    pub merge: Vec<i64>,
}

/// A validated set of fact changes produced by one evidence verdict.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConsolidationPlan {
    pub evidence_id: i64,
    pub observed_at: i64,
    pub creates: Vec<NewFactPlan>,
    pub updates: Vec<UpdateFactPlan>,
    pub repeats: Vec<i64>,
    pub merges: Vec<MergeFactPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateFact {
    pub id: i64,
    pub key: Option<String>,
    pub content: String,
    pub pinned: bool,
    pub updated_at: i64,
    pub evidence_count: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
pub struct ConsolidationCounts {
    pub added: usize,
    pub updated: usize,
    pub repeated: usize,
    pub merged: usize,
    pub discarded: bool,
}

/// Store statistics, in JSON field order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Stats {
    pub facts: i64,
    pub pinned_facts: i64,
    pub exchanges: i64,
    pub conversations: i64,
    pub evidence_pending: i64,
    pub evidence_failed: i64,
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
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let changed = delete_fact_in_tx(&tx, id)?;
        tx.commit()?;
        Ok(changed)
    }

    pub fn delete_fact_by_key(&self, key: &str) -> Result<bool, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let changed = if let Some(id) = tx
            .query_row("SELECT id FROM facts WHERE key = ?", params![key], |row| {
                row.get::<_, i64>(0)
            })
            .optional()?
        {
            delete_fact_in_tx(&tx, id)?
        } else {
            false
        };
        tx.commit()?;
        Ok(changed)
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
        let conversation_hint = conversation_hint
            .map(str::trim)
            .filter(|hint| !hint.is_empty());
        let inserted = tx.execute(
            "INSERT OR IGNORE INTO exchanges(user_text, assistant_text, created_at, \
             conversation_hint, content_hash) VALUES (?, ?, ?, ?, ?)",
            params![user_text, assistant_text, now, conversation_hint, digest],
        )? > 0;
        let exchange_id = if inserted {
            Some(tx.last_insert_rowid())
        } else {
            let existing = tx
                .query_row(
                    "SELECT id, conversation_hint FROM exchanges WHERE content_hash = ?",
                    params![digest],
                    |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Option<String>>(1)?)),
                )
                .optional()?;
            if let Some((id, existing_hint)) = existing {
                if let Some(hint) = conversation_hint
                    && existing_hint.as_deref().is_none_or(str::is_empty)
                {
                    tx.execute(
                        "UPDATE exchanges SET conversation_hint = ? WHERE id = ?",
                        params![hint, id],
                    )?;
                }
                Some(id)
            } else {
                None
            }
        };
        tx.commit()?;
        Ok((inserted, exchange_id))
    }

    /// Return the conversation key stored on the archived exchange matching the
    /// supplied visible user/assistant pair, if one exists.
    pub fn conversation_key_for_pair(
        &self,
        user_text: &str,
        assistant_text: &str,
    ) -> Result<Option<String>, StoreError> {
        let digest = pair_hash(user_text, assistant_text);
        let conn = self.lock_conn()?;
        let hint = conn
            .query_row(
                "SELECT conversation_hint FROM exchanges WHERE content_hash = ?",
                params![digest],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        Ok(hint)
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

    // ----- evidence, consolidation history, conversations -----

    pub fn add_evidence_batch(&self, items: &[NewEvidence]) -> Result<Vec<i64>, StoreError> {
        let now = now_unix();
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let mut ids = Vec::new();
        for item in items {
            let content = py_strip(&item.content);
            if content.is_empty() {
                continue;
            }
            let key_hint = item
                .key_hint
                .as_deref()
                .map(py_strip)
                .filter(|key| !key.is_empty());
            let model = item
                .model
                .as_deref()
                .map(py_strip)
                .filter(|model| !model.is_empty());
            tx.execute(
                "INSERT INTO memory_evidence(exchange_id, model, key_hint, content, \
                 observed_at, status, attempts, created_at) \
                 VALUES (?, ?, ?, ?, ?, 'pending', 0, ?)",
                params![
                    item.exchange_id,
                    model,
                    key_hint,
                    content,
                    item.observed_at,
                    now
                ],
            )?;
            ids.push(tx.last_insert_rowid());
        }
        tx.commit()?;
        Ok(ids)
    }

    pub fn pending_evidence(&self, limit: usize) -> Result<Vec<Evidence>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM memory_evidence WHERE status = 'pending' \
             ORDER BY observed_at ASC, id ASC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![limit], evidence_from_row)?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        Ok(items)
    }

    pub fn evidence_by_id(&self, id: i64) -> Result<Option<Evidence>, StoreError> {
        let conn = self.lock_conn()?;
        let evidence = conn
            .query_row(
                "SELECT * FROM memory_evidence WHERE id = ?",
                params![id],
                evidence_from_row,
            )
            .optional()?;
        Ok(evidence)
    }

    pub fn evidence_for_fact(&self, fact_id: i64) -> Result<Vec<FactEvidence>, StoreError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT fe.fact_id, fe.evidence_id, fe.role, e.content, e.observed_at, \
                    e.exchange_id, e.status, fe.created_at \
             FROM fact_evidence fe JOIN memory_evidence e ON e.id = fe.evidence_id \
             WHERE fe.fact_id = ? ORDER BY e.observed_at ASC, e.id ASC",
        )?;
        let rows = stmt.query_map(params![fact_id], |row| {
            Ok(FactEvidence {
                fact_id: row.get(0)?,
                evidence_id: row.get(1)?,
                role: row.get(2)?,
                content: row.get(3)?,
                observed_at: row.get(4)?,
                exchange_id: row.get(5)?,
                status: row.get(6)?,
                created_at: row.get(7)?,
            })
        })?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        Ok(items)
    }

    pub fn history_for_fact(&self, fact_id: i64) -> Result<Vec<FactHistory>, StoreError> {
        let conn = self.lock_conn()?;
        let mut stmt =
            conn.prepare("SELECT * FROM fact_history WHERE fact_id = ? ORDER BY id ASC")?;
        let rows = stmt.query_map(params![fact_id], fact_history_from_row)?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        Ok(items)
    }

    pub fn evidence_count(&self, fact_id: i64) -> Result<i64, StoreError> {
        let conn = self.lock_conn()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM fact_evidence WHERE fact_id = ?",
            params![fact_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    pub fn fail_evidence_attempt(
        &self,
        id: i64,
        error: &str,
        max_attempts: i64,
    ) -> Result<String, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let attempts: Option<i64> = tx
            .query_row(
                "SELECT attempts FROM memory_evidence WHERE id = ?",
                params![id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(attempts) = attempts else {
            return Err(StoreError::value_error("evidence not found"));
        };
        let next = attempts + 1;
        let status = if next >= max_attempts.max(1) {
            "failed"
        } else {
            "pending"
        };
        let clipped_error: String = error.chars().take(1000).collect();
        let now = now_unix();
        tx.execute(
            "UPDATE memory_evidence SET attempts = ?, status = ?, last_error = ?, \
             processed_at = CASE WHEN ? = 'failed' THEN ? ELSE NULL END WHERE id = ?",
            params![next, status, clipped_error, status, now, id],
        )?;
        tx.commit()?;
        Ok(status.to_string())
    }

    pub fn requeue_failed_evidence(&self) -> Result<usize, StoreError> {
        let conn = self.lock_conn()?;
        let changed = conn.execute(
            "UPDATE memory_evidence SET status = 'pending', attempts = 0, \
             last_error = NULL, processed_at = NULL WHERE status = 'failed'",
            [],
        )?;
        Ok(changed)
    }

    /// Apply one validated consolidation plan and mark its evidence row done.
    pub fn apply_consolidation_plan(
        &self,
        plan: &ConsolidationPlan,
    ) -> Result<ConsolidationCounts, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let status: Option<String> = tx
            .query_row(
                "SELECT status FROM memory_evidence WHERE id = ?",
                params![plan.evidence_id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(status) = status else {
            return Err(StoreError::value_error("evidence not found"));
        };
        if status != "pending" && status != "failed" {
            return Err(StoreError::value_error("evidence is not pending or failed"));
        }

        let now = now_unix();
        let observed_at = plan.observed_at;
        let mut merged_away: HashSet<i64> = HashSet::new();
        for merge in &plan.merges {
            if merge.merge.contains(&merge.keep) {
                return Err(StoreError::value_error(
                    "merge target cannot also be merged away",
                ));
            }
            let keep_exists = tx
                .query_row(
                    "SELECT 1 FROM facts WHERE id = ?",
                    params![merge.keep],
                    |_| Ok(()),
                )
                .optional()?
                .is_some();
            if !keep_exists {
                return Err(StoreError::value_error("merge target fact not found"));
            }
            for remove in &merge.merge {
                if !merged_away.insert(*remove) {
                    return Err(StoreError::value_error(
                        "fact is scheduled for more than one merge",
                    ));
                }
                let pinned: Option<i64> = tx
                    .query_row(
                        "SELECT pinned FROM facts WHERE id = ?",
                        params![remove],
                        |row| row.get(0),
                    )
                    .optional()?;
                let Some(pinned) = pinned else {
                    return Err(StoreError::value_error("fact to merge not found"));
                };
                if pinned != 0 {
                    return Err(StoreError::value_error(
                        "pinned facts cannot be merged away",
                    ));
                }
            }
        }
        for update in &plan.updates {
            if merged_away.contains(&update.fact_id) {
                return Err(StoreError::value_error(
                    "a fact scheduled for merge cannot also be updated",
                ));
            }
            if !matches!(update.operation.as_str(), "update" | "end") {
                return Err(StoreError::value_error("invalid update operation"));
            }
        }
        let mut counts = ConsolidationCounts::default();

        for create in &plan.creates {
            let content = py_strip(&create.content);
            if content.is_empty() {
                return Err(StoreError::value_error(
                    "new fact content must not be empty",
                ));
            }
            let mut key = create
                .key
                .as_deref()
                .map(py_strip)
                .filter(|key| !key.is_empty())
                .map(str::to_string);
            if let Some(candidate_key) = &key {
                let used = tx
                    .query_row(
                        "SELECT 1 FROM facts WHERE key = ?",
                        params![candidate_key],
                        |_| Ok(()),
                    )
                    .optional()?
                    .is_some();
                if used {
                    key = None;
                }
            }
            let key = key.unwrap_or_else(|| auto_key_for_content(content));
            let existing_id: Option<i64> = tx
                .query_row("SELECT id FROM facts WHERE key = ?", params![key], |row| {
                    row.get(0)
                })
                .optional()?;
            if let Some(existing_id) = existing_id {
                tx.execute(
                    "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                     VALUES (?, ?, 'support', ?)",
                    params![existing_id, plan.evidence_id, now],
                )?;
                tx.execute(
                    "UPDATE facts SET updated_at = MAX(updated_at, ?) WHERE id = ?",
                    params![observed_at, existing_id],
                )?;
                counts.repeated += 1;
            } else {
                tx.execute(
                    "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) \
                     VALUES (?, ?, 0, 'auto', ?, ?)",
                    params![content, key, observed_at, observed_at],
                )?;
                let fact_id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                     VALUES (?, ?, 'support', ?)",
                    params![fact_id, plan.evidence_id, now],
                )?;
                counts.added += 1;
            }
        }

        for update in &plan.updates {
            let existing: Option<(String, i64)> = tx
                .query_row(
                    "SELECT content, updated_at FROM facts WHERE id = ?",
                    params![update.fact_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let Some((previous_content, existing_updated_at)) = existing else {
                return Err(StoreError::value_error("fact to update not found"));
            };
            let new_content = py_strip(&update.content);
            if new_content.is_empty() {
                return Err(StoreError::value_error(
                    "updated fact content must not be empty",
                ));
            }
            if existing_updated_at > observed_at {
                tx.execute(
                    "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                     VALUES (?, ?, 'repeat', ?)",
                    params![update.fact_id, plan.evidence_id, now],
                )?;
                tx.execute(
                    "UPDATE facts SET updated_at = MAX(updated_at, ?) WHERE id = ?",
                    params![observed_at, update.fact_id],
                )?;
                counts.repeated += 1;
                continue;
            }
            if previous_content != new_content {
                tx.execute(
                    "INSERT INTO fact_history(fact_id, previous_content, new_content, \
                     operation, evidence_id, reason, changed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    params![
                        update.fact_id,
                        previous_content,
                        new_content,
                        update.operation,
                        plan.evidence_id,
                        "consolidation",
                        now
                    ],
                )?;
                tx.execute(
                    "UPDATE facts SET content = ?, updated_at = MAX(updated_at, ?) WHERE id = ?",
                    params![new_content, observed_at, update.fact_id],
                )?;
            } else {
                tx.execute(
                    "UPDATE facts SET updated_at = MAX(updated_at, ?) WHERE id = ?",
                    params![observed_at, update.fact_id],
                )?;
            }
            tx.execute(
                "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                 VALUES (?, ?, ?, ?)",
                params![update.fact_id, plan.evidence_id, update.operation, now],
            )?;
            counts.updated += 1;
        }

        for fact_id in &plan.repeats {
            let exists = tx
                .query_row("SELECT 1 FROM facts WHERE id = ?", params![fact_id], |_| {
                    Ok(())
                })
                .optional()?
                .is_some();
            if !exists {
                return Err(StoreError::value_error("fact to repeat not found"));
            }
            tx.execute(
                "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                 VALUES (?, ?, 'repeat', ?)",
                params![fact_id, plan.evidence_id, now],
            )?;
            tx.execute(
                "UPDATE facts SET updated_at = MAX(updated_at, ?) WHERE id = ?",
                params![observed_at, fact_id],
            )?;
            counts.repeated += 1;
        }

        for merge in &plan.merges {
            let keep_content: String = tx.query_row(
                "SELECT content FROM facts WHERE id = ?",
                params![merge.keep],
                |row| row.get(0),
            )?;
            for remove in &merge.merge {
                let remove_content: String = tx.query_row(
                    "SELECT content FROM facts WHERE id = ?",
                    params![remove],
                    |row| row.get(0),
                )?;
                // Preserve every proof link and prior revision under the target.
                tx.execute(
                    "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                     SELECT ?, evidence_id, role, created_at FROM fact_evidence WHERE fact_id = ?",
                    params![merge.keep, remove],
                )?;
                tx.execute(
                    "DELETE FROM fact_evidence WHERE fact_id = ?",
                    params![remove],
                )?;
                tx.execute(
                    "UPDATE fact_history SET fact_id = ? WHERE fact_id = ?",
                    params![merge.keep, remove],
                )?;
                tx.execute(
                    "INSERT INTO fact_history(fact_id, previous_content, new_content, \
                     operation, evidence_id, reason, changed_at) VALUES (?, ?, ?, 'merge', ?, ?, ?)",
                    params![
                        merge.keep,
                        remove_content,
                        keep_content,
                        plan.evidence_id,
                        format!("merged fact {remove}"),
                        now
                    ],
                )?;
                tx.execute("DELETE FROM facts WHERE id = ?", params![remove])?;
                counts.merged += 1;
            }
            tx.execute(
                "INSERT OR IGNORE INTO fact_evidence(fact_id, evidence_id, role, created_at) \
                 VALUES (?, ?, 'merge', ?)",
                params![merge.keep, plan.evidence_id, now],
            )?;
            tx.execute(
                "UPDATE facts SET updated_at = MAX(updated_at, ?) WHERE id = ?",
                params![observed_at, merge.keep],
            )?;
        }

        let has_action = counts.added + counts.updated + counts.repeated + counts.merged > 0;
        let new_status = if has_action {
            "consolidated"
        } else {
            "discarded"
        };
        tx.execute(
            "UPDATE memory_evidence SET status = ?, last_error = NULL, processed_at = ? \
             WHERE id = ?",
            params![new_status, now, plan.evidence_id],
        )?;
        counts.discarded = !has_action;
        tx.commit()?;
        Ok(counts)
    }

    pub fn get_conversation_by_key(
        &self,
        conversation_key: &str,
    ) -> Result<Option<Conversation>, StoreError> {
        let conn = self.lock_conn()?;
        let conversation = conn
            .query_row(
                "SELECT * FROM conversations WHERE conversation_key = ?",
                params![conversation_key],
                conversation_from_row,
            )
            .optional()?;
        Ok(conversation)
    }

    /// Store a new rolling summary. Returns true when the stored text changed.
    pub fn upsert_conversation_summary(
        &self,
        conversation_key: &str,
        summary: &str,
    ) -> Result<bool, StoreError> {
        let key = py_strip(conversation_key);
        if key.is_empty() {
            return Ok(false);
        }
        let summary = py_strip(summary);
        if summary.is_empty() {
            return Ok(false);
        }
        let now = now_unix();
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let existing: Option<(i64, String)> = tx
            .query_row(
                "SELECT id, summary FROM conversations WHERE conversation_key = ?",
                params![key],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let changed = match existing {
            Some((id, existing_summary)) => {
                if existing_summary == summary {
                    false
                } else {
                    tx.execute(
                        "UPDATE conversations SET summary = ?, updated_at = ? WHERE id = ?",
                        params![summary, now, id],
                    )?;
                    true
                }
            }
            None => {
                tx.execute(
                    "INSERT INTO conversations(conversation_key, summary, created_at, updated_at) \
                     VALUES (?, ?, ?, ?)",
                    params![key, summary, now, now],
                )?;
                true
            }
        };
        tx.commit()?;
        Ok(changed)
    }

    pub fn list_conversations(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Conversation>, StoreError> {
        let limit = clamp_limit(limit, 1000);
        let offset = clamp_offset(offset);
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
        )?;
        let rows = stmt.query_map(params![limit, offset], conversation_from_row)?;
        let mut items = Vec::new();
        for row in rows {
            items.push(row?);
        }
        Ok(items)
    }

    pub fn delete_conversation(&self, id: i64) -> Result<bool, StoreError> {
        let conn = self.lock_conn()?;
        let changed = conn.execute("DELETE FROM conversations WHERE id = ?", params![id])?;
        Ok(changed > 0)
    }

    // ----- stats / export / import -----

    pub fn stats(&self) -> Result<Stats, StoreError> {
        let (facts, exchanges, pinned_facts, conversations, evidence_pending, evidence_failed) = {
            let conn = self.lock_conn()?;
            let facts: i64 = conn.query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))?;
            let exchanges: i64 =
                conn.query_row("SELECT COUNT(*) FROM exchanges", [], |row| row.get(0))?;
            let pinned_facts: i64 =
                conn.query_row("SELECT COUNT(*) FROM facts WHERE pinned = 1", [], |row| {
                    row.get(0)
                })?;
            let conversations: i64 =
                conn.query_row("SELECT COUNT(*) FROM conversations", [], |row| row.get(0))?;
            let evidence_pending: i64 = conn.query_row(
                "SELECT COUNT(*) FROM memory_evidence WHERE status = 'pending'",
                [],
                |row| row.get(0),
            )?;
            let evidence_failed: i64 = conn.query_row(
                "SELECT COUNT(*) FROM memory_evidence WHERE status = 'failed'",
                [],
                |row| row.get(0),
            )?;
            (
                facts,
                exchanges,
                pinned_facts,
                conversations,
                evidence_pending,
                evidence_failed,
            )
        };
        let db_bytes = fs::metadata(&self.path).map_or(0, |meta| meta.len());
        Ok(Stats {
            facts,
            pinned_facts,
            exchanges,
            conversations,
            evidence_pending,
            evidence_failed,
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

    pub async fn conversation_key_for_pair_async(
        &self,
        user_text: &str,
        assistant_text: &str,
    ) -> Result<Option<String>, StoreError> {
        let this = self.clone();
        let user_text = user_text.to_string();
        let assistant_text = assistant_text.to_string();
        tokio::task::spawn_blocking(move || {
            this.conversation_key_for_pair(&user_text, &assistant_text)
        })
        .await
        .map_err(join_error)?
    }

    pub async fn history_for_fact_async(
        &self,
        fact_id: i64,
    ) -> Result<Vec<FactHistory>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.history_for_fact(fact_id))
            .await
            .map_err(join_error)?
    }

    pub async fn evidence_for_fact_async(
        &self,
        fact_id: i64,
    ) -> Result<Vec<FactEvidence>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.evidence_for_fact(fact_id))
            .await
            .map_err(join_error)?
    }

    pub async fn evidence_count_async(&self, fact_id: i64) -> Result<i64, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.evidence_count(fact_id))
            .await
            .map_err(join_error)?
    }

    pub async fn requeue_failed_evidence_async(&self) -> Result<usize, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.requeue_failed_evidence())
            .await
            .map_err(join_error)?
    }

    pub async fn get_conversation_by_key_async(
        &self,
        conversation_key: &str,
    ) -> Result<Option<Conversation>, StoreError> {
        let this = self.clone();
        let conversation_key = conversation_key.to_string();
        tokio::task::spawn_blocking(move || this.get_conversation_by_key(&conversation_key))
            .await
            .map_err(join_error)?
    }

    pub async fn upsert_conversation_summary_async(
        &self,
        conversation_key: &str,
        summary: &str,
    ) -> Result<bool, StoreError> {
        let this = self.clone();
        let conversation_key = conversation_key.to_string();
        let summary = summary.to_string();
        tokio::task::spawn_blocking(move || {
            this.upsert_conversation_summary(&conversation_key, &summary)
        })
        .await
        .map_err(join_error)?
    }

    pub async fn list_conversations_async(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Conversation>, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.list_conversations(limit, offset))
            .await
            .map_err(join_error)?
    }

    pub async fn delete_conversation_async(&self, id: i64) -> Result<bool, StoreError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.delete_conversation(id))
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

fn evidence_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Evidence> {
    Ok(Evidence {
        id: row.get("id")?,
        exchange_id: row.get("exchange_id")?,
        model: row.get("model")?,
        key_hint: row.get("key_hint")?,
        content: row.get("content")?,
        observed_at: row.get("observed_at")?,
        status: row.get("status")?,
        attempts: row.get("attempts")?,
        last_error: row.get("last_error")?,
        created_at: row.get("created_at")?,
        processed_at: row.get("processed_at")?,
    })
}

fn fact_history_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FactHistory> {
    Ok(FactHistory {
        id: row.get("id")?,
        fact_id: row.get("fact_id")?,
        previous_content: row.get("previous_content")?,
        new_content: row.get("new_content")?,
        operation: row.get("operation")?,
        evidence_id: row.get("evidence_id")?,
        reason: row.get("reason")?,
        changed_at: row.get("changed_at")?,
    })
}

fn conversation_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Conversation> {
    Ok(Conversation {
        id: row.get("id")?,
        conversation_key: row.get("conversation_key")?,
        summary: row.get("summary")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn auto_key_for_content(content: &str) -> String {
    let digest = Sha256::digest(content.as_bytes());
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    format!("auto_{}", &hex[..12])
}

fn delete_fact_in_tx(tx: &Transaction<'_>, id: i64) -> rusqlite::Result<bool> {
    let mut stmt = tx.prepare("SELECT evidence_id FROM fact_evidence WHERE fact_id = ?")?;
    let evidence_ids: Vec<i64> = stmt
        .query_map(params![id], |row| row.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);
    tx.execute("DELETE FROM fact_evidence WHERE fact_id = ?", params![id])?;
    tx.execute("DELETE FROM fact_history WHERE fact_id = ?", params![id])?;
    let changed = tx.execute("DELETE FROM facts WHERE id = ?", params![id])? > 0;
    for evidence_id in evidence_ids {
        let remaining: i64 = tx.query_row(
            "SELECT COUNT(*) FROM fact_evidence WHERE evidence_id = ?",
            params![evidence_id],
            |row| row.get(0),
        )?;
        if remaining == 0 {
            tx.execute(
                "DELETE FROM memory_evidence WHERE id = ?",
                params![evidence_id],
            )?;
        }
    }
    Ok(changed)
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
        let path = dir.path().join("sensen.sqlite3");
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
                expand_tilde(Path::new("~/sensen.sqlite3")),
                home.join("sensen.sqlite3")
            );
            assert_eq!(expand_tilde(Path::new("~")), home);
        }
        assert_eq!(
            expand_tilde(Path::new("~other/sensen.sqlite3")),
            PathBuf::from("~other/sensen.sqlite3")
        );
        assert_eq!(
            expand_tilde(Path::new("relative/sensen.sqlite3")),
            PathBuf::from("relative/sensen.sqlite3")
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
