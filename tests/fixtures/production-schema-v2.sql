-- Schema-only fixture of a production memory database at schema version 2.
--
-- Extracted read-only from sqlite_master of the production database. It has no
-- rows and no live data: only the user-visible tables, indexes, FTS5 virtual
-- tables, and triggers are kept (SQLite recreates the FTS5 shadow tables
-- itself). The migration tests load this file into a temporary database and
-- insert synthetic rows to check production-schema compatibility.

CREATE TABLE facts (
    id INTEGER PRIMARY KEY,
    key TEXT UNIQUE,
    content TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    source TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX idx_facts_pinned_updated
    ON facts(pinned, updated_at DESC);

CREATE TABLE exchanges (
    id INTEGER PRIMARY KEY,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    conversation_hint TEXT,
    content_hash TEXT NOT NULL UNIQUE
);

CREATE INDEX idx_exchanges_created
    ON exchanges(created_at DESC);

CREATE VIRTUAL TABLE exchanges_fts USING fts5(
    user_text,
    assistant_text,
    content='exchanges',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER exchanges_ai AFTER INSERT ON exchanges BEGIN
    INSERT INTO exchanges_fts(rowid, user_text, assistant_text)
        VALUES (new.id, new.user_text, new.assistant_text);
END;

CREATE TRIGGER exchanges_ad AFTER DELETE ON exchanges BEGIN
    INSERT INTO exchanges_fts(exchanges_fts, rowid, user_text, assistant_text)
        VALUES('delete', old.id, old.user_text, old.assistant_text);
END;

CREATE TRIGGER exchanges_au AFTER UPDATE ON exchanges BEGIN
    INSERT INTO exchanges_fts(exchanges_fts, rowid, user_text, assistant_text)
        VALUES('delete', old.id, old.user_text, old.assistant_text);
    INSERT INTO exchanges_fts(rowid, user_text, assistant_text)
        VALUES (new.id, new.user_text, new.assistant_text);
END;

CREATE VIRTUAL TABLE facts_fts USING fts5(
    content,
    content='facts',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content)
        VALUES('delete', old.id, old.content);
END;

CREATE TRIGGER facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content)
        VALUES('delete', old.id, old.content);
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;

-- The production database records schema version 2 in its header.
PRAGMA user_version = 2;
