from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2

SCHEMA_SQL = """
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
"""


def _fact_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["pinned"] = bool(item.get("pinned"))
    return item


def _exchange_row(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def pair_hash(user_text: str, assistant_text: str) -> str:
    digest = hashlib.sha256()
    user_bytes = user_text.encode("utf-8", errors="surrogatepass")
    assistant_bytes = assistant_text.encode("utf-8", errors="surrogatepass")
    digest.update(len(user_bytes).to_bytes(8, "big"))
    digest.update(user_bytes)
    digest.update(len(assistant_bytes).to_bytes(8, "big"))
    digest.update(assistant_bytes)
    return digest.hexdigest()


class MemoryStore:
    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self.path = Path(db_path).expanduser()
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=5.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"memory database schema version {version} is newer than supported {SCHEMA_VERSION}"
                )
            if version == 1:
                # v2 switches fact search to the English Porter stemmer so
                # natural queries such as "what do I like" match "likes".
                self._conn.executescript(
                    """
                    DROP TRIGGER IF EXISTS facts_ai;
                    DROP TRIGGER IF EXISTS facts_ad;
                    DROP TRIGGER IF EXISTS facts_au;
                    DROP TABLE IF EXISTS facts_fts;
                    """
                )
            self._conn.executescript(SCHEMA_SQL)
            if version == 1:
                self._conn.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')")
            if version < SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.commit()
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def health(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return bool(row and row[0] == 1)

    # ----- facts -----

    def upsert_fact(
        self,
        content: str,
        *,
        key: str | None = None,
        pinned: bool | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        content = content.strip()
        if not content:
            raise ValueError("fact content must not be empty")
        if key is not None:
            key = key.strip() or None
        now = int(time.time())
        with self._lock, self._conn:
            if key is not None:
                row = self._conn.execute(
                    "SELECT id, pinned, source FROM facts WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    new_pinned = int(bool(pinned)) if pinned is not None else int(row["pinned"])
                    new_source = source if source is not None else row["source"]
                    self._conn.execute(
                        "UPDATE facts SET content = ?, pinned = ?, source = ?, updated_at = ? WHERE id = ?",
                        (content, new_pinned, new_source, now, row["id"]),
                    )
                    fact_id = int(row["id"])
                else:
                    cur = self._conn.execute(
                        "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (content, key, int(bool(pinned)), source, now, now),
                    )
                    fact_id = int(cur.lastrowid)
            else:
                cur = self._conn.execute(
                    "INSERT INTO facts(content, key, pinned, source, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (content, None, int(bool(pinned)), source, now, now),
                )
                fact_id = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is None:
            raise RuntimeError("fact write did not return a row")
        return _fact_row(row)

    def get_fact(self, fact_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        return _fact_row(row) if row is not None else None

    def get_fact_by_key(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM facts WHERE key = ?", (key,)).fetchone()
        return _fact_row(row) if row is not None else None

    def list_facts(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        offset = max(0, offset)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM facts ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_fact_row(row) for row in rows]

    def pinned_facts(self, limit: int = 1000) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 10_000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM facts WHERE pinned = 1 ORDER BY updated_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_fact_row(row) for row in rows]

    def recent_auto_facts(self, limit: int = 12) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM facts WHERE source = 'auto' "
                "ORDER BY updated_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_fact_row(row) for row in rows]

    def delete_fact(self, fact_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            return cur.rowcount > 0

    def delete_fact_by_key(self, key: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM facts WHERE key = ?", (key,))
            return cur.rowcount > 0

    def search_facts(self, match: str, limit: int = 8) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT f.*, bm25(facts_fts) AS rank "
                "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
                "WHERE facts_fts MATCH ? ORDER BY bm25(facts_fts) ASC, f.updated_at DESC LIMIT ?",
                (match, limit),
            ).fetchall()
        results = []
        for row in rows:
            item = _fact_row(row)
            item["rank"] = float(row["rank"])
            results.append(item)
        return results

    # ----- exchanges -----

    def add_exchange(
        self,
        user_text: str,
        assistant_text: str,
        conversation_hint: str | None = None,
        created_at: int | None = None,
    ) -> tuple[bool, int | None]:
        if not user_text.strip() or not assistant_text.strip():
            raise ValueError("user and assistant text must not be empty")
        digest = pair_hash(user_text, assistant_text)
        now = int(created_at if created_at is not None else time.time())
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO exchanges(user_text, assistant_text, created_at, "
                "conversation_hint, content_hash) VALUES (?, ?, ?, ?, ?)",
                (user_text, assistant_text, now, conversation_hint, digest),
            )
            inserted = cur.rowcount > 0
            if inserted:
                exchange_id: int | None = int(cur.lastrowid)
            else:
                row = self._conn.execute(
                    "SELECT id FROM exchanges WHERE content_hash = ?", (digest,)
                ).fetchone()
                exchange_id = int(row["id"]) if row is not None else None
        return inserted, exchange_id

    def list_exchanges(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        offset = max(0, offset)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM exchanges ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_exchange_row(row) for row in rows]

    def delete_exchange(self, exchange_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM exchanges WHERE id = ?", (exchange_id,))
            return cur.rowcount > 0

    def search_exchanges(self, match: str, limit: int = 8) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 1000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.*, bm25(exchanges_fts) AS rank "
                "FROM exchanges_fts JOIN exchanges e ON e.id = exchanges_fts.rowid "
                "WHERE exchanges_fts MATCH ? "
                "ORDER BY bm25(exchanges_fts) ASC, e.created_at DESC LIMIT ?",
                (match, limit),
            ).fetchall()
        results = []
        for row in rows:
            item = _exchange_row(row)
            item["rank"] = float(row["rank"])
            results.append(item)
        return results

    def stats(self) -> dict[str, Any]:
        with self._lock:
            fact_count = int(self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
            exchange_count = int(self._conn.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0])
            pinned_count = int(
                self._conn.execute("SELECT COUNT(*) FROM facts WHERE pinned = 1").fetchone()[0]
            )
        try:
            db_bytes = self.path.stat().st_size
        except OSError:
            db_bytes = 0
        return {
            "facts": fact_count,
            "pinned_facts": pinned_count,
            "exchanges": exchange_count,
            "db_bytes": db_bytes,
            "schema_version": SCHEMA_VERSION,
        }

    def export_data(self) -> dict[str, Any]:
        with self._lock:
            facts = [
                _fact_row(row) for row in self._conn.execute(
                    "SELECT * FROM facts ORDER BY id ASC"
                ).fetchall()
            ]
            exchanges = [
                _exchange_row(row) for row in self._conn.execute(
                    "SELECT * FROM exchanges ORDER BY id ASC"
                ).fetchall()
            ]
        return {
            "version": 1,
            "exported_at": int(time.time()),
            "facts": facts,
            "exchanges": exchanges,
        }

    def import_data(self, data: dict[str, Any]) -> dict[str, int]:
        if not isinstance(data, dict):
            raise ValueError("import payload must be a JSON object")
        facts = data.get("facts") or []
        exchanges = data.get("exchanges") or []
        if not isinstance(facts, list) or not isinstance(exchanges, list):
            raise ValueError("facts and exchanges must be lists")
        imported_facts = 0
        imported_exchanges = 0
        for item in facts:
            if not isinstance(item, dict):
                raise ValueError("each fact must be an object")
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("each fact needs non-empty content")
            key = item.get("key")
            pinned = item.get("pinned")
            source = item.get("source")
            created_at = item.get("created_at")
            updated_at = item.get("updated_at")
            fact = self.upsert_fact(
                content,
                key=key if isinstance(key, str) and key.strip() else None,
                pinned=bool(pinned) if pinned is not None else False,
                source=source if isinstance(source, str) else None,
            )
            with self._lock, self._conn:
                if isinstance(created_at, (int, float)):
                    self._conn.execute(
                        "UPDATE facts SET created_at = ? WHERE id = ?",
                        (int(created_at), fact["id"]),
                    )
                if isinstance(updated_at, (int, float)):
                    self._conn.execute(
                        "UPDATE facts SET updated_at = ? WHERE id = ?",
                        (int(updated_at), fact["id"]),
                    )
            imported_facts += 1
        for item in exchanges:
            if not isinstance(item, dict):
                raise ValueError("each exchange must be an object")
            user_text = item.get("user_text")
            assistant_text = item.get("assistant_text")
            if not isinstance(user_text, str) or not isinstance(assistant_text, str):
                raise ValueError("each exchange needs user_text and assistant_text")
            if not user_text.strip() or not assistant_text.strip():
                raise ValueError("exchange text must not be empty")
            conversation_hint = item.get("conversation_hint")
            created_at = item.get("created_at")
            inserted, _ = self.add_exchange(
                user_text,
                assistant_text,
                conversation_hint=conversation_hint if isinstance(conversation_hint, str) else None,
                created_at=int(created_at) if isinstance(created_at, (int, float)) else None,
            )
            if inserted:
                imported_exchanges += 1
        return {"facts": imported_facts, "exchanges": imported_exchanges}
