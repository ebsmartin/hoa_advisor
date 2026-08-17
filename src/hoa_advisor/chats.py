"""Conversation history.

Chats live in their own SQLite file, deliberately not in the index database.
Re-indexing is a routine operation — ``hoa reset`` and ``hoa ingest --force``
both rebuild the index from scratch — and losing months of saved questions
because you re-read a scanned page would be an unpleasant surprise.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'chat',   -- 'chat' | 'violation'
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_updated ON conversations(updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    ordinal         INTEGER NOT NULL,
    role            TEXT NOT NULL,             -- 'user' | 'assistant'
    content         TEXT NOT NULL,
    sources_json    TEXT NOT NULL DEFAULT '[]',
    meta_json       TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, ordinal);
"""

MAX_TITLE = 70
# How many prior turns to replay as model context. The whole conversation is
# kept on disk and shown in the UI; only the tail is sent to the model.
CONTEXT_TURNS = 4


@dataclass
class Message:
    role: str
    content: str
    sources: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "sources": self.sources,
            "meta": self.meta,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def make_title(text: str) -> str:
    """A short title from the first question — no extra model call."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= MAX_TITLE:
        return cleaned or "New chat"
    return cleaned[: MAX_TITLE - 1].rsplit(" ", 1)[0] + "…"


def create(conn: sqlite3.Connection, title: str, kind: str = "chat") -> int:
    now = _now()
    cursor = conn.execute(
        "INSERT INTO conversations (title, kind, created_at, updated_at) VALUES (?,?,?,?)",
        (title[:MAX_TITLE], kind, now, now),
    )
    conn.commit()
    return int(cursor.lastrowid)


def add_message(
    conn: sqlite3.Connection,
    conversation_id: int,
    role: str,
    content: str,
    *,
    sources: list | None = None,
    meta: dict | None = None,
) -> None:
    row = conn.execute(
        "SELECT COALESCE(MAX(ordinal), -1) + 1 AS n FROM messages WHERE conversation_id = ?",
        (conversation_id,),
    ).fetchone()
    conn.execute(
        """INSERT INTO messages
           (conversation_id, ordinal, role, content, sources_json, meta_json, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (
            conversation_id,
            row["n"],
            role,
            content,
            json.dumps(sources or []),
            json.dumps(meta or {}),
            _now(),
        ),
    )
    conn.execute(
        "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conversation_id)
    )
    conn.commit()


def list_conversations(conn: sqlite3.Connection, limit: int = 200) -> list[dict]:
    rows = conn.execute(
        """SELECT c.id, c.title, c.kind, c.created_at, c.updated_at,
                  (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS messages
           FROM conversations c
           WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
           ORDER BY c.updated_at DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_messages(conn: sqlite3.Connection, conversation_id: int) -> list[dict]:
    rows = conn.execute(
        """SELECT role, content, sources_json, meta_json
           FROM messages WHERE conversation_id = ? ORDER BY ordinal""",
        (conversation_id,),
    ).fetchall()
    return [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"]),
            "meta": json.loads(row["meta_json"]),
        }
        for row in rows
    ]


def model_history(conn: sqlite3.Connection, conversation_id: int) -> list[dict]:
    """The tail of the conversation, as plain role/content for the model.

    Sources are excluded: they are re-retrieved for every question, and
    replaying old excerpt blocks would both bloat the request and let a stale
    excerpt outrank the ones actually retrieved for the new question.
    """
    rows = conn.execute(
        """SELECT role, content FROM messages
           WHERE conversation_id = ? ORDER BY ordinal DESC LIMIT ?""",
        (conversation_id, CONTEXT_TURNS * 2),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def rename(conn: sqlite3.Connection, conversation_id: int, title: str) -> None:
    conn.execute(
        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
        (title[:MAX_TITLE] or "Untitled", _now(), conversation_id),
    )
    conn.commit()


def delete(conn: sqlite3.Connection, conversation_id: int) -> None:
    conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
    conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    conn.commit()


def exists(conn: sqlite3.Connection, conversation_id: int) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        is not None
    )
