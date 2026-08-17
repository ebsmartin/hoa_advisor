"""SQLite storage: documents, pages, chunks, embeddings, and the BM25 index.

Everything lives in one file so the whole index is portable and inspectable.
Embeddings are stored as raw float32 blobs and loaded into a single numpy
matrix at query time — at this corpus size (a few thousand chunks) an exact
brute-force cosine scan is faster than any approximate index and has no
recall loss.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY,
    rel_path      TEXT NOT NULL UNIQUE,
    abs_path      TEXT NOT NULL,
    title         TEXT NOT NULL,
    category      TEXT NOT NULL,
    doc_year      INTEGER,
    doc_date      TEXT,
    authority     INTEGER NOT NULL DEFAULT 50,
    sha256        TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    page_count    INTEGER NOT NULL DEFAULT 0,
    ocr_pages     INTEGER NOT NULL DEFAULT 0,
    kind          TEXT NOT NULL,
    ingested_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    id       INTEGER PRIMARY KEY,
    doc_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no  INTEGER NOT NULL,
    text     TEXT NOT NULL,
    source   TEXT NOT NULL,          -- 'text' | 'ocr'
    UNIQUE (doc_id, page_no)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL,
    page_start  INTEGER NOT NULL,
    page_end    INTEGER NOT NULL,
    heading     TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    has_ocr     INTEGER NOT NULL DEFAULT 0,
    UNIQUE (doc_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, ordinal);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    dim      INTEGER NOT NULL,
    vec      BLOB NOT NULL
);

-- BM25 index over chunk text plus the document title and section heading, so
-- a query naming a document or an article number matches even when the body
-- text does not repeat it.
--
-- This stores its own copy of the text rather than using contentless or
-- external-content mode. Contentless tables reject a plain DELETE unless
-- SQLite is new enough for contentless_delete=1, and re-indexing a changed
-- document has to delete rows. The duplicated text costs a few megabytes on
-- a corpus this size, which is the right trade for not depending on the
-- host's SQLite build.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title, heading, body,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS fts_map (
    rowid    INTEGER PRIMARY KEY,
    chunk_id INTEGER NOT NULL UNIQUE REFERENCES chunks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open (creating if needed) the index database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def delete_document(conn: sqlite3.Connection, doc_id: int) -> None:
    """Remove a document and everything derived from it, FTS rows included.

    An FTS5 virtual table is not covered by foreign keys, so its rows have to
    be deleted explicitly — and before the chunks they map to disappear.
    """
    rows = conn.execute(
        "SELECT m.rowid FROM fts_map m JOIN chunks c ON c.id = m.chunk_id WHERE c.doc_id = ?",
        (doc_id,),
    ).fetchall()
    for row in rows:
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (row["rowid"],))
    conn.execute(
        "DELETE FROM fts_map WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)",
        (doc_id,),
    )
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
