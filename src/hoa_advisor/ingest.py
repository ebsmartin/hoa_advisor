"""Ingest pipeline: discover → extract → OCR → chunk → index → embed.

Ingest is incremental and content-addressed. A document whose SHA-256 is
unchanged is skipped entirely, so re-running after adding one new PDF costs
one PDF's worth of work rather than the whole corpus.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from . import db, extract, ocr
from .chunking import chunk_pages, embed_text
from .config import Config
from .embeddings import Embedder
from .embeddings import store as store_embeddings
from .llm import build_ocr_llm, estimate_cost


@dataclass
class IngestReport:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    # Documents that indexed without producing a single chunk. Not an error,
    # but they cannot match any search, so they must be reported rather than
    # disappearing quietly into a success count.
    empty: list[str] = field(default_factory=list)
    pages: int = 0
    ocr_pages: int = 0
    chunks: int = 0
    ocr_cost: float = 0.0
    embed_cost: float = 0.0

    @property
    def total_cost(self) -> float:
        return self.ocr_cost + self.embed_cost


def _existing_sha(conn: sqlite3.Connection, rel_path: str) -> tuple[int, str] | None:
    row = conn.execute(
        "SELECT id, sha256 FROM documents WHERE rel_path = ?", (rel_path,)
    ).fetchone()
    return (row["id"], row["sha256"]) if row else None


def _insert_document(conn: sqlite3.Connection, doc: extract.ExtractedDoc, ocr_pages: int) -> int:
    cursor = conn.execute(
        """
        INSERT INTO documents (rel_path, abs_path, title, category, doc_year, doc_date,
                               authority, sha256, size_bytes, page_count, ocr_pages,
                               kind, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc.rel_path,
            str(doc.abs_path),
            doc.title,
            doc.category,
            doc.doc_year,
            doc.doc_date,
            doc.authority,
            doc.sha256,
            doc.size_bytes,
            len(doc.pages),
            ocr_pages,
            doc.kind,
            datetime.now(UTC).isoformat(timespec="seconds"),
        ),
    )
    doc_id = int(cursor.lastrowid)

    conn.executemany(
        "INSERT INTO pages (doc_id, page_no, text, source) VALUES (?, ?, ?, ?)",
        [(doc_id, p.page_no, p.text, p.source) for p in doc.pages],
    )
    # doc_type is not a column; it is recoverable from classify() and is only
    # needed for display, so it is stored in the title-adjacent meta table.
    db.set_meta(conn, f"doctype:{doc_id}", doc.doc_type)
    return doc_id


def _index_chunks(
    conn: sqlite3.Connection, doc_id: int, doc: extract.ExtractedDoc, cfg: Config
) -> list[tuple[int, str]]:
    """Write chunks + FTS rows. Returns ``(chunk_id, text_to_embed)`` pairs."""
    chunks = chunk_pages(
        doc.pages,
        target_chars=cfg.chunking.target_chars,
        overlap_chars=cfg.chunking.overlap_chars,
    )
    pending: list[tuple[int, str]] = []

    for chunk in chunks:
        cursor = conn.execute(
            """
            INSERT INTO chunks (doc_id, ordinal, page_start, page_end, heading, text, has_ocr)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                chunk.ordinal,
                chunk.page_start,
                chunk.page_end,
                chunk.heading,
                chunk.text,
                int(chunk.has_ocr),
            ),
        )
        chunk_id = int(cursor.lastrowid)

        fts_cursor = conn.execute(
            "INSERT INTO chunks_fts (title, heading, body) VALUES (?, ?, ?)",
            (f"{doc.title} {doc.doc_type} {doc.category}", chunk.heading, chunk.text),
        )
        conn.execute(
            "INSERT INTO fts_map (rowid, chunk_id) VALUES (?, ?)",
            (int(fts_cursor.lastrowid), chunk_id),
        )
        pending.append((chunk_id, embed_text(doc.title, doc.doc_type, chunk)))

    return pending


def ingest(
    cfg: Config,
    *,
    force: bool = False,
    skip_ocr: bool = False,
    limit: int | None = None,
    on_event=None,
) -> IngestReport:
    """Run the full pipeline. ``on_event(kind, message)`` receives progress."""

    def emit(kind: str, message: str) -> None:
        if on_event:
            on_event(kind, message)

    if not cfg.docs_root.exists():
        raise FileNotFoundError(f"docs_root does not exist: {cfg.docs_root}")

    report = IngestReport()
    conn = db.connect(cfg.db_path)
    cfg.ocr_cache_dir.mkdir(parents=True, exist_ok=True)

    ocr_llm = None
    embedder = Embedder(cfg.embeddings.model, cfg.embeddings.dim, cfg.embeddings.batch_size)
    pending_embeddings: list[tuple[int, str]] = []

    paths = extract.discover(cfg.docs_root)
    if limit:
        paths = paths[:limit]
    report.scanned = len(paths)

    for path in paths:
        rel_path = str(path.relative_to(cfg.docs_root))
        try:
            digest = extract.sha256_file(path)
            existing = _existing_sha(conn, rel_path)

            if existing and existing[1] == digest and not force:
                report.skipped += 1
                emit("skip", rel_path)
                continue

            emit("start", rel_path)
            doc = extract.extract(path, cfg.docs_root)

            ocr_count = 0
            if not skip_ocr:
                scanned_pages = [
                    p for p in doc.pages if ocr.needs_ocr(p, cfg.ocr.min_chars_per_page)
                ]
                if scanned_pages and doc.kind == "pdf":
                    if ocr_llm is None:
                        ocr_llm = build_ocr_llm(cfg)
                    emit("ocr", f"{rel_path}: {len(scanned_pages)} page(s) need OCR")
                    ocr_count = ocr.apply_ocr(
                        doc,
                        ocr_llm,
                        cache_dir=cfg.ocr_cache_dir,
                        min_chars=cfg.ocr.min_chars_per_page,
                        long_edge=cfg.ocr.render_long_edge,
                        # rel_path bound as a default: the callback fires from
                        # OCR worker threads, so it must not close over the
                        # loop variable.
                        progress=lambda page_no, _total, name=rel_path: emit(
                            "ocr-page", f"{name}: page {page_no}"
                        ),
                    )

            if existing:
                db.delete_document(conn, existing[0])
                report.updated += 1
            else:
                report.added += 1

            doc_id = _insert_document(conn, doc, ocr_count)
            chunked = _index_chunks(conn, doc_id, doc, cfg)
            if not chunked:
                report.empty.append(rel_path)
                emit("empty", f"{rel_path}: produced no searchable text")
            pending_embeddings.extend(chunked)

            report.pages += len(doc.pages)
            report.ocr_pages += ocr_count
            conn.commit()
            emit("done", rel_path)

        except Exception as exc:  # one bad file must not abort the run
            conn.rollback()
            report.failed.append((rel_path, f"{type(exc).__name__}: {exc}"))
            emit("error", f"{rel_path}: {exc}")

    # Embed everything new in one pass so batches are full.
    if pending_embeddings:
        emit("embed", f"embedding {len(pending_embeddings)} chunks")
        chunk_ids = [chunk_id for chunk_id, _ in pending_embeddings]
        texts = [text for _, text in pending_embeddings]
        matrix = embedder.embed(
            texts,
            progress=lambda done, total: emit("embed-progress", f"{done}/{total}"),
        )
        store_embeddings(conn, chunk_ids, matrix)
        conn.commit()
        report.chunks = len(chunk_ids)
        report.embed_cost = estimate_cost(cfg.embeddings.model, embedder.usage)

    if ocr_llm:
        report.ocr_cost = ocr_llm.cost

    db.set_meta(conn, "last_ingest", datetime.now(UTC).isoformat(timespec="seconds"))
    db.set_meta(conn, "embed_model", cfg.embeddings.model)
    conn.commit()
    conn.close()
    return report


def prune(cfg: Config) -> list[str]:
    """Drop indexed documents whose source file no longer exists."""
    conn = db.connect(cfg.db_path)
    removed: list[str] = []
    for row in conn.execute("SELECT id, abs_path, rel_path FROM documents").fetchall():
        if not Path(row["abs_path"]).exists():
            db.delete_document(conn, row["id"])
            removed.append(row["rel_path"])
    conn.commit()
    conn.close()
    return removed
