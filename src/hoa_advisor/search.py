"""Hybrid retrieval: BM25 keyword search fused with dense vector search.

Neither arm alone is enough for this corpus. Questions phrased in everyday
language ("can I park my RV out front?") need the dense arm to reach text
that says "recreational vehicle" and "on-street parking". Questions naming an
exact token — a section number, a dollar amount, a vendor, a date — need BM25,
because an embedding of a whole paragraph washes out a single rare term.

The two ranked lists are combined with Reciprocal Rank Fusion, which needs no
score calibration between arms and degrades gracefully when one of them
returns nothing useful.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from . import db
from .config import Config
from .embeddings import Embedder, load_matrix
from .llm import LLM

RRF_K = 60

# Words that only add noise to a keyword query over legal prose.
_STOPWORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "have", "how", "i", "if", "in", "is", "it", "its", "may", "me",
    "my", "of", "on", "or", "our", "that", "the", "their", "there", "this", "to",
    "was", "we", "what", "when", "where", "which", "who", "will", "with", "you",
    "your",
}


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    rel_path: str
    abs_path: str
    title: str
    doc_type: str
    category: str
    doc_year: int | None
    doc_date: str | None
    authority: int
    page_start: int
    page_end: int
    heading: str
    text: str
    has_ocr: bool
    kind: str
    score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    neighbor: bool = False

    @property
    def page_label(self) -> str:
        if self.kind == "docx":
            suffix = "" if self.page_start == self.page_end else f"–{self.page_end}"
            return f"part {self.page_start}{suffix} (approx.)"
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}–{self.page_end}"

    @property
    def citation(self) -> str:
        year = f", {self.doc_year}" if self.doc_year else ""
        return f"{self.title}{year} · {self.page_label}"


_CHUNK_SELECT = """
SELECT c.id AS chunk_id, c.doc_id, c.page_start, c.page_end, c.heading, c.text,
       c.has_ocr, c.ordinal,
       d.rel_path, d.abs_path, d.title, d.category, d.doc_year, d.doc_date,
       d.authority, d.kind
FROM chunks c JOIN documents d ON d.id = c.doc_id
"""


def _row_to_hit(conn: sqlite3.Connection, row: sqlite3.Row) -> Hit:
    doc_type = db.get_meta(conn, f"doctype:{row['doc_id']}") or "Document"
    return Hit(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        rel_path=row["rel_path"],
        abs_path=row["abs_path"],
        title=row["title"],
        doc_type=doc_type,
        category=row["category"],
        doc_year=row["doc_year"],
        doc_date=row["doc_date"],
        authority=row["authority"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        heading=row["heading"] or "",
        text=row["text"],
        has_ocr=bool(row["has_ocr"]),
        kind=row["kind"],
    )


def build_fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    Every token is quoted, which both neutralises FTS operator characters and
    stops a stray hyphen or quote in the user's question from raising a
    syntax error mid-query.
    """
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'&.-]*", text.lower())
    keep = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    if not keep:
        keep = tokens
    if not keep:
        return ""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(keep))


def bm25_search(conn: sqlite3.Connection, query: str, limit: int) -> list[tuple[int, float]]:
    """Keyword arm. Returns ``(chunk_id, bm25 score)``, best first."""
    match = build_fts_query(query)
    if not match:
        return []
    try:
        rows = conn.execute(
            """
            SELECT m.chunk_id AS chunk_id,
                   bm25(chunks_fts, 3.0, 2.0, 1.0) AS score
            FROM chunks_fts
            JOIN fts_map m ON m.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(row["chunk_id"], row["score"]) for row in rows]


def dense_search(
    chunk_ids: list[int],
    matrix: np.ndarray,
    query_vec: np.ndarray,
    limit: int,
) -> list[tuple[int, float]]:
    """Vector arm. Exact cosine over the whole corpus."""
    if matrix.size == 0 or not chunk_ids:
        return []
    scores = matrix @ query_vec
    limit = min(limit, len(chunk_ids))
    top = np.argpartition(-scores, limit - 1)[:limit]
    top = top[np.argsort(-scores[top])]
    return [(chunk_ids[i], float(scores[i])) for i in top]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    weights: list[float] | None = None,
) -> dict[int, float]:
    """Fuse ranked lists by reciprocal rank, ignoring raw score scales."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[int, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, (chunk_id, _score) in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (RRF_K + rank)
    return fused


EXPANSION_SYSTEM = """You rewrite a homeowner's question into search queries for a \
keyword-and-vector search over one HOA's governing documents (declaration/CC&Rs, bylaws, \
rules and regulations, board policies, meeting minutes, budgets, insurance, contracts).

Return 4 to 6 lines, one query per line, nothing else. No numbering, no commentary.

Line 1: the user's question, lightly normalised.
Remaining lines: alternate phrasings that use the formal or legal vocabulary the documents \
would actually use, and the specific nouns a drafter would have written. Example: for "can I \
put up a flag?", include terms like "flagpole", "flag display", "exterior alteration", \
"architectural review". Include likely section or document names where obvious."""


def expand_query(llm: LLM, question: str) -> list[str]:
    """Ask the model for alternate phrasings, to lift keyword recall.

    This is the single biggest recall win on plain-English questions: the
    documents say "recreational vehicle" and the homeowner says "camper".
    Failure here is non-fatal — retrieval falls back to the raw question.
    """
    try:
        # Low effort, generous budget. Rewriting a question is not a reasoning
        # task, and at the chat model's effort the thinking tokens consume the
        # whole allowance and the call returns an empty string.
        raw = llm.complete(EXPANSION_SYSTEM, question, max_tokens=2000, effort="low")
    except Exception:
        return [question]
    lines = [line.strip(" -•\t") for line in raw.splitlines() if line.strip()]
    queries = [line for line in lines if len(line) > 2][:6]
    if question not in queries:
        queries.insert(0, question)
    return queries or [question]


class Retriever:
    """Loads the index once and answers repeated queries against it.

    One instance is shared for the life of the server, but a SQLite
    connection may only be used on the thread that opened it, and the web
    layer runs each streaming request on a different worker thread. So the
    expensive, immutable part — the embedding matrix — is shared, while the
    connection is thread-local and opened on first use per thread.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.embedder = Embedder(cfg.embeddings.model, cfg.embeddings.dim)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self.chunk_ids, self.matrix = load_matrix(self.conn)

    @property
    def conn(self) -> sqlite3.Connection:
        """This thread's connection, opened on first use."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = db.connect(self.cfg.db_path)
            self._local.conn = conn
            with self._lock:
                self._connections.append(conn)
        return conn

    def close(self) -> None:
        """Close every connection this retriever opened, on any thread.

        Closing another thread's connection is permitted; only *using* one is
        restricted. Without this, replacing the retriever on reload would leak
        a file handle per worker thread.
        """
        with self._lock:
            connections, self._connections = self._connections, []
        for conn in connections:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    @property
    def is_empty(self) -> bool:
        return not self.chunk_ids

    def _hydrate(self, chunk_ids: list[int]) -> dict[int, Hit]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" * len(chunk_ids))
        rows = self.conn.execute(
            f"{_CHUNK_SELECT} WHERE c.id IN ({placeholders})", chunk_ids
        ).fetchall()
        return {row["chunk_id"]: _row_to_hit(self.conn, row) for row in rows}

    def _neighbors(self, hits: list[Hit], window: int) -> list[Hit]:
        """Pull the chunks adjacent to each hit, for continuity of a clause."""
        if window <= 0 or not hits:
            return []
        wanted: set[tuple[int, int]] = set()
        rows = self.conn.execute(
            f"SELECT c.id AS chunk_id, c.doc_id, c.ordinal FROM chunks c "
            f"WHERE c.id IN ({','.join('?' * len(hits))})",
            [h.chunk_id for h in hits],
        ).fetchall()
        for row in rows:
            for offset in range(-window, window + 1):
                if offset:
                    wanted.add((row["doc_id"], row["ordinal"] + offset))
        if not wanted:
            return []

        clauses = " OR ".join("(c.doc_id = ? AND c.ordinal = ?)" for _ in wanted)
        params = [value for pair in wanted for value in pair]
        rows = self.conn.execute(f"{_CHUNK_SELECT} WHERE {clauses}", params).fetchall()

        have = {h.chunk_id for h in hits}
        neighbors = []
        for row in rows:
            if row["chunk_id"] in have:
                continue
            hit = _row_to_hit(self.conn, row)
            hit.neighbor = True
            neighbors.append(hit)
        return neighbors

    def search(
        self,
        question: str,
        *,
        expansion_llm: LLM | None = None,
        top_k: int | None = None,
    ) -> tuple[list[Hit], list[str]]:
        """Retrieve for ``question``. Returns ``(hits, queries actually run)``."""
        cfg = self.cfg.retrieval
        top_k = top_k or cfg.top_k

        queries = [question]
        if expansion_llm and cfg.query_expansion:
            queries = expand_query(expansion_llm, question)

        # Keyword arm: every query variant, so rare terms in any phrasing count.
        bm25_lists = [bm25_search(self.conn, q, cfg.candidates) for q in queries]

        # Vector arm: embed all variants in one call, keep the best score per
        # chunk across them rather than fusing near-duplicate rankings.
        dense_list: list[tuple[int, float]] = []
        if self.chunk_ids:
            vectors = self.embedder.embed(queries)
            best: dict[int, float] = {}
            for vector in vectors:
                for chunk_id, score in dense_search(
                    self.chunk_ids, self.matrix, vector, cfg.candidates
                ):
                    if score > best.get(chunk_id, -2.0):
                        best[chunk_id] = score
            dense_list = sorted(best.items(), key=lambda kv: -kv[1])[: cfg.candidates]

        lists = [lst for lst in bm25_lists if lst]
        weights = [1.0] * len(lists)
        if dense_list:
            lists.append(dense_list)
            # The dense arm carries more weight than any single keyword
            # phrasing, since the phrasings are variations on one intent.
            weights.append(float(max(1, len(bm25_lists))))

        if not lists:
            return [], queries

        fused = reciprocal_rank_fusion(lists, weights)
        ordered = sorted(fused.items(), key=lambda kv: -kv[1])[: top_k * 2]
        hydrated = self._hydrate([chunk_id for chunk_id, _ in ordered])

        hits: list[Hit] = []
        bm25_ranked = {cid: i for i, (cid, _) in enumerate(bm25_lists[0] if bm25_lists else [], 1)}
        dense_ranked = {cid: i for i, (cid, _) in enumerate(dense_list, 1)}
        for chunk_id, score in ordered:
            hit = hydrated.get(chunk_id)
            if not hit:
                continue
            hit.score = score
            hit.bm25_rank = bm25_ranked.get(chunk_id)
            hit.dense_rank = dense_ranked.get(chunk_id)
            hits.append(hit)

        # A governing document outranks a policy, which outranks minutes; a
        # newer document outranks an older one. Applied as a gentle tiebreak
        # so relevance still dominates.
        hits.sort(
            key=lambda h: (-h.score, -h.authority / 1000.0, -(h.doc_year or 0) / 10000.0)
        )
        hits = hits[:top_k]

        hits.extend(self._neighbors(hits, cfg.neighbor_window))
        return hits, queries
