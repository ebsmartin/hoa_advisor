"""Embedding generation and the local vector store.

Vectors are produced by an API call and then stored locally as float32 blobs
in the same SQLite file as everything else. Retrieval is an exact cosine scan
over a numpy matrix — at a few thousand chunks that is sub-millisecond, and
unlike an approximate index it cannot silently drop the one clause that
answers the question.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from . import secrets
from .llm import Usage


class Embedder:
    def __init__(self, model: str, dim: int, batch_size: int = 64):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.usage = Usage()
        self._client = None

    def _get_client(self):
        if self._client is None:
            key = secrets.get_api_key("openai")
            if not key:
                raise RuntimeError(secrets.key_status("openai")[1])
            from openai import OpenAI

            self._client = OpenAI(api_key=key)
        return self._client

    def embed(self, texts: list[str], progress=None) -> np.ndarray:
        """Embed ``texts``, returning an L2-normalised (n, dim) float32 array."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # The API rejects empty strings; a blank chunk should never reach
            # here, but a single one would fail the whole batch.
            batch = [text if text.strip() else "(empty)" for text in batch]
            response = client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
            if response.usage:
                self.usage += Usage(response.usage.prompt_tokens or 0, 0)
            if progress:
                progress(min(start + len(batch), len(texts)), len(texts))

        matrix = np.asarray(vectors, dtype=np.float32)
        return normalize(matrix)


def normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so cosine similarity is a plain dot product."""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def store(conn: sqlite3.Connection, chunk_ids: list[int], matrix: np.ndarray) -> None:
    conn.executemany(
        "INSERT INTO embeddings(chunk_id, dim, vec) VALUES (?, ?, ?) "
        "ON CONFLICT(chunk_id) DO UPDATE SET dim = excluded.dim, vec = excluded.vec",
        [
            (chunk_id, matrix.shape[1], matrix[i].tobytes())
            for i, chunk_id in enumerate(chunk_ids)
        ],
    )


def load_matrix(conn: sqlite3.Connection) -> tuple[list[int], np.ndarray]:
    """Load every stored vector as ``(chunk_ids, matrix)``."""
    rows = conn.execute("SELECT chunk_id, dim, vec FROM embeddings ORDER BY chunk_id").fetchall()
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)

    dim = rows[0]["dim"]
    chunk_ids = [row["chunk_id"] for row in rows]
    matrix = np.empty((len(rows), dim), dtype=np.float32)
    for i, row in enumerate(rows):
        matrix[i] = np.frombuffer(row["vec"], dtype=np.float32, count=dim)
    return chunk_ids, matrix
