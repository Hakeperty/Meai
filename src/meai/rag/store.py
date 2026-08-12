"""sqlite-vec vector store.

One file on disk, no server, no daemon to keep alive. Chunk text and its
citation metadata live in the same database as the vectors, so producing
"(budget.xlsx, blad Kostnader)" alongside an answer is a join, not a second
lookup that can drift out of sync.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SCHEMA_VERSION = 1


@dataclass
class Hit:
    rowid: int
    doc: str
    source: str
    kind: str
    locator: str
    page: int | None
    text: str
    distance: float

    def citation(self) -> str:
        return f"{self.doc} ({self.locator})" if self.locator else self.doc


class VectorStore:
    def __init__(self, path: Path, dim: int) -> None:
        self.path = Path(path)
        self.dim = dim
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        self._load_extension()
        self._create_schema()

    def _load_extension(self) -> None:
        import sqlite_vec

        try:
            self.db.enable_load_extension(True)
        except AttributeError as exc:  # pragma: no cover - platform build issue
            raise RuntimeError(
                "This Python's sqlite3 was built without extension loading, so "
                "sqlite-vec cannot be used. Use the project's own venv "
                "(scripts/setup.ps1), which installs a compatible interpreter."
            ) from exc
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)

    def _create_schema(self) -> None:
        self.db.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id       INTEGER PRIMARY KEY,
                doc      TEXT NOT NULL,
                source   TEXT NOT NULL,
                kind     TEXT NOT NULL,
                locator  TEXT NOT NULL DEFAULT '',
                page     INTEGER,
                ordinal  INTEGER NOT NULL DEFAULT 0,
                text     TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc);
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                embedding float[{self.dim}] distance_metric=cosine
            );
            """
        )
        self.db.commit()

    # -- writing ----------------------------------------------------------
    def reset(self) -> None:
        """Rebuild from scratch. Indexing is cheap; stale chunks are not."""
        self.db.executescript(
            "DELETE FROM chunks; DELETE FROM vec_chunks; DELETE FROM meta;"
        )
        self.db.commit()

    def set_meta(self, **values: object) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [(k, json.dumps(v)) for k, v in values.items()],
        )
        self.db.commit()

    def get_meta(self, key: str, default: object = None) -> object:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def add(self, records: Sequence[dict], embeddings: np.ndarray) -> int:
        import sqlite_vec

        if len(records) != len(embeddings):
            raise ValueError(
                f"{len(records)} records but {len(embeddings)} embeddings — refusing "
                "to write a misaligned index"
            )
        if len(records) and embeddings.shape[1] != self.dim:
            raise ValueError(
                f"embedding dim {embeddings.shape[1]} != store dim {self.dim}. "
                "The embedding model changed; delete the index and rebuild."
            )
        cursor = self.db.cursor()
        for record, vector in zip(records, embeddings):
            cursor.execute(
                "INSERT INTO chunks(doc, source, kind, locator, page, ordinal, text) "
                "VALUES (:doc, :source, :kind, :locator, :page, :ordinal, :text)",
                record,
            )
            rowid = cursor.lastrowid
            cursor.execute(
                "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                (rowid, sqlite_vec.serialize_float32(np.asarray(vector, dtype=np.float32))),
            )
        self.db.commit()
        return len(records)

    # -- reading ----------------------------------------------------------
    def count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])

    def documents(self) -> list[str]:
        rows = self.db.execute("SELECT DISTINCT doc FROM chunks ORDER BY doc").fetchall()
        return [r["doc"] for r in rows]

    def search(self, query_vector: np.ndarray, k: int = 6) -> list[Hit]:
        import sqlite_vec

        rows = self.db.execute(
            """
            SELECT c.id, c.doc, c.source, c.kind, c.locator, c.page, c.text, v.distance
            FROM vec_chunks v
            JOIN chunks c ON c.id = v.rowid
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance
            """,
            (sqlite_vec.serialize_float32(np.asarray(query_vector, dtype=np.float32)), k),
        ).fetchall()
        return [
            Hit(
                rowid=r["id"], doc=r["doc"], source=r["source"], kind=r["kind"],
                locator=r["locator"], page=r["page"], text=r["text"],
                distance=float(r["distance"]),
            )
            for r in rows
        ]

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_store(path: Path, dim: int) -> VectorStore:
    return VectorStore(path, dim)
