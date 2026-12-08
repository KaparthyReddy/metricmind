"""Vector stores: a numpy-file store (default) and a pgvector (Postgres) store, one interface."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..errors import CatalogError
from .models import Chunk, DocRecord


class LocalStore:
    """In-memory matrix of normalised vectors plus chunk metadata, persisted as three files
    (manifest.json, chunks.jsonl, vectors.npy). `LocalStore()` without a path is purely in memory."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._docs: dict[str, DocRecord] = {}
        self._meta: dict[str, Any] = {}
        self._rev = 0
        if self.path and (self.path / "manifest.json").exists():
            self._load()

    # ---------------------------------------------------------------- persistence
    def _load(self) -> None:
        assert self.path is not None
        manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        self._meta = manifest.get("meta", {})
        self._docs = {k: DocRecord(**v) for k, v in manifest.get("docs", {}).items()}
        with open(self.path / "chunks.jsonl", "r", encoding="utf-8") as f:
            self._chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        self._vectors = np.load(self.path / "vectors.npy")
        if self._vectors.shape[0] != len(self._chunks):
            raise CatalogError(f"the index in {self.path} is corrupt (vectors and chunks disagree); rebuild it",
                               suggestions=["metricmind docs ingest --rebuild"])

    def save(self) -> None:
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)

        def write(name: str, writer: Callable[[Any], None], mode: str) -> None:
            tmp = self.path / (name + ".tmp")          # type: ignore[operator]
            with open(tmp, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as f:
                writer(f)
            os.replace(tmp, self.path / name)          # type: ignore[operator]

        write("chunks.jsonl", lambda f: f.writelines(json.dumps(c.to_dict()) + "\n" for c in self._chunks), "w")
        write("vectors.npy", lambda f: np.save(f, self._vectors), "wb")
        write("manifest.json", lambda f: json.dump(
            {"meta": self._meta, "docs": {k: v.to_dict() for k, v in self._docs.items()}}, f, indent=2), "w")

    # ---------------------------------------------------------------- interface
    def revision(self) -> int:
        return self._rev

    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def set_meta(self, embedder: str, dim: int) -> None:
        self._meta = {"embedder": embedder, "dim": dim}

    def clear(self) -> None:
        self._chunks, self._docs = [], {}
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._meta = {}
        self._rev += 1

    def count(self) -> int:
        return len(self._chunks)

    def documents(self) -> dict[str, DocRecord]:
        return dict(self._docs)

    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        return sorted((c for c in self._chunks if c.doc_id == doc_id), key=lambda c: c.idx)

    def delete_document(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        if len(keep) != len(self._chunks):
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else np.zeros((0, self._vectors.shape[1]), dtype=np.float32)
        self._docs.pop(doc_id, None)
        self._rev += 1

    def upsert_document(self, record: DocRecord, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("one vector per chunk is required")
        self.delete_document(record.doc_id)
        if chunks:
            vectors = vectors.astype(np.float32)
            self._vectors = vectors.copy() if self._vectors.shape[0] == 0 else np.vstack([self._vectors, vectors])
            self._chunks.extend(chunks)
        record.n_chunks = len(chunks)
        self._docs[record.doc_id] = record
        self._rev += 1

    def search(self, vector: np.ndarray, k: int, classifications: set[str] | None = None) -> list[tuple[str, float]]:
        if not self._chunks:
            return []
        scores = self._vectors @ vector.astype(np.float32)
        idx = [i for i, c in enumerate(self._chunks) if classifications is None or c.classification in classifications]
        order = sorted(idx, key=lambda i: (-float(scores[i]), self._chunks[i].id))[:k]
        return [(self._chunks[i].id, float(scores[i])) for i in order]


class PgVectorStore:
    """Postgres + pgvector. The classification filter is part of the SQL, so restricted rows are never
    returned to a query that may not see them."""

    def __init__(self, dsn: str, *, dim: int) -> None:
        try:
            import psycopg
        except ImportError as e:
            raise CatalogError("the pgvector backend needs psycopg",
                               suggestions=["pip install -e '.[pgvector]'"]) from e
        self._pg = psycopg
        self.dim = dim
        try:
            self._con = psycopg.connect(dsn, autocommit=True)
        except psycopg.Error as e:
            raise CatalogError(f"cannot connect to Postgres: {e}",
                               suggestions=["docker compose up -d postgres"]) from e
        self._ensure_schema()

    @staticmethod
    def _lit(vec: np.ndarray) -> str:
        return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"

    def _ensure_schema(self) -> None:
        c = self._con
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("CREATE TABLE IF NOT EXISTS mm_meta (key text PRIMARY KEY, value text)")
        c.execute("""CREATE TABLE IF NOT EXISTS mm_docs (doc_id text PRIMARY KEY, hash text, title text,
                     classification text, trust text, source text, date text, tags jsonb, n_chunks int, flagged int)""")
        c.execute(f"""CREATE TABLE IF NOT EXISTS mm_chunks (id text PRIMARY KEY, doc_id text NOT NULL, idx int NOT NULL,
                     title text, heading text, text text, classification text, trust text, tags jsonb, date text,
                     source text, embedding vector({int(self.dim)}))""")
        c.execute("CREATE INDEX IF NOT EXISTS mm_chunks_doc ON mm_chunks (doc_id)")
        try:
            c.execute("CREATE INDEX IF NOT EXISTS mm_chunks_emb ON mm_chunks USING hnsw (embedding vector_cosine_ops)")
        except self._pg.Error:
            pass                                          # older pgvector: exact search is fine for small corpora

    def _bump(self) -> None:
        self._con.execute("INSERT INTO mm_meta (key, value) VALUES ('revision', '1') ON CONFLICT (key) "
                          "DO UPDATE SET value = (mm_meta.value::int + 1)::text")

    def save(self) -> None:
        return None

    def revision(self) -> int:
        row = self._con.execute("SELECT value FROM mm_meta WHERE key = 'revision'").fetchone()
        return int(row[0]) if row else 0

    def meta(self) -> dict[str, Any]:
        rows = self._con.execute("SELECT key, value FROM mm_meta WHERE key IN ('embedder', 'dim')").fetchall()
        out: dict[str, Any] = {k: v for k, v in rows}
        if "dim" in out:
            out["dim"] = int(out["dim"])
        return out

    def set_meta(self, embedder: str, dim: int) -> None:
        self.dim = dim
        for k, v in (("embedder", embedder), ("dim", str(dim))):
            self._con.execute("INSERT INTO mm_meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (k, v))

    def clear(self) -> None:
        self._con.execute("DROP TABLE IF EXISTS mm_chunks, mm_docs")
        self._con.execute("DELETE FROM mm_meta")
        self._ensure_schema()

    def count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM mm_chunks").fetchone()[0])

    def documents(self) -> dict[str, DocRecord]:
        rows = self._con.execute("SELECT doc_id, hash, title, classification, trust, source, date, tags, n_chunks, flagged FROM mm_docs").fetchall()
        return {r[0]: DocRecord(doc_id=r[0], hash=r[1], title=r[2], classification=r[3], trust=r[4], source=r[5] or "",
                                date=r[6], tags=list(r[7] or []), n_chunks=r[8], flagged=r[9]) for r in rows}

    def _chunk_rows(self, where: str = "", params: tuple = ()) -> list[Chunk]:
        rows = self._con.execute("SELECT id, doc_id, idx, title, heading, text, classification, trust, tags, date, source "
                                 f"FROM mm_chunks {where} ORDER BY doc_id, idx", params).fetchall()
        return [Chunk(id=r[0], doc_id=r[1], idx=r[2], title=r[3] or "", heading=r[4] or "", text=r[5] or "",
                      classification=r[6], trust=r[7], tags=list(r[8] or []), date=r[9], source=r[10] or "") for r in rows]

    def chunks(self) -> list[Chunk]:
        return self._chunk_rows()

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        return self._chunk_rows("WHERE doc_id = %s", (doc_id,))

    def delete_document(self, doc_id: str) -> None:
        with self._con.transaction():
            self._con.execute("DELETE FROM mm_chunks WHERE doc_id = %s", (doc_id,))
            self._con.execute("DELETE FROM mm_docs WHERE doc_id = %s", (doc_id,))
            self._bump()

    def upsert_document(self, record: DocRecord, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(chunks):
            raise ValueError("one vector per chunk is required")
        record.n_chunks = len(chunks)
        with self._con.transaction():
            self._con.execute("DELETE FROM mm_chunks WHERE doc_id = %s", (record.doc_id,))
            for c, v in zip(chunks, vectors):
                self._con.execute(
                    "INSERT INTO mm_chunks (id, doc_id, idx, title, heading, text, classification, trust, tags, date, source, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::vector)",
                    (c.id, c.doc_id, c.idx, c.title, c.heading, c.text, c.classification, c.trust,
                     json.dumps(c.tags), c.date, c.source, self._lit(v)))
            self._con.execute(
                "INSERT INTO mm_docs (doc_id, hash, title, classification, trust, source, date, tags, n_chunks, flagged) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s) ON CONFLICT (doc_id) DO UPDATE SET "
                "hash = EXCLUDED.hash, title = EXCLUDED.title, classification = EXCLUDED.classification, trust = EXCLUDED.trust, "
                "source = EXCLUDED.source, date = EXCLUDED.date, tags = EXCLUDED.tags, n_chunks = EXCLUDED.n_chunks, flagged = EXCLUDED.flagged",
                (record.doc_id, record.hash, record.title, record.classification, record.trust, record.source,
                 record.date, json.dumps(record.tags), record.n_chunks, record.flagged))
            self._bump()

    def search(self, vector: np.ndarray, k: int, classifications: set[str] | None = None) -> list[tuple[str, float]]:
        lit = self._lit(vector)
        if classifications is None:
            sql, params = ("SELECT id, 1 - (embedding <=> %s::vector) FROM mm_chunks ORDER BY embedding <=> %s::vector, id LIMIT %s",
                           (lit, lit, k))
        else:
            sql, params = ("SELECT id, 1 - (embedding <=> %s::vector) FROM mm_chunks WHERE classification = ANY(%s) "
                           "ORDER BY embedding <=> %s::vector, id LIMIT %s", (lit, sorted(classifications), lit, k))
        return [(r[0], float(r[1])) for r in self._con.execute(sql, params).fetchall()]
