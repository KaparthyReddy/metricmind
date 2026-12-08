"""Wiring: build the store, embedder and index from the settings."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings, get_settings
from ..logging import get_logger
from .embeddings import Embedder, get_embedder
from .index import DocumentIndex
from .ingest import IngestReport, Ingestor
from .stores import LocalStore, PgVectorStore

log = get_logger("metricmind.retrieval")


def open_store(settings: Settings, embedder: Embedder):
    if settings.vector_backend == "pgvector":
        return PgVectorStore(settings.pg_dsn, dim=embedder.dim)
    return LocalStore(settings.index_dir)


def build_index(settings: Settings | None = None, *, embedder: Embedder | None = None, store=None) -> DocumentIndex:
    s = settings or get_settings()
    emb = embedder or get_embedder(s)
    return DocumentIndex(store if store is not None else open_store(s, emb), emb)


def ingest_default(settings: Settings | None = None, *, rebuild: bool = False,
                   directory: str | Path | None = None) -> IngestReport:
    s = settings or get_settings()
    emb = get_embedder(s)
    store = open_store(s, emb)
    if rebuild:
        store.clear()
    return Ingestor(store, emb).ingest_directory(directory or s.docs_dir)


def open_index_if_exists(settings: Settings | None = None) -> DocumentIndex | None:
    s = settings or get_settings()
    if s.vector_backend == "local" and not (s.index_dir / "manifest.json").exists():
        return None
    try:
        return build_index(s)
    except Exception as e:  # noqa: BLE001 - a missing or incompatible index means "no documents", with a log line
        log.warning("document index unavailable: %s", e)
        return None
