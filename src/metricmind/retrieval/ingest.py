"""Ingestion: parse, chunk, embed, store. Incremental (unchanged documents are skipped), prunes
documents whose file is gone, rebuilds everything when the embedder changes."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import CatalogError
from ..logging import get_logger
from .chunking import chunk_document, parse_document
from .models import DocRecord
from .sanitize import sanitize_text

log = get_logger("metricmind.ingest")


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    flagged: dict[str, int] = field(default_factory=dict)      # doc id -> suspicious chunks
    chunks: int = 0                                            # chunks in the store afterwards
    rebuilt: bool = False


class Ingestor:
    def __init__(self, store, embedder, *, max_chars: int = 900, overlap: int = 150, batch: int = 32) -> None:
        self.store, self.embedder = store, embedder
        self.max_chars, self.overlap, self.batch = max_chars, overlap, batch

    def _hash(self, text: str) -> str:
        h = hashlib.sha256()
        h.update(f"{self.embedder.name}|{self.max_chars}|{self.overlap}|".encode())
        h.update(text.encode("utf-8"))
        return h.hexdigest()

    def _prepare_store(self) -> bool:
        meta = self.store.meta()
        rebuilt = False
        if self.store.documents() and (meta.get("embedder") != self.embedder.name or meta.get("dim") != self.embedder.dim):
            log.info("the embedder changed (%s -> %s): rebuilding the index", meta.get("embedder"), self.embedder.name)
            self.store.clear()
            rebuilt = True
        self.store.set_meta(self.embedder.name, self.embedder.dim)
        return rebuilt

    def _embed(self, texts: list[str]) -> np.ndarray:
        parts = [self.embedder.embed(texts[i:i + self.batch]) for i in range(0, len(texts), self.batch)]
        return np.vstack(parts) if parts else np.zeros((0, self.embedder.dim), dtype=np.float32)

    def ingest_directory(self, directory: str | Path, *, prune: bool = True) -> IngestReport:
        root = Path(directory)
        if not root.is_dir():
            raise CatalogError(f"document directory not found: {root}")

        found: dict[str, tuple] = {}
        for f in sorted(root.rglob("*.md")):
            rel = str(f.relative_to(root))
            text = f.read_text(encoding="utf-8")
            doc = parse_document(text, source=rel)
            if doc.id in found:
                raise CatalogError(f"duplicate document id '{doc.id}' in {found[doc.id][1].source} and {rel}")
            found[doc.id] = (text, doc)

        report = IngestReport(rebuilt=self._prepare_store())
        existing = self.store.documents()

        for doc_id, (text, doc) in found.items():
            digest = self._hash(text)
            old = existing.get(doc_id)
            if old is not None and old.hash == digest and not report.rebuilt:
                report.unchanged.append(doc_id)
                continue
            chunks = chunk_document(doc, max_chars=self.max_chars, overlap=self.overlap)
            flagged = sum(1 for c in chunks if sanitize_text(c.text).suspicious)
            record = DocRecord(doc_id=doc.id, hash=digest, title=doc.title, classification=doc.classification,
                               trust=doc.trust, source=doc.source, date=doc.date, tags=list(doc.tags),
                               n_chunks=len(chunks), flagged=flagged)
            self.store.upsert_document(record, chunks, self._embed([c.embed_text() for c in chunks]))
            (report.updated if old is not None and not report.rebuilt else report.added).append(doc_id)
            if flagged:
                report.flagged[doc_id] = flagged
                log.warning("document '%s' has %d chunk(s) with instruction-like content", doc_id, flagged)

        if prune:
            for doc_id in list(existing):
                if doc_id not in found:
                    self.store.delete_document(doc_id)
                    report.removed.append(doc_id)

        for doc_id, rec in self.store.documents().items():          # flags of untouched documents stay visible
            if rec.flagged and doc_id not in report.flagged:
                report.flagged[doc_id] = rec.flagged
        self.store.save()
        report.chunks = self.store.count()
        return report
