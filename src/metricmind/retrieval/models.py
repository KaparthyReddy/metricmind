"""Data model of the document index."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DOC_CLASSES = ("public", "internal", "restricted")
TRUST_LEVELS = ("internal", "external")


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    body: str
    classification: str = "internal"
    trust: str = "internal"            # "external" = content written outside the company (vendors, web, email)
    owner: str = ""
    date: str | None = None
    tags: tuple[str, ...] = ()
    source: str = ""


@dataclass
class Chunk:
    id: str                            # "<doc id>#<index>"
    doc_id: str
    idx: int
    title: str
    heading: str
    text: str
    classification: str
    trust: str
    tags: list[str] = field(default_factory=list)
    date: str | None = None
    source: str = ""

    def header(self) -> str:
        return f"{self.title} | {self.heading}" if self.heading else self.title

    def embed_text(self) -> str:
        """What gets embedded: the chunk together with its context (contextual chunk headers)."""
        return f"{self.header()}\n{self.text}"

    def index_text(self) -> str:
        return f"{self.header()} {' '.join(self.tags)}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)


@dataclass
class DocRecord:
    doc_id: str
    hash: str
    title: str
    classification: str
    trust: str
    source: str
    date: str | None
    tags: list[str]
    n_chunks: int
    flagged: int = 0                   # chunks the sanitizer found suspicious at ingestion

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchHit:
    chunk: Chunk                       # text is already sanitized
    score: float                       # fused (reciprocal rank) score
    dense_score: float | None = None   # cosine similarity
    bm25_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    suspicious: bool = False
    findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        c = self.chunk
        return {
            "chunk_id": c.id, "doc_id": c.doc_id, "title": c.title, "heading": c.heading,
            "classification": c.classification, "trust": c.trust, "date": c.date, "text": c.text,
            "score": round(self.score, 6),
            "dense_score": None if self.dense_score is None else round(self.dense_score, 4),
            "bm25_score": None if self.bm25_score is None else round(self.bm25_score, 4),
            "dense_rank": self.dense_rank, "sparse_rank": self.sparse_rank,
            "suspicious": self.suspicious, "findings": self.findings,
        }
