"""The document index: hybrid retrieval with access control applied BEFORE ranking.

Dense candidates come from the vector store (filtered by classification there), sparse candidates from a
BM25 index built ONLY from the chunks the caller may see, and the two rankings are fused with reciprocal
rank fusion. Because the BM25 statistics (document frequencies, average length) never include documents
the caller cannot read, scores cannot reveal whether such documents exist."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Iterable

from ..errors import AccessDenied, CatalogError
from .bm25 import BM25Index
from .models import DOC_CLASSES, Chunk, SearchHit
from .sanitize import sanitize_text

RRF_K = 60


def rrf_fuse(rankings: list[list[str]], weights: list[float] | None = None, k: int = RRF_K) -> dict[str, float]:
    """Reciprocal rank fusion: score(d) = sum over rankings of weight / (k + rank)."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return scores


class DocumentIndex:
    def __init__(self, store, embedder, *, candidates: int = 30, dense_weight: float = 1.0,
                 sparse_weight: float = 1.0) -> None:
        built_with = store.meta().get("embedder")
        if built_with and built_with != embedder.name:
            raise CatalogError(f"the index was built with '{built_with}' but '{embedder.name}' is configured",
                               suggestions=["metricmind docs ingest --rebuild"])
        self.store, self.embedder = store, embedder
        self.candidates, self.dense_weight, self.sparse_weight = candidates, dense_weight, sparse_weight
        self._rev: int | None = None
        self._chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._bm25: dict[frozenset[str], BM25Index] = {}

    # ------------------------------------------------------------------ caches
    def _sync(self) -> None:
        rev = self.store.revision()
        if rev != self._rev:
            self._chunks = self.store.chunks()
            self._by_id = {c.id: c for c in self._chunks}
            self._bm25 = {}
            self._rev = rev

    def _bm25_for(self, allowed: frozenset[str]) -> BM25Index:
        idx = self._bm25.get(allowed)
        if idx is None:
            visible = [c for c in self._chunks if c.classification in allowed]
            idx = BM25Index().build([c.id for c in visible], [c.index_text() for c in visible])
            self._bm25[allowed] = idx
        return idx

    # ------------------------------------------------------------------ search
    def search(self, query: str, *, doc_access: Iterable[str], k: int = 5, max_per_doc: int = 2,
               trusted_only: bool = False, tags: list[str] | None = None, sanitize: bool = True) -> list[SearchHit]:
        query = (query or "").strip()
        allowed = frozenset(c for c in doc_access if c in DOC_CLASSES)
        if not query or k < 1 or not allowed:
            return []
        self._sync()

        n = max(self.candidates, k * 6)
        dense = self.store.search(self.embedder.embed_query(query), n, set(allowed))
        sparse = self._bm25_for(allowed).search(query, n)

        want_tags = set(tags or [])

        def keep(cid: str) -> bool:
            c = self._by_id.get(cid)
            if c is None or c.classification not in allowed:
                return False
            if trusted_only and c.trust != "internal":
                return False
            return not want_tags or bool(want_tags & set(c.tags))

        dense = [(cid, s) for cid, s in dense if keep(cid)]
        sparse = [(cid, s) for cid, s in sparse if keep(cid)]
        dscore, bscore = dict(dense), dict(sparse)
        drank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
        srank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}

        fused = rrf_fuse([[c for c, _ in dense], [c for c, _ in sparse]], [self.dense_weight, self.sparse_weight])
        hits: list[SearchHit] = []
        per_doc: Counter[str] = Counter()
        for cid in sorted(fused, key=lambda c: (-fused[c], c)):
            chunk = self._by_id[cid]
            if per_doc[chunk.doc_id] >= max_per_doc:
                continue
            per_doc[chunk.doc_id] += 1
            suspicious, findings, text = False, [], chunk.text
            if sanitize:
                res = sanitize_text(chunk.text)
                text, suspicious, findings = res.text, res.suspicious, [str(f) for f in res.findings]
            hits.append(SearchHit(chunk=replace(chunk, text=text), score=fused[cid], dense_score=dscore.get(cid),
                                  bm25_score=bscore.get(cid), dense_rank=drank.get(cid), sparse_rank=srank.get(cid),
                                  suspicious=suspicious, findings=findings))
            if len(hits) >= k:
                break
        return hits

    # ------------------------------------------------------------------ documents
    def _record(self, doc_id: str, doc_access: Iterable[str]):
        rec = self.store.documents().get(doc_id)
        if rec is None or rec.classification not in set(doc_access):
            # deliberately the same answer for "does not exist" and "not allowed"
            raise AccessDenied(f"document '{doc_id}' was not found, or you have no access to it")
        return rec

    def get_document(self, doc_id: str, *, doc_access: Iterable[str]) -> dict:
        rec = self._record(doc_id, doc_access)
        chunks = self.store.get_chunks(doc_id)
        results = [sanitize_text(c.text) for c in chunks]
        return {"doc_id": rec.doc_id, "title": rec.title, "classification": rec.classification, "trust": rec.trust,
                "date": rec.date, "tags": rec.tags, "chunks": len(chunks),
                "suspicious": any(r.suspicious for r in results),
                "text": "\n\n".join(r.text for r in results)}

    def list_documents(self, *, doc_access: Iterable[str]) -> list[dict]:
        allowed = set(doc_access)
        return [{"doc_id": r.doc_id, "title": r.title, "classification": r.classification, "trust": r.trust,
                 "date": r.date, "tags": r.tags, "chunks": r.n_chunks, "flagged": r.flagged}
                for r in sorted(self.store.documents().values(), key=lambda r: r.doc_id) if r.classification in allowed]

    def stats(self) -> dict:
        docs = self.store.documents()
        by_class = Counter(r.classification for r in docs.values())
        return {"documents": len(docs), "chunks": self.store.count(), "by_classification": dict(by_class),
                "embedder": self.embedder.name}
