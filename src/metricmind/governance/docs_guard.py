"""DocsGuard: the governed way to read documents. Resolves the caller's role to the document classes it
may read, runs the search, and audits it (ids only, never document text)."""
from __future__ import annotations

import time
from typing import Any

from ..retrieval import DocumentIndex, SearchHit, format_context
from .audit import AuditLog
from .guard import new_request_id
from .policy import Policies, Principal


class DocsGuard:
    def __init__(self, *, index: DocumentIndex, policies: Policies, audit: AuditLog) -> None:
        self.index, self.policies, self.audit = index, policies, audit

    def _access(self, principal: Principal) -> list[str]:
        return list(self.policies.role(principal.role).doc_access)

    def search(self, principal: Principal, query: str, *, k: int = 5, max_per_doc: int = 2, trusted_only: bool = False,
               tags: list[str] | None = None, request_id: str | None = None,
               question: str | None = None) -> list[SearchHit]:
        rid = request_id or new_request_id()
        t0 = time.perf_counter()
        rec: dict[str, Any] = dict(request_id=rid, user=principal.user, role=principal.role, action="doc_search",
                                   question=question, query=query[:500])
        try:
            access = self._access(principal)
            hits = self.index.search(query, doc_access=access, k=k, max_per_doc=max_per_doc,
                                     trusted_only=trusted_only, tags=tags)
        except Exception as e:  # noqa: BLE001
            self.audit.record(**rec, allowed=False, error=getattr(e, "code", type(e).__name__), message=str(e)[:300])
            raise
        self.audit.record(**rec, allowed=True, doc_access=access, chunks=[h.chunk.id for h in hits],
                          docs=sorted({h.chunk.doc_id for h in hits}),
                          suspicious=[h.chunk.id for h in hits if h.suspicious],
                          elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))
        return hits

    def read(self, principal: Principal, doc_id: str, *, request_id: str | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = dict(request_id=request_id or new_request_id(), user=principal.user, role=principal.role,
                                   action="doc_read", doc_id=doc_id)
        try:
            doc = self.index.get_document(doc_id, doc_access=self._access(principal))
        except Exception as e:  # noqa: BLE001
            self.audit.record(**rec, allowed=False, error=getattr(e, "code", type(e).__name__), message=str(e)[:300])
            raise
        self.audit.record(**rec, allowed=True, classification=doc["classification"], suspicious=doc["suspicious"])
        return doc

    def list(self, principal: Principal) -> list[dict[str, Any]]:
        docs = self.index.list_documents(doc_access=self._access(principal))
        self.audit.record(request_id=new_request_id(), user=principal.user, role=principal.role,
                          action="doc_list", allowed=True, count=len(docs))
        return docs

    @staticmethod
    def context(hits: list[SearchHit], **kw: Any) -> str:
        return format_context(hits, **kw)
