"""A governed LlamaIndex retriever: LlamaIndex pipelines can retrieve from our document index, but every
search still goes through DocsGuard (role-based document classes, audit, sanitising).
Needs `pip install -e '.[llamaindex]'`."""
from __future__ import annotations

from typing import Any

from ..errors import CatalogError
from ..governance import Principal
from ..governance.docs_guard import DocsGuard


def governed_retriever(docs: DocsGuard, principal: Principal, *, k: int = 5) -> Any:
    try:
        from llama_index.core.base.base_retriever import BaseRetriever
        from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    except ImportError as e:
        raise CatalogError("LlamaIndex is not installed", suggestions=["pip install -e '.[llamaindex]'"]) from e

    class GovernedRetriever(BaseRetriever):
        def __init__(self) -> None:
            super().__init__()

        def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
            hits = docs.search(principal, query_bundle.query_str, k=k)
            nodes = []
            for h in hits:
                c = h.chunk
                node = TextNode(text=c.text, id_=c.id,
                                metadata={"doc_id": c.doc_id, "title": c.title, "heading": c.heading,
                                          "classification": c.classification, "trust": c.trust,
                                          "suspicious": h.suspicious})
                nodes.append(NodeWithScore(node=node, score=h.score))
            return nodes

    return GovernedRetriever()
