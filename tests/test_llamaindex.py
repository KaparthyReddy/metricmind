import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401

from metricmind.governance import AuditLog, Principal
from metricmind.governance.docs_guard import DocsGuard

pytest.importorskip("llama_index.core")
from metricmind.agents.llamaindex_bridge import governed_retriever  # noqa: E402


@pytest.fixture()
def docs(doc_index, policies, tmp_path):
    return DocsGuard(index=doc_index, policies=policies, audit=AuditLog(tmp_path / "audit.jsonl"))


def test_the_retriever_returns_governed_nodes(docs):
    nodes = governed_retriever(docs, Principal("ann", "analyst"), k=3).retrieve("outerwear size chart returns")
    assert nodes and nodes[0].node.metadata["doc_id"] == "quality-memo-outerwear-sizing" and nodes[0].score > 0
    assert docs.audit.read_all()[-1]["action"] == "doc_search"


def test_roles_apply_through_llamaindex_too(docs):
    q = "Project Atlas acquisition Northwind Footwear"
    analyst = governed_retriever(docs, Principal("ann", "analyst"), k=5).retrieve(q)
    exec_ = governed_retriever(docs, Principal("e", "exec"), k=5).retrieve(q)
    assert all(n.node.metadata["doc_id"] != "board-strategy-2026" for n in analyst)
    assert exec_[0].node.metadata["doc_id"] == "board-strategy-2026"
