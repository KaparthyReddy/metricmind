import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401

from metricmind.errors import AccessDenied
from metricmind.governance import AuditLog, Principal
from metricmind.governance.docs_guard import DocsGuard


def P(role):
    return Principal(user="tester", role=role)


@pytest.fixture()
def dg(doc_index, policies, tmp_path):
    return DocsGuard(index=doc_index, policies=policies, audit=AuditLog(tmp_path / "audit.jsonl"))


def test_search_uses_the_role_and_is_audited_with_ids_only(dg):
    hits = dg.search(P("analyst"), "why did online orders drop in EMEA in August 2025", question="why?")
    assert hits[0].chunk.doc_id == "postmortem-inc-2417"
    rec = dg.audit.read_all()[-1]
    assert rec["action"] == "doc_search" and rec["allowed"] and rec["role"] == "analyst" and rec["question"] == "why?"
    assert rec["chunks"][0] == hits[0].chunk.id and "postmortem-inc-2417" in rec["docs"]
    assert rec["doc_access"] == ["public", "internal"]
    log_text = dg.audit.path.read_text()
    assert hits[0].chunk.text[:60] not in log_text                          # document text never enters the audit log


def test_roles_see_different_documents(dg):
    q = "Project Atlas acquisition Northwind Footwear"
    assert all(h.chunk.doc_id != "board-strategy-2026" for h in dg.search(P("analyst"), q, k=8))
    assert dg.search(P("exec"), q, k=1)[0].chunk.doc_id == "board-strategy-2026"
    assert dg.search(P("admin"), q, k=1)[0].chunk.doc_id == "board-strategy-2026"
    for h in dg.search(P("viewer"), "EMEA outage postmortem", k=8):
        assert h.chunk.classification == "public"


def test_reading_documents_is_governed_and_audited(dg):
    assert dg.read(P("exec"), "board-strategy-2026")["classification"] == "restricted"
    with pytest.raises(AccessDenied):
        dg.read(P("analyst"), "board-strategy-2026")
    recs = dg.audit.read_all()
    assert [r["allowed"] for r in recs] == [True, False] and recs[1]["doc_id"] == "board-strategy-2026"
    assert recs[1]["error"] == "access_denied" and dg.audit.verify()[0]


def test_unknown_roles_are_refused_and_audited(dg):
    with pytest.raises(AccessDenied):
        dg.search(P("intern"), "returns")
    rec = dg.audit.read_all()[-1]
    assert not rec["allowed"] and rec["error"] == "access_denied"


def test_listing(dg):
    ids = {d["doc_id"] for d in dg.list(P("regional_manager_emea"))}
    assert "emea-ops-playbook" in ids and "board-strategy-2026" not in ids
    assert dg.audit.read_all()[-1]["action"] == "doc_list"


def test_suspicious_chunks_are_recorded_for_monitoring(dg):
    dg.search(P("analyst"), "Voltix supplier newsletter delivery windows", k=6, max_per_doc=6)
    assert dg.audit.read_all()[-1]["suspicious"]


def test_context_helper(dg):
    hits = dg.search(P("analyst"), "return policy 30 days", k=2)
    block = dg.context(hits)
    assert block.startswith("<retrieved_documents") and block.count("<document ") == len(hits)
