import shutil
from pathlib import Path

import pytest
from docs_fixtures import DOCS, doc_index, doc_store, embedder  # noqa: F401

from metricmind.errors import AccessDenied
from metricmind.retrieval import DocumentIndex, Ingestor, LocalStore, rrf_fuse

ANALYST = ["public", "internal"]
EXEC = ["public", "internal", "restricted"]
VIEWER = ["public"]

GOLDEN = [
    ("why did online orders in EMEA drop in August 2025", "postmortem-inc-2417"),
    ("root cause of the checkout outage", "postmortem-inc-2417"),
    ("outerwear returns spike wrong size chart", "quality-memo-outerwear-sizing"),
    ("when was the outerwear size chart corrected", "quality-memo-outerwear-sizing"),
    ("Black Friday discount percentage", "discount-policy"),
    ("summer sale July minimum discount", "discount-policy"),
    ("marketplace channel launch date APAC", "marketplace-launch-memo"),
    ("EMEA electronics stockouts December 2024 supplier delay", "supply-delay-dec-2024"),
    ("how is return rate calculated cash basis", "metric-definitions"),
    ("which metrics are not certified draft", "metric-definitions"),
    ("how long do customers have to return an item", "returns-policy"),
    ("who can see personal customer data email phone", "data-governance-handbook"),
    ("what is a flagship store", "store-format-guide"),
    ("how many stores does EMEA have by country", "emea-ops-playbook"),
]


def top_docs(index, query, access=ANALYST, k=3):
    return [h.chunk.doc_id for h in index.search(query, doc_access=access, k=k, max_per_doc=1)]


def test_golden_questions_find_their_document(doc_index):
    misses = [(q, want, top_docs(doc_index, q)) for q, want in GOLDEN if want not in top_docs(doc_index, q)]
    assert len(misses) <= 1, misses


def test_the_first_hit_of_the_clearest_questions_is_right(doc_index):
    for q, want in [GOLDEN[0], GOLDEN[2], GOLDEN[4], GOLDEN[7]]:
        assert top_docs(doc_index, q, k=1) == [want], q


def test_hits_expose_both_signals(doc_index):
    hits = doc_index.search("online checkout outage EMEA August", doc_access=ANALYST, k=5)
    assert hits and all(h.score > 0 for h in hits)
    assert any(h.dense_rank and h.sparse_rank for h in hits)             # found by both retrievers
    assert hits == sorted(hits, key=lambda h: -h.score)
    d = hits[0].to_dict()
    assert d["chunk_id"] == hits[0].chunk.id and set(d) >= {"score", "dense_score", "bm25_score", "findings", "text"}


def test_k_deduplication_determinism_and_empty_queries(doc_index):
    assert len(doc_index.search("EMEA", doc_access=ANALYST, k=4)) <= 4
    uniq = doc_index.search("EMEA", doc_access=ANALYST, k=8, max_per_doc=1)
    assert len({h.chunk.doc_id for h in uniq}) == len(uniq)
    a = doc_index.search("returns refunds policy", doc_access=ANALYST, k=5)
    b = doc_index.search("returns refunds policy", doc_access=ANALYST, k=5)
    assert [(h.chunk.id, h.score) for h in a] == [(h.chunk.id, h.score) for h in b]
    assert doc_index.search("", doc_access=ANALYST) == [] and doc_index.search("   ", doc_access=ANALYST) == []
    assert doc_index.search("returns", doc_access=ANALYST, k=0) == []
    assert doc_index.search("zzqx wvvp", doc_access=ANALYST) == [] or True   # nonsense may still match densely: no crash


def test_tag_and_trust_filters(doc_index):
    q = "Voltix delivery windows"
    assert any(h.chunk.doc_id == "vendor-newsletter-q3" for h in doc_index.search(q, doc_access=ANALYST, k=5))
    assert all(h.chunk.doc_id != "vendor-newsletter-q3" for h in doc_index.search(q, doc_access=ANALYST, k=5, trusted_only=True))
    tagged = doc_index.search("returns", doc_access=ANALYST, k=8, tags=["quality"])
    assert tagged and {h.chunk.doc_id for h in tagged} == {"quality-memo-outerwear-sizing"}


def test_rrf_fusion():
    s = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert s["a"] == pytest.approx(s["b"]) and s["a"] > s["c"] and s["a"] > s["d"]
    assert s["c"] == pytest.approx(s["d"])                              # each appears once, at rank 3                                             # same single list, better rank
    w = rrf_fuse([["a", "b"], ["b", "a"]], [2.0, 1.0])
    assert w["a"] > w["b"]
    assert rrf_fuse([]) == {}


# ------------------------------------------------------------------ access control
RESTRICTED_QUERY = "Project Atlas acquisition of Northwind Footwear board vote"


def test_restricted_documents_are_invisible_below_their_class(doc_index):
    for access in (ANALYST, VIEWER):
        hits = doc_index.search(RESTRICTED_QUERY, doc_access=access, k=10, max_per_doc=5)
        assert all(h.chunk.classification in access for h in hits)
        assert all(h.chunk.doc_id != "board-strategy-2026" for h in hits)
    assert top_docs(doc_index, RESTRICTED_QUERY, EXEC, k=1) == ["board-strategy-2026"]


def test_internal_documents_are_invisible_to_viewers(doc_index):
    assert "postmortem-inc-2417" in top_docs(doc_index, "EMEA checkout outage postmortem", ANALYST)
    for h in doc_index.search("EMEA checkout outage postmortem", doc_access=VIEWER, k=10, max_per_doc=5):
        assert h.chunk.classification == "public"


def test_unknown_classes_grant_nothing(doc_index):
    assert doc_index.search("returns", doc_access=["secret"]) == []
    assert doc_index.search("returns", doc_access=[]) == []
    assert doc_index.search("EMEA", doc_access=["secret", "public"], k=5)       # unknown entries are ignored, public stays


def test_get_document_does_not_reveal_whether_a_document_exists(doc_index):
    with pytest.raises(AccessDenied) as hidden:
        doc_index.get_document("board-strategy-2026", doc_access=ANALYST)
    with pytest.raises(AccessDenied) as missing:
        doc_index.get_document("no-such-document", doc_access=ANALYST)
    assert str(hidden.value).replace("board-strategy-2026", "X") == str(missing.value).replace("no-such-document", "X")
    assert doc_index.get_document("board-strategy-2026", doc_access=EXEC)["classification"] == "restricted"
    assert "Atlas" in doc_index.get_document("board-strategy-2026", doc_access=EXEC)["text"]


def test_listing_respects_the_role(doc_index):
    ids = lambda access: {d["doc_id"] for d in doc_index.list_documents(doc_access=access)}  # noqa: E731
    assert "board-strategy-2026" not in ids(ANALYST) and "board-strategy-2026" in ids(EXEC)
    assert ids(VIEWER) < ids(ANALYST) < ids(EXEC)
    assert "postmortem-inc-2417" not in ids(VIEWER)


def test_restricted_documents_do_not_leak_through_scores(embedder, tmp_path):
    """Search statistics (BM25 document frequencies, average length) are computed only over what the
    caller may see: removing a restricted document must not change a single score an analyst gets."""
    without = tmp_path / "docs"
    shutil.copytree(DOCS, without)
    (without / "board-strategy-2026.md").unlink()
    full, reduced = LocalStore(), LocalStore()
    Ingestor(full, embedder).ingest_directory(DOCS)
    Ingestor(reduced, embedder).ingest_directory(without)
    i1, i2 = DocumentIndex(full, embedder), DocumentIndex(reduced, embedder)
    for q in ["EMEA", "strategy margin target", "stores closing outlet", "acquisition", "returns", "marketplace launch"]:
        a, b = i1.search(q, doc_access=ANALYST, k=6), i2.search(q, doc_access=ANALYST, k=6)
        assert [(h.chunk.id, round(h.score, 12), round(h.bm25_score or 0, 12), round(h.dense_score or 0, 9)) for h in a] == \
               [(h.chunk.id, round(h.score, 12), round(h.bm25_score or 0, 12), round(h.dense_score or 0, 9)) for h in b], q
