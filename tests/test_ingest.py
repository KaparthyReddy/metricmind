import shutil
from pathlib import Path

import pytest
from docs_fixtures import doc_store, embedder  # noqa: F401

from metricmind.errors import CatalogError
from metricmind.retrieval import DocumentIndex, HashEmbedder, Ingestor, LocalStore
from metricmind.retrieval.sanitize import sanitize_text

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
ACCESS = ["public", "internal"]


def n_docs():
    return len(list(DOCS.glob("*.md")))


@pytest.fixture()
def docs_copy(tmp_path):
    dst = tmp_path / "docs"
    shutil.copytree(DOCS, dst)
    return dst


def test_first_ingest_and_idempotence(embedder):
    store = LocalStore()
    ing = Ingestor(store, embedder)
    first = ing.ingest_directory(DOCS)
    assert len(first.added) == n_docs() and not first.updated and not first.unchanged and not first.rebuilt
    assert first.chunks == store.count() > n_docs()
    second = ing.ingest_directory(DOCS)
    assert len(second.unchanged) == n_docs() and not second.added and not second.updated and second.chunks == first.chunks


def test_injection_fixture_is_flagged_and_normal_documents_are_not(doc_store):
    flagged = {d: r.flagged for d, r in doc_store.documents().items() if r.flagged}
    assert set(flagged) == {"vendor-newsletter-q3"}
    for c in doc_store.chunks():
        if c.doc_id != "vendor-newsletter-q3":
            res = sanitize_text(c.text)
            assert not res.suspicious and not any(f.severity == "high" for f in res.findings), (c.id, res.findings)


def test_changed_document_is_updated_and_searchable(docs_copy, embedder):
    store = LocalStore()
    ing = Ingestor(store, embedder)
    ing.ingest_directory(docs_copy)
    p = docs_copy / "returns-policy.md"
    p.write_text(p.read_text(encoding="utf-8").replace("30 days", "45 days"), encoding="utf-8")
    report = ing.ingest_directory(docs_copy)
    assert report.updated == ["returns-policy"] and len(report.unchanged) == n_docs() - 1
    hits = DocumentIndex(store, embedder).search("how long do customers have to return an item", doc_access=ACCESS, k=3)
    assert any("45 days" in h.chunk.text for h in hits) and not any("30 days of delivery" in h.chunk.text for h in hits)


def test_removed_files_are_pruned(docs_copy, embedder):
    store = LocalStore()
    ing = Ingestor(store, embedder)
    ing.ingest_directory(docs_copy)
    before = store.count()
    (docs_copy / "store-format-guide.md").unlink()
    report = ing.ingest_directory(docs_copy)
    assert report.removed == ["store-format-guide"] and "store-format-guide" not in store.documents()
    assert store.count() < before and all(c.doc_id != "store-format-guide" for c in store.chunks())


def test_prune_can_be_turned_off(docs_copy, embedder):
    store = LocalStore()
    ing = Ingestor(store, embedder)
    ing.ingest_directory(docs_copy)
    (docs_copy / "store-format-guide.md").unlink()
    assert ing.ingest_directory(docs_copy, prune=False).removed == [] and "store-format-guide" in store.documents()


def test_duplicate_ids_and_broken_files_fail_loudly(docs_copy, embedder):
    ing = Ingestor(LocalStore(), embedder)
    text = (docs_copy / "returns-policy.md").read_text(encoding="utf-8")
    (docs_copy / "copy-of-returns.md").write_text(text, encoding="utf-8")
    with pytest.raises(CatalogError, match="duplicate document id 'returns-policy'"):
        ing.ingest_directory(docs_copy)
    (docs_copy / "copy-of-returns.md").unlink()
    (docs_copy / "broken.md").write_text("no front matter here", encoding="utf-8")
    with pytest.raises(CatalogError, match="broken.md"):
        ing.ingest_directory(docs_copy)
    with pytest.raises(CatalogError, match="not found"):
        ing.ingest_directory(docs_copy / "nope")


def test_changing_the_embedder_rebuilds_everything():
    store = LocalStore()
    Ingestor(store, HashEmbedder(256)).ingest_directory(DOCS)
    report = Ingestor(store, HashEmbedder(512)).ingest_directory(DOCS)
    assert report.rebuilt and len(report.added) == n_docs() and not report.unchanged
    assert store.meta() == {"embedder": "hash-512", "dim": 512}


def test_an_index_refuses_a_different_embedder(doc_store):
    with pytest.raises(CatalogError, match="was built with"):
        DocumentIndex(doc_store, HashEmbedder(512))


def test_persisted_index_reopens(tmp_path, embedder):
    Ingestor(LocalStore(tmp_path / "idx"), embedder).ingest_directory(DOCS)
    reopened = LocalStore(tmp_path / "idx")
    assert reopened.count() > 0 and len(reopened.documents()) == n_docs()
    hits = DocumentIndex(reopened, embedder).search("checkout outage", doc_access=ACCESS, k=3)
    assert hits[0].chunk.doc_id == "postmortem-inc-2417"
    again = Ingestor(reopened, embedder).ingest_directory(DOCS)
    assert len(again.unchanged) == n_docs()
