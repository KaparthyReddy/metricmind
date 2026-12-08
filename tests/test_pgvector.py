"""Integration test for the Postgres backend. Skipped unless Postgres with pgvector is reachable
(docker compose up -d postgres), so it never breaks a normal run."""
import os

import pytest

psycopg = pytest.importorskip("psycopg")

from metricmind.retrieval import DocumentIndex, HashEmbedder, Ingestor, PgVectorStore  # noqa: E402

pytestmark = pytest.mark.integration
DSN = os.environ.get("METRICMIND_PG_DSN", "postgresql://metricmind:metricmind@localhost:5432/metricmind")
EMB = HashEmbedder(1024)


@pytest.fixture(scope="module")
def pg():
    try:
        store = PgVectorStore(DSN, dim=EMB.dim)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no Postgres with pgvector available: {e}")
    store.clear()
    Ingestor(store, EMB).ingest_directory(os.path.join(os.path.dirname(__file__), "..", "data", "docs"))
    yield store
    store.clear()


def test_search_and_access_control_in_sql(pg):
    index = DocumentIndex(pg, EMB)
    hits = index.search("why did online orders in EMEA drop in August 2025", doc_access=["public", "internal"], k=3)
    assert hits[0].chunk.doc_id == "postmortem-inc-2417"
    hidden = index.search("Project Atlas acquisition Northwind", doc_access=["public", "internal"], k=10, max_per_doc=5)
    assert all(h.chunk.doc_id != "board-strategy-2026" for h in hidden)
    assert index.search("Project Atlas acquisition Northwind", doc_access=["restricted"], k=1)[0].chunk.doc_id == "board-strategy-2026"


def test_incremental_and_revision(pg):
    before = pg.revision()
    again = Ingestor(pg, EMB).ingest_directory(os.path.join(os.path.dirname(__file__), "..", "data", "docs"))
    assert not again.added and not again.updated and pg.revision() == before
