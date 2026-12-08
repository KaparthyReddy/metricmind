from pathlib import Path

import pytest

from metricmind.retrieval import DocumentIndex, HashEmbedder, Ingestor, LocalStore

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"


@pytest.fixture(scope="session")
def embedder():
    return HashEmbedder(dim=1024)


@pytest.fixture(scope="session")
def doc_store(embedder):
    store = LocalStore()
    Ingestor(store, embedder).ingest_directory(DOCS)
    return store


@pytest.fixture(scope="session")
def doc_index(doc_store, embedder):
    return DocumentIndex(doc_store, embedder)
