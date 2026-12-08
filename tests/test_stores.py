import numpy as np
import pytest

from metricmind.retrieval import Chunk, DocRecord, HashEmbedder, LocalStore

EMB = HashEmbedder(256)


def chunk(doc, idx, text, cls="internal", trust="internal"):
    return Chunk(id=f"{doc}#{idx:03d}", doc_id=doc, idx=idx, title=doc, heading="", text=text,
                 classification=cls, trust=trust, tags=["t"], date="2025-01-01", source=f"{doc}.md")


def rec(doc, cls="internal", n=1, h="h1"):
    return DocRecord(doc_id=doc, hash=h, title=doc, classification=cls, trust="internal", source="", date=None,
                     tags=["t"], n_chunks=n)


def put(store, doc, texts, cls="internal", h="h1"):
    chunks = [chunk(doc, i, t, cls) for i, t in enumerate(texts)]
    store.upsert_document(rec(doc, cls, len(chunks), h), chunks, EMB.embed(texts))


def fresh():
    s = LocalStore()
    s.set_meta(EMB.name, EMB.dim)
    put(s, "outage", ["online checkout outage in EMEA", "payment certificate expired"])
    put(s, "marketing", ["search campaign spend and clicks"])
    put(s, "board", ["acquisition plan for footwear brand"], cls="restricted")
    return s


def test_search_returns_the_nearest_chunk_first():
    s = fresh()
    hits = s.search(EMB.embed_query("checkout outage"), 3)
    assert hits[0][0] == "outage#000" and hits == sorted(hits, key=lambda h: (-h[1], h[0]))
    assert s.count() == 4 and set(s.documents()) == {"outage", "marketing", "board"}


def test_classification_filter_is_applied_inside_the_store():
    s = fresh()
    q = EMB.embed_query("acquisition plan footwear brand")
    assert s.search(q, 5)[0][0] == "board#000"
    assert all(not cid.startswith("board") for cid, _ in s.search(q, 5, {"public", "internal"}))
    assert s.search(q, 5, set()) == []


def test_replace_and_delete_documents():
    s = fresh()
    put(s, "outage", ["completely different text about returns"], h="h2")
    assert s.count() == 3 and s.documents()["outage"].hash == "h2" and s.documents()["outage"].n_chunks == 1
    assert all("checkout" not in c.text for c in s.chunks())
    s.delete_document("marketing")
    assert s.count() == 2 and "marketing" not in s.documents()
    s.delete_document("nonexistent")
    assert [c.idx for c in s.get_chunks("outage")] == [0]


def test_revision_changes_on_every_write():
    s = fresh()
    r = s.revision()
    s.delete_document("board")
    assert s.revision() > r


def test_persistence_roundtrip(tmp_path):
    s = LocalStore(tmp_path / "idx")
    s.set_meta(EMB.name, EMB.dim)
    put(s, "outage", ["online checkout outage in EMEA"])
    put(s, "board", ["acquisition plan"], cls="restricted")
    s.save()
    assert {p.name for p in (tmp_path / "idx").iterdir()} == {"manifest.json", "chunks.jsonl", "vectors.npy"}

    t = LocalStore(tmp_path / "idx")
    assert t.count() == 2 and t.meta() == {"embedder": "hash-256", "dim": 256}
    assert t.documents()["board"].classification == "restricted"
    q = EMB.embed_query("checkout outage")
    assert t.search(q, 2) == s.search(q, 2)
    assert np.array_equal(t._vectors, s._vectors)


def test_corrupt_index_is_detected(tmp_path):
    s = LocalStore(tmp_path / "idx")
    s.set_meta(EMB.name, EMB.dim)
    put(s, "a", ["one", "two"])
    s.save()
    (tmp_path / "idx" / "chunks.jsonl").write_text("")
    from metricmind.errors import CatalogError
    with pytest.raises(CatalogError, match="corrupt"):
        LocalStore(tmp_path / "idx")


def test_vector_count_must_match_chunks():
    s = LocalStore()
    with pytest.raises(ValueError):
        s.upsert_document(rec("x"), [chunk("x", 0, "a")], np.zeros((2, 256), dtype=np.float32))


def test_clear():
    s = fresh()
    s.clear()
    assert s.count() == 0 and s.documents() == {} and s.search(EMB.embed_query("x"), 3) == [] and s.meta() == {}
