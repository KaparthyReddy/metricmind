from pathlib import Path

import pytest

from metricmind.errors import CatalogError
from metricmind.governance import DOC_CLASSES as POLICY_CLASSES
from metricmind.retrieval import DOC_CLASSES, chunk_document, parse_document

ROOT = Path(__file__).resolve().parents[1]

DOC = """---
id: sample-doc
title: Sample
classification: internal
tags: [a, b]
date: 2025-01-02
---
# Sample

Intro paragraph one. It has two sentences.

## Part A

Alpha text. More alpha text.

## Part B

Beta text.
"""


def test_parse_front_matter():
    d = parse_document(DOC, "sample.md")
    assert (d.id, d.title, d.classification, d.trust) == ("sample-doc", "Sample", "internal", "internal")
    assert d.tags == ("a", "b") and d.date == "2025-01-02" and d.body.startswith("# Sample")


@pytest.mark.parametrize("text", [
    "# no front matter\n\nbody",
    "---\ntitle: x\n---\nbody",
    "---\nid: Bad ID\ntitle: x\n---\nbody",
    "---\nid: ok-id\ntitle: x\nclassification: secret\n---\nbody",
    "---\nid: ok-id\ntitle: x\ntrust: maybe\n---\nbody",
    "---\nid: ok-id\ntitle: x\n---\n\n",
    "---\n- just\n- a list\n---\nbody",
    "---\nid: ok-id\ntitle: x\ntags: nope\n---\nbody",
    "---\nid: [unclosed\n---\nbody",
])
def test_invalid_documents_are_rejected(text):
    with pytest.raises(CatalogError, match="bad.md"):
        parse_document(text, "bad.md")


def test_headings_become_paths_and_ids_are_stable():
    chunks = chunk_document(parse_document(DOC))
    assert [c.heading for c in chunks] == ["Sample", "Sample > Part A", "Sample > Part B"]
    assert [c.id for c in chunks] == ["sample-doc#000", "sample-doc#001", "sample-doc#002"]
    assert chunks[1].text.startswith("Alpha text.")
    assert all(c.classification == "internal" and c.tags == ["a", "b"] for c in chunks)
    assert chunk_document(parse_document(DOC)) == chunks


def test_embed_text_carries_the_context():
    c = chunk_document(parse_document(DOC))[1]
    assert "Sample | Sample > Part A" in c.embed_text() and "Alpha text." in c.embed_text()


def _long_doc(paragraphs=40):
    body = "\n\n".join(f"Paragraph {i} talks about topic{i} in some detail. It also mentions item{i} twice: item{i}." for i in range(paragraphs))
    return parse_document(f"---\nid: long-doc\ntitle: Long\n---\n# Long\n\n{body}\n")


def test_size_limit_and_full_coverage():
    doc = _long_doc()
    chunks = chunk_document(doc, max_chars=300, overlap=100)
    assert len(chunks) > 5 and all(0 < len(c.text) <= 300 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    for i in range(40):
        assert f"topic{i} " in joined                      # nothing was lost


def test_overlap_repeats_context_between_chunks():
    chunks = chunk_document(_long_doc(), max_chars=300, overlap=120)
    assert any(set(a.text.split("\n\n")) & set(b.text.split("\n\n")) for a, b in zip(chunks, chunks[1:]))
    no_overlap = chunk_document(_long_doc(), max_chars=300, overlap=0)
    assert not any(set(a.text.split("\n\n")) & set(b.text.split("\n\n")) for a, b in zip(no_overlap, no_overlap[1:]))


def test_one_enormous_sentence_is_split():
    doc = parse_document("---\nid: big\ntitle: Big\n---\n" + "word " * 1000 + "\n")
    chunks = chunk_document(doc, max_chars=200)
    assert len(chunks) >= 25 and all(len(c.text) <= 200 for c in chunks)
    doc = parse_document("---\nid: big2\ntitle: Big\n---\n" + "x" * 1000 + "\n")
    assert all(len(c.text) <= 200 for c in chunk_document(doc, max_chars=200))


def test_real_documents_parse_and_chunk():
    docs = [parse_document(p.read_text(encoding="utf-8"), p.name) for p in sorted((ROOT / "data" / "docs").glob("*.md"))]
    assert len(docs) >= 12 and len({d.id for d in docs}) == len(docs)
    assert {d.classification for d in docs} == {"public", "internal", "restricted"}
    assert any(d.trust == "external" for d in docs)
    for d in docs:
        chunks = chunk_document(d)
        assert chunks and all(c.text.strip() for c in chunks)


def test_document_classes_match_the_policy_module():
    assert tuple(DOC_CLASSES) == tuple(POLICY_CLASSES)
