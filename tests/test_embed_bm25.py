import json

import httpx
import numpy as np
import pytest

from metricmind.errors import LLMError
from metricmind.retrieval import BM25Index, HashEmbedder, OllamaEmbedder
from metricmind.retrieval.text import stem, tokenize


# ------------------------------------------------------------------ text
@pytest.mark.parametrize("word, expected", [
    ("returns", "return"), ("returned", "return"), ("returning", "return"), ("sales", "sale"), ("sale", "sale"),
    ("policies", "policy"), ("outages", "outage"), ("stockouts", "stockout"), ("analysis", "analysis"),
    ("cat", "cat"), ("2417", "2417"), ("launched", "launch"), ("discounts", "discount"),
])
def test_stemmer(word, expected):
    assert stem(word) == expected


def test_tokenizer():
    assert tokenize("The Returns of INC-2417!") == ["return", "inc", "2417"]
    assert tokenize("") == [] and tokenize("the of and") == []


# ------------------------------------------------------------------ hash embedder
def test_hash_embedder_is_deterministic_normalised_and_batch_consistent():
    a, b = HashEmbedder(512), HashEmbedder(512)
    texts = ["online checkout outage in EMEA", "marketing spend on search campaigns"]
    va, vb = a.embed(texts), b.embed(texts)
    assert np.array_equal(va, vb) and va.shape == (2, 512) and va.dtype == np.float32
    assert np.allclose(np.linalg.norm(va, axis=1), 1.0, atol=1e-5)
    assert np.allclose(a.embed([texts[1]])[0], va[1]) and np.allclose(a.embed_query(texts[0]), va[0])
    assert a.name == "hash-512" and a.dim == 512
    assert not np.array_equal(HashEmbedder(256).embed(texts[:1])[0][:10], va[0][:10]) or HashEmbedder(256).dim != a.dim


def test_hash_embedder_similarity_ordering():
    e = HashEmbedder(1024)
    q, near, far = e.embed(["online checkout outage in EMEA", "EMEA online checkout was down",
                            "marketing spend on search campaigns"])
    assert float(q @ near) > 0.3 > float(q @ far) + 0.2


def test_hash_embedder_edge_cases():
    e = HashEmbedder(128)
    assert e.embed([]).shape == (0, 128)
    assert float(np.linalg.norm(e.embed([""])[0])) == 0.0
    with pytest.raises(ValueError):
        HashEmbedder(8)


# ------------------------------------------------------------------ ollama embedder (mocked HTTP)
def _ollama(handler, model="nomic-embed-text"):
    return OllamaEmbedder("http://ollama.test", model, transport=httpx.MockTransport(handler))


def test_ollama_request_response_and_prefixes():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0, 0.0]] * len(body["input"])})

    emb = _ollama(handler)
    v = emb.embed(["a", "b"])
    assert seen[0][0] == "/api/embed" and seen[0][1]["model"] == "nomic-embed-text"
    assert seen[0][1]["input"] == ["search_document: a", "search_document: b"]
    assert v.shape == (2, 3) and v[0][0] == pytest.approx(0.6) and v[0][1] == pytest.approx(0.8)
    emb.embed_query("hello")
    assert seen[1][1]["input"] == ["search_query: hello"]
    assert emb.dim == 3 and len(seen) == 2                      # dim is learned from real calls, no extra probe


def test_ollama_models_without_prefixes_get_none():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    _ollama(handler, model="all-minilm").embed(["x"])
    assert seen[0]["input"] == ["x"]


def test_ollama_falls_back_to_the_legacy_endpoint():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/api/embed":
            return httpx.Response(404, text="404 page not found")
        return httpx.Response(200, json={"embedding": [0.0, 2.0]})

    v = _ollama(handler).embed(["a", "b"])
    assert calls == ["/api/embed", "/api/embeddings", "/api/embeddings"] and v.shape == (2, 2)


def test_ollama_errors_are_actionable():
    def not_installed(request):
        return httpx.Response(404, json={"error": "model 'nomic-embed-text' not found, try pulling it first"})

    with pytest.raises(LLMError) as e:
        _ollama(not_installed).embed(["x"])
    assert "ollama pull nomic-embed-text" in e.value.suggestions

    with pytest.raises(LLMError, match="500"):
        _ollama(lambda r: httpx.Response(500, text="boom")).embed(["x"])

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="cannot reach"):
        _ollama(down).embed(["x"])

    with pytest.raises(LLMError, match="unexpected"):
        _ollama(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]})).embed(["a", "b"])


# ------------------------------------------------------------------ BM25
CORPUS = ["online checkout outage in EMEA", "marketing spend on search campaigns", "returns policy for outerwear"]


def test_bm25_ranks_and_stems():
    idx = BM25Index().build(["a", "b", "c"], CORPUS)
    assert idx.search("checkout outage", 3)[0][0] == "a"
    assert idx.search("returned outerwear", 3)[0][0] == "c"          # returned -> return, matches "returns"
    assert idx.search("search campaign", 3)[0][0] == "b"
    assert [i for i, _ in idx.search("outage", 1)] == ["a"]


def test_bm25_rare_terms_outweigh_common_ones():
    texts = [f"weekly report number {i}" for i in range(10)] + ["weekly report about xylophone"]
    idx = BM25Index().build([f"d{i}" for i in range(11)], texts)
    assert idx.search("report xylophone", 3)[0][0] == "d10"


def test_bm25_edge_cases_and_determinism():
    assert BM25Index().build([], []).search("anything", 5) == []
    idx = BM25Index().build(["a", "b"], ["same words here", "same words here"])
    assert idx.search("same", 5) == idx.search("same", 5) and [i for i, _ in idx.search("same", 5)] == ["a", "b"]
    assert idx.search("zzz unknown", 5) == [] and idx.search("the of", 5) == []
    assert len(idx.search("same", 1)) == 1
