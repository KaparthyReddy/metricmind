"""Embedders. HashEmbedder needs no model (deterministic feature hashing of word stems and bigrams);
OllamaEmbedder calls a local Ollama server (nomic-embed-text by default)."""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

import httpx
import numpy as np

from ..config import Settings, get_settings
from ..errors import LLMError
from .text import tokenize


class Embedder(Protocol):
    name: str

    @property
    def dim(self) -> int: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        if dim < 64:
            raise ValueError("dim must be at least 64")
        self._dim = dim
        self.name = f"hash-{dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        uni = Counter(toks)
        bi = Counter(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
        v = np.zeros(self._dim, dtype=np.float32)
        for table, weight in ((uni, 1.0), (bi, 0.5)):
            for tok, c in table.items():
                h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % self._dim
                sign = 1.0 if h[4] & 1 else -1.0
                v[idx] += sign * weight * (1.0 + math.log(c))
        return v

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class OllamaEmbedder:
    def __init__(self, host: str, model: str, *, timeout: float = 60.0, batch: int = 16,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        self.name = f"ollama-{model}"
        self._batch = batch
        self._client = httpx.Client(base_url=host.rstrip("/"), timeout=timeout, transport=transport)
        self._dim: int | None = None
        self._legacy = False
        self._nomic = "nomic" in model.lower()          # these models expect task prefixes

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self._embed_raw(["dimension probe"]).shape[1])
        return self._dim

    def _post(self, path: str, payload: dict) -> httpx.Response:
        try:
            return self._client.post(path, json=payload)
        except httpx.HTTPError as e:
            raise LLMError(f"cannot reach Ollama at {self._client.base_url}: {e}",
                           suggestions=["start it with: ollama serve"]) from e

    def _check(self, r: httpx.Response) -> None:
        if r.status_code >= 400:
            low = r.text.lower()
            if r.status_code == 404 and "model" in low and "not found" in low:
                raise LLMError(f"the embedding model '{self.model}' is not installed",
                               suggestions=[f"ollama pull {self.model}"])
            raise LLMError(f"Ollama embedding request failed ({r.status_code}): {r.text[:200]}")

    def _embed_raw(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            part = texts[start:start + self._batch]
            if not self._legacy:
                r = self._post("/api/embed", {"model": self.model, "input": part})
                if r.status_code == 404 and not ("model" in r.text.lower() and "not found" in r.text.lower()):
                    self._legacy = True                       # an older Ollama without /api/embed
                else:
                    self._check(r)
                    embs = r.json().get("embeddings")
                    if not isinstance(embs, list) or len(embs) != len(part):
                        raise LLMError("Ollama returned an unexpected embedding response")
                    rows.extend(embs)
                    continue
            for t in part:
                r = self._post("/api/embeddings", {"model": self.model, "prompt": t})
                self._check(r)
                emb = r.json().get("embedding")
                if not isinstance(emb, list):
                    raise LLMError("Ollama returned an unexpected embedding response")
                rows.append(emb)
        arr = np.asarray(rows, dtype=np.float32)
        if arr.size:
            self._dim = int(arr.shape[1])
        return _normalise(arr) if arr.size else np.zeros((0, self._dim or 0), dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        prefix = "search_document: " if self._nomic else ""
        return self._embed_raw([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "search_query: " if self._nomic else ""
        return self._embed_raw([prefix + text])[0]


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embed_backend == "ollama":
        return OllamaEmbedder(s.ollama_host, s.embed_model, timeout=s.llm_timeout_s)
    return HashEmbedder(s.embed_dim)
