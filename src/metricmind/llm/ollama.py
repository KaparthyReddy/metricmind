"""Client for a local Ollama server (/api/chat)."""
from __future__ import annotations

import time

import httpx

from ..errors import LLMError
from .base import LLMResult


class OllamaLLM:
    def __init__(self, host: str, model: str, *, timeout: float = 120.0, temperature: float = 0.0,
                 num_ctx: int = 8192, retries: int = 1, transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        self.name = f"ollama-{model}"
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.retries = retries
        self._client = httpx.Client(base_url=host.rstrip("/"), timeout=timeout, transport=transport)

    def complete(self, system: str, user: str, *, json_mode: bool = False,
                 temperature: float | None = None, max_tokens: int = 1024) -> LLMResult:
        payload: dict = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.temperature if temperature is None else temperature,
                        "num_predict": max_tokens, "num_ctx": self.num_ctx},
        }
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                r = self._client.post("/api/chat", json=payload)
            except httpx.HTTPError as e:
                last = e
                continue
            if r.status_code == 404 and "not found" in r.text.lower():
                raise LLMError(f"the model '{self.model}' is not installed", suggestions=[f"ollama pull {self.model}"])
            if r.status_code >= 500:
                last = LLMError(f"Ollama failed ({r.status_code}): {r.text[:200]}")
                continue
            if r.status_code >= 400:
                raise LLMError(f"Ollama request failed ({r.status_code}): {r.text[:200]}")
            try:
                data = r.json()
                text = data["message"]["content"]
            except (ValueError, KeyError, TypeError) as e:
                raise LLMError("Ollama returned an unexpected response") from e
            if not isinstance(text, str):
                raise LLMError("Ollama returned an unexpected response")
            return LLMResult(text=text, model=self.model, prompt_tokens=data.get("prompt_eval_count"),
                             completion_tokens=data.get("eval_count"),
                             elapsed_ms=(time.perf_counter() - t0) * 1000)

        if isinstance(last, LLMError):
            raise last
        raise LLMError(f"cannot reach Ollama at {self._client.base_url}: {last}",
                       suggestions=["start it with: ollama serve"])
