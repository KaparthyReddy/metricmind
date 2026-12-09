from __future__ import annotations

from ..config import Settings, get_settings
from .base import LLM
from .ollama import OllamaLLM


def get_llm(settings: Settings | None = None) -> LLM | None:
    """The configured model, or None for the deterministic heuristic backend."""
    s = settings or get_settings()
    if s.llm_backend == "ollama":
        return OllamaLLM(s.ollama_host, s.llm_model, timeout=s.llm_timeout_s, temperature=s.llm_temperature)
    return None
