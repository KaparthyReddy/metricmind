"""The LLM interface used by the agents. Anything with a `complete` method fits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    elapsed_ms: float = 0.0


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, *, json_mode: bool = False,
                 temperature: float | None = None, max_tokens: int = 1024) -> LLMResult: ...
