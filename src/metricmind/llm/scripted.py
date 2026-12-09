"""A test double: returns canned responses and records every call."""
from __future__ import annotations

from typing import Any, Callable

from ..errors import LLMError
from .base import LLMResult


class ScriptedLLM:
    name = "scripted"

    def __init__(self, responses: list[str] | Callable[[str, str], str]) -> None:
        self._responses = responses if callable(responses) else list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, user: str, *, json_mode: bool = False,
                 temperature: float | None = None, max_tokens: int = 1024) -> LLMResult:
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        if callable(self._responses):
            text = self._responses(system, user)
        else:
            if not self._responses:
                raise LLMError("the scripted LLM has no more responses")
            text = self._responses.pop(0)
        return LLMResult(text=text, model="scripted")
