"""Session memory: remembers what the user asked (the resolved query specification, never results), so a
follow-up such as 'and for APAC?' or 'what about last quarter?' can be understood. Memory is per user and
per session; nothing about data values is stored, so it can never widen what a role can see."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from ..catalog import Filter, TimeRange
from .nlu import Parsed

_SESSION = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_FOLLOWUP_INTENTS = ("metric", "compare", "rank", "explain", "forecast")


class MemoryStore(Protocol):
    def load(self, key: str) -> list[dict[str, Any]]: ...
    def save(self, key: str, turns: list[dict[str, Any]]) -> None: ...
    def delete(self, key: str) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, list[dict[str, Any]]] = {}

    def load(self, key: str) -> list[dict[str, Any]]:
        return json.loads(json.dumps(self._data.get(key, [])))

    def save(self, key: str, turns: list[dict[str, Any]]) -> None:
        self._data[key] = json.loads(json.dumps(turns))

    def delete(self, key: str) -> None:
        self._data.pop(key, None)


class FileMemoryStore:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json")

    def load(self, key: str) -> list[dict[str, Any]]:
        p = self._path(key)
        if not p.exists():
            return []
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def save(self, key: str, turns: list[dict[str, Any]]) -> None:
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(turns), encoding="utf-8")
        os.replace(tmp, p)

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class SessionMemory:
    def __init__(self, store: MemoryStore, *, max_turns: int = 6) -> None:
        self.store, self.max_turns = store, max_turns

    @staticmethod
    def _key(user: str, session: str) -> str:
        if not _SESSION.match(session):
            raise ValueError("the session id may only contain letters, digits, '-' and '_' (at most 64 characters)")
        return f"{user}:{session}"

    def history(self, user: str, session: str) -> list[dict[str, Any]]:
        return self.store.load(self._key(user, session))

    def last_spec(self, user: str, session: str) -> dict[str, Any] | None:
        turns = self.history(user, session)
        return turns[-1]["spec"] if turns else None

    def remember(self, user: str, session: str, question: str, intent: str, spec: dict[str, Any]) -> None:
        key = self._key(user, session)
        turns = self.store.load(key)
        turns.append({"ts": time.time(), "question": question[:300], "intent": intent, "spec": spec})
        self.store.save(key, turns[-self.max_turns:])

    def clear(self, user: str, session: str) -> None:
        self.store.delete(self._key(user, session))


# ---------------------------------------------------------------------------------------------- follow-ups
def spec_from_parsed(p: Parsed) -> dict[str, Any]:
    baseline = p.baseline.model_dump(mode="json", exclude_none=True) if isinstance(p.baseline, TimeRange) else p.baseline
    return {"metrics": list(p.metrics), "dimensions": list(p.dimensions),
            "filters": [f.model_dump(mode="json") for f in p.filters],
            "time": p.time.model_dump(mode="json", exclude_none=True) if p.time else None,
            "baseline": baseline, "grain": p.grain, "intent": p.intent}


def is_followup(p: Parsed, prev: dict[str, Any] | None) -> bool:
    """A question without a metric of its own that only adds or changes constraints."""
    if not prev or not prev.get("metrics") or p.metrics:
        return False
    return bool(p.filters or p.dimensions or p.time or p.grain or p.baseline)


def merge_followup(prev: dict[str, Any], p: Parsed) -> Parsed:
    inherited = ["metrics"]
    dims = p.dimensions
    if not dims and prev.get("dimensions"):
        dims = list(prev["dimensions"])
        inherited.append("dimensions")
    replaced = {f.dimension for f in p.filters}
    kept = [Filter(**f) for f in prev.get("filters", []) if f["dimension"] not in replaced]
    if kept:
        inherited.append("filters")
    time_ = p.time
    if time_ is None and prev.get("time"):
        time_ = TimeRange(**prev["time"])
        inherited.append("time period")
    baseline = p.baseline
    if baseline is None and prev.get("baseline"):
        b = prev["baseline"]
        baseline = TimeRange(**b) if isinstance(b, dict) else b
    grain = p.grain or prev.get("grain")
    intent = p.intent
    if intent in ("docs", "clarify", "metric"):
        intent = prev.get("intent") if prev.get("intent") in _FOLLOWUP_INTENTS else "metric"
    return replace(p, metrics=list(prev["metrics"]), dimensions=dims, filters=kept + list(p.filters), time=time_,
                   baseline=baseline, grain=grain, intent=intent,
                   assumptions=[*p.assumptions, "treated as a follow-up to your previous question "
                                f"(kept: {', '.join(inherited)})"])
