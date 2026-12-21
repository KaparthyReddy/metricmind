"""Data model shared by the planner, executor, composer and verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Intent = Literal["metric", "compare", "explain", "describe", "docs", "rank", "forecast", "sql", "catalog",
                 "clarify", "refuse"]
INTENTS = ("metric", "compare", "explain", "describe", "docs", "rank", "forecast", "sql", "catalog",
           "clarify", "refuse")

EVIDENCE_PREFIX = {"table": "q", "compare": "c", "docs": "d", "definition": "m", "forecast": "f", "error": "e"}
RECOVERABLE_CODES = frozenset({"invalid_query", "unknown_metric", "unknown_dimension", "invalid_arguments"})


class ToolCall(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,15}$")
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    purpose: str = ""


class Plan(BaseModel):
    intent: Intent
    steps: list[ToolCall] = Field(default_factory=list)
    message: str = ""                                   # for clarify / refuse: what to tell the user
    assumptions: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    source: str = "heuristic"                           # heuristic | llm | llm+fallback

    @model_validator(mode="after")
    def _unique_step_ids(self) -> "Plan":
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be unique")
        return self


@dataclass
class Observation:
    """What one tool call produced (or why it failed). `id` is the evidence id the answer cites ([q1], [d2] ...)."""
    id: str
    step: str
    tool: str
    kind: str                                           # table | compare | docs | definition | forecast | error
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    numbers: list[float] = field(default_factory=list)  # numeric values an answer may cite
    error: dict[str, Any] | None = None
    uncertified: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rls_tables: list[str] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    suspicious: bool = False
    purpose: str = ""

    @property
    def recoverable(self) -> bool:
        return (not self.ok) and bool(self.error) and self.error.get("code") in RECOVERABLE_CODES

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "step": self.step, "tool": self.tool, "kind": self.kind, "ok": self.ok,
                "summary": self.summary, "data": self.data, "error": self.error,
                "uncertified": self.uncertified, "notes": self.notes, "row_filters": self.rls_tables,
                "queries": self.queries, "suspicious": self.suspicious}
