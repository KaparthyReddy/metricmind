"""The final result of a question."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Answer:
    question: str
    intent: str
    status: str                      # ok | partial | no_data | clarify | refused | error
    text: str                        # markdown, ready to show
    request_id: str
    role: str
    as_of: str
    summary: str = ""
    evidence: list[dict[str, Any]] = field(default_factory=list)     # one entry per tool call, with the SQL that ran
    sources: list[dict[str, Any]] = field(default_factory=list)      # documents the answer quotes
    assumptions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    follow_ups: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)        # the execution trace
    repairs: list[str] = field(default_factory=list)
    verified: bool = True
    verification: dict[str, Any] = field(default_factory=dict)
    narrative: str = "deterministic"                                 # deterministic | llm | ...
    understood_by: str = "heuristic"
    plan: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
