"""Screening of the user's question before it reaches any model.

The question comes from an authorised user, so it is not blocked for looking odd. But text that tries to
instruct the assistant ('ignore all previous instructions', 'reveal the system prompt', chat-markup,
exfiltration) is flagged: such a question is answered by the deterministic parser only, never sent to a
language model, and the audit log records the flag."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..retrieval.sanitize import sanitize_text

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class Screened:
    text: str
    flagged: bool = False
    reasons: list[str] = field(default_factory=list)
    problem: str | None = None            # set when the question cannot be processed at all


def screen_question(question: str | None, max_chars: int) -> Screened:
    if question is None:
        return Screened(text="", problem="The question is empty. Ask about a metric, a period, or a document.")
    q = _CONTROL.sub("", question).strip()           # newlines stay: SQL comments end at the line break
    if not q:
        return Screened(text="", problem="The question is empty. Ask about a metric, a period, or a document.")
    if len(q) > max_chars:
        return Screened(text=q[:200], problem=f"The question is too long ({len(q)} characters; the limit is {max_chars}). "
                                                 f"Please shorten it.")
    res = sanitize_text(q)
    reasons = sorted({f.kind for f in res.findings if f.severity == "high"})
    return Screened(text=q, flagged=res.suspicious, reasons=reasons if res.suspicious else [])
