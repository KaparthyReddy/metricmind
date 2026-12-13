"""Numeric verification: every number in an answer must be traceable to evidence.

A number in the text is parsed together with its unit ($1,234.50 -> currency, 12.34% and +12.32 pp -> a
ratio, 6.27x, $1.8M ...) and compared with the numbers the tools returned, with the tolerance that the
displayed precision implies (a figure shown with two decimals must be within half a unit of the second
decimal). Signs are ignored ('fell by 27.41%' matches a change of -0.2741). Years are allowed. Numbers that
come from the user's own question, from the relevant passages of retrieved documents, or from our own
system messages are allowed too; everything else is reported as unsupported.

Ignored: code blocks, evidence citations ([q1]), dates and period labels (2025-08-14, 2025-Q3, Q3),
list numbering."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .models import Observation

_FENCE = re.compile(r"```.*?```", re.S)
_INLINE = re.compile(r"`[^`\n]*`")
_CITE = re.compile(r"\[([a-z]\d+)(?::[^\]]*)?\]")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{4}-\d{2}\b|\b\d{4}-?Q[1-4]\b|\bQ[1-4]\b|\bFY\d{2,4}\b", re.I)
_LIST = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_LINK = re.compile(r"https?://|www\.|\]\(|!\[|<a\s|<img\s", re.I)
_NUM = re.compile(
    r"(?<![\w.])(?P<sign>[+\-\u2212]?)\s?(?P<cur>[$€£])?\s?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
    r"(?P<suf>\s?(?:%|pp\b|x\b|k\b|m\b|bn\b|million\b|billion\b|thousand\b))?", re.I)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


@dataclass
class NumberToken:
    text: str
    value: float             # magnitude: sign dropped, percentages as ratios, k/M/bn applied
    tol: float
    kind: str                # plain | currency | percent | multiple
    plain: str               # the digits as written, without separators ('2417', '55.5')
    year_like: bool


def _clean(text: str) -> str:
    t = _FENCE.sub(" ", text)
    t = _INLINE.sub(" ", t)
    t = _CITE.sub(" ", t)
    t = _DATE.sub(" ", t)
    return _LIST.sub("", t)


def extract_numbers(text: str) -> list[NumberToken]:
    out: list[NumberToken] = []
    for m in _NUM.finditer(_clean(text)):
        int_s, frac = m.group("int"), m.group("frac") or ""
        plain = int_s.replace(",", "") + frac
        base = float(plain)
        decimals = max(len(frac) - 1, 0)
        suf = (m.group("suf") or "").strip().lower()
        if suf in ("%", "pp"):
            kind, value, tol = "percent", base / 100.0, 0.5 * 10 ** -decimals / 100.0
        elif suf == "x":
            kind, value, tol = "multiple", base, 0.5 * 10 ** -decimals
        else:
            scale = _SCALE.get(suf, 1.0)
            kind = "currency" if m.group("cur") else "plain"
            value, tol = base * scale, 0.5 * 10 ** -decimals * scale
        tol += 1e-9 * max(1.0, abs(value))
        year_like = kind == "plain" and not frac and "," not in int_s and len(int_s) == 4 and 1990 <= base <= 2100
        out.append(NumberToken(m.group(0).strip(), value, tol, kind, plain, year_like))
    return out


@dataclass
class VerificationReport:
    ok: bool = True
    checked: int = 0
    unsupported: list[dict[str, Any]] = field(default_factory=list)
    bad_citations: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checked": self.checked, "unsupported": self.unsupported,
                "bad_citations": self.bad_citations, "issues": self.issues}


def _evidence_values(observations: Iterable[Observation], derived: Iterable[float], question: str) -> list[float]:
    vals: list[float] = []
    for o in observations:
        if o.ok:
            vals.extend(abs(v) for v in o.numbers)
    vals.extend(abs(v) for v in derived)
    vals.extend(t.value for t in extract_numbers(question))
    return vals


def _plain_tokens(observations: Iterable[Observation], trusted_text: Iterable[str]) -> set[str]:
    plain: set[str] = set()

    def add(s: str) -> None:
        for t in extract_numbers(s):
            plain.add(t.plain)

    for o in observations:
        if o.ok and o.kind == "docs":
            for h in o.data.get("hits", []):
                if h.get("relevant"):
                    add(str(h.get("title", "")))
                    add(str(h.get("heading", "")))
                    add(str(h.get("text", "")))
    for s in trusted_text:
        add(str(s))
    return plain

def _label_tokens(observations: Iterable[Observation]) -> set[str]:
    """Digits inside the TEXT cells of result tables: 'Chicago Central #26', 'Aurora Tops 12'. They are labels
    from the data, not statistics, so a plain number matching one of them is not a claim to verify."""
    out: set[str] = set()
    for o in observations:
        if not o.ok:
            continue
        for row in o.data.get("rows") or []:
            if isinstance(row, (list, tuple)):
                for v in row:
                    if isinstance(v, str):
                        out.update(t.plain for t in extract_numbers(v))
    return out


def verify(text: str, observations: list[Observation], *, derived: Iterable[float] = (), question: str = "",
           trusted_text: Iterable[str] = ()) -> VerificationReport:
    values = _evidence_values(observations, derived, question)
    plain = _plain_tokens(observations, trusted_text)
    labels = _label_tokens(observations)
    ids = {o.id for o in observations if o.id}

    rep = VerificationReport()
    for tok in extract_numbers(text):
        rep.checked += 1
        if (tok.year_like or any(abs(v - tok.value) <= tok.tol for v in values) or tok.plain in plain
                or (tok.kind == "plain" and tok.plain in labels)):
            continue
        rep.unsupported.append({"text": tok.text, "value": tok.value})
    rep.bad_citations = sorted({c for c in _CITE.findall(text) if c not in ids})
    rep.ok = not rep.unsupported and not rep.bad_citations
    return rep


def verify_summary(text: str, observations: list[Observation], *, derived: Iterable[float] = (), question: str = "",
                   trusted_text: Iterable[str] = (), max_chars: int = 700) -> VerificationReport:
    """The stricter check for model-written prose: the numbers must all be supported, and there must be no
    links or images (a classic exfiltration channel) and no long text."""
    rep = verify(text, observations, derived=derived, question=question, trusted_text=trusted_text)
    if _LINK.search(text):
        rep.issues.append("contains a link or an image")
    if len(text) > max_chars:
        rep.issues.append(f"longer than {max_chars} characters")
    if not text.strip():
        rep.issues.append("empty")
    rep.ok = rep.ok and not rep.issues
    return rep
