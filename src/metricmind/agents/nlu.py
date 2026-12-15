"""Deterministic question understanding for the heuristic planner.

Nothing here is hand-written per metric: the vocabulary is built from the catalog itself (metric and
dimension names, synonyms, governed dimension values), so adding a metric to catalog.yaml teaches the
parser a new word. Longest match wins, so 'return on ad spend' is the metric ROAS and not 'ad spend'.

Parsing is conservative: dimensions only count after a grouping word ('by region', 'top 5 stores',
'which category'), two-letter value codes must be upper case ('UK' yes, 'uk' no, 'IN' never),
and every interpretation the parser had to choose (what 'last quarter' means, 'best' for a metric where
lower is better) is returned as an assumption that the answer states."""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from ..catalog import Catalog, Filter, TimeRange, resolve_time_range
from ..retrieval.text import stem

_WORD = re.compile(r"[A-Za-z0-9]+")

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
          "oct": 10, "nov": 11, "dec": 12}

# For these metrics a LOWER value is better, so 'best' means lowest and 'worst' means highest.
LOWER_IS_BETTER = frozenset({"return_rate", "unit_return_rate", "stockout_rate", "cogs", "discounts", "discount_rate",
                             "refunds", "returned_units", "cpc", "marketing_spend", "marketing_pct_of_revenue"})

VALUE_ALIASES: dict[str, tuple[str, str]] = {
    "north america": ("region", "NA"), "asia pacific": ("region", "APAC"), "latin america": ("region", "LATAM"),
    "latam": ("region", "LATAM"),
    "united states": ("country", "US"), "usa": ("country", "US"), "united kingdom": ("country", "UK"),
    "britain": ("country", "UK"), "uk": ("country", "UK"), "germany": ("country", "DE"), "france": ("country", "FR"),
    "uae": ("country", "AE"), "emirates": ("country", "AE"), "japan": ("country", "JP"),
    "australia": ("country", "AU"), "india": ("country", "IN"), "singapore": ("country", "SG"),
    "brazil": ("country", "BR"), "mexico": ("country", "MX"), "canada": ("country", "CA"),
    "instore": ("channel", "in_store"),
}

TRIGGERS = frozenset({"by", "per", "each", "every", "across", "which", "top", "bottom", "best", "worst",
                      "highest", "lowest", "most", "least", "largest", "smallest", "fewest"})
NEGATIONS = frozenset({"excluding", "exclude", "except", "without", "not", "ex"})
ASCENDING_WORDS = frozenset({"bottom", "lowest", "smallest", "least", "fewest"})
TRIGGER_STEMS = frozenset(stem(w) for w in TRIGGERS)


# ---------------------------------------------------------------------------------------------- tokens
@dataclass(frozen=True)
class Tok:
    raw: str
    low: str                 # lower case and stemmed
    start: int
    end: int


def tokenize(text: str) -> list[Tok]:
    return [Tok(m.group(), stem(m.group().lower()), m.start(), m.end()) for m in _WORD.finditer(text)]


# ---------------------------------------------------------------------------------------------- lexicon
@dataclass(frozen=True)
class Entry:
    kind: str                           # metric | dimension | value
    target: str                         # metric name | dimension name | "dimension|value"
    phrase: tuple[str, ...]
    exact: str | None = None            # required original spelling (two-letter codes)
    exact_ci: str | None = None         # required spelling, any case ('tops' for the value Tops)


def _phrase(label: str) -> tuple[str, ...]:
    return tuple(stem(w) for w in _WORD.findall(label.lower()))


class Lexicon:
    def __init__(self, catalog: Catalog) -> None:
        self.entries: list[Entry] = []
        for m in catalog.metrics.values():
            for label in [m.name, *m.synonyms]:
                self._add("metric", m.name, label)
        for d in catalog.dimensions.values():
            for label in [d.name, *d.synonyms]:
                self._add("dimension", d.name, label)
            for v in d.values:
                if len(v) <= 2:
                    if v.upper() != "IN":                          # 'IN' is an English word: only 'india' means India
                        self.entries.append(Entry("value", f"{d.name}|{v}", (v.lower(),), exact=v))
                else:
                    self._add("value", f"{d.name}|{v}", v)
        for alias, (dim, val) in VALUE_ALIASES.items():
            d = catalog.dimensions.get(dim)
            if d is not None and val in d.values:
                self._add("value", f"{dim}|{val}", alias)
        self.by_first: dict[str, list[Entry]] = {}
        for e in self.entries:
            self.by_first.setdefault(e.phrase[0], []).append(e)

    def _add(self, kind: str, target: str, label: str) -> None:
        phrase = _phrase(label)
        if not phrase:
            return
        exact_ci = None
        if kind == "value" and len(phrase) == 1 and phrase[0] in TRIGGER_STEMS:
            exact_ci = label.lower()        # the value 'Tops' only matches the word 'tops', never the ranking word 'top'
        self.entries.append(Entry(kind, target, phrase, exact_ci=exact_ci))


@dataclass
class Span:
    start: int
    end: int
    entry: Entry


def find_spans(tokens: list[Tok], lex: Lexicon) -> list[Span]:
    cands: list[Span] = []
    for i, t in enumerate(tokens):
        for e in lex.by_first.get(t.low, ()):
            n = len(e.phrase)
            if i + n > len(tokens):
                continue
            if (all(tokens[i + k].low == e.phrase[k] for k in range(n))
                    and (e.exact is None or tokens[i].raw == e.exact)
                    and (e.exact_ci is None or tokens[i].raw.lower() == e.exact_ci)):
                cands.append(Span(i, i + n, e))
    order = sorted(range(len(cands)), key=lambda j: (-(cands[j].end - cands[j].start), cands[j].start, j))
    taken = [False] * len(tokens)
    chosen: list[Span] = []
    for j in order:
        s = cands[j]
        if any(taken[s.start:s.end]):
            continue
        for k in range(s.start, s.end):
            taken[k] = True
        chosen.append(s)
    return sorted(chosen, key=lambda s: s.start)


def _trigger_before(tokens: list[Tok], idx: int) -> bool:
    return any(tokens[k].raw.lower() in TRIGGERS for k in range(max(0, idx - 3), idx))


PREPS = frozenset({"in", "for", "from", "of", "on"})
SKIP = frozenset({"and", "or", "nor", "the", "a", "an", "all", "any", "both", "our"})


def _negated(tokens: list[Tok], idx: int, value_idx: set[int]) -> bool:
    """A value is negated when a negation word ('excluding', 'except', 'not', ...) leads up to it with only
    connectors, articles and other values in between: 'excluding online and marketplace' negates both,
    'excluding online in EMEA' negates only online."""
    i = idx - 1
    if i >= 1 and tokens[i].raw.lower() in PREPS and tokens[i - 1].raw.lower() in NEGATIONS:
        return True                                          # 'not in EMEA', 'except for online'
    while i >= 0:
        w = tokens[i].raw.lower()
        if w in NEGATIONS:
            return True
        if w in SKIP or i in value_idx:
            i -= 1
            continue
        return False
    return False


# ---------------------------------------------------------------------------------------------- time
_MON = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

_BASE_YEAR = re.compile(
    r"\b(?:year[- ]over[- ]year|yoy|(?:vs\.?|versus|compared (?:to|with)|against)\s+(?:the\s+)?(?:same\s+"
    r"(?:period|time|month|quarter)\s+)?(?:last|previous|prior)\s+year|same period last year|a year ago)\b")
_BASE_PERIOD = re.compile(
    r"\b(?:month[- ]over[- ]month|mom|week[- ]over[- ]week|quarter[- ]over[- ]quarter|qoq|"
    r"(?:vs\.?|versus|compared (?:to|with)|against)\s+(?:the\s+)?(?:previous|prior|preceding|last)\s+"
    r"(?:period|month|quarter|week)|previous period|prior period)\b")

_PERIOD_PATTERNS = [
    ("date", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("month_iso", re.compile(r"\b(\d{4})-(\d{2})\b(?!-\d)")),
    ("quarter_iso", re.compile(r"\b(\d{4})-?q([1-4])\b")),
    ("q_year", re.compile(r"\bq([1-4])\s*(?:of\s+)?(?:fy)?(\d{4})\b")),
    ("year_q", re.compile(r"\b(\d{4})\s+q([1-4])\b")),
    ("month_year", re.compile(rf"\b{_MON}\.?,?\s+(\d{{4}})\b")),
    ("year", re.compile(r"\b(20\d{2})\b")),
]
_REL_N = re.compile(r"\b(?:last|past|previous|prior)\s+(\d{1,4})\s*(day|week|month|year)s?\b")
_REL_ONE = re.compile(r"\b(?:last|past|previous|prior)\s+(day|week|month|quarter|year)\b")
_THIS = re.compile(r"\bthis\s+(week|month|quarter|year)\b")
_YTD = re.compile(r"\b(?:ytd|year[- ]to[- ]date)\b")
_Q_ONLY = re.compile(r"\bq([1-4])\b")
_MONTH_ONLY = re.compile(rf"\b(?:in|during|for|of|since)\s+{_MON}\b(?!\s*\d)")


@dataclass
class TimeInfo:
    time: TimeRange | None = None
    baseline: Any = None                        # "previous_period" | "previous_year" | TimeRange | None
    assumptions: list[str] = field(default_factory=list)


def _period_from(kind: str, m: re.Match[str]) -> str | None:
    g = m.groups()
    try:
        if kind == "date":
            y, mo, d = int(g[0]), int(g[1]), int(g[2])
            date(y, mo, d)
            return f"{y:04d}-{mo:02d}-{d:02d}"
        if kind == "month_iso":
            y, mo = int(g[0]), int(g[1])
            return f"{y:04d}-{mo:02d}" if 1 <= mo <= 12 else None
        if kind in ("quarter_iso", "year_q"):
            return f"{int(g[0]):04d}-Q{int(g[1])}"
        if kind == "q_year":
            return f"{int(g[1]):04d}-Q{int(g[0])}"
        if kind == "month_year":
            return f"{int(g[1]):04d}-{MONTHS[g[0][:3]]:02d}"
        if kind == "year":
            return f"{int(g[0]):04d}"
    except (ValueError, KeyError):
        return None
    return None


def _find_periods(text: str) -> list[tuple[int, str]]:
    claimed: list[tuple[int, int]] = []
    found: list[tuple[int, str]] = []
    for kind, rx in _PERIOD_PATTERNS:
        for m in rx.finditer(text):
            if any(not (m.end() <= a or m.start() >= b) for a, b in claimed):
                continue
            p = _period_from(kind, m)
            if p is None:
                continue
            claimed.append((m.start(), m.end()))
            found.append((m.start(), p))
    found.sort()
    return found


def _last_complete(unit: str, as_of: date) -> str:
    if unit == "month":
        end = date(as_of.year, as_of.month, calendar.monthrange(as_of.year, as_of.month)[1])
        if as_of == end:
            y, m = as_of.year, as_of.month
        elif as_of.month > 1:
            y, m = as_of.year, as_of.month - 1
        else:
            y, m = as_of.year - 1, 12
        return f"{y:04d}-{m:02d}"
    if unit == "quarter":
        q = (as_of.month - 1) // 3 + 1
        end = date(as_of.year, q * 3, calendar.monthrange(as_of.year, q * 3)[1])
        y = as_of.year
        if as_of != end:
            q -= 1
            if q == 0:
                q, y = 4, y - 1
        return f"{y:04d}-Q{q}"
    return f"{as_of.year if as_of == date(as_of.year, 12, 31) else as_of.year - 1:04d}"


def _this_unit(unit: str, as_of: date) -> str:
    if unit == "month":
        return f"{as_of.year:04d}-{as_of.month:02d}"
    if unit == "quarter":
        return f"{as_of.year:04d}-Q{(as_of.month - 1) // 3 + 1}"
    return f"{as_of.year:04d}"


def _blank(text: str, m: re.Match[str]) -> str:
    return text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]


def parse_time_info(low: str, as_of: date) -> TimeInfo:
    """`low` is the lower-cased question."""
    info = TimeInfo()
    text = low

    m = _BASE_YEAR.search(text)                         # comparison phrases first: they contain 'last year' etc.
    if m:
        info.baseline = "previous_year"
        text = _blank(text, m)
    else:
        m = _BASE_PERIOD.search(text)
        if m:
            info.baseline = "previous_period"
            text = _blank(text, m)

    periods = _find_periods(text)
    if periods:
        distinct: list[str] = []
        for _, p in periods:
            if p not in distinct:
                distinct.append(p)
        if len(distinct) >= 2:
            ordered = sorted(distinct, key=lambda p: resolve_time_range(TimeRange(period=p), as_of)[0])  # type: ignore[index]
            info.time = TimeRange(period=ordered[-1])
            info.baseline = TimeRange(period=ordered[-2])
        else:
            info.time = TimeRange(period=distinct[0])
        return info

    m = _REL_N.search(text)
    if m:
        info.time = TimeRange(last=f"{int(m.group(1))}{m.group(2)[0]}")
        return info
    m = _YTD.search(text)
    if m:
        info.time = TimeRange(start=date(as_of.year, 1, 1), end=as_of)
        return info
    m = _REL_ONE.search(text)
    if m:
        unit = m.group(1)
        if unit in ("day", "week"):
            info.time = TimeRange(last="1d" if unit == "day" else "1w")
            info.assumptions.append(f"interpreted 'last {unit}' as the trailing {'day' if unit == 'day' else '7 days'} "
                                    f"ending {as_of}")
        else:
            period = _last_complete(unit, as_of)
            info.time = TimeRange(period=period)
            info.assumptions.append(f"interpreted 'last {unit}' as {period}, the most recent complete {unit} "
                                    f"as of {as_of}")
        return info
    m = _THIS.search(text)
    if m:
        unit = m.group(1)
        if unit == "week":
            info.time = TimeRange(last="1w")
        else:
            info.time = TimeRange(period=_this_unit(unit, as_of))
            info.assumptions.append(f"interpreted 'this {unit}' as {info.time.period}, the {unit} of the last data day ({as_of})")
        return info
    m = _MONTH_ONLY.search(text)
    if m:
        mo = MONTHS[m.group(1)[:3]]
        y = as_of.year if mo <= as_of.month else as_of.year - 1
        info.time = TimeRange(period=f"{y:04d}-{mo:02d}")
        info.assumptions.append(f"no year given: used {info.time.period}, the latest {m.group(1)} on or before {as_of}")
        return info
    m = _Q_ONLY.search(text)
    if m:
        info.time = TimeRange(period=f"{as_of.year:04d}-Q{m.group(1)}")
        info.assumptions.append(f"no year given: used {info.time.period}")
    return info


# ---------------------------------------------------------------------------------------------- other signals
_GRAIN_ADJ = {"daily": "day", "weekly": "week", "monthly": "month", "quarterly": "quarter", "yearly": "year",
              "annual": "year", "annually": "year"}
_GRAIN_BY = re.compile(r"\b(?:by|per|each|every)\s+(day|week|month|quarter|year)\b")
_GRAIN_SEQ = re.compile(r"\b(day|week|month|quarter|year)[- ](?:by|over)[- ]\1\b")
_TREND = re.compile(r"\b(?:trend|over time|history|timeline|evolution|evolve)\b")
_LIMIT = re.compile(r"\b(?:top|bottom|best|worst|highest|lowest)\s+(\d{1,3})\b")
_HORIZON = re.compile(r"\bnext\s+(\d+)\s*(day|week|month|quarter)s?\b")
_HORIZON_ONE = re.compile(r"\bnext\s+(day|week|month|quarter)\b")
_DAYS = {"day": 1, "week": 7, "month": 30, "quarter": 91}


def parse_grain(text: str) -> str | None:
    for word in text.split():
        w = word.strip(".,;:!?")
        if w in _GRAIN_ADJ:
            return _GRAIN_ADJ[w]
    m = _GRAIN_BY.search(text) or _GRAIN_SEQ.search(text)
    if m:
        return m.group(1)
    if _TREND.search(text):
        return "month"
    return None


_RX_SQL = re.compile(r"^\s*(?:sql\s*:\s*)?(select|with)\b", re.I)
_RX_CATALOG = re.compile(r"\b(?:list|show|which|what)\b.*\b(?:metrics|kpis|measures)\b.*"
                         r"\b(?:available|can i ask|do you have|exist|know|supported)\b|"
                         r"^\s*(?:list|show)(?: me)?(?: all| the)?(?: available)? (?:metrics|kpis)\b")
_RX_EXPLAIN = re.compile(r"\b(?:why|what caused|what happened|what explains|reasons? for|root cause|how come)\b|"
                         r"\bexplain\b.*\b(?:drop|dip|spike|increase|decrease|decline|change|jump|fall|surge|rise|difference|gap)\b")
_RX_DESCRIBE = re.compile(r"\b(?:what is|what's|what are|define|definition|meaning of|what does .* mean|describe)\b|"
                          r"\bhow (?:is|are|do you|do we|does)\b.*\b(?:calculated|computed|measured|defined|derived)\b")
_RX_DEFINITION_WORDS = re.compile(r"\b(?:calculated|computed|defined|derived|measured|definition|meaning|mean|formula)\b")
_RX_FORECAST = re.compile(r"\b(?:forecast|predict|prediction|projection|projected|outlook)\b|"
                          r"\bnext\s+(?:\d+\s+)?(?:day|week|month|quarter)s?\b")
_RX_COMPARE = re.compile(r"\b(?:compare|compared|comparison|versus|vs|growth|grew|grow|change|changed|increase|increased|"
                         r"decrease|decreased|dropped|declined|fell|rose|delta|difference)\b")
_RX_RANK = re.compile(r"\b(?:top|bottom|best|worst|highest|lowest|most|least|largest|smallest|rank|ranking|leading|fewest)\b")
_RX_DOCS = re.compile(r"\b(?:policy|policies|procedure|handbook|playbook|guideline|guidelines|memo|postmortem|"
                      r"document|documented|who can|who is|who owns|who may|who has access|allowed to|permitted|"
                      r"permission|access to|how do i|how can i|where can i|escalat\w*|responsible for)\b")
_RX_QUANT = re.compile(r"\b(?:how many|how much|total|sum|number of|count|average|per|by|top|bottom|best|worst|"
                       r"highest|lowest|most|least)\b")


@dataclass
class Parsed:
    question: str
    intent: str = "docs"
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    time: TimeRange | None = None
    baseline: Any = None
    grain: str | None = None
    limit: int | None = None
    descending: bool = True
    horizon_days: int | None = None
    assumptions: list[str] = field(default_factory=list)


def parse_question(question: str, catalog: Catalog, as_of: date, lexicon: Lexicon | None = None) -> Parsed:
    q = question.strip()
    low = q.lower()
    lex = lexicon or Lexicon(catalog)
    tokens = tokenize(q)
    p = Parsed(question=q)

    # ---- vocabulary: metrics, grouping dimensions, filter values ----
    by_dim: dict[str, dict[str, list[str]]] = {}
    spans = find_spans(tokens, lex)
    value_idx = {k for sp in spans if sp.entry.kind == "value" for k in range(sp.start, sp.end)}
    for s in spans:
        e = s.entry
        if e.kind == "metric":
            if e.target not in p.metrics:
                p.metrics.append(e.target)
        elif e.kind == "dimension":
            if _trigger_before(tokens, s.start) and e.target not in p.dimensions:
                p.dimensions.append(e.target)
        else:
            dim, val = e.target.split("|", 1)
            slot = by_dim.setdefault(dim, {"pos": [], "neg": []})
            bucket = slot["neg"] if _negated(tokens, s.start, value_idx) else slot["pos"]
            if val not in bucket:
                bucket.append(val)
    for dim, slot in by_dim.items():
        for key, single, many in (("pos", "=", "in"), ("neg", "!=", "not_in")):
            vals = slot[key]
            if len(vals) == 1:
                p.filters.append(Filter(dimension=dim, op=single, value=vals[0]))      # type: ignore[arg-type]
            elif vals:
                p.filters.append(Filter(dimension=dim, op=many, value=list(vals)))     # type: ignore[arg-type]

    # ---- time, grain, ranking ----
    ti = parse_time_info(low, as_of)
    p.time, p.baseline = ti.time, ti.baseline
    p.assumptions.extend(ti.assumptions)
    blanked = _BASE_YEAR.sub(" ", _BASE_PERIOD.sub(" ", low))
    p.grain = parse_grain(blanked)

    words = set(re.findall(r"[a-z]+", low))
    m = _LIMIT.search(low)
    if m:
        p.limit = int(m.group(1))
    if words & ASCENDING_WORDS:
        p.descending = False
    lower_better = bool(p.metrics) and p.metrics[0] in LOWER_IS_BETTER
    if "best" in words and lower_better:
        p.descending = False
        p.assumptions.append(f"'best' means the lowest value for {p.metrics[0]}")
    if "worst" in words:
        p.descending = True if lower_better else False
        if lower_better:
            p.assumptions.append(f"'worst' means the highest value for {p.metrics[0]}")

    m = _HORIZON.search(low)
    if m:
        p.horizon_days = int(m.group(1)) * _DAYS[m.group(2)]
    else:
        m = _HORIZON_ONE.search(low)
        if m:
            p.horizon_days = _DAYS[m.group(1)]

    # ---- intent ----
    has_baseline = p.baseline is not None
    if _RX_SQL.match(q):
        p.intent = "sql"
    elif _RX_CATALOG.search(low):
        p.intent = "catalog"
    elif _RX_EXPLAIN.search(low) and p.metrics:
        p.intent = "explain"
    elif (p.metrics and _RX_DESCRIBE.search(low) and p.time is None and not has_baseline
          and not _RX_DOCS.search(low)
          and (_RX_DEFINITION_WORDS.search(low) or (not p.dimensions and not p.filters))):
        p.intent = "describe"
    elif p.metrics and _RX_FORECAST.search(low):
        p.intent = "forecast"
    elif p.metrics and (has_baseline or _RX_COMPARE.search(low)):
        p.intent = "compare"
    elif p.metrics and p.dimensions and _RX_RANK.search(low):
        p.intent = "rank"
    elif (p.metrics and _RX_DOCS.search(low) and not _RX_QUANT.search(low)
          and p.time is None and not p.filters and not p.dimensions):
        p.intent = "docs"                                  # e.g. 'who can see customer data': policy, not a number
    elif p.metrics:
        p.intent = "metric"
    else:
        p.intent = "docs"
    return p
