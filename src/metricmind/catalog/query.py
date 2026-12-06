"""The typed query specification (what the LLM or a user asks for) and time-range resolution."""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

from ..errors import InvalidQuery

Scalar = Union[str, int, float]
Op = Literal["=", "!=", "in", "not_in", ">", ">=", "<", "<=", "between", "contains"]
Grain = Literal["day", "week", "month", "quarter", "year"]

_LAST_RE = re.compile(r"^(\d{1,4})([dwmy])$", re.I)


class Filter(BaseModel):
    dimension: str
    op: Op = "="
    value: Union[Scalar, list[Scalar]]

    @model_validator(mode="after")
    def _shape(self) -> "Filter":
        if self.op in ("in", "not_in"):
            if not isinstance(self.value, list) or not self.value:
                raise ValueError(f"operator '{self.op}' needs a non-empty list")
        elif self.op == "between":
            if not isinstance(self.value, list) or len(self.value) != 2:
                raise ValueError("operator 'between' needs exactly two values")
        elif isinstance(self.value, list):
            raise ValueError(f"operator '{self.op}' takes a single value")
        return self


class TimeRange(BaseModel):
    """Exactly one way to say when: trailing window (last='90d'|'12w'|'6m'|'1y'), a calendar
    period (period='2025'|'2025-Q3'|'2025-08'|'2025-08-14'), or explicit start/end dates."""

    start: Optional[date] = None
    end: Optional[date] = None
    last: Optional[str] = None
    period: Optional[str] = None

    @model_validator(mode="after")
    def _exclusive(self) -> "TimeRange":
        if sum([bool(self.last), bool(self.period), bool(self.start or self.end)]) > 1:
            raise ValueError("use only one of: last, period, start/end")
        if self.last and not _LAST_RE.match(self.last):
            raise ValueError("last must look like 90d, 12w, 6m or 1y")
        return self

    def is_empty(self) -> bool:
        return not (self.last or self.period or self.start or self.end)


class OrderBy(BaseModel):
    field: str
    desc: bool = True


class MetricQuery(BaseModel):
    metrics: list[str] = Field(min_length=1)
    dimensions: list[str] = Field(default_factory=list)
    grain: Optional[Grain] = None
    filters: list[Filter] = Field(default_factory=list)
    time: TimeRange = Field(default_factory=TimeRange)
    order_by: list[OrderBy] = Field(default_factory=list)
    limit: Optional[int] = Field(default=None, ge=1)


def add_months(d: date, n: int) -> date:
    y, m0 = divmod(d.year * 12 + (d.month - 1) + n, 12)
    m = m0 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def _period_bounds(p: str) -> tuple[date, date]:
    p = p.strip()
    if re.fullmatch(r"\d{4}", p):
        y = int(p)
        return date(y, 1, 1), date(y, 12, 31)
    m = re.fullmatch(r"(\d{4})-(0[1-9]|1[0-2])", p)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        return date(y, mo, 1), date(y, mo, calendar.monthrange(y, mo)[1])
    m = re.fullmatch(r"(\d{4})-[Qq]([1-4])", p)
    if m:
        y, q = int(m.group(1)), int(m.group(2))
        first, last = (q - 1) * 3 + 1, (q - 1) * 3 + 3
        return date(y, first, 1), date(y, last, calendar.monthrange(y, last)[1])
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", p)
    if m:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return d, d
    raise InvalidQuery(f"cannot read the period '{p}'", suggestions=["2025", "2025-Q3", "2025-08", "2025-08-14"])


def resolve_time_range(tr: TimeRange, as_of: date) -> tuple[date, date] | None:
    """Turn a TimeRange into inclusive (start, end) dates. Trailing windows end at `as_of`, the
    last day of data, so answers do not depend on the wall clock."""
    if tr.last:
        m = _LAST_RE.match(tr.last)
        assert m is not None
        n, unit = int(m.group(1)), m.group(2).lower()
        if n < 1:
            raise InvalidQuery("the trailing window must be at least 1")
        if unit == "d":
            start = as_of - timedelta(days=n - 1)
        elif unit == "w":
            start = as_of - timedelta(days=7 * n - 1)
        elif unit == "m":
            start = add_months(as_of, -n) + timedelta(days=1)
        else:
            start = add_months(as_of, -12 * n) + timedelta(days=1)
        return start, as_of
    if tr.period:
        return _period_bounds(tr.period)
    if tr.start or tr.end:
        start, end = tr.start or date(1970, 1, 1), tr.end or as_of
        if start > end:
            raise InvalidQuery("the start date is after the end date")
        return start, end
    return None
