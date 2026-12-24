"""Daily time series: gap filling, and the training set built from the certified metric definitions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

import numpy as np

from ..catalog import Catalog, MetricQuery, TimeRange, compile_query

ADDITIVE_UNITS = ("currency", "count", "units")


@dataclass
class Series:
    name: str
    metric: str
    start: date
    values: np.ndarray

    @property
    def end(self) -> date:
        return self.start + timedelta(days=len(self.values) - 1)


def forecastable_metrics(catalog: Catalog) -> list[str]:
    return [m.name for m in catalog.metrics.values() if m.unit in ADDITIVE_UNITS]


def fill_daily(rows: Iterable[tuple[date, float | None]], end: date) -> tuple[date, np.ndarray] | None:
    """(first day, one value per day up to `end`): days without a row count as zero, leading zeros are dropped
    (a channel that did not exist yet). None when every value is zero."""
    by_day = {d: float(v) for d, v in rows if v is not None}
    days = sorted(d for d, v in by_day.items() if v != 0.0)
    if not days:
        return None
    first = days[0]
    n = (end - first).days + 1
    arr = np.zeros(n, dtype=float)
    for d, v in by_day.items():
        i = (d - first).days
        if 0 <= i < n:
            arr[i] = v
    return first, arr


def build_training_series(catalog: Catalog, wh, metrics: Iterable[str],
                          dims: Iterable[str] = ("region", "channel", "category"), *, min_len: int = 250) -> list[Series]:
    """The offline training set: each metric overall and sliced by the given dimensions, one daily series per slice.
    Uses the same certified definitions as every answer (through the compiler), as an operator job."""
    as_of = wh.as_of()
    out: list[Series] = []
    for metric in metrics:
        name = catalog.metric(metric).name
        available = set(catalog.available_dimensions([name]))
        for dim in [None, *[d for d in dims if d in available]]:
            q = MetricQuery(metrics=[name], dimensions=[dim] if dim else [], grain="day",
                            time=TimeRange(start=date(2000, 1, 1), end=as_of))
            cq = compile_query(catalog, q, as_of=as_of, max_rows=2_000_000)
            res = wh.execute(cq.sql, cq.params, max_rows=2_000_000, timeout_s=300)
            groups: dict[str, list[tuple[date, float]]] = {}
            for row in res.rows:
                key, day, val = (str(row[0]), row[1], row[2]) if dim else ("all", row[0], row[1])
                groups.setdefault(key, []).append((day, val))
            for key, rows in sorted(groups.items()):
                filled = fill_daily(rows, as_of)
                if filled is None or len(filled[1]) < min_len:
                    continue
                label = name if dim is None else f"{name}[{dim}={key}]"
                out.append(Series(name=label, metric=name, start=filled[0], values=filled[1]))
    return out
