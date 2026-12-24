"""Held-out evaluation: a model against two baselines on days it never saw during training."""
from __future__ import annotations

from datetime import timedelta
from typing import Callable

import numpy as np

from .baselines import moving_average, seasonal_naive
from .series import Series

BlockFn = Callable[[np.ndarray, "date"], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _new() -> dict[str, float]:
    return {"actual": 0.0, "model": 0.0, "snaive": 0.0, "ma": 0.0, "inside": 0.0, "cells": 0.0, "windows": 0.0}


def _summary(a: dict[str, float]) -> dict[str, float] | None:
    if a["actual"] <= 0 or a["cells"] <= 0:
        return None
    return {"wape_model": a["model"] / a["actual"], "wape_seasonal_naive": a["snaive"] / a["actual"],
            "wape_moving_average": a["ma"] / a["actual"], "coverage": a["inside"] / a["cells"],
            "windows": int(a["windows"])}


def evaluate_holdout(block_fn: BlockFn, series_list: list[Series], *, window: int, horizon: int,
                     holdout_days: int, step: int = 7) -> dict:
    by_metric: dict[str, dict[str, float]] = {}
    total = _new()
    for s in series_list:
        v, n = s.values, len(s.values)
        for o in range(n - holdout_days, n - horizon + 1, step):
            if o < window:
                continue
            w = v[o - window:o]
            if float(np.mean(w)) <= 0:
                continue
            actual = v[o:o + horizon]
            lo, mid, hi = block_fn(w, s.start + timedelta(days=o))
            parts = {"actual": float(np.sum(np.abs(actual))),
                     "model": float(np.sum(np.abs(actual - mid))),
                     "snaive": float(np.sum(np.abs(actual - seasonal_naive(v[:o], horizon)))),
                     "ma": float(np.sum(np.abs(actual - moving_average(v[:o], horizon)))),
                     "inside": float(np.sum((actual >= lo) & (actual <= hi))), "cells": float(horizon),
                     "windows": 1.0}
            for acc in (by_metric.setdefault(s.metric, _new()), total):
                for k, x in parts.items():
                    acc[k] += x
    return {"by_metric": {m: sm for m, a in by_metric.items() if (sm := _summary(a))},
            "overall": _summary(total), "holdout_days": holdout_days, "horizon": horizon}
