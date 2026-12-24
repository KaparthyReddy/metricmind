"""Baseline forecasters and error measures (numpy only)."""
from __future__ import annotations

import math

import numpy as np

PERIOD = 7


def seasonal_naive(values: np.ndarray, horizon: int, weeks: int = 4) -> np.ndarray:
    """Each future day gets the average of the same weekday over the last `weeks` weeks."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < PERIOD:
        return np.full(horizon, float(v.mean()) if n else 0.0)
    weeks = max(1, min(weeks, n // PERIOD))
    base = np.stack([v[n - PERIOD * k: n - PERIOD * k + PERIOD] for k in range(1, weeks + 1)])
    profile = base.mean(axis=0)
    return np.array([profile[h % PERIOD] for h in range(horizon)], dtype=float)


def moving_average(values: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return np.full(horizon, float(v[-window:].mean()) if len(v) else 0.0)


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    """Weighted absolute percentage error: sum |error| / sum |actual| (stable when some days are near zero)."""
    a = np.asarray(actual, dtype=float)
    denom = float(np.sum(np.abs(a)))
    return float(np.sum(np.abs(a - np.asarray(pred, dtype=float))) / denom) if denom > 0 else math.nan


def rolling_origins(n: int, horizon: int, *, span: int = 84, step: int = 7, min_train: int = 56) -> list[int]:
    """Forecast origins (indices) for a rolling evaluation; the last one ends exactly at the last observation."""
    last = n - horizon
    first = max(min_train, last - span)
    if last < first:
        return []
    return list(range(last, first - 1, -step))[::-1]


def rolling_eval(values: np.ndarray, horizon: int, *, span: int = 84, step: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Seasonal-naive forecasts from rolling origins over the recent past: (actuals, predictions) flattened."""
    v = np.asarray(values, dtype=float)
    h = min(horizon, 28)
    acts, preds = [], []
    for o in rolling_origins(len(v), h, span=span, step=step):
        preds.append(seasonal_naive(v[:o], h))
        acts.append(v[o:o + h])
    if not acts:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(acts), np.concatenate(preds)


def calibrate_interval(actual: np.ndarray, pred: np.ndarray, *, lo_q: float = 0.1, hi_q: float = 0.9,
                       min_cells: int = 30) -> tuple[float, float]:
    """Relative error quantiles of past forecasts: lower = point * (1 + q_lo), upper = point * (1 + q_hi)."""
    mask = pred > 0
    if int(mask.sum()) < min_cells:
        return -0.3, 0.3
    rel = (actual[mask] - pred[mask]) / pred[mask]
    return min(float(np.quantile(rel, lo_q)), -0.02), max(float(np.quantile(rel, hi_q)), 0.02)
