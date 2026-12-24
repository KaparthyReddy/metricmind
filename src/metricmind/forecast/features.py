"""Model inputs (numpy only): a scale-free history window plus calendar features of the days to predict."""
from __future__ import annotations

import math
from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable

import numpy as np

from .series import Series

CAL_DIM = 9          # weekday one-hot (7) + sin and cos of the day of the year


@lru_cache(maxsize=16384)
def _cal_row(ordinal: int) -> tuple[float, ...]:
    d = date.fromordinal(ordinal)
    row = [0.0] * 7
    row[d.weekday()] = 1.0
    ang = 2.0 * math.pi * d.timetuple().tm_yday / 366.0
    return (*row, math.sin(ang), math.cos(ang))


def calendar_features(first: date, n: int) -> np.ndarray:
    o = first.toordinal()
    return np.array([_cal_row(o + i) for i in range(n)], dtype=np.float32)


def feature_dim(window: int, horizon: int) -> int:
    return window + horizon * CAL_DIM


def build_features(window: np.ndarray, next_date: date, horizon: int) -> tuple[np.ndarray, float]:
    """(model input, scale). The window is divided by its mean, so the model sees shapes, not business size."""
    w = np.asarray(window, dtype=float)
    scale = float(np.mean(w))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("the history window is empty or all zero")
    x = np.concatenate([w / scale, calendar_features(next_date, horizon).ravel()]).astype(np.float32)
    return x, scale


def split_origins(n: int, window: int, horizon: int, holdout_days: int, val_days: int,
                  stride: int = 1) -> tuple[list[int], list[int]]:
    """Forecast origins for training and validation of one series of length n. Targets of training windows end
    before the validation block, validation targets end before the final `holdout_days`, which are never used."""
    train_end = n - holdout_days - val_days
    val_end = n - holdout_days
    train = list(range(window, train_end - horizon + 1, stride))
    val = list(range(max(window, train_end), val_end - horizon + 1, 3))
    return train, val


def make_xy(series: Series, origins: Iterable[int], window: int,
            horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ss = [], [], []
    v = series.values
    for o in origins:
        w = v[o - window:o]
        scale = float(np.mean(w))
        if not math.isfinite(scale) or scale <= 0:
            continue
        x, _ = build_features(w, series.start + timedelta(days=o), horizon)
        xs.append(x)
        ys.append((v[o:o + horizon] / scale).astype(np.float32))
        ss.append(scale)
    if not xs:
        return (np.zeros((0, feature_dim(window, horizon)), np.float32), np.zeros((0, horizon), np.float32),
                np.zeros(0))
    return np.stack(xs), np.stack(ys), np.array(ss)
