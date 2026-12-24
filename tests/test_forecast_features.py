from datetime import date, timedelta

import numpy as np
import pytest

from metricmind.forecast.features import (CAL_DIM, build_features, calendar_features, feature_dim, make_xy,
                                          split_origins)
from metricmind.forecast.series import Series, fill_daily


def test_calendar_features():
    f = calendar_features(date(2025, 12, 29), 3)                       # a Monday
    assert f.shape == (3, CAL_DIM) and [int(np.argmax(r[:7])) for r in f] == [0, 1, 2]
    ang = 2 * np.pi * 363 / 366
    assert f[0, 7] == pytest.approx(np.sin(ang), abs=1e-6) and f[0, 8] == pytest.approx(np.cos(ang), abs=1e-6)


def test_features_are_scale_free():
    w = np.arange(1.0, 57.0)
    x1, s1 = build_features(w, date(2025, 6, 1), 28)
    x2, s2 = build_features(w * 10, date(2025, 6, 1), 28)
    assert x1.shape == (feature_dim(56, 28),) and np.allclose(x1, x2) and s2 == pytest.approx(10 * s1)
    with pytest.raises(ValueError):
        build_features(np.zeros(56), date(2025, 6, 1), 28)


def test_splits_never_leak_the_holdout_or_validation_targets():
    n, L, H, hold, val = 400, 56, 28, 84, 56
    train, valid = split_origins(n, L, H, hold, val, stride=2)
    assert min(train) == L and all(b - a == 2 for a, b in zip(train, train[1:]))
    assert max(o + H - 1 for o in train) < n - hold - val
    assert min(valid) >= n - hold - val and max(o + H - 1 for o in valid) < n - hold


def test_make_xy_targets_are_the_scaled_future_and_quiet_windows_are_skipped():
    v = np.concatenate([np.zeros(60), np.arange(1.0, 241.0)])
    s = Series("x", "revenue", date(2024, 1, 1), v)
    X, Y, S = make_xy(s, [56, 100, 150], 56, 28)
    assert X.shape == (2, feature_dim(56, 28))                          # origin 56 has an all-zero window
    assert np.allclose(Y[0] * S[0], v[100:128]) and np.allclose(Y[1] * S[1], v[150:178])


def test_fill_daily():
    rows = [(date(2025, 1, 3), 5.0), (date(2025, 1, 5), 7.0), (date(2025, 1, 1), 0.0), (date(2025, 1, 4), None)]
    first, arr = fill_daily(rows, date(2025, 1, 6))
    assert first == date(2025, 1, 3) and list(arr) == [5.0, 0.0, 7.0, 0.0]
    assert fill_daily([(date(2025, 1, 1), 0.0)], date(2025, 1, 6)) is None
