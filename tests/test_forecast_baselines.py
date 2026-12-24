import math
from datetime import date

import numpy as np
import pytest

from metricmind.forecast import BaselinePredictor, moving_average, rollout, seasonal_naive, wape
from metricmind.forecast.baselines import calibrate_interval, rolling_origins

WEEK = np.array([10.0, 12, 14, 16, 18, 30, 25])


def weekly(n, noise=0.0, seed=0):
    base = np.tile(WEEK, n // 7 + 1)[:n]
    if not noise:
        return base
    return base * (1 + np.random.default_rng(seed).normal(0, noise, n))


def test_seasonal_naive_continues_a_weekly_pattern():
    assert np.allclose(seasonal_naive(weekly(100), 20), weekly(120)[100:])


def test_seasonal_naive_averages_the_last_four_weeks():
    v = np.concatenate([weekly(21) * 5, weekly(7) * 1, weekly(7) * 2, weekly(7) * 3, weekly(7) * 4])
    assert np.allclose(seasonal_naive(v, 7), WEEK * 2.5)


def test_moving_average_and_wape():
    assert np.allclose(moving_average(np.arange(1.0, 101.0), 3), np.mean(np.arange(73.0, 101.0)))
    assert wape(np.array([10.0, 10.0]), np.array([8.0, 12.0])) == pytest.approx(0.2)
    assert math.isnan(wape(np.zeros(3), np.ones(3)))


def test_rolling_origins_end_at_the_last_observation():
    o = rolling_origins(200, 28)
    assert o[-1] == 172 and all(b - a == 7 for a, b in zip(o, o[1:])) and min(o) >= 56
    assert rolling_origins(50, 28) == []


def test_calibration_has_a_floor_and_a_default():
    lo, hi = calibrate_interval(np.ones(100), np.ones(100))
    assert (lo, hi) == (-0.02, 0.02)
    assert calibrate_interval(np.ones(5), np.ones(5)) == (-0.3, 0.3)


def test_baseline_prediction_is_well_formed():
    p = BaselinePredictor().predict(weekly(300, noise=0.08, seed=1), date(2025, 12, 31), 28, "revenue")
    assert len(p.point) == len(p.lower) == len(p.upper) == 28
    assert np.all(p.lower <= p.point + 1e-9) and np.all(p.point <= p.upper + 1e-9) and np.all(p.lower >= 0)
    assert np.all(p.upper > p.lower) and p.model == "seasonal-naive"
    assert 0.03 < p.backtest["mape"] < 0.2 and p.backtest["mape"] == p.backtest["baseline_mape"]
    assert 0.55 <= p.backtest["coverage"] <= 1.0


def test_a_clean_pattern_is_forecast_exactly():
    p = BaselinePredictor().predict(weekly(200), date(2025, 12, 31), 14)
    assert np.allclose(p.point, weekly(214)[200:]) and p.backtest["mape"] == pytest.approx(0.0, abs=1e-9)


def test_an_all_zero_history_does_not_crash():
    p = BaselinePredictor().predict(np.zeros(120), date(2025, 12, 31), 7)
    assert np.all(p.point == 0) and np.all(p.upper == 0) and p.backtest == {}


def stub(window, next_date):
    mid = np.full(28, window[-1] + 1.0)
    return mid - 1.0, mid, mid + 1.0


def test_rollout_feeds_medians_back_and_widens_later_blocks():
    lo, mid, hi = rollout(stub, np.arange(1.0, 101.0), date(2025, 12, 31), 70, window=56, block=28)
    assert len(mid) == 70 and (mid[0], mid[27], mid[28], mid[56]) == (101.0, 101.0, 102.0, 103.0)
    assert hi[0] - mid[0] == pytest.approx(1.0) and hi[28] - mid[28] == pytest.approx(math.sqrt(2))
    assert hi[56] - mid[56] == pytest.approx(math.sqrt(3)) and np.all(lo <= mid) and np.all(mid <= hi)


def test_rollout_dates_horizon_and_clamping():
    seen = []

    def fn(window, next_date):
        seen.append(next_date)
        mid = np.full(28, 5.0)
        return mid - 10.0, mid, mid + 1.0

    lo, mid, hi = rollout(fn, np.ones(60), date(2025, 12, 31), 40, window=56, block=28)
    assert seen == [date(2026, 1, 1), date(2026, 1, 29)] and len(mid) == 40 and np.all(lo == 0.0)
    assert len(rollout(fn, np.ones(60), date(2025, 12, 31), 5, window=56, block=28)[1]) == 5
