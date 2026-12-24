from datetime import date

import numpy as np
import pytest

pytest.importorskip("torch")

from metricmind.config import Settings  # noqa: E402
from metricmind.forecast import ModelPredictor, ModelRegistry, build_local_predictor  # noqa: E402
from metricmind.forecast.series import Series  # noqa: E402
from metricmind.forecast.torch_model import TorchQuantileForecaster, train_model  # noqa: E402
from metricmind.forecast.train import train_and_register  # noqa: E402

WEEK = np.array([10.0, 12, 14, 16, 18, 30, 25])
CFG = dict(window=28, horizon=14, holdout_days=42, val_days=28, hidden=64, epochs=40, patience=40, batch=64,
           lr=3e-3, stride=1, seed=0)


def synth(seed, n=420, level=100.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    v = (level * np.tile(WEEK / WEEK.mean(), n // 7 + 1)[:n] * (1 + 0.0005 * t) * (1 + 0.1 * np.sin(2 * np.pi * t / 365))
         * (1 + rng.normal(0, 0.03, n)))
    return Series(f"revenue[{seed}]", "revenue", date(2024, 1, 1), np.maximum(v, 0))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    reg = ModelRegistry(tmp_path_factory.mktemp("models"))
    series = [synth(1), synth(2, level=40.0), synth(3, level=900.0)]
    version, meta = train_and_register(series, reg, version="vtest", **CFG)
    return reg, series, version, meta


def test_training_reduces_the_loss():
    net, info = train_model([synth(1), synth(2)], **{k: v for k, v in CFG.items()})
    assert info["train_loss"][-1] < info["train_loss"][0] and info["n_train"] > 0 and info["n_val"] > 0


def test_predicted_quantiles_are_ordered_and_not_negative(trained):
    reg, series, version, _ = trained
    m = TorchQuantileForecaster.load(reg.path(version))
    lo, mid, hi = m.predict_block(series[0].values[-28:], date(2025, 3, 1))
    assert lo.shape == mid.shape == hi.shape == (14,) and np.all(lo <= mid) and np.all(mid <= hi) and np.all(lo >= 0)


def test_the_registered_model_has_an_honest_evaluation(trained):
    reg, _, version, meta = trained
    assert reg.current_version() == version == meta["version"] if "version" in meta else True
    ov = reg.meta(version)["evaluation"]["overall"]
    assert 0 <= ov["wape_model"] < 0.2 and 0 <= ov["coverage"] <= 1 and ov["windows"] > 0
    assert "revenue" in reg.meta(version)["evaluation"]["by_metric"] and reg.meta(version)["holdout_days"] == 42


def test_reloading_gives_the_same_predictions(trained):
    reg, series, version, _ = trained
    a = TorchQuantileForecaster.load(reg.path(version))
    b = TorchQuantileForecaster.load(reg.path(version))
    w = series[1].values[-28:]
    assert all(np.allclose(x, y) for x, y in zip(a.predict_block(w, date(2025, 3, 1)), b.predict_block(w, date(2025, 3, 1))))


def test_the_predictor_rolls_forward_and_reports_the_stored_evaluation(trained):
    reg, series, version, _ = trained
    p = ModelPredictor(TorchQuantileForecaster.load(reg.path(version)), reg.meta(version), version)
    out = p.predict(series[0].values, date(2025, 2, 25), 40, "revenue")
    assert len(out.point) == 40 and np.all(out.lower <= out.point) and np.all(out.point <= out.upper)
    ev = reg.meta(version)["evaluation"]["by_metric"]["revenue"]
    assert out.backtest["mape"] == pytest.approx(ev["wape_model"]) and any("rolled forward" in n for n in out.notes)
    quiet = p.predict(np.zeros(100), date(2025, 2, 25), 7, "revenue")
    assert quiet.model == "seasonal-naive" and any("too short or too quiet" in n for n in quiet.notes)


def test_the_local_predictor_prefers_the_registered_model(trained):
    reg, *_ = trained
    assert build_local_predictor(Settings(model_dir=reg.base)).name.startswith("torch-quantile-mlp")
    assert build_local_predictor(Settings(model_dir=reg.base / "missing")).name == "seasonal-naive"
