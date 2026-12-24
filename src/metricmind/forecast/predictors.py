"""Predictors: numbers in, quantiles out. None of them touches data or the warehouse."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Protocol

import httpx
import numpy as np

from ..errors import ToolError
from ..logging import get_logger
from .baselines import calibrate_interval, rolling_eval, seasonal_naive, wape
from .registry import ModelRegistry

log = get_logger("metricmind.forecast")


@dataclass
class Prediction:
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    model: str
    backtest: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Predictor(Protocol):
    name: str

    def predict(self, values: np.ndarray, last_date: date, horizon: int, metric: str = "series") -> Prediction: ...


BlockFn = Callable[[np.ndarray, date], tuple[np.ndarray, np.ndarray, np.ndarray]]


def rollout(block_fn: BlockFn, values: np.ndarray, last_date: date, horizon: int, *, window: int,
            block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forecast `horizon` days with a model that predicts `block` days at a time. Later blocks are conditioned on
    the medians of earlier ones, so their intervals are widened by sqrt(block number)."""
    hist = [float(x) for x in values]
    los, mids, his = [], [], []
    produced, k = 0, 0
    while produced < horizon:
        w = np.asarray(hist[-window:], dtype=float)
        lo, mid, hi = block_fn(w, last_date + timedelta(days=produced + 1))
        f = math.sqrt(k + 1)
        take = min(block, horizon - produced)
        los.append(np.maximum(mid - (mid - lo) * f, 0.0)[:take])
        mids.append(mid[:take])
        his.append((mid + (hi - mid) * f)[:take])
        hist.extend(float(x) for x in mid[:take])
        produced += take
        k += 1
    return np.concatenate(los), np.concatenate(mids), np.concatenate(his)


class BaselinePredictor:
    """Seasonal naive (the same weekday over the last 4 weeks) with an interval from its own past errors."""
    name = "seasonal-naive"

    def predict(self, values: np.ndarray, last_date: date, horizon: int, metric: str = "series") -> Prediction:
        v = np.asarray(values, dtype=float)
        point = seasonal_naive(v, horizon)
        actual, pred = rolling_eval(v, horizon)
        q_lo, q_hi = calibrate_interval(actual, pred)
        lower, upper = np.maximum(point * (1 + q_lo), 0.0), point * (1 + q_hi)
        backtest: dict[str, float] = {}
        if len(actual):
            w = wape(actual, pred)
            if math.isfinite(w):
                inside = float(np.mean((actual >= pred * (1 + q_lo)) & (actual <= pred * (1 + q_hi))))
                backtest = {"mape": w, "baseline_mape": w, "coverage": inside}
        return Prediction(point, lower, upper, self.name, backtest,
                          ["Seasonal-naive method: the average of the same weekday over the last 4 weeks.",
                           "The interval comes from the spread of this method's own past forecast errors."])


class ModelPredictor:
    """A trained PyTorch model; its held-out evaluation (from training time) is what the answer reports."""

    def __init__(self, model: Any, meta: dict[str, Any], version: str = "") -> None:
        self.model, self.meta = model, meta
        self.name = f"torch-quantile-mlp {version}".strip()
        self._fallback = BaselinePredictor()

    def predict(self, values: np.ndarray, last_date: date, horizon: int, metric: str = "series") -> Prediction:
        L, H = int(self.meta["window"]), int(self.meta["horizon"])
        v = np.asarray(values, dtype=float)
        if len(v) < L or float(np.mean(v[-L:])) <= 0:
            p = self._fallback.predict(v, last_date, horizon, metric)
            p.notes.append("The recent history is too short or too quiet for the trained model, so the "
                           "seasonal-naive method was used instead.")
            return p
        lo, mid, hi = rollout(self.model.predict_block, v, last_date, horizon, window=L, block=H)
        ev = self.meta.get("evaluation") or {}
        stats = (ev.get("by_metric") or {}).get(metric)
        scope = f"for {metric.replace('_', ' ')}"
        if not stats:
            stats, scope = ev.get("overall"), "across all trained metrics"
        backtest: dict[str, float] = {}
        if stats:
            backtest = {"mape": float(stats["wape_model"]), "baseline_mape": float(stats["wape_seasonal_naive"]),
                        "coverage": float(stats["coverage"])}
        notes = [f"Quantile model trained on daily history; the interval is its 10th to 90th percentile. The "
                 f"evaluation covers the last {self.meta.get('holdout_days')} days of the training data, which "
                 f"the model never saw, {scope}."]
        if horizon > H:
            notes.append(f"Beyond {H} days the forecast is rolled forward in blocks of {H} days and the interval "
                         f"is widened.")
        return Prediction(mid, lo, hi, self.name, backtest, notes)


class RemotePredictor:
    """Calls the model service (`metricmind forecast serve`). It only ever receives numbers."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = 30.0,
                 client: httpx.Client | None = None) -> None:
        self.name = f"remote:{url}"
        self._client = client or httpx.Client(base_url=url.rstrip("/"), timeout=timeout)
        self._headers = {"x-api-key": api_key} if api_key else {}

    def predict(self, values: np.ndarray, last_date: date, horizon: int, metric: str = "series") -> Prediction:
        body = {"values": [float(x) for x in values], "last_date": last_date.isoformat(), "horizon": horizon,
                "metric": metric}
        try:
            r = self._client.post("/predict", json=body, headers=self._headers)
        except httpx.HTTPError as e:
            raise ToolError("the forecast service is not reachable", suggestions=["metricmind forecast serve"]) from e
        if r.status_code == 401:
            raise ToolError("the forecast service rejected the API key")
        if r.status_code >= 400:
            raise ToolError(f"the forecast service failed ({r.status_code}): {r.text[:200]}")
        d = r.json()
        return Prediction(np.array(d["point"], dtype=float), np.array(d["lower"], dtype=float),
                          np.array(d["upper"], dtype=float), str(d["model"]),
                          {k: float(x) for k, x in (d.get("backtest") or {}).items()}, list(d.get("notes") or []))


def build_local_predictor(settings: Any) -> Predictor:
    reg = ModelRegistry(settings.model_dir)
    version = reg.current_version()
    if version:
        try:
            from .torch_model import TorchQuantileForecaster
            return ModelPredictor(TorchQuantileForecaster.load(reg.path(version)), reg.meta(version), version)
        except ImportError:
            log.warning("a trained model exists but PyTorch is not installed: using the seasonal-naive method")
        except Exception:  # noqa: BLE001 - a broken model file must not take forecasting down
            log.exception("could not load model %s: using the seasonal-naive method", version)
    return BaselinePredictor()


def build_predictor(settings: Any) -> Predictor:
    if settings.forecast_url:
        return RemotePredictor(settings.forecast_url, api_key=settings.forecast_api_key)
    return build_local_predictor(settings)
