"""Train a model on a set of series, evaluate it on the held-out days, and register it."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from ..errors import CatalogError
from .evaluate import evaluate_holdout
from .registry import ModelRegistry
from .series import Series


def train_and_register(series_list: list[Series], registry: ModelRegistry, *, window: int = 56, horizon: int = 28,
                       holdout_days: int = 84, val_days: int = 56, hidden: int = 256, epochs: int = 60,
                       patience: int = 8, batch: int = 256, lr: float = 2e-3, stride: int = 2, seed: int = 0,
                       version: str | None = None, promote: bool = True,
                       progress: Callable[[int, float, float], None] | None = None) -> tuple[str, dict]:
    try:
        from .torch_model import TorchQuantileForecaster, save_model, train_model
        import torch
    except ImportError as e:
        raise CatalogError("PyTorch is not installed", suggestions=["pip install -e '.[ml]'"]) from e
    if not series_list:
        raise CatalogError("there are no series to train on")

    net, info = train_model(series_list, window=window, horizon=horizon, holdout_days=holdout_days,
                            val_days=val_days, hidden=hidden, epochs=epochs, patience=patience, batch=batch, lr=lr,
                            stride=stride, seed=seed, progress=progress)
    model = TorchQuantileForecaster(net, window, horizon)
    evaluation = evaluate_holdout(model.predict_block, series_list, window=window, horizon=horizon,
                                  holdout_days=holdout_days)
    last = max(s.end for s in series_list)
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "window": window,
            "horizon": horizon, "hidden": hidden, "quantiles": [0.1, 0.5, 0.9], "holdout_days": holdout_days,
            "val_days": val_days, "seed": seed, "series": len(series_list),
            "metrics": sorted({s.metric for s in series_list}), "last_data_day": last.isoformat(),
            "trained_through": (last.toordinal() - holdout_days and
                                datetime.fromordinal(last.toordinal() - holdout_days).date().isoformat()),
            "torch": torch.__version__, "training": {k: ([round(x, 6) for x in v] if isinstance(v, list) else v)
                                                      for k, v in info.items()},
            "evaluation": evaluation}
    v = registry.save(lambda p: save_model(net, p), meta, version=version, promote=promote)
    return v, meta
