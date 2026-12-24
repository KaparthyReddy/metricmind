"""The PyTorch quantile forecaster. Imported only when torch is installed."""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from .features import CAL_DIM, build_features, feature_dim, make_xy, split_origins
from .series import Series

QUANTILES = (0.1, 0.5, 0.9)


class QuantileMLP(nn.Module):
    """History window + calendar of the target days -> 10th, 50th and 90th percentile for each target day.
    The quantiles cannot cross: lower = median - softplus(a), upper = median + softplus(b)."""

    def __init__(self, window: int, horizon: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(feature_dim(window, horizon), hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, horizon * 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x).view(-1, self.horizon, 3)
        mid = out[..., 0]
        return torch.stack([mid - nn.functional.softplus(out[..., 1]), mid,
                            mid + nn.functional.softplus(out[..., 2])], dim=-1)


def pinball(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    q = torch.tensor(QUANTILES, dtype=pred.dtype, device=pred.device)
    err = target.unsqueeze(-1) - pred
    return torch.maximum(q * err, (q - 1) * err).mean()


def train_model(series_list: list[Series], *, window: int = 56, horizon: int = 28, holdout_days: int = 84,
                val_days: int = 56, hidden: int = 256, dropout: float = 0.1, epochs: int = 60, patience: int = 8,
                batch: int = 256, lr: float = 2e-3, stride: int = 2, seed: int = 0,
                progress: Callable[[int, float, float], None] | None = None) -> tuple[QuantileMLP, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xt, yt, xv, yv = [], [], [], []
    for s in series_list:
        tr, va = split_origins(len(s.values), window, horizon, holdout_days, val_days, stride)
        x, y, _ = make_xy(s, tr, window, horizon)
        xt.append(x), yt.append(y)
        x, y, _ = make_xy(s, va, window, horizon)
        xv.append(x), yv.append(y)
    Xt, Yt = torch.from_numpy(np.concatenate(xt)), torch.from_numpy(np.concatenate(yt))
    Xv, Yv = torch.from_numpy(np.concatenate(xv)), torch.from_numpy(np.concatenate(yv))
    if len(Xt) == 0:
        raise ValueError("there are no training windows: the series are too short")

    net = QuantileMLP(window, horizon, hidden, dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, best_state, best_epoch, bad = float("inf"), copy.deepcopy(net.state_dict()), 0, 0
    train_hist: list[float] = []
    val_hist: list[float] = []
    for epoch in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = torch.from_numpy(perm[i:i + batch])
            opt.zero_grad()
            loss = pinball(net(Xt[idx]), Yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(idx)
        train_loss = total / len(perm)
        net.eval()
        with torch.no_grad():
            val_loss = float(pinball(net(Xv), Yv)) if len(Xv) else train_loss
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        if progress:
            progress(epoch + 1, train_loss, val_loss)
        if val_loss < best - 1e-6:
            best, best_state, best_epoch, bad = val_loss, copy.deepcopy(net.state_dict()), epoch + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"train_loss": train_hist, "val_loss": val_hist, "epochs_run": len(train_hist),
                 "best_epoch": best_epoch, "n_train": int(len(Xt)), "n_val": int(len(Xv))}


def save_model(net: QuantileMLP, path: Path) -> None:
    torch.save(net.state_dict(), path)


class TorchQuantileForecaster:
    def __init__(self, net: QuantileMLP, window: int, horizon: int) -> None:
        self.net, self.window, self.horizon = net.eval(), window, horizon

    @classmethod
    def load(cls, directory: str | Path) -> "TorchQuantileForecaster":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        net = QuantileMLP(meta["window"], meta["horizon"], meta["hidden"])
        net.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        return cls(net, meta["window"], meta["horizon"])

    def predict_block(self, window: np.ndarray, next_date: date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, scale = build_features(np.asarray(window, dtype=float)[-self.window:], next_date, self.horizon)
        with torch.no_grad():
            out = self.net(torch.from_numpy(x).unsqueeze(0))[0].numpy().astype(float)
        out = np.maximum(out * scale, 0.0)
        return out[:, 0], out[:, 1], out[:, 2]
