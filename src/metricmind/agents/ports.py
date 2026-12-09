"""Interfaces the agents depend on but do not implement (the forecaster arrives in a later batch)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from ..catalog import Filter
from ..governance import Principal


@dataclass
class ForecastSpec:
    metric: str
    dimensions: list[str] = field(default_factory=list)
    filters: list[Filter] = field(default_factory=list)
    horizon_days: int = 28


@dataclass
class ForecastResult:
    metric: str
    unit: str
    dates: list[date]
    point: list[float]
    lower: list[float]
    upper: list[float]
    history_end: date
    model: str
    backtest: dict[str, float] = field(default_factory=dict)     # e.g. {"mape": 0.07, "baseline_mape": 0.11}
    notes: list[str] = field(default_factory=list)


class ForecastProvider(Protocol):
    def metrics(self) -> list[str]: ...
    def supports(self, metric: str) -> bool: ...
    def forecast(self, principal: Principal, spec: ForecastSpec) -> ForecastResult: ...
