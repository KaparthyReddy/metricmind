"""The ForecastProvider the agent calls: fetches the asker's governed history, then predicts."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from ..agents.ports import ForecastResult, ForecastSpec
from ..catalog import MetricQuery, TimeRange
from ..errors import InvalidQuery, ToolError
from ..governance import Guard, Principal
from .predictors import Predictor, build_predictor
from .series import ADDITIVE_UNITS, fill_daily, forecastable_metrics


class GovernedForecaster:
    def __init__(self, guard: Guard, predictor: Predictor, *, history_days: int = 730, min_history: int = 120,
                 max_horizon: int = 180) -> None:
        self.guard, self.predictor = guard, predictor
        self.history_days, self.min_history, self.max_horizon = history_days, min_history, max_horizon

    def metrics(self) -> list[str]:
        return forecastable_metrics(self.guard.catalog)

    def supports(self, metric: str) -> bool:
        m = self.guard.catalog.find_metric(metric)
        return m is not None and m.unit in ADDITIVE_UNITS

    def forecast(self, principal: Principal, spec: ForecastSpec) -> ForecastResult:
        cat = self.guard.catalog
        name = cat.metric(spec.metric).name
        if not self.supports(name):
            raise InvalidQuery(f"'{name}' cannot be forecast: only additive daily metrics are supported",
                               suggestions=self.metrics())
        if not 1 <= spec.horizon_days <= self.max_horizon:
            raise InvalidQuery(f"the forecast horizon must be between 1 and {self.max_horizon} days")

        as_of = self.guard.wh.as_of()
        cap = self.guard.policies.max_rows(principal.role)
        days = min(self.history_days, cap - 1)                      # the history must fit the role's row limit
        q = MetricQuery(metrics=[name], filters=list(spec.filters), grain="day",
                        time=TimeRange(start=as_of - timedelta(days=days - 1), end=as_of))
        gr = self.guard.metric_query(principal, q, question=f"forecast {name}")
        if gr.result.truncated:
            raise ToolError("the history for this forecast was cut at your row limit")
        filled = fill_daily([(r[0], r[1]) for r in gr.result.rows], as_of)
        have = 0 if filled is None else len(filled[1])
        if filled is None or have < self.min_history:
            raise InvalidQuery(f"there is not enough history to forecast {name} for this slice: {have} day(s) of "
                               f"data, at least {self.min_history} are needed")
        values = filled[1]

        pred = self.predictor.predict(values, as_of, spec.horizon_days, name)
        notes: list[str] = [f"Based on {have} days of history ending {as_of}.", *pred.notes]
        if spec.dimensions:
            notes.append(f"A forecast covers one series at a time, so the breakdown by "
                         f"{', '.join(spec.dimensions)} was ignored. Use a filter (for example region = EMEA) to "
                         f"forecast one slice.")
        if gr.rls_tables:
            notes.append("The history behind this forecast is limited by your row-level security.")
        if gr.uncertified:
            notes.append(f"{', '.join(gr.uncertified)} is a draft metric: treat the forecast as provisional.")
        return ForecastResult(
            metric=name, unit=cat.metrics[name].unit,
            dates=[as_of + timedelta(days=i + 1) for i in range(spec.horizon_days)],
            point=[float(x) for x in pred.point], lower=[float(x) for x in pred.lower],
            upper=[float(x) for x in pred.upper], history_end=as_of, model=pred.model, backtest=pred.backtest,
            notes=notes)


def build_forecaster(settings: Any, guard: Guard) -> GovernedForecaster:
    return GovernedForecaster(guard, build_predictor(settings), history_days=settings.forecast_history_days)
