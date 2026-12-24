from datetime import date, timedelta

import numpy as np
import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401

from metricmind.agents import Agent, ForecastSpec, InMemoryStore, SessionMemory
from metricmind.catalog import Filter
from metricmind.config import Settings
from metricmind.errors import AccessDenied, InvalidQuery
from metricmind.forecast import BaselinePredictor, GovernedForecaster
from metricmind.governance import Principal
from metricmind.governance.docs_guard import DocsGuard

ANN = Principal("ann", "analyst")


@pytest.fixture()
def provider(guard):
    return GovernedForecaster(guard, BaselinePredictor())


def spec(metric="revenue", horizon=14, **kw):
    return ForecastSpec(metric=metric, horizon_days=horizon, **kw)


def test_the_forecast_is_well_formed(provider):
    r = provider.forecast(ANN, spec("net sales"))
    assert r.metric == "revenue" and r.unit == "currency" and r.history_end == date(2025, 12, 31)
    assert r.dates == [date(2026, 1, 1) + timedelta(days=i) for i in range(14)]
    assert all(lo <= p <= hi for lo, p, hi in zip(r.lower, r.point, r.upper)) and min(r.lower) >= 0
    assert r.model == "seasonal-naive" and {"mape", "baseline_mape", "coverage"} <= set(r.backtest)
    assert any("days of history ending 2025-12-31" in n for n in r.notes)


def test_the_level_matches_the_recent_past(provider, wh):
    last28 = wh.execute("SELECT SUM(net_amount) FROM fact_sales WHERE order_date BETWEEN '2025-12-04' AND '2025-12-31'").scalar() / 28
    assert np.mean(provider.forecast(ANN, spec()).point) == pytest.approx(last28, rel=1e-6)


def test_history_is_fetched_through_the_access_policy(provider, guard):
    emea = provider.forecast(Principal("rm", "regional_manager_emea"), spec())
    everyone = provider.forecast(ANN, spec())
    assert np.mean(emea.point) < np.mean(everyone.point) and any("row-level" in n for n in emea.notes)
    assert provider.forecast(Principal("v", "viewer"), spec()).metric == "revenue"        # a 200-row cap still works
    last = [r for r in guard.audit.read_all() if r["action"] == "metric_query"][-1]
    assert last["question"] == "forecast revenue"


def test_filters_narrow_the_slice(provider):
    emea = provider.forecast(ANN, spec(filters=[Filter(dimension="region", op="=", value="EMEA")]))
    assert np.mean(emea.point) < np.mean(provider.forecast(ANN, spec()).point)


def test_refusals_and_errors(provider, guard):
    with pytest.raises(AccessDenied):
        provider.forecast(Principal("e", "exec"), spec("units_per_order"))
    with pytest.raises(InvalidQuery) as e:
        provider.forecast(ANN, spec("return_rate"))
    assert "revenue" in e.value.suggestions
    for h in (0, 181):
        with pytest.raises(InvalidQuery):
            provider.forecast(ANN, spec(horizon=h))
    with pytest.raises(InvalidQuery, match="history"):
        GovernedForecaster(guard, BaselinePredictor(), min_history=5000).forecast(ANN, spec())


def test_breakdowns_are_ignored_with_a_note(provider):
    r = provider.forecast(ANN, spec(dimensions=["region"]))
    assert any("breakdown by region was ignored" in n for n in r.notes)


def test_the_agent_forecasts_and_the_answer_verifies(guard, doc_index, policies, catalog, provider):
    agent = Agent(guard=guard, catalog=catalog, docs=DocsGuard(index=doc_index, policies=policies, audit=guard.audit),
                  settings=Settings(llm_backend="heuristic", agent_llm_mode="never", agent_llm_summary=False),
                  forecaster=provider, memory=SessionMemory(InMemoryStore()))
    a = agent.ask("forecast revenue for the next 2 weeks", ANN)
    assert a.status == "ok" and a.verified and a.evidence[0]["kind"] == "forecast"
    assert "Expected total over the period" in a.text and "80% prediction interval" in a.text
    assert "weighted average error" in a.text and len(a.evidence[0]["data"]["rows"]) == 14
    b = agent.ask("forecast revenue by region for the next week", ANN)
    assert b.status == "ok" and b.verified and "breakdown by region was ignored" in b.text
