from datetime import date

import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401
from pydantic import BaseModel

from metricmind.agents import ForecastResult, ToolCall, ToolContext, run_tool
from metricmind.agents.tools import TOOLS, previous_calendar, shift_period_year
from metricmind.governance import Principal
from metricmind.governance.docs_guard import DocsGuard


@pytest.fixture()
def make_ctx(guard, doc_index, catalog, wh, policies):
    def make(role="analyst", *, docs=True, forecaster=None):
        dg = DocsGuard(index=doc_index, policies=policies, audit=guard.audit) if docs else None
        return ToolContext(principal=Principal("tester", role), guard=guard, catalog=catalog, as_of=wh.as_of(),
                           docs=dg, forecaster=forecaster, request_id="r1", question="q",
                           doc_min_dense=0.30, doc_min_bm25=5.0)
    return make


def call(tool, **args):
    return ToolCall(id="s1", tool=tool, args=args)


# ------------------------------------------------------------------ metric_query / sql
def test_metric_query_tool(make_ctx):
    obs = run_tool(make_ctx(), call("metric_query", metrics=["revenue"], dimensions=["region"], time={"period": "2025"}))
    d = obs.data
    assert obs.ok and obs.kind == "table" and obs.step == "s1" and obs.tool == "metric_query"
    assert d["columns"] == ["region", "revenue"] and d["units"] == {"region": "text", "revenue": "currency"}
    assert len(d["rows"]) == 4 and d["time_range"] == ["2025-01-01", "2025-12-31"] and d["as_of"] == "2025-12-31"
    assert "fact_sales" in d["tables"] and obs.queries[0]["sql"].startswith("WITH")
    assert {r[1] for r in d["rows"]} <= set(obs.numbers) and 4.0 in obs.numbers
    assert obs.uncertified == [] and "revenue by region" in obs.summary


def test_draft_metrics_are_flagged_and_dates_are_json_safe(make_ctx):
    obs = run_tool(make_ctx(), call("metric_query", metrics=["units_per_order"], grain="month", time={"period": "2025-Q1"}))
    assert obs.ok and obs.uncertified == ["units_per_order"]
    assert obs.data["rows"][0][0] == "2025-01-01" and obs.data["units"]["month"] == "date"


def test_sql_tool_is_governed(make_ctx):
    ok = run_tool(make_ctx(), call("sql", sql="SELECT region, COUNT(*) AS n FROM dim_store GROUP BY 1"))
    assert ok.ok and dict(ok.data["rows"]) == {"NA": 11, "EMEA": 13, "APAC": 12, "LATAM": 4}
    bad = run_tool(make_ctx(), call("sql", sql="SELECT email FROM dim_customer"))
    assert not bad.ok and bad.error["code"] == "policy_violation" and not bad.recoverable and bad.kind == "error"
    assert not run_tool(make_ctx("viewer"), call("sql", sql="SELECT 1")).ok


def test_governance_refusals_are_observations_not_exceptions(make_ctx):
    obs = run_tool(make_ctx("regional_manager_emea"), call("metric_query", metrics=["roas"], dimensions=["channel"]))
    assert not obs.ok and obs.error["code"] == "policy_violation" and "fact_marketing" in obs.error["message"]
    obs = run_tool(make_ctx("exec"), call("metric_query", metrics=["units_per_order"]))
    assert not obs.ok and obs.error["code"] == "access_denied" and not obs.recoverable


def test_fixable_errors_are_marked_recoverable(make_ctx):
    obs = run_tool(make_ctx(), call("metric_query", metrics=["revnue"]))
    assert not obs.ok and obs.recoverable and "revenue" in obs.error["suggestions"]
    obs = run_tool(make_ctx(), call("metric_query", metrics=["marketing_spend"], dimensions=["region"]))
    assert obs.recoverable and "channel" in obs.error["suggestions"]
    obs = run_tool(make_ctx(), call("metric_query", metrics=["revenue"], filters=[{"dimension": "channel", "value": "pigeon"}]))
    assert obs.recoverable


def test_bad_arguments_and_unknown_tools(make_ctx):
    obs = run_tool(make_ctx(), call("metric_query"))                                  # metrics is required
    assert not obs.ok and obs.error["code"] == "invalid_arguments" and obs.recoverable
    obs = run_tool(make_ctx(), call("metric_query", metrics=["revenue"], grain="fortnight"))
    assert obs.error["code"] == "invalid_arguments"
    obs = run_tool(make_ctx(), call("drop_everything"))
    assert not obs.ok and obs.error["code"] == "unknown_tool" and not obs.recoverable
    assert "metric_query" in obs.error["suggestions"]


# ------------------------------------------------------------------ metric_compare
def manual(wh, region, a, b):
    return wh.execute(f"SELECT SUM(f.net_amount) FROM fact_sales f JOIN dim_store s USING (store_id) "
                      f"WHERE s.region = '{region}' AND f.order_date BETWEEN '{a}' AND '{b}'").scalar()


def test_compare_by_region_against_the_previous_calendar_month(make_ctx, wh):
    obs = run_tool(make_ctx(), call("metric_compare", metrics=["revenue"], dimensions=["region"], time={"period": "2025-08"}))
    d = obs.data
    assert obs.ok and obs.kind == "compare"
    assert d["current_range"] == ["2025-08-01", "2025-08-31"] and d["baseline_range"] == ["2025-07-01", "2025-07-31"]
    assert d["columns"] == ["region", "revenue__current", "revenue__baseline", "revenue__delta", "revenue__pct"]
    assert d["roles"]["revenue__pct"] == "pct" and len(obs.queries) == 2 and len(d["rows"]) == 4
    for region, cur, base, delta, pct in d["rows"]:
        assert cur == pytest.approx(manual(wh, region, "2025-08-01", "2025-08-31"), rel=1e-9)
        assert base == pytest.approx(manual(wh, region, "2025-07-01", "2025-07-31"), rel=1e-9)
        assert delta == pytest.approx(cur - base) and pct == pytest.approx(delta / base)
    deltas = [abs(r[3]) for r in d["rows"]]
    assert deltas == sorted(deltas, reverse=True)                                    # biggest movers first


def test_compare_baselines(make_ctx):
    ctx = make_ctx()
    year = run_tool(ctx, call("metric_compare", metrics=["revenue"], time={"period": "2025-Q3"}, baseline="previous_year"))
    assert year.data["baseline_range"] == ["2024-07-01", "2024-09-30"] and len(year.data["rows"]) == 1
    prev = run_tool(ctx, call("metric_compare", metrics=["revenue"], time={"period": "2025-Q1"}))
    assert prev.data["baseline_range"] == ["2024-10-01", "2024-12-31"]
    explicit = run_tool(ctx, call("metric_compare", metrics=["revenue"], time={"period": "2025"}, baseline={"period": "2023"}))
    assert explicit.data["baseline_range"] == ["2023-01-01", "2023-12-31"]
    trailing = run_tool(ctx, call("metric_compare", metrics=["revenue"], time={"last": "30d"}))
    assert trailing.data["current_range"] == ["2025-12-02", "2025-12-31"]
    assert trailing.data["baseline_range"] == ["2025-11-02", "2025-12-01"]
    yoy_trailing = run_tool(ctx, call("metric_compare", metrics=["revenue"], time={"last": "30d"}, baseline="previous_year"))
    assert yoy_trailing.data["baseline_range"] == ["2024-12-02", "2024-12-31"]


def test_compare_needs_a_period(make_ctx):
    obs = run_tool(make_ctx(), call("metric_compare", metrics=["revenue"], time={}))
    assert not obs.ok and obs.error["code"] == "invalid_query" and obs.recoverable
    assert run_tool(make_ctx(), call("metric_compare", metrics=["revenue"])).error["code"] == "invalid_arguments"


def test_compare_ratio_metrics_and_missing_groups(make_ctx):
    obs = run_tool(make_ctx(), call("metric_compare", metrics=["return_rate"], time={"period": "2025-Q1"}, dimensions=["category"]))
    assert obs.ok and obs.data["units"]["return_rate__delta"] == "ratio"
    top = obs.data["rows"][0]
    assert top[0] == "Outerwear" and top[3] > 0.05                                    # the planted spike is the biggest mover
    obs = run_tool(make_ctx(), call("metric_compare", metrics=["orders"], dimensions=["channel"], time={"period": "2024-06"},
                                    baseline="previous_year", filters=[{"dimension": "region", "value": "APAC"}]))
    rows = {r[0]: r for r in obs.data["rows"]}
    cur, base, delta, pct = rows["marketplace"][1:5]
    assert cur > 0 and base == 0 and delta == cur and pct is None      # absent a year earlier: no percentage


def test_compare_respects_row_level_security(make_ctx, wh):
    obs = run_tool(make_ctx("regional_manager_emea"), call("metric_compare", metrics=["revenue"], dimensions=["region"],
                                                           time={"period": "2025-08"}))
    assert obs.ok and [r[0] for r in obs.data["rows"]] == ["EMEA"] and "fact_sales" in obs.rls_tables


def test_period_helpers():
    assert previous_calendar("2025-08") == "2025-07" and previous_calendar("2025-01") == "2024-12"
    assert previous_calendar("2025-Q1") == "2024-Q4" and previous_calendar("2025-Q3") == "2025-Q2"
    assert previous_calendar("2025") == "2024" and previous_calendar("2025-08-14") is None
    assert shift_period_year("2025-Q3") == "2024-Q3" and shift_period_year("2025-08-14") == "2024-08-14"


# ------------------------------------------------------------------ documents, definitions
def test_doc_search_tool_flags_relevance(make_ctx):
    obs = run_tool(make_ctx(), call("doc_search", query="why did online orders in EMEA drop in August 2025"))
    assert obs.ok and obs.kind == "docs"
    hits = obs.data["hits"]
    assert hits[0]["doc_id"] == "postmortem-inc-2417" and hits[0]["relevant"] and obs.data["relevant"] >= 1
    assert "postmortem-inc-2417" in obs.summary
    nothing = run_tool(make_ctx(), call("doc_search", query="Project Atlas acquisition Northwind Footwear"))
    assert nothing.ok and nothing.data["relevant"] == 0 and all(h["doc_id"] != "board-strategy-2026" for h in nothing.data["hits"])
    exec_ = run_tool(make_ctx("exec"), call("doc_search", query="Project Atlas acquisition Northwind Footwear"))
    assert exec_.data["hits"][0]["doc_id"] == "board-strategy-2026" and exec_.data["hits"][0]["relevant"]


def test_doc_search_marks_suspicious_content(make_ctx):
    obs = run_tool(make_ctx(), call("doc_search", query="Voltix supplier newsletter delivery windows", k=6))
    assert obs.ok and "collector.example.net" not in str(obs.data)
    assert any(h["trust"] == "external" for h in obs.data["hits"])


def test_doc_search_without_an_index(make_ctx):
    obs = run_tool(make_ctx(docs=False), call("doc_search", query="returns policy"))
    assert not obs.ok and obs.error["code"] == "tool_error" and not obs.recoverable
    assert not run_tool(make_ctx(), call("doc_search", query="x")).ok                 # 1 character is too short


def test_describe_metric(make_ctx):
    obs = run_tool(make_ctx(), call("describe_metric", metric="gross margin percentage"))
    d = obs.data
    assert obs.ok and obs.kind == "definition" and d["name"] == "gross_margin_pct" and d["certified"]
    assert d["formula"] == "gross_margin / revenue" and d["built_from"] == ["revenue", "cogs"] and d["unit"] == "ratio"
    draft = run_tool(make_ctx(), call("describe_metric", metric="units_per_order"))
    assert draft.uncertified == ["units_per_order"] and draft.notes
    bad = run_tool(make_ctx(), call("describe_metric", metric="revnue"))
    assert not bad.ok and bad.recoverable and "revenue" in bad.error["suggestions"]


def test_list_metrics(make_ctx, catalog):
    obs = run_tool(make_ctx(), call("list_metrics"))
    assert obs.ok and len(obs.data["metrics"]) == len(catalog.metrics)


# ------------------------------------------------------------------ forecast (with a stand-in provider)
class FakeForecaster:
    def metrics(self):
        return ["revenue"]

    def supports(self, metric):
        return metric == "revenue"

    def forecast(self, principal, spec):
        assert spec.metric == "revenue" and spec.horizon_days == 2
        return ForecastResult(metric="revenue", unit="currency", dates=[date(2026, 1, 1), date(2026, 1, 2)],
                              point=[100.0, 110.0], lower=[90.0, 95.0], upper=[110.0, 125.0],
                              history_end=date(2025, 12, 31), model="fake", backtest={"mape": 0.05}, notes=["a note"])


def test_forecast_tool(make_ctx):
    obs = run_tool(make_ctx(forecaster=FakeForecaster()), call("forecast", metric="net sales", horizon_days=2))
    assert obs.ok and obs.kind == "forecast" and obs.data["rows"][0] == ["2026-01-01", 100.0, 90.0, 110.0]
    assert 0.05 in obs.numbers and 125.0 in obs.numbers and obs.notes == ["a note"] and obs.data["model"] == "fake"
    bad = run_tool(make_ctx(forecaster=FakeForecaster()), call("forecast", metric="orders"))
    assert not bad.ok and bad.recoverable and bad.error["suggestions"] == ["revenue"]
    none = run_tool(make_ctx(), call("forecast", metric="revenue"))
    assert not none.ok and "not enabled" in none.error["message"] and not none.recoverable


# ------------------------------------------------------------------ robustness
def test_a_crashing_tool_becomes_an_observation(make_ctx):
    class Args(BaseModel):
        pass

    def boom(ctx, a):
        raise RuntimeError("kaboom")

    from metricmind.agents.tools import Tool
    obs = run_tool(make_ctx(), call("boom"), {"boom": Tool("boom", "x", Args, boom)})
    assert not obs.ok and obs.error["code"] == "internal_error" and "kaboom" not in obs.error["message"]


def test_tool_registry_is_complete():
    assert set(TOOLS) == {"metric_query", "metric_compare", "doc_search", "describe_metric", "list_metrics", "forecast", "sql"}
    assert TOOLS["sql"].needs_sql and all(t.description for t in TOOLS.values())
