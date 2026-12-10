from datetime import date

import pytest

from metricmind.agents import PlanContext, TOOLS, build_plan, parse_question

AS_OF = date(2025, 12, 31)


@pytest.fixture()
def plan(catalog):
    def make(question, **ctx):
        p = parse_question(question, catalog, AS_OF)
        return build_plan(p, catalog, PlanContext(as_of=AS_OF, **ctx))
    return make


def tools(pl):
    return [s.tool for s in pl.steps]


def test_metric_plan(plan):
    pl = plan("revenue by region last 12 months")
    assert pl.intent == "metric" and tools(pl) == ["metric_query"]
    assert pl.steps[0].args == {"metrics": ["revenue"], "dimensions": ["region"], "filters": [],
                                "time": {"last": "12m"}, "limit": 50}


def test_no_period_is_stated_as_an_assumption(plan):
    pl = plan("revenue by region")
    assert "time" not in pl.steps[0].args and any("no period given" in a and "2025-12-31" in a for a in pl.assumptions)


def test_grain_and_filters(plan):
    pl = plan("monthly revenue trend for outerwear in 2025")
    a = pl.steps[0].args
    assert a["grain"] == "month" and a["filters"] == [{"dimension": "category", "op": "=", "value": "Outerwear"}]
    assert "limit" not in a and a["time"] == {"period": "2025"}


def test_rank_plan(plan):
    pl = plan("top 3 stores by revenue in 2025")
    a = pl.steps[0].args
    assert pl.intent == "rank" and a["limit"] == 3 and a["order_by"] == [{"field": "revenue", "desc": True}]
    pl = plan("which category has the lowest return rate in 2025")
    a = pl.steps[0].args
    assert a["limit"] == 5 and a["order_by"] == [{"field": "return_rate", "desc": False}]
    assert any("top 5" in x for x in pl.assumptions)


def test_compare_plans(plan):
    a = plan("compare revenue 2025 vs 2024").steps[0].args
    assert a["time"] == {"period": "2025"} and a["baseline"] == {"period": "2024"}
    a = plan("revenue year over year").steps[0].args
    assert a["time"] == {"last": "12m"} and a["baseline"] == "previous_year"
    pl = plan("how did revenue change")
    assert pl.steps[0].args["time"] == {"last": "30d"} and pl.steps[0].args["baseline"] == "previous_period"
    assert any("30 days" in x for x in pl.assumptions)
    assert plan("orders in Q3 2025 versus the previous quarter by region").steps[0].args["dimensions"] == ["region"]


def test_explain_plan_is_a_multi_step_investigation(plan):
    pl = plan("why did online orders in EMEA drop in August 2025")
    assert pl.intent == "explain" and tools(pl) == ["metric_compare"] * 4 + ["doc_search"]
    assert pl.steps[0].args["dimensions"] == [] if "dimensions" in pl.steps[0].args else True
    dims = [s.args["dimensions"] for s in pl.steps[1:4]]
    assert dims == [["category"], ["brand"], ["store_format"]]                 # channel and region are pinned by the question
    assert all(s.args["filters"] == pl.steps[0].args["filters"] and s.args["time"] == {"period": "2025-08"}
               for s in pl.steps[:4])
    assert pl.steps[4].args["k"] == 4 and pl.steps[0].purpose


def test_explain_without_pinned_filters_breaks_down_by_the_usual_suspects(plan):
    pl = plan("why did the return rate spike in Q1 2025")
    assert [s.args.get("dimensions") for s in pl.steps[1:4]] == [["channel"], ["region"], ["category"]]
    assert tools(plan("why did the return rate spike in Q1 2025", has_docs=False))[-1] == "metric_compare"


def test_explain_without_a_period_asks_which(plan):
    pl = plan("why did revenue drop")
    assert pl.intent == "clarify" and pl.steps == [] and "period" in pl.message and pl.suggestions


def test_other_intents(plan):
    assert tools(plan("what is gross margin percentage")) == ["describe_metric"]
    assert plan("what is gross margin percentage").steps[0].args == {"metric": "gross_margin_pct"}
    pl = plan("what is the returns policy")
    assert tools(pl) == ["doc_search"] and pl.steps[0].args["query"] == "what is the returns policy"
    assert tools(plan("which metrics are available")) == ["list_metrics"]
    assert plan("sql: select 1").steps[0].args == {"sql": "select 1"}
    assert plan("SELECT COUNT(*) FROM dim_store").steps[0].args["sql"].startswith("SELECT")
    assert tools(plan("hello there")) == ["doc_search"]


def test_forecast_plan(plan):
    pl = plan("forecast revenue for the next 8 weeks")
    assert tools(pl) == ["forecast"] and pl.steps[0].args["horizon_days"] == 56
    pl = plan("forecast revenue")
    assert pl.steps[0].args["horizon_days"] == 28 and any("28 days" in a for a in pl.assumptions)
    pl = plan("forecast revenue for the next 400 days")
    assert pl.steps[0].args["horizon_days"] == 180 and any("limited" in a for a in pl.assumptions)


QUESTIONS = [
    "revenue by region last 12 months", "top 5 stores by revenue", "monthly orders trend", "compare revenue 2025 vs 2024",
    "revenue year over year", "why did online orders in EMEA drop in August 2025", "why did the return rate spike in Q1 2025",
    "what is roas", "what is the returns policy", "which metrics are available", "forecast orders next month",
    "SELECT COUNT(*) FROM fact_sales", "revenue excluding online and marketplace by country", "stockout rate by category last 6 months",
    "worst return rate by brand in 2025", "marketing spend by channel per quarter", "gross margin pct for EMEA and APAC in Q2 2025",
    "revenue for outerwear vs apparel", "hello there", "average order value by store format in 2025",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_plan_is_valid_for_its_tools(plan, question):
    pl = plan(question)
    assert len(pl.steps) <= 8
    assert len({s.id for s in pl.steps}) == len(pl.steps)
    for s in pl.steps:
        assert s.tool in TOOLS
        TOOLS[s.tool].args_model(**s.args)                   # raises if the planner produced invalid arguments
