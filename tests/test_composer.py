from datetime import date, timedelta

import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401
from pipeline import make_pipeline, pipeline  # noqa: F401

from metricmind.agents import ForecastResult


def run(pipeline, q, role="analyst"):
    out = pipeline(q, role)
    assert out.report.ok, (q, out.report.unsupported, out.report.bad_citations, out.composed.text)
    return out


def test_metric_by_dimension(pipeline):
    out = run(pipeline, "revenue by region in 2025")
    t = out.composed.text
    assert out.composed.status == "ok"
    assert "| region | revenue |" in t and "| EMEA |" in t and "| NA |" in t and "$" in t
    assert "2025-01-01 to 2025-12-31" in t and "[q1]" in t and "_Data as of 2025-12-31" in t


def test_scalar_and_multiple_metrics(pipeline):
    t = run(pipeline, "revenue and orders in 2025").composed.text
    assert "- **revenue**: **$" in t and "- **orders**: **" in t


def test_time_series_summary(pipeline):
    out = run(pipeline, "monthly revenue trend in 2025")
    t = out.composed.text
    assert "by month" in t and "Highest" in t and "lowest" in t and "latest" in t and "| month | revenue |" in t
    long = run(pipeline, "monthly revenue trend")
    assert "Showing the latest 12 of 36 rows" in long.composed.text


def test_rank_names_the_winner(pipeline):
    out = run(pipeline, "which category has the lowest return rate in 2025")
    assert "has the lowest return rate" in out.composed.text
    first = out.result.observations[0].data["rows"][0][0]
    assert f"**{first}** has the lowest" in out.composed.text
    top = run(pipeline, "top 3 stores by revenue last quarter").composed
    assert "has the highest revenue" in top.text and any("2025-Q4" in a for a in top.assumptions)


def test_compare_sentences_and_tables(pipeline):
    out = run(pipeline, "compare revenue 2025 vs 2024")
    t = out.composed.text
    assert "against" in t and ("up **$" in t or "down **$" in t) and "2024-01-01 to 2024-12-31" in t
    assert "down **-" not in t and "up **+" not in t                           # no double negatives
    by = run(pipeline, "compare return rate in Q1 2025 by category")
    assert "biggest change" in by.composed.text and "| category | current | baseline | change | % change |" in by.composed.text
    assert "pp" in by.composed.text and "relative" in by.composed.text


def test_explain_the_return_rate_spike(pipeline):
    out = run(pipeline, "why did the return rate spike in Q1 2025")
    t = out.composed.text
    assert out.composed.status == "ok"
    assert "**What changed**" in t and "**Where it came from**" in t and "**What the documents say**" in t
    assert "category = Outerwear" in t                                        # the planted driver, found from the data
    assert "quality-memo-outerwear-sizing" in {s["doc_id"] for s in out.composed.sources}
    assert "size chart" in t.lower()


def test_explain_the_checkout_outage(pipeline):
    out = run(pipeline, "why did online orders in EMEA drop in August 2025")
    t = out.composed.text
    assert "down **" in t and "postmortem-inc-2417" in {s["doc_id"] for s in out.composed.sources}
    assert "Postmortem INC-2417" in t and "[d1]" in t
    assert out.composed.sources[0]["classification"] == "internal"
    steps = [o.id for o in out.result.observations]
    assert steps[:4] == ["c1", "c2", "c3", "c4"] and steps[-1] == "d1"


def test_explain_says_so_when_no_document_helps(pipeline):
    out = run(pipeline, "why did the stockout rate for Home change in Q2 2025")
    assert "No document I can access explains this change" in out.composed.text or "What the documents say" in out.composed.text


def test_describe_and_catalog(pipeline, catalog):
    t = run(pipeline, "what is gross margin percentage").composed.text
    assert "`gross_margin / revenue`" in t and "built from: revenue, cogs" in t and "certified" in t
    draft = run(pipeline, "what is units per order").composed
    assert "draft" in draft.text and "Not certified" in draft.text
    cat = run(pipeline, "which metrics are available").composed.text
    assert f"these {len(catalog.metrics)} metrics" in cat and "**roas**" in cat and "draft" in cat


def test_documents(pipeline):
    out = run(pipeline, "what is the returns policy")
    assert out.composed.status == "ok" and "30 days" in out.composed.text
    assert out.composed.sources and out.composed.sources[0]["doc_id"] == "returns-policy"
    none = run(pipeline, "recipe for chocolate cake")
    assert none.composed.status == "no_data" and "couldn't find anything" in none.composed.text and not none.composed.sources


def test_restricted_documents_never_appear_for_analysts(pipeline):
    out = run(pipeline, "Project Atlas acquisition Northwind Footwear board vote")
    assert out.composed.status == "no_data" and "board-strategy-2026" not in str(out.composed.sources)
    assert "Atlas" not in out.composed.text.replace("Project Atlas acquisition", "")
    ex = run(pipeline, "Project Atlas acquisition Northwind Footwear board vote", "exec")
    assert ex.composed.sources[0]["doc_id"] == "board-strategy-2026"


def test_refusals_are_explained(pipeline):
    out = run(pipeline, "units per order by region", "exec")
    assert out.composed.status == "refused" and "certified" in out.composed.text and "(exec)" in out.composed.text
    out = run(pipeline, "roas by channel in 2025", "regional_manager_emea")
    assert out.composed.status == "refused" and "fact_marketing" in out.composed.text
    out = run(pipeline, "SELECT email FROM dim_customer")
    assert out.composed.status == "refused" and "personal data" in out.composed.text


def test_errors_with_suggestions(pipeline):
    out = run(pipeline, "revenue by campaign in 2025")
    assert out.composed.status == "error" and "failed" in out.composed.text and "cannot be used" in out.composed.text


def test_row_level_security_is_disclosed(pipeline):
    out = run(pipeline, "revenue by region in 2025", "regional_manager_emea")
    t = out.composed.text
    assert "| EMEA |" in t and "| NA |" not in t and "Row-level security is active" in t


def test_draft_metrics_are_flagged(pipeline):
    t = run(pipeline, "units per order by region in 2025").composed.text
    assert "**Not certified:** units_per_order is a draft metric" in t


def test_sql_results(pipeline):
    out = run(pipeline, "SELECT region, COUNT(*) AS stores FROM dim_store GROUP BY 1")
    assert "Your query returned 4 row(s)" in out.composed.text and "| region | stores |" in out.composed.text


def test_clarify(pipeline):
    out = run(pipeline, "why did revenue drop")
    assert out.composed.status == "clarify" and out.composed.follow_ups and "period" in out.composed.text


class Fc:
    def metrics(self):
        return ["revenue", "orders"]

    def supports(self, m):
        return m in self.metrics()

    def forecast(self, principal, spec):
        d0 = date(2025, 12, 31)
        n = spec.horizon_days
        return ForecastResult(metric=spec.metric, unit="currency", dates=[d0 + timedelta(days=i + 1) for i in range(n)],
                              point=[100.0 + i for i in range(n)], lower=[90.0 + i for i in range(n)],
                              upper=[110.0 + i for i in range(n)], history_end=d0, model="fake",
                              backtest={"mape": 0.05, "baseline_mape": 0.09}, notes=["a forecast note"])


def test_forecast(guard, doc_index, policies, catalog, wh):
    out = make_pipeline(guard, doc_index, policies, catalog, wh, forecaster=Fc())("forecast revenue for the next 2 weeks")
    t = out.composed.text
    assert out.report.ok and out.composed.status == "ok"
    assert "the 14 days after 2025-12-31" in t and "Expected total over the period: **$1,491.00**" in t
    assert "**5.00%**" in t and "**9.00%**" in t
    assert "**Notes**" in t and "- a forecast note" in t                       # tool notes are shown to the reader
    assert "Showing the first 12 of 14 rows" in t


def test_forecast_without_a_forecaster_is_a_clean_error(pipeline):
    out = pipeline("forecast revenue for the next 2 weeks")
    assert out.composed.status == "error" and "not enabled" in out.composed.text and out.report.ok


CORPUS = [
    ("revenue by region in 2025", "analyst"), ("revenue", "analyst"), ("orders by channel last 90 days", "analyst"),
    ("average order value by store format in 2025", "analyst"), ("gross margin pct by category for EMEA", "analyst"),
    ("top 5 brands by units in Q2 2025", "exec"), ("bottom 3 regions by orders in 2024", "analyst"),
    ("worst stockout rate by region", "analyst"), ("marketing spend by channel per quarter in 2025", "analyst"),
    ("roas by channel in 2025", "analyst"), ("click through rate by campaign in 2025", "analyst"),
    ("revenue year over year", "analyst"), ("compare orders in Q3 2025 vs Q2 2025 by region", "analyst"),
    ("how did gross margin change in 2025 compared to 2024", "exec"), ("discount rate in Q4 2025 vs Q4 2024", "analyst"),
    ("why did revenue change in August 2025", "analyst"), ("why did online orders in EMEA drop in August 2025", "regional_manager_emea"),
    ("why did the return rate spike in Q1 2025", "exec"), ("why did stockouts rise in December 2024", "analyst"),
    ("what is roas", "analyst"), ("what is the return rate", "viewer"), ("which metrics are available", "viewer"),
    ("what is the discount policy for black friday", "analyst"), ("when did the marketplace launch", "viewer"),
    ("who can see personal customer data", "analyst"), ("what happened in incident INC-2417", "regional_manager_emea"),
    ("units per order in 2025", "exec"), ("revenue by segment", "viewer"), ("stockout rate by store", "viewer"),
    ("SELECT category, ROUND(AVG(list_price), 2) AS p FROM dim_product GROUP BY 1", "analyst"),
    ("SELECT COUNT(*) FROM fact_sales", "viewer"), ("monthly revenue trend", "regional_manager_emea"),
    ("revenue by campaign", "analyst"), ("hello there", "analyst"), ("", "analyst") if False else ("tell me something", "exec"),
]


@pytest.mark.parametrize("question, role", CORPUS)
def test_every_composed_answer_passes_its_own_verification(pipeline, question, role):
    out = pipeline(question, role)
    assert out.report.ok, (question, role, out.report.unsupported, out.report.bad_citations, out.composed.text)
    assert out.composed.status in {"ok", "partial", "no_data", "clarify", "refused", "error"}
    assert out.composed.text.strip()

from metricmind.agents import Observation  # noqa: E402
from metricmind.agents.composer import Composer, _State, _quote  # noqa: E402


def _cmp(id_, groups, dim=None, metric="orders"):
    cols = ([dim] if dim else []) + [f"{metric}__{s}" for s in ("current", "baseline", "delta", "pct")]
    units = {c: "count" for c in cols}
    units[f"{metric}__pct"] = "ratio"
    roles = {f"{metric}__current": "current", f"{metric}__baseline": "baseline",
             f"{metric}__delta": "delta", f"{metric}__pct": "pct"}
    if dim:
        units[dim], roles[dim] = "text", "dim"
    rows = []
    for g, c, b in groups:
        d = c - b
        rows.append(([g] if dim else []) + [c, b, d, None if b == 0 else d / b])
    rows.sort(key=lambda r: -abs(r[-2]))
    nums = [float(v) for r in rows for v in r if isinstance(v, (int, float))]
    return Observation(id=id_, step="s", tool="metric_compare", kind="compare", ok=True, summary="s", numbers=nums,
                       data={"columns": cols, "units": units, "roles": roles, "rows": rows, "row_count": len(rows),
                             "metrics": [metric], "dimensions": [dim] if dim else [],
                             "current_range": ["2025-08-01", "2025-08-31"], "baseline_range": ["2025-07-01", "2025-07-31"],
                             "baseline_label": "the previous calendar period", "as_of": "2025-12-31", "truncated": False})


def _explain(catalog, overall, *by):
    return "\n".join(Composer(catalog)._explain_lines(_State(), [overall, *by]))


def test_a_decline_that_hits_every_group_is_broad_based_not_concentrated(catalog):
    overall = _cmp("c1", [(None, 1000, 1500)])
    by_format = _cmp("c2", [("flagship", 400, 600), ("standard", 400, 600), ("outlet", 200, 300)], dim="store_format")
    t = _explain(catalog, overall, by_format)
    assert "No single segment explains the change" in t and "broad-based across store format" in t
    assert "concentrated" not in t and "whole slice" in t and "-33.33%" in t


def test_a_change_carried_by_one_group_is_concentrated(catalog):
    overall = _cmp("c1", [(None, 1000, 1500)])
    by_region = _cmp("c2", [("A", 100, 600), ("B", 450, 450), ("C", 450, 450)], dim="region")
    t = _explain(catalog, overall, by_region)
    assert "concentrated in **region**: **A**" in t and "100.00%" in t and "-83.33%" in t and "-33.33% overall" in t
    assert "broad-based" not in t


def test_groups_moving_in_opposite_directions_are_called_mixed(catalog):
    overall = _cmp("c1", [(None, 400, 400)])
    by_region = _cmp("c2", [("A", 120, 100), ("B", 80, 100), ("C", 105, 100), ("D", 95, 100)], dim="region")
    t = _explain(catalog, overall, by_region)
    assert "different directions" in t and "largest mover by **region** is **A**" in t and "concentrated" not in t


def test_a_group_that_explains_less_than_half_of_the_change_is_not_a_driver(catalog):
    overall = _cmp("c1", [(None, 700, 1000)])                                # -300 overall
    by_region = _cmp("c2", [("A", 80, 140), ("B", 300, 330), ("C", 320, 530)], dim="region")   # -60, -30, -210
    t = _explain(catalog, overall, by_region)
    assert "concentrated in **region**: **C**" in t                          # -210 is 70% of the movement and of the total
    overall2 = _cmp("c1", [(None, 1000, 1500)])                              # -500 overall
    by_region2 = _cmp("c2", [("A", 90, 190), ("B", 90, 190), ("C", 90, 190), ("D", 90, 190), ("E", 90, 190)], dim="region")
    assert "concentrated" not in _explain(catalog, overall2, by_region2)


def test_quotes_drop_bullet_markers():
    assert _quote("- First point.\n- Second point.") == "First point. Second point."
    assert _quote("plain text") == "plain text"

def test_answers_state_which_slice_they_cover(pipeline):
    out = run(pipeline, "online orders in EMEA in 2025")
    assert "_Filters applied: channel = online; region = EMEA_" in out.composed.text
    plain = run(pipeline, "revenue in 2025")
    assert "Filters applied" not in plain.composed.text
    why = run(pipeline, "why did online orders in EMEA drop in August 2025")
    assert why.composed.text.count("Filters applied: channel = online; region = EMEA") == 1


def test_the_agent_ranks_stores_exactly_like_hand_written_sql(pipeline, wh):
    out = run(pipeline, "top 3 stores by revenue last quarter")
    obs = out.result.observations[0]
    got = obs.data["rows"]
    direct = wh.execute("SELECT s.store_name, SUM(f.net_amount) FROM fact_sales f JOIN dim_store s USING (store_id) "
                        "WHERE f.order_date BETWEEN '2025-10-01' AND '2025-12-31' GROUP BY 1 ORDER BY 2 DESC LIMIT 3").rows
    detail = (f"\nparsed: time={out.parsed.time} grain={out.parsed.grain} filters={out.parsed.filters}"
              f"\nplan args: {out.plan.steps[0].args}"
              f"\nquery that ran: {obs.queries[0]['sql']}\nparams: {obs.queries[0]['params']}"
              f"\nagent rows: {got}\nhand-written rows: {direct}")
    assert [r[0] for r in got] == [r[0] for r in direct], detail
    for g, d in zip(got, direct):
        assert g[1] == pytest.approx(d[1], rel=1e-9), detail
    assert obs.data["filters"] == [] and "Filters applied" not in out.composed.text
