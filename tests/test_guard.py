import pytest

from metricmind.catalog import Filter, MetricQuery, TimeRange
from metricmind.errors import AccessDenied, InvalidQuery, PolicyViolation
from metricmind.governance import Principal


def P(role: str) -> Principal:
    return Principal(user="tester", role=role)


Q_REGION = MetricQuery(metrics=["revenue"], dimensions=["region"], time=TimeRange(period="2025"))


def test_metric_query_end_to_end(guard):
    gr = guard.metric_query(P("analyst"), Q_REGION, question="revenue by region?")
    assert gr.kind == "metrics" and gr.metrics == ["revenue"] and gr.as_of == "2025-12-31"
    assert {r[0] for r in gr.result.rows} == {"NA", "EMEA", "APAC", "LATAM"}
    assert "revenue" in gr.to_dict()["columns"] and gr.to_dict()["rows"]


def test_regional_manager_sees_only_emea_and_the_numbers_match(guard):
    emea = guard.metric_query(P("regional_manager_emea"), Q_REGION)
    admin = guard.metric_query(P("admin"), Q_REGION)
    assert [r[0] for r in emea.result.rows] == ["EMEA"]
    assert emea.rls_tables and "fact_sales" in emea.rls_tables
    assert emea.result.rows[0][1] == pytest.approx(dict(admin.result.rows)["EMEA"], rel=1e-9)


def test_regional_manager_totals_are_emea_only(guard):
    total = guard.metric_query(P("regional_manager_emea"), MetricQuery(metrics=["revenue"], time=TimeRange(period="2025")))
    admin = guard.metric_query(P("admin"), Q_REGION)
    assert total.result.rows[0][0] == pytest.approx(dict(admin.result.rows)["EMEA"], rel=1e-9)


def test_regional_manager_cannot_reach_marketing(guard):
    with pytest.raises(PolicyViolation) as e:
        guard.metric_query(P("regional_manager_emea"), MetricQuery(metrics=["roas"], dimensions=["channel"]))
    assert "fact_marketing" in str(e.value)
    with pytest.raises(PolicyViolation):
        guard.metric_query(P("regional_manager_emea"), MetricQuery(metrics=["marketing_spend"]))


def test_certified_only_roles_cannot_use_draft_metrics(guard):
    for role in ("exec", "viewer", "regional_manager_emea"):
        with pytest.raises(AccessDenied) as e:
            guard.metric_query(P(role), MetricQuery(metrics=["units_per_order"]))
        assert "units_per_order" in str(e.value)


def test_analysts_may_use_drafts_but_they_are_flagged(guard):
    gr = guard.metric_query(P("analyst"), MetricQuery(metrics=["units_per_order", "revenue"]))
    assert gr.uncertified == ["units_per_order"]


def test_viewer_is_limited_to_its_tables(guard):
    ok = guard.metric_query(P("viewer"), MetricQuery(metrics=["revenue"], dimensions=["region"]))
    assert ok.result.rows
    with pytest.raises(PolicyViolation):                       # segment needs dim_customer
        guard.metric_query(P("viewer"), MetricQuery(metrics=["revenue"], dimensions=["segment"]))
    with pytest.raises(PolicyViolation):                       # inventory is not in the viewer's tables
        guard.metric_query(P("viewer"), MetricQuery(metrics=["stockout_rate"]))
    assert len(guard.metric_query(P("viewer"), MetricQuery(metrics=["revenue"], dimensions=["store"])).result.rows) <= 200


def test_free_sql_goes_through_the_engine(guard):
    gr = guard.sql(P("analyst"), "SELECT region, COUNT(*) AS stores FROM dim_store GROUP BY 1")
    assert dict(gr.result.rows) == {"NA": 11, "EMEA": 13, "APAC": 12, "LATAM": 4}
    emea = guard.sql(P("regional_manager_emea"), "SELECT region, COUNT(*) AS stores FROM dim_store GROUP BY 1")
    assert dict(emea.result.rows) == {"EMEA": 13} and emea.rls_tables == ["dim_store"]
    with pytest.raises(PolicyViolation):
        guard.sql(P("analyst"), "SELECT email FROM dim_customer")
    with pytest.raises(PolicyViolation):
        guard.sql(P("viewer"), "SELECT 1")
    assert guard.sql(P("admin"), "SELECT email FROM dim_customer LIMIT 3").result.rows.__len__() == 3


def test_row_cap_applies_to_results(guard):
    gr = guard.sql(P("regional_manager_emea"), "SELECT order_id FROM fact_sales")
    assert len(gr.result.rows) == 500 and gr.result.truncated


def test_unknown_role_and_bad_specs(guard):
    with pytest.raises(AccessDenied):
        guard.metric_query(P("intern"), Q_REGION)
    with pytest.raises(InvalidQuery):
        guard.metric_query(P("analyst"), MetricQuery(metrics=["marketing_spend"], dimensions=["region"]))
    with pytest.raises(InvalidQuery):
        guard.metric_query(P("analyst"), MetricQuery(metrics=["revenue"], filters=[Filter(dimension="channel", value="pigeon")]))


def test_explain_does_not_execute_or_audit(guard):
    before = len(guard.audit.read_all())
    d = guard.explain_sql(P("regional_manager_emea"), "SELECT COUNT(*) FROM fact_sales")
    assert d.allowed and "fact_sales" in d.rls_tables
    assert len(guard.audit.read_all()) == before


def test_every_request_is_audited_including_refusals(guard):
    guard.metric_query(P("analyst"), Q_REGION, question="q1")
    with pytest.raises(PolicyViolation):
        guard.sql(P("analyst"), "SELECT email FROM dim_customer")
    with pytest.raises(AccessDenied):
        guard.metric_query(P("exec"), MetricQuery(metrics=["units_per_order"]))
    recs = guard.audit.read_all()
    assert [r["allowed"] for r in recs] == [True, False, False]
    assert recs[0]["question"] == "q1" and recs[0]["rows"] == 4 and recs[0]["tables"]
    assert recs[1]["error"] == "policy_violation" and "pii_column" in recs[1]["message"]
    assert recs[2]["error"] == "access_denied"
    ok, n, problem = guard.audit.verify()
    assert ok and n == 3 and problem is None
    assert all(r["user"] == "tester" for r in recs)
