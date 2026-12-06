import pytest

from metricmind.catalog import Filter, MetricQuery, OrderBy, TimeRange, compile_query, resolve_time_range
from metricmind.errors import InvalidQuery
from datetime import date


def run(catalog, wh, **kw):
    cq = compile_query(catalog, MetricQuery(**kw), as_of=wh.as_of())
    assert cq.sql.count("?") == len(cq.params)
    return cq, wh.execute(cq.sql, cq.params)


def col(res, name):
    return [r[res.columns.index(name)] for r in res.rows]


def test_revenue_by_region_matches_direct_sql(catalog, wh):
    _, res = run(catalog, wh, metrics=["revenue"], dimensions=["region"])
    assert set(res.columns) == {"region", "revenue"}
    assert sum(col(res, "revenue")) == pytest.approx(wh.execute("SELECT SUM(net_amount) FROM fact_sales").scalar(), rel=1e-9)
    assert set(col(res, "region")) == {"NA", "EMEA", "APAC", "LATAM"}


def test_synonyms_in_queries(catalog, wh):
    cq, _ = run(catalog, wh, metrics=["net sales"], dimensions=["territory"])
    assert cq.metrics == ["revenue"] and cq.dimensions == ["region"]


def test_ratio_aov(catalog, wh):
    _, res = run(catalog, wh, metrics=["aov", "revenue", "orders"])
    rev, orders, aov = res.rows[0][res.columns.index("revenue")], res.rows[0][res.columns.index("orders")], res.rows[0][res.columns.index("aov")]
    assert aov == pytest.approx(rev / orders, rel=1e-9)


def test_cross_fact_return_rate_matches_manual(catalog, wh):
    _, res = run(catalog, wh, metrics=["return_rate"], dimensions=["category"], time=TimeRange(period="2025"))
    manual = wh.execute("""
        SELECT p.category, r.refunds / s.revenue AS rr
        FROM (SELECT p.category, SUM(f.refund_amount) AS refunds FROM fact_returns f JOIN dim_product p USING (product_id)
              WHERE f.return_date BETWEEN '2025-01-01' AND '2025-12-31' GROUP BY 1) r
        JOIN (SELECT p.category, SUM(f.net_amount) AS revenue FROM fact_sales f JOIN dim_product p USING (product_id)
              WHERE f.order_date BETWEEN '2025-01-01' AND '2025-12-31' GROUP BY 1) s USING (category)
        JOIN (SELECT DISTINCT category FROM dim_product) p USING (category)""")
    expected = dict(zip([r[0] for r in manual.rows], [r[1] for r in manual.rows]))
    got = dict(zip(col(res, "category"), col(res, "return_rate")))
    assert got.keys() == expected.keys()
    for k in got:
        assert got[k] == pytest.approx(expected[k], rel=1e-9)


def test_multi_fact_roas_by_channel(catalog, wh):
    _, res = run(catalog, wh, metrics=["roas", "revenue", "marketing_spend"], dimensions=["channel"], time=TimeRange(period="2025"))
    assert set(col(res, "channel")) == {"in_store", "online", "marketplace"}
    for row in res.rows:
        d = dict(zip(res.columns, row))
        assert d["roas"] == pytest.approx(d["revenue"] / d["marketing_spend"], rel=1e-9)


def test_time_range_and_grain(catalog, wh):
    _, res = run(catalog, wh, metrics=["revenue"], grain="month")
    assert len(res.rows) == 36 and res.columns == ["month", "revenue"]
    assert col(res, "month") == sorted(col(res, "month"))
    _, q3 = run(catalog, wh, metrics=["revenue"], time=TimeRange(period="2025-Q3"))
    direct = wh.execute("SELECT SUM(net_amount) FROM fact_sales WHERE order_date BETWEEN '2025-07-01' AND '2025-09-30'").scalar()
    assert q3.rows[0][0] == pytest.approx(direct, rel=1e-9)
    _, last = run(catalog, wh, metrics=["revenue"], time=TimeRange(last="3m"))
    direct = wh.execute("SELECT SUM(net_amount) FROM fact_sales WHERE order_date BETWEEN '2025-10-01' AND '2025-12-31'").scalar()
    assert last.rows[0][0] == pytest.approx(direct, rel=1e-9)


def test_resolve_time_range():
    as_of = date(2025, 12, 31)
    assert resolve_time_range(TimeRange(last="90d"), as_of) == (date(2025, 10, 3), as_of)
    assert resolve_time_range(TimeRange(last="1y"), as_of) == (date(2025, 1, 1), as_of)
    assert resolve_time_range(TimeRange(period="2025-02"), as_of) == (date(2025, 2, 1), date(2025, 2, 28))
    assert resolve_time_range(TimeRange(), as_of) is None
    with pytest.raises(InvalidQuery):
        resolve_time_range(TimeRange(period="soon"), as_of)
    with pytest.raises(ValueError):
        TimeRange(last="3m", period="2025")


def test_filters_are_canonicalised_and_bound(catalog, wh):
    cq, res = run(catalog, wh, metrics=["revenue"], dimensions=["region"],
                  filters=[Filter(dimension="channel", op="=", value="Online"),
                           Filter(dimension="region", op="in", value=["emea", "apac"])])
    assert "Online" not in cq.sql and "online" in [str(p) for p in cq.params]
    assert set(col(res, "region")) == {"EMEA", "APAC"}


def test_values_never_reach_the_sql_text(catalog, wh):
    evil = "x'; DROP TABLE fact_sales; --"
    with pytest.raises(InvalidQuery):
        compile_query(catalog, MetricQuery(metrics=["revenue"], filters=[Filter(dimension="channel", value=evil)]), as_of=wh.as_of())
    cq = compile_query(catalog, MetricQuery(metrics=["revenue"], filters=[Filter(dimension="product", op="contains", value=evil)]), as_of=wh.as_of())
    assert "DROP" not in cq.sql and any("DROP" in str(p) for p in cq.params)
    assert wh.execute(cq.sql, cq.params).rows[0][0] is None


def test_unavailable_dimension_is_rejected(catalog, wh):
    with pytest.raises(InvalidQuery) as e:
        run(catalog, wh, metrics=["marketing_spend"], dimensions=["region"])
    assert "channel" in e.value.suggestions
    with pytest.raises(InvalidQuery):
        run(catalog, wh, metrics=["roas"], dimensions=["campaign"])


def test_order_and_limit(catalog, wh):
    cq, res = run(catalog, wh, metrics=["revenue", "orders"], dimensions=["store"], order_by=[OrderBy(field="orders")], limit=5)
    assert len(res.rows) == 5 and col(res, "orders") == sorted(col(res, "orders"), reverse=True)
    with pytest.raises(InvalidQuery):
        run(catalog, wh, metrics=["revenue"], order_by=[OrderBy(field="orders")])
    assert compile_query(catalog, MetricQuery(metrics=["revenue"], limit=10**6), as_of=wh.as_of(), max_rows=50).limit == 50


def test_safe_division_is_generated(catalog, wh):
    cq, _ = run(catalog, wh, metrics=["gross_margin_pct"])
    assert "NULLIF" in cq.sql.upper()


def test_no_dimensions_two_facts(catalog, wh):
    _, res = run(catalog, wh, metrics=["marketing_pct_of_revenue"], time=TimeRange(period="2025"))
    assert len(res.rows) == 1 and 0 < res.rows[0][0] < 1
