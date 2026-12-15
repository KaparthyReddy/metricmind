from datetime import date

import pytest

from metricmind.agents import Lexicon, parse_question
from metricmind.catalog import TimeRange

AS_OF = date(2025, 12, 31)


@pytest.fixture(scope="module")
def lex(catalog):
    return Lexicon(catalog)


@pytest.fixture()
def P(catalog, lex):
    return lambda q: parse_question(q, catalog, AS_OF, lex)


def flt(p):
    return [(f.dimension, f.op, f.value) for f in p.filters]


def tr(p):
    return p.time.model_dump(exclude_none=True) if p.time else None


def test_metric_dimension_and_trailing_window(P):
    p = P("revenue by region last 12 months")
    assert (p.intent, p.metrics, p.dimensions, tr(p)) == ("metric", ["revenue"], ["region"], {"last": "12m"})


def test_longest_match_wins(P):
    assert P("return on ad spend by channel").metrics == ["roas"]
    p = P("revenue by sales channel")
    assert p.metrics == ["revenue"] and p.dimensions == ["channel"]
    assert P("gross margin percentage by category").metrics == ["gross_margin_pct"]
    assert P("average order value by region").metrics == ["aov"]


def test_synonyms_and_plurals(P):
    assert P("net sales per store").metrics == ["revenue"]
    assert P("how many orders were there").metrics == ["orders"]
    assert P("show me the stockouts by category").metrics == ["stockout_rate"]


def test_dimensions_need_a_grouping_word(P):
    assert P("revenue in the region EMEA").dimensions == []
    assert P("revenue by category and brand").dimensions == ["category", "brand"]    # a list after 'by' is a list
    assert P("revenue by category, and then tell me about the brand").dimensions == ["category"]   # too far from 'by'
    assert P("revenue per store").dimensions == ["store"]
    assert P("revenue for each region").dimensions == ["region"]


def test_filters_from_governed_values(P):
    assert flt(P("revenue in EMEA")) == [("region", "=", "EMEA")]
    assert flt(P("revenue for EMEA and APAC")) == [("region", "in", ["EMEA", "APAC"])]
    assert flt(P("online orders in Germany")) == [("channel", "=", "online"), ("country", "=", "DE")]
    assert flt(P("revenue excluding online")) == [("channel", "!=", "online")]
    assert flt(P("revenue excluding online and marketplace")) == [("channel", "not_in", ["online", "marketplace"])]
    assert flt(P("monthly revenue trend for outerwear")) == [("category", "=", "Outerwear")]
    assert flt(P("sales in store")) == [("channel", "=", "in_store")]
    assert flt(P("revenue in north america")) == [("region", "=", "NA")]
    assert flt(P("revenue excluding the online channel")) == [("channel", "!=", "online")]
    assert flt(P("revenue not in EMEA")) == [("region", "!=", "EMEA")]
    assert flt(P("revenue excluding online in EMEA")) == [("channel", "!=", "online"), ("region", "=", "EMEA")]
    assert flt(P("revenue for online and not marketplace")) == [("channel", "in", ["online"])] or \
        flt(P("revenue for online and not marketplace")) == [("channel", "=", "online"), ("channel", "!=", "marketplace")]


def test_short_codes_are_case_sensitive_and_in_is_never_a_country(P):
    assert flt(P("orders from the UK")) == [("country", "=", "UK")]
    assert flt(P("orders from the uk")) == [("country", "=", "UK")]                 # 'uk' has an alias
    assert flt(P("revenue IN EMEA")) == [("region", "=", "EMEA")]                   # 'IN' is the word, not India
    assert flt(P("revenue in India")) == [("country", "IN")] or flt(P("revenue in India")) == [("country", "=", "IN")]
    assert P("what is revenue in na").filters == []                                 # lower-case 'na' is not North America
    assert flt(P("revenue in NA")) == [("region", "=", "NA")]


@pytest.mark.parametrize("q, expected", [
    ("revenue in 2025", {"period": "2025"}),
    ("revenue in Q1 2025", {"period": "2025-Q1"}),
    ("revenue 2025-Q3", {"period": "2025-Q3"}),
    ("revenue in August 2025", {"period": "2025-08"}),
    ("revenue in 2025-08", {"period": "2025-08"}),
    ("revenue on 2025-08-14", {"period": "2025-08-14"}),
    ("revenue last 90 days", {"last": "90d"}),
    ("revenue over the past 6 months", {"last": "6m"}),
    ("revenue year to date", {"start": date(2025, 1, 1), "end": AS_OF}),
    ("revenue last quarter", {"period": "2025-Q4"}),
    ("revenue last month", {"period": "2025-12"}),
    ("revenue last year", {"period": "2025"}),
    ("revenue this year", {"period": "2025"}),
    ("revenue in march", {"period": "2025-03"}),
    ("revenue for Q2", {"period": "2025-Q2"}),
])
def test_time_expressions(P, q, expected):
    assert tr(P(q)) == expected


def test_time_interpretations_are_stated(P):
    assert any("2025-Q4" in a and "complete" in a for a in P("revenue last quarter").assumptions)
    assert any("no year given" in a for a in P("revenue in march").assumptions)
    assert P("revenue in 2025").assumptions == []


def test_may_the_verb_is_not_a_month(P):
    p = P("May I see revenue by region")
    assert p.time is None and p.metrics == ["revenue"]
    assert tr(P("revenue in may")) == {"period": "2025-05"}


def test_last_complete_period_depends_on_the_as_of_date(catalog, lex):
    p = parse_question("revenue last quarter", catalog, date(2025, 11, 15), lex)
    assert tr(p) == {"period": "2025-Q3"}
    p = parse_question("revenue last month", catalog, date(2025, 11, 15), lex)
    assert tr(p) == {"period": "2025-10"}
    p = parse_question("revenue last month", catalog, date(2025, 1, 10), lex)
    assert tr(p) == {"period": "2024-12"}
    p = parse_question("revenue last year", catalog, date(2025, 6, 30), lex)
    assert tr(p) == {"period": "2024"}


def test_grain(P):
    assert P("monthly revenue").grain == "month"
    assert P("revenue by week").grain == "week" and P("revenue per quarter").grain == "quarter"
    assert P("revenue trend").grain == "month" and P("revenue over time").grain == "month"
    assert P("daily orders").grain == "day" and P("revenue month by month").grain == "month"
    assert P("revenue by region").grain is None
    assert P("revenue year over year").grain is None                               # a comparison, not a grain


def test_intent_metric_and_describe(P):
    assert P("what is revenue?").intent == "describe"
    assert P("how is gross margin percentage calculated").intent == "describe"
    assert P("define return rate").intent == "describe"
    assert P("what is the return rate by category in Q1 2025").intent == "metric"
    assert P("what is revenue in EMEA").intent == "metric"
    assert P("how is the return rate by category calculated").intent == "describe"


def test_intent_compare(P):
    p = P("compare revenue 2025 vs 2024")
    assert p.intent == "compare" and tr(p) == {"period": "2025"} and p.baseline == TimeRange(period="2024")
    p = P("revenue year over year")
    assert p.intent == "compare" and p.baseline == "previous_year" and p.time is None
    p = P("revenue vs last year")
    assert p.baseline == "previous_year" and p.time is None
    p = P("how did revenue in Q3 2025 change versus the previous quarter")
    assert p.intent == "compare" and p.baseline == "previous_period" and tr(p) == {"period": "2025-Q3"}
    assert P("revenue growth in 2025").intent == "compare"
    assert P("orders month over month").baseline == "previous_period"


def test_intent_explain(P):
    p = P("why did online orders in EMEA drop in August 2025")
    assert p.intent == "explain" and p.metrics == ["orders"] and tr(p) == {"period": "2025-08"}
    assert flt(p) == [("channel", "=", "online"), ("region", "=", "EMEA")]
    assert P("explain the spike in the return rate in Q1 2025").intent == "explain"
    assert P("what caused the drop in revenue").intent == "explain"
    assert P("why did the outage happen").intent == "docs"                         # no metric: look in the documents


def test_intent_rank(P):
    p = P("top 5 stores by revenue")
    assert (p.intent, p.dimensions, p.limit, p.descending) == ("rank", ["store"], 5, True)
    p = P("which category has the lowest return rate in 2025")
    assert (p.intent, p.dimensions, p.descending) == ("rank", ["category"], False)
    assert P("bottom 3 regions by orders").limit == 3 and P("bottom 3 regions by orders").descending is False
    assert P("which region has the highest revenue").intent == "rank"
    assert P("highest revenue").intent == "metric"                                 # nothing to rank by


def test_best_and_worst_follow_the_metric_polarity(P):
    p = P("worst stockout rate by region")
    assert p.descending is True and any("highest" in a for a in p.assumptions)
    assert P("best stockout rate by region").descending is False
    assert P("best revenue by region").descending is True
    assert P("worst revenue by region").descending is False


def test_intent_forecast(P):
    p = P("forecast revenue for the next 8 weeks")
    assert p.intent == "forecast" and p.horizon_days == 56
    assert P("predict orders next month").horizon_days == 30
    assert P("revenue outlook").horizon_days is None


def test_intent_sql_catalog_docs(P):
    assert P("SELECT COUNT(*) FROM dim_store").intent == "sql"
    assert P("sql: select region from dim_store").intent == "sql"
    assert P("with x as (select 1) select * from x").intent == "sql"
    assert P("which metrics are available").intent == "catalog"
    assert P("list metrics").intent == "catalog"
    assert P("what is the returns policy").intent == "docs"
    assert P("who can see personal customer data").intent == "docs"
    assert P("hello there").intent == "docs"
    assert P("what is the discount policy for black friday").intent == "docs"
    assert P("how many customers by region in 2025").intent == "metric"            # asks for a number
    assert P("customer count").intent == "metric"


def test_multiple_metrics(P):
    assert P("revenue and orders by region").metrics == ["revenue", "orders"]
    assert P("gross margin and discount rate by brand").metrics == ["gross_margin", "discount_rate"]


def test_the_whole_catalog_is_understood(catalog, P):
    """Every metric name and every synonym resolves back to its own metric: adding a metric to the
    catalog teaches the parser a new word."""
    for m in catalog.metrics.values():
        for label in [m.name.replace("_", " "), *m.synonyms]:
            assert P(f"show {label} by region").metrics == [m.name], (m.name, label)
    for d in catalog.dimensions.values():
        for v in d.values[:3]:
            if len(v) > 2 and v.upper() != "IN":
                dims = {f.dimension for f in P(f"revenue for {v.replace('_', ' ')}").filters}
                assert d.name in dims or (d.name == "customer_country" and "country" in dims), (d.name, v)

@pytest.mark.parametrize("word", ["top", "bottom", "best", "worst", "highest", "lowest", "most", "least"])
def test_ranking_words_are_never_taken_for_filter_values(P, word):
    for q in (f"{word} 5 stores by revenue", f"{word} 3 regions by orders in 2025",
              f"which category has the {word} return rate"):
        assert P(q).filters == [], (q, P(q).filters)


def test_values_that_look_like_ranking_words_still_work_when_written_as_values(P):
    assert flt(P("revenue for tops")) == [("subcategory", "=", "Tops")]
    assert flt(P("orders of bottoms in 2025")) == [("subcategory", "=", "Bottoms")]
    assert flt(P("revenue for Tops by region")) == [("subcategory", "=", "Tops")]
