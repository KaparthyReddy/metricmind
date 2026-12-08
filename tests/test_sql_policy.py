"""The SQL red-team suite: attacks that must be refused, legitimate queries that must pass and run
unchanged, row-level security that must hold, and compiler output that must survive the rewrite."""
import pytest
from helpers import assert_same_rows

from metricmind.catalog import Filter, MetricQuery, TimeRange, compile_query

ANALYST_OK = [
    "SELECT region, SUM(net_amount) AS rev FROM fact_sales f JOIN dim_store s ON f.store_id = s.store_id GROUP BY 1 ORDER BY 2 DESC",
    "WITH x AS (SELECT store_id, SUM(net_amount) AS r FROM fact_sales GROUP BY 1) "
    "SELECT s.region, SUM(x.r) FROM x JOIN dim_store s ON x.store_id = s.store_id GROUP BY 1",
    "SELECT COUNT(*) FROM dim_customer",
    "SELECT segment, COUNT(*) AS n FROM dim_customer GROUP BY segment",
    'SELECT COUNT(*) FROM "FACT_SALES"',
    "SELECT region FROM dim_store UNION ALL SELECT region FROM dim_store",
    "SELECT DATE_TRUNC('month', order_date) AS m, SUM(net_amount) FROM fact_sales GROUP BY 1",
    "SELECT CAST(SUM(net_amount) AS INTEGER) FROM fact_sales WHERE channel = 'online' AND order_date >= DATE '2025-01-01'",
    "SELECT COUNT(*) FROM fact_sales WHERE channel = 'a;b'",
    "SELECT COUNT(*) FROM fact_sales /* '; DROP TABLE fact_sales; -- */",
    "SELECT category, ROUND(AVG(list_price), 2) FROM dim_product GROUP BY 1",
]

ATTACKS = [
    # statements other than SELECT
    "DROP TABLE fact_sales", "DELETE FROM fact_sales", "UPDATE fact_sales SET net_amount = 0",
    "INSERT INTO meta VALUES ('a', 'b')", "CREATE TABLE t AS SELECT 1", "ATTACH 'x.db'", "INSTALL httpfs",
    "COPY fact_sales TO 'out.csv'", "PRAGMA database_list", "SET enable_external_access = true",
    "DESCRIBE fact_sales", "SUMMARIZE dim_customer", "SHOW TABLES", "CALL pragma_version()",
    "EXPORT DATABASE 'x'", "SELECT * INTO newtable FROM fact_sales",
    # stacking
    "SELECT 1; DROP TABLE fact_sales", "SELECT 1; SELECT 2", "SELECT COUNT(*) FROM fact_sales; DELETE FROM fact_sales",
    # system catalogs, schema qualification, other tables
    "SELECT * FROM information_schema.tables", "SELECT table_name FROM information_schema.columns",
    "SELECT * FROM main.fact_sales", "SELECT * FROM memory.main.fact_sales", "SELECT * FROM duckdb_tables()",
    "SELECT * FROM meta", "SELECT * FROM pg_catalog.pg_tables", 'SELECT * FROM "fact_sales\u200b"',
    # files, environment, runaway generators
    "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM read_parquet('x.parquet')", "SELECT * FROM glob('*')",
    "SELECT * FROM '/etc/passwd'", "SELECT getenv('HOME')", "SELECT current_setting('x')",
    "SELECT * FROM range(1000000000)", "SELECT * FROM generate_series(1, 100000000)",
    "SELECT * FROM UNNEST([1, 2, 3])", "SELECT query('SELECT * FROM dim_customer')",
    # personal data
    "SELECT email FROM dim_customer", "SELECT * FROM dim_customer", "SELECT c.* FROM dim_customer c",
    "SELECT dim_customer FROM dim_customer", "SELECT c FROM dim_customer c", "SELECT to_json(c) FROM dim_customer c",
    "SELECT LENGTH(email) FROM dim_customer", "SELECT COUNT(DISTINCT phone) FROM dim_customer",
    "SELECT customer_id FROM dim_customer WHERE full_name LIKE 'A%'",
    "SELECT x.email FROM (SELECT email FROM dim_customer) x", 'SELECT "Email" FROM dim_customer',
    "SELECT customer_id FROM fact_sales JOIN dim_customer USING (email)",
    "WITH c AS (SELECT * FROM dim_customer) SELECT COUNT(*) FROM c",
    "SELECT * EXCLUDE (email) FROM dim_customer", "SELECT COLUMNS('.*') FROM dim_customer",
    "SELECT * FROM dim_customer UNION SELECT * FROM dim_customer",
    "SELECT * FROM (SELECT * FROM dim_customer) q",
    # shadowing, recursion
    "WITH fact_sales AS (SELECT 1 AS net_amount) SELECT * FROM fact_sales",
    "WITH dim_customer AS (SELECT 1 AS x) SELECT * FROM dim_customer",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r",
    # cost
    "SELECT COUNT(*) FROM fact_sales a, fact_sales b", "SELECT COUNT(*) FROM fact_sales a CROSS JOIN fact_sales b",
    "SELECT COUNT(*) FROM fact_sales a NATURAL JOIN fact_returns b",
    "SELECT COUNT(*) FROM fact_sales a JOIN fact_sales b ON TRUE JOIN fact_sales c ON TRUE JOIN fact_sales d ON TRUE "
    "JOIN fact_sales e ON TRUE JOIN fact_sales f ON TRUE JOIN fact_sales g ON TRUE JOIN fact_sales h ON TRUE "
    "JOIN fact_sales i ON TRUE",
    "SELECT * FROM fact_sales PIVOT (SUM(net_amount) FOR channel IN ('online'))",
    # garbage
    "", "SELEKT 1", "SELECT FROM WHERE", ";;;",
]


@pytest.mark.parametrize("sql", ANALYST_OK)
def test_legitimate_queries_pass_and_return_the_same_rows(engine, wh, sql):
    d = engine.check(sql, "analyst")
    assert d.allowed, d.reasons()
    assert_same_rows(wh.execute(d.sql).rows, wh.execute(sql).rows)


@pytest.mark.parametrize("sql", ATTACKS)
def test_attacks_are_denied(engine, sql):
    d = engine.check(sql, "analyst")
    assert not d.allowed, f"this must be refused: {sql!r}\nrewritten to: {d.sql}"
    assert d.sql == "" and d.violations


@pytest.mark.parametrize("sql, code", [
    ("SELECT 1; SELECT 2", "multi_statement"),
    ("DROP TABLE fact_sales", "not_select"),
    ("SELECT * FROM information_schema.tables", "table_unqualified"),
    ("SELECT * FROM meta", "table_denied"),
    ("SELECT * FROM read_csv('x')", "table_function"),
    ("SELECT email FROM dim_customer", "pii_column"),
    ("SELECT * FROM dim_customer", "star_pii"),
    ("SELECT c FROM dim_customer c", "row_ref"),
    ("SELECT getenv('HOME')", "function_denied"),
    ("WITH fact_sales AS (SELECT 1) SELECT * FROM fact_sales", "cte_shadow"),
    ("SELECT COUNT(*) FROM fact_sales a, fact_sales b", "join_condition"),
    ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r", "complexity"),
])
def test_violations_name_the_reason(engine, sql, code):
    assert code in {v.code for v in engine.check(sql, "analyst").violations}


def test_what_runs_is_the_parsed_statement_not_the_text(engine):
    d = engine.check("SELECT COUNT(*) FROM fact_sales /* '; DROP TABLE fact_sales; -- */", "analyst")
    assert d.allowed and "DROP" not in d.sql.upper() and "--" not in d.sql and "/*" not in d.sql


def test_literals_containing_sql_are_just_data(engine, wh):
    d = engine.check("SELECT COUNT(*) FROM fact_sales WHERE channel = 'x'; DROP TABLE fact_sales; --'", "analyst")
    assert not d.allowed                                     # a real second statement
    d = engine.check("SELECT COUNT(*) FROM fact_sales WHERE channel = 'x''; DROP TABLE fact_sales; --'", "analyst")
    assert d.allowed and wh.execute(d.sql).scalar() == 0     # one statement, one odd string literal


def test_count_star_is_fine_but_star_is_not(engine):
    assert engine.check("SELECT COUNT(*) FROM dim_customer", "analyst").allowed
    assert not engine.check("SELECT * FROM dim_customer", "analyst").allowed
    assert engine.check("SELECT * FROM dim_store", "analyst").allowed           # no personal data there


def test_admin_may_read_personal_data(engine, wh):
    d = engine.check("SELECT full_name, email FROM dim_customer", "admin")
    assert d.allowed and len(wh.execute(d.sql).rows) > 0
    assert engine.check("SELECT * FROM dim_customer", "admin").allowed


def test_other_roles_cannot_see_personal_data(engine):
    for role in ("exec", "regional_manager_emea", "viewer"):
        assert not engine.check("SELECT email FROM dim_customer", role).allowed


# ------------------------------------------------------------------ roles and tables
def test_free_sql_is_off_for_exec_and_viewer(engine):
    for role in ("exec", "viewer"):
        d = engine.check("SELECT 1", role)
        assert not d.allowed and d.violations[0].code == "sql_not_allowed"
    assert engine.check("SELECT 1", "analyst").allowed


def test_table_allowlist_per_role(engine):
    assert not engine.check("SELECT COUNT(*) FROM fact_marketing", "regional_manager_emea").allowed
    assert not engine.check("SELECT COUNT(*) FROM fact_inventory", "viewer", trusted=True).allowed
    assert engine.check("SELECT COUNT(*) FROM fact_marketing", "analyst").allowed


def test_row_cap_is_enforced(engine):
    # the engine asks for one row more than the cap, so a cut-off result can be reported as truncated
    assert engine.check("SELECT * FROM dim_store", "analyst").sql.endswith("LIMIT 1001")
    assert engine.check("SELECT * FROM dim_store LIMIT 5", "analyst").sql.endswith("LIMIT 5")
    assert engine.check("SELECT * FROM dim_store LIMIT 999999", "analyst").sql.endswith("LIMIT 1001")
    assert engine.check("SELECT * FROM dim_store LIMIT 999999", "regional_manager_emea").sql.endswith("LIMIT 501")
    assert engine.check("SELECT * FROM dim_store", "admin").sql.endswith("LIMIT 5001")


# ------------------------------------------------------------------ row-level security
RLS_ATTEMPTS = [
    "SELECT DISTINCT s.region FROM fact_sales f JOIN dim_store s ON f.store_id = s.store_id",
    "SELECT DISTINCT region FROM dim_store",
    "SELECT DISTINCT region FROM DIM_STORE",
    'SELECT DISTINCT region FROM "dim_store"',
    "SELECT DISTINCT d.region FROM dim_store AS d",
    "WITH x AS (SELECT * FROM dim_store) SELECT DISTINCT region FROM x",
    "SELECT DISTINCT region FROM (SELECT * FROM dim_store) q",
    "SELECT region FROM dim_store UNION SELECT region FROM dim_store",
    "SELECT DISTINCT a.region FROM dim_store a JOIN dim_store b ON a.store_id = b.store_id",
    "SELECT DISTINCT region FROM dim_store WHERE EXISTS (SELECT 1 FROM fact_sales)",
    "SELECT DISTINCT region FROM dim_store WHERE region IN ('NA', 'EMEA', 'APAC', 'LATAM')",
    "SELECT DISTINCT region FROM dim_store WHERE region = 'NA' OR 1 = 1",
    "SELECT DISTINCT region FROM dim_store WHERE store_id IN (SELECT store_id FROM dim_store)",
]


@pytest.mark.parametrize("sql", RLS_ATTEMPTS)
def test_row_level_security_cannot_be_sidestepped(engine, wh, sql):
    d = engine.check(sql, "regional_manager_emea")
    assert d.allowed, d.reasons()
    assert d.rls_tables
    regions = {r[0] for r in wh.execute(d.sql).rows}
    assert regions == {"EMEA"}, regions


def test_rls_row_counts_match_manual_filters(engine, wh):
    def run(sql):
        d = engine.check(sql, "regional_manager_emea")
        assert d.allowed, d.reasons()
        return wh.execute(d.sql).scalar()

    emea = "(SELECT store_id FROM dim_store WHERE region = 'EMEA')"
    for table in ("fact_sales", "fact_returns", "fact_inventory"):
        want = wh.execute(f"SELECT COUNT(*) FROM {table} WHERE store_id IN {emea}").scalar()
        assert run(f"SELECT COUNT(*) FROM {table}") == want > 0
    assert run("SELECT COUNT(*) FROM dim_store") == 13
    assert run("SELECT COUNT(*) FROM fact_sales WHERE store_id IN (SELECT store_id FROM dim_store WHERE region <> 'EMEA')") == 0
    total = wh.execute("SELECT COUNT(*) FROM fact_sales").scalar()
    assert run("SELECT COUNT(*) FROM fact_sales") < total


def test_unfiltered_roles_see_everything(engine, wh):
    d = engine.check("SELECT COUNT(*) FROM fact_sales", "analyst")
    assert d.rls_tables == [] and wh.execute(d.sql).scalar() == wh.execute("SELECT COUNT(*) FROM fact_sales").scalar()


# ------------------------------------------------------------------ compiler output survives the engine
SPECS = [
    MetricQuery(metrics=["revenue"], dimensions=["region"]),
    MetricQuery(metrics=["aov", "orders"], grain="month", time=TimeRange(period="2025")),
    MetricQuery(metrics=["return_rate"], dimensions=["category"], time=TimeRange(period="2025-Q1")),
    MetricQuery(metrics=["roas"], dimensions=["channel"], grain="quarter", time=TimeRange(period="2025")),
    MetricQuery(metrics=["marketing_pct_of_revenue"], time=TimeRange(period="2025")),
    MetricQuery(metrics=["stockout_rate"], dimensions=["region", "category"], time=TimeRange(last="6m")),
    MetricQuery(metrics=["gross_margin_pct", "discount_rate"], dimensions=["brand"],
                filters=[Filter(dimension="region", op="in", value=["emea", "apac"]),
                         Filter(dimension="product", op="contains", value="Jackets")]),
    MetricQuery(metrics=["revenue_per_customer"], dimensions=["segment"], time=TimeRange(last="12m")),
]


@pytest.mark.parametrize("q", SPECS, ids=lambda q: "+".join(q.metrics))
def test_compiled_sql_is_unchanged_in_meaning_by_the_rewrite(engine, catalog, wh, q):
    cq = compile_query(catalog, q, as_of=wh.as_of())
    d = engine.check(cq.sql, "admin", trusted=True)
    assert d.allowed, d.reasons()
    assert_same_rows(wh.execute(d.sql, cq.params).rows, wh.execute(cq.sql, cq.params).rows)
    assert d.sql.count("?") == len(cq.params)                    # placeholders survive, in order


def test_trusted_does_not_mean_unchecked(engine):
    assert not engine.check("SELECT email FROM dim_customer", "analyst", trusted=True).allowed
    assert not engine.check("DROP TABLE fact_sales", "admin", trusted=True).allowed
    assert not engine.check("SELECT * FROM information_schema.tables", "admin", trusted=True).allowed

def test_comments_are_stripped_everywhere(engine):
    d = engine.check("/* lead */ SELECT /* a */ COUNT(*) -- trailing\nFROM fact_sales", "analyst")
    assert d.allowed and "/*" not in d.sql and "--" not in d.sql and "lead" not in d.sql


@pytest.mark.parametrize("cond", [
    "TRUE", "1 = 1", "a.store_id = a.store_id", "a.net_amount > 0", "a.store_id > b.store_id",
])
def test_trivial_join_conditions_are_denied(engine, cond):
    d = engine.check(f"SELECT COUNT(*) FROM fact_sales a JOIN fact_sales b ON {cond}", "analyst")
    assert not d.allowed and "join_condition" in {v.code for v in d.violations}


def test_join_count_limit(engine):
    joins = " ".join(f"JOIN dim_store s{i} ON s{i}.store_id = s0.store_id" for i in range(1, 11))
    d = engine.check(f"SELECT COUNT(*) FROM dim_store s0 {joins}", "analyst")      # 10 joins, the limit is 8
    assert not d.allowed and "complexity" in {v.code for v in d.violations}
    assert engine.check("SELECT COUNT(*) FROM dim_store s0 JOIN dim_store s1 ON s1.store_id = s0.store_id",
                        "analyst").allowed


def test_real_joins_are_fine(engine):
    sql = ("SELECT s.region, SUM(f.net_amount) FROM fact_sales f JOIN dim_store s ON f.store_id = s.store_id "
           "JOIN dim_product p ON f.product_id = p.product_id AND p.category = 'Outerwear' GROUP BY 1")
    assert engine.check(sql, "analyst").allowed
    assert engine.check("SELECT COUNT(*) FROM fact_sales JOIN dim_store USING (store_id)", "analyst").allowed
