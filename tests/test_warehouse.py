import pytest

from metricmind.errors import QueryFailed, QueryTimeout


def test_as_of_and_meta(wh):
    assert wh.as_of().isoformat() == "2025-12-31"
    assert wh.meta()["scale"] == "0.25"


def test_row_cap(wh):
    res = wh.execute("SELECT * FROM range(100)", max_rows=10)
    assert res.truncated and len(res.rows) == 10


def test_timeout_stops_runaway_queries(wh):
    with pytest.raises(QueryTimeout):
        wh.execute("SELECT SUM(hash(a.range * b.range)) FROM range(200000) a, range(200000) b", timeout_s=0.5)
    assert wh.execute("SELECT 1").scalar() == 1            # and the connection still works


def test_read_only(wh):
    with pytest.raises(QueryFailed):
        wh.execute("INSERT INTO meta VALUES ('x', 'y')")


def test_no_external_access_and_locked_config(wh):
    with pytest.raises(QueryFailed):
        wh.execute("SELECT * FROM read_csv('/etc/hosts')")
    with pytest.raises(QueryFailed):
        wh.execute("SET enable_external_access = true")


def test_introspection(wh):
    t = wh.tables()
    assert {"fact_sales", "dim_customer", "meta"} <= set(t)
    assert ("email", "VARCHAR") in t["dim_customer"]
