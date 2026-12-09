from datetime import date

import pytest

from metricmind.agents import (FileMemoryStore, InMemoryStore, Lexicon, SessionMemory, is_followup, merge_followup,
                               parse_question, spec_from_parsed)
from metricmind.catalog import Filter, TimeRange

AS_OF = date(2025, 12, 31)


@pytest.fixture(params=["memory", "file"])
def memory(request, tmp_path):
    store = InMemoryStore() if request.param == "memory" else FileMemoryStore(tmp_path / "mem")
    return SessionMemory(store, max_turns=3)


def test_remember_and_recall(memory):
    assert memory.last_spec("ann", "s1") is None
    memory.remember("ann", "s1", "revenue by region", "metric", {"metrics": ["revenue"]})
    memory.remember("ann", "s1", "and orders", "metric", {"metrics": ["orders"]})
    assert memory.last_spec("ann", "s1") == {"metrics": ["revenue"] and ["orders"]}
    assert [t["question"] for t in memory.history("ann", "s1")] == ["revenue by region", "and orders"]


def test_users_and_sessions_are_isolated(memory):
    memory.remember("ann", "s1", "q", "metric", {"metrics": ["revenue"]})
    assert memory.last_spec("bob", "s1") is None and memory.last_spec("ann", "s2") is None
    memory.clear("ann", "s1")
    assert memory.last_spec("ann", "s1") is None


def test_history_is_bounded(memory):
    for i in range(7):
        memory.remember("ann", "s1", f"q{i}", "metric", {"metrics": [f"m{i}"]})
    assert [t["question"] for t in memory.history("ann", "s1")] == ["q4", "q5", "q6"]


@pytest.mark.parametrize("bad", ["", "a b", "../x", "x" * 65, "s;1", "é"])
def test_session_ids_are_validated(memory, bad):
    with pytest.raises(ValueError):
        memory.remember("ann", bad, "q", "metric", {})


def test_file_store_survives_a_restart_and_corruption(tmp_path):
    SessionMemory(FileMemoryStore(tmp_path)).remember("ann", "s1", "q", "metric", {"metrics": ["revenue"]})
    assert SessionMemory(FileMemoryStore(tmp_path)).last_spec("ann", "s1") == {"metrics": ["revenue"]}
    for p in tmp_path.glob("*.json"):
        p.write_text("{not json")
    assert SessionMemory(FileMemoryStore(tmp_path)).last_spec("ann", "s1") is None


# ------------------------------------------------------------------ follow-ups
@pytest.fixture()
def parse(catalog):
    lex = Lexicon(catalog)
    return lambda q: parse_question(q, catalog, AS_OF, lex)


def prev_spec(parse, q="revenue by region last 12 months"):
    return spec_from_parsed(parse(q))


def test_spec_roundtrip_is_json_safe(parse):
    import json
    spec = spec_from_parsed(parse("compare revenue 2025 vs 2024 for EMEA"))
    assert json.loads(json.dumps(spec)) == spec
    assert spec["baseline"] == {"period": "2024"} and spec["time"] == {"period": "2025"}
    assert spec["filters"] == [{"dimension": "region", "op": "=", "value": "EMEA"}]


def test_followup_detection(parse):
    prev = prev_spec(parse)
    assert is_followup(parse("and for APAC?"), prev) and is_followup(parse("what about last quarter?"), prev)
    assert is_followup(parse("by category instead"), prev)
    assert not is_followup(parse("orders by region"), prev)                  # has its own metric
    assert not is_followup(parse("and for APAC?"), None)
    assert not is_followup(parse("hello there"), prev)                       # adds no constraint


def test_followup_changes_the_filter_and_keeps_the_rest(parse):
    p = merge_followup(prev_spec(parse), parse("and for APAC?"))
    assert (p.intent, p.metrics, p.dimensions) == ("metric", ["revenue"], ["region"])
    assert p.filters == [Filter(dimension="region", op="=", value="APAC")]
    assert p.time == TimeRange(last="12m") and any("follow-up" in a for a in p.assumptions)


def test_followup_replaces_time_dimension_and_grain(parse):
    prev = prev_spec(parse)
    assert merge_followup(prev, parse("what about last quarter?")).time == TimeRange(period="2025-Q4")
    p = merge_followup(prev, parse("by category instead"))
    assert p.dimensions == ["category"] and p.time == TimeRange(last="12m")
    assert merge_followup(prev, parse("monthly please")).grain == "month"


def test_followup_filters_accumulate_across_dimensions(parse):
    prev = prev_spec(parse, "revenue for EMEA by category")
    p = merge_followup(prev, parse("only online"))
    assert {(f.dimension, f.value) for f in p.filters} == {("region", "EMEA"), ("channel", "online")}
    p2 = merge_followup(spec_from_parsed(p), parse("and for APAC?"))
    assert {(f.dimension, f.value) for f in p2.filters} == {("channel", "online"), ("region", "APAC")}


def test_followup_keeps_the_kind_of_question(parse):
    prev = prev_spec(parse, "compare revenue 2025 vs 2024")
    p = merge_followup(prev, parse("and for EMEA?"))
    assert p.intent == "compare" and p.time == TimeRange(period="2025") and p.baseline == TimeRange(period="2024")
    prev = prev_spec(parse, "why did online orders in EMEA drop in August 2025")
    assert merge_followup(prev, parse("and in APAC?")).intent == "explain"
