import copy
from pathlib import Path

import pytest
import yaml

from metricmind.catalog import Catalog
from metricmind.catalog.check import check_against_warehouse
from metricmind.errors import CatalogError, InvalidQuery, UnknownDimension, UnknownMetric

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def raw() -> dict:
    return yaml.safe_load((ROOT / "semantic" / "catalog.yaml").read_text())


def test_loads_and_has_expected_shape(catalog):
    assert len(catalog.metrics) >= 25
    assert {"region", "channel", "category"} <= set(catalog.dimensions)
    assert catalog.metrics["revenue"].certified
    assert not catalog.metrics["units_per_order"].certified


def test_synonyms_resolve(catalog):
    assert catalog.metric("net sales").name == "revenue"
    assert catalog.metric("Average Order Value").name == "aov"
    assert catalog.metric("return on ad spend").name == "roas"
    assert catalog.dimension("territory").name == "region"


def test_unknown_names_come_with_suggestions(catalog):
    with pytest.raises(UnknownMetric) as e:
        catalog.metric("revnue")
    assert "revenue" in e.value.suggestions
    with pytest.raises(UnknownDimension):
        catalog.dimension("zodiac sign")


def test_canonical_values(catalog):
    assert catalog.canonical_value("region", "emea") == "EMEA"
    assert catalog.canonical_value("channel", "In Store") == "in_store"
    with pytest.raises(InvalidQuery) as e:
        catalog.canonical_value("channel", "carrier pigeon")
    assert "valid_values" in e.value.detail


def test_base_metrics_and_dimensions(catalog):
    assert catalog.base_metrics("aov") == ["revenue", "orders"]
    assert set(catalog.base_metrics("return_rate")) == {"refunds", "revenue"}
    assert "region" in catalog.available_dimensions(["revenue"])
    assert "region" not in catalog.available_dimensions(["marketing_spend"])
    assert catalog.available_dimensions(["roas"]) == ["channel"]


def _mutate(raw, fn):
    r = copy.deepcopy(raw)
    fn(r)
    return r


@pytest.mark.parametrize("mutation, expected", [
    (lambda r: r["metrics"][0].update(entity="nope"), "unknown entity"),
    (lambda r: r["metrics"][0].update(expression="f.net_amount * 2"), "aggregate"),
    (lambda r: r["metrics"][0].update(expression="SUM(net_amount)"), "qualified"),
    (lambda r: r["metrics"][0].update(expression="SUM(zzz.net_amount)"), "alias"),
    (lambda r: r["entities"][0]["dimensions"].update(bogus="f.channel"), "unknown dimension"),
    (lambda r: r["metrics"][1].update(synonyms=["net sales"]), "synonym"),
    (lambda r: r["metrics"].append({"name": "x_bad", "description": "d", "kind": "derived", "expression": "nope / orders"}), "unknown metric"),
    (lambda r: r["metrics"].extend([
        {"name": "cyc_a", "description": "d", "kind": "derived", "expression": "cyc_b + 1"},
        {"name": "cyc_b", "description": "d", "kind": "derived", "expression": "cyc_a + 1"}]), "cycle"),
    (lambda r: r["metrics"].append({"name": "x_fn", "description": "d", "kind": "derived", "expression": "ABS(revenue)"}), "allowed"),
    (lambda r: r["metrics"].append(copy.deepcopy(r["metrics"][0])), "duplicate"),
])
def test_validation_rejects_bad_catalogs(raw, mutation, expected):
    with pytest.raises(CatalogError, match=expected):
        Catalog.from_dict(_mutate(raw, mutation))


def test_catalog_matches_the_warehouse(catalog, wh):
    assert check_against_warehouse(catalog, wh) == []


def test_drift_is_detected(raw, wh):
    r = copy.deepcopy(raw)
    r["dimensions"][0]["values"].append("ANTARCTICA")                 # region value that does not exist
    problems = check_against_warehouse(Catalog.from_dict(r), wh)
    assert any("ANTARCTICA" in p for p in problems)
