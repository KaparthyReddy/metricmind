import copy
from pathlib import Path

import pytest
import yaml

from metricmind.errors import AccessDenied, CatalogError
from metricmind.governance import Policies, check_policies_against_warehouse

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def raw():
    return yaml.safe_load((ROOT / "semantic" / "policies.yaml").read_text())


def test_real_policies_are_valid(policies, catalog, wh):
    assert policies.validate(catalog) == []
    assert check_policies_against_warehouse(policies, wh) == []
    assert {"admin", "exec", "analyst", "regional_manager_emea", "viewer"} <= set(policies.roles)


def test_role_lookup_and_caps(policies):
    assert policies.max_rows("viewer") == 200
    assert policies.max_rows("regional_manager_emea") == 500
    with pytest.raises(AccessDenied) as e:
        policies.role("intern")
    assert "analyst" in e.value.suggestions


def _problems(raw, catalog, mutate):
    r = copy.deepcopy(raw)
    mutate(r)
    return Policies.from_dict(r).validate(catalog)


@pytest.mark.parametrize("mutate, expected", [
    (lambda r: r["roles"]["viewer"]["tables"].append("fact_nope"), "unknown table"),
    (lambda r: r["roles"]["viewer"].update(metrics=["revnue"]), "unknown metric"),
    (lambda r: r["roles"]["viewer"].update(dimensions=["zodiac"]), "unknown dimension"),
    (lambda r: r["roles"]["viewer"].update(doc_access=["secret"]), "document class"),
    (lambda r: r["roles"]["viewer"]["row_filters"].update(fact_marketing="1 = 1") if "row_filters" in r["roles"]["viewer"]
     else r["roles"]["viewer"].update(row_filters={"fact_marketing": "1 = 1"}), "cannot read"),
    (lambda r: r["roles"]["regional_manager_emea"]["row_filters"].update(dim_store="region = = 'EMEA'"), "row filter"),
    (lambda r: r["roles"]["regional_manager_emea"]["row_filters"].update(dim_store="region IN (SELECT 1) UNION SELECT 2"), "row filter"),
    (lambda r: r["roles"]["regional_manager_emea"]["row_filters"].update(
        fact_sales="store_id IN (SELECT store_id FROM fact_marketing)"), "reads table"),
    (lambda r: r["roles"]["regional_manager_emea"]["row_filters"].pop("fact_returns"), "without a row filter"),
    (lambda r: r["roles"]["viewer"].update(tables=["*", "fact_sales"]), "'*' cannot be combined"),
])
def test_validation_catches_mistakes(raw, catalog, mutate, expected):
    problems = _problems(raw, catalog, mutate)
    assert any(expected in p for p in problems), problems


def test_malformed_files_are_rejected():
    with pytest.raises(CatalogError):
        Policies.from_dict(["not", "a", "mapping"])
    with pytest.raises(CatalogError):
        Policies.from_dict({"roles": {}})
    with pytest.raises(CatalogError):
        Policies.from_dict({"roles": {"x": {"max_rows": "lots"}}})


def test_bad_row_filter_is_caught_by_the_warehouse_check(raw, wh):
    r = copy.deepcopy(raw)
    r["roles"]["regional_manager_emea"]["row_filters"]["dim_store"] = "no_such_column = 'EMEA'"
    problems = check_policies_against_warehouse(Policies.from_dict(r), wh)
    assert any("dim_store" in p and "does not run" in p for p in problems)
