from pathlib import Path

import pytest

from metricmind.catalog import load_catalog
from metricmind.data.generate import create_warehouse
from metricmind.governance import AuditLog, Guard, SqlPolicyEngine, load_policies
from metricmind.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def warehouse_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("wh") / "warehouse.duckdb"
    create_warehouse(path, scale=0.25, seed=7)
    return path


@pytest.fixture(scope="session")
def wh(warehouse_path) -> Warehouse:
    return Warehouse(warehouse_path)


@pytest.fixture(scope="session")
def catalog():
    return load_catalog(ROOT / "semantic" / "catalog.yaml")


@pytest.fixture(scope="session")
def policies():
    return load_policies(ROOT / "semantic" / "policies.yaml")


@pytest.fixture(scope="session")
def engine(catalog, policies):
    return SqlPolicyEngine(catalog, policies)


@pytest.fixture()
def guard(catalog, wh, policies, tmp_path):
    return Guard(catalog=catalog, warehouse=wh, policies=policies, audit=AuditLog(tmp_path / "audit.jsonl"))
