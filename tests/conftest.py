from pathlib import Path

import pytest

from metricmind.catalog import load_catalog
from metricmind.data.generate import create_warehouse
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
