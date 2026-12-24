import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from metricmind.cli import app
from metricmind.config import get_settings
from metricmind.retrieval import ingest_default

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


@pytest.fixture()
def cli_env(tmp_path, monkeypatch, warehouse_path):
    var = tmp_path / "var"
    var.mkdir()
    shutil.copy(warehouse_path, var / "warehouse.duckdb")
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("METRICMIND_VAR_DIR", str(var))
    monkeypatch.setenv("METRICMIND_LLM_BACKEND", "heuristic")
    monkeypatch.setenv("METRICMIND_FORECAST_ENABLED", "false")
    monkeypatch.setenv("METRICMIND_MODEL_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()
    ingest_default(get_settings())
    yield var
    get_settings.cache_clear()


def ask_json(*args):
    r = runner.invoke(app, ["ask", *args, "--json"])
    return r, json.loads(r.stdout)


def test_ask_prints_a_verified_answer_as_json(cli_env):
    r, out = ask_json("revenue by region in 2025")
    assert r.exit_code == 0 and out["status"] == "ok" and out["verified"] and "| EMEA |" in out["text"]
    assert out["evidence"][0]["queries"][0]["params"] == ["2025-01-01", "2025-12-31"]


def test_the_role_option_applies(cli_env):
    _, out = ask_json("revenue by region in 2025", "--role", "regional_manager_emea")
    assert "| EMEA |" in out["text"] and "| NA |" not in out["text"]
    _, out = ask_json("units per order by region", "--role", "exec")
    assert out["status"] == "refused"


def test_sessions_persist_between_invocations(cli_env):
    ask_json("revenue by region in 2025", "--session", "t1")
    _, out = ask_json("and for APAC?", "--session", "t1")
    assert out["understood_by"] == "heuristic+memory" and "Filters applied: region = APAC" in out["text"]
    assert any((cli_env / "memory").iterdir())


def test_errors_exit_non_zero_and_audit_is_written(cli_env):
    r, out = ask_json("forecast revenue for the next 2 weeks")
    assert r.exit_code == 1 and out["status"] == "error"
    assert (cli_env / "audit" / "audit.jsonl").exists()
    assert runner.invoke(app, ["audit", "verify"]).exit_code == 0


def test_the_human_output_shows_steps_and_status(cli_env):
    r = runner.invoke(app, ["ask", "revenue by region in 2025", "--trace"])
    assert r.exit_code == 0 and "status: ok" in r.stdout and "verified: yes" in r.stdout and "metric_query" in r.stdout

def test_forecasts_work_when_enabled(cli_env, monkeypatch):
    monkeypatch.setenv("METRICMIND_FORECAST_ENABLED", "true")
    get_settings.cache_clear()
    r, out = ask_json("forecast revenue for the next 2 weeks")
    assert r.exit_code == 0 and out["status"] == "ok" and out["verified"] and "Expected total" in out["text"]
