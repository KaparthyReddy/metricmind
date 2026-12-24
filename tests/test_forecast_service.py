import json
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from metricmind.errors import ToolError
from metricmind.forecast import BaselinePredictor, RemotePredictor
from metricmind.forecast.service import create_app

WEEK = np.array([10.0, 12, 14, 16, 18, 30, 25])
VALUES = [float(x) for x in np.tile(WEEK, 20)[:120]]
KEY = {"x-api-key": "secret"}


@pytest.fixture()
def client():
    return TestClient(create_app(BaselinePredictor(), api_key="secret"))


def body(**kw):
    return {"values": VALUES, "last_date": "2025-12-31", "horizon": 14, "metric": "revenue", **kw}


def test_health_is_open_and_predict_needs_the_key(client):
    assert client.get("/health").json() == {"status": "ok", "predictor": "seasonal-naive"}
    assert client.post("/predict", json=body()).status_code == 401
    assert client.post("/predict", json=body(), headers={"x-api-key": "nope"}).status_code == 401
    r = client.post("/predict", json=body(), headers=KEY)
    d = r.json()
    assert r.status_code == 200 and len(d["point"]) == len(d["lower"]) == len(d["upper"]) == 14
    assert d["model"] == "seasonal-naive" and "coverage" in d["backtest"]


@pytest.mark.parametrize("patch", [{"values": [1.0] * 10}, {"values": [-1.0] * 40}, {"horizon": 0}, {"horizon": 181},
                                   {"metric": "bad metric!"}, {"last_date": "tomorrow"}])
def test_invalid_requests_are_rejected(client, patch):
    assert client.post("/predict", json=body(**patch), headers=KEY).status_code == 422


def test_non_finite_numbers_are_rejected_without_echoing_the_input(client):
    text = json.dumps(body(values=VALUES[:-1] + [float("nan")]))
    r = client.post("/predict", content=text, headers={**KEY, "content-type": "application/json"})
    assert r.status_code == 422 and "NaN" not in r.text and "nan" not in r.text.lower().replace("finite", "")
    assert r.json()["detail"][0]["loc"] == ["body", "values"] and "finite" in r.json()["detail"][0]["msg"]


def test_the_remote_predictor_matches_the_local_one(client):
    remote = RemotePredictor("http://testserver", api_key="secret", client=client)
    got = remote.predict(np.array(VALUES), date(2025, 12, 31), 14, "revenue")
    want = BaselinePredictor().predict(np.array(VALUES), date(2025, 12, 31), 14, "revenue")
    assert np.allclose(got.point, want.point) and np.allclose(got.lower, want.lower) and np.allclose(got.upper, want.upper)
    assert got.backtest == pytest.approx(want.backtest)


def test_remote_failures_are_tool_errors(client):
    with pytest.raises(ToolError, match="API key"):
        RemotePredictor("http://testserver", api_key="wrong", client=client).predict(np.array(VALUES), date(2025, 12, 31), 7)
    with pytest.raises(ToolError, match="not reachable"):
        RemotePredictor("http://127.0.0.1:9", timeout=0.5).predict(np.array(VALUES), date(2025, 12, 31), 7)
