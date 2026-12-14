"""The thermal rail's default markers (GET /api/rail) and the early-estimate field of render_result."""
import json
import math

import pytest

from test_web_core import NOW, FakeCollector, empty_client, data_dir, filled_copy, filled_db, make_client  # noqa: F401

from hvac import config, db
from hvac.analysis import engine
from hvac.analysis.stats import AnalysisResult
from hvac.web import app as webapp

KINDS = {"now", "balance", "coldlimit", "design", "low", "custom"}


def _markers(client):
    r = client.get("/api/rail")
    assert r.status_code == 200
    assert "NaN" not in r.text
    body = r.json()
    for m in body["markers"]:
        assert m["kind"] in KINDS
        assert isinstance(m["temp"], (int, float)) and math.isfinite(m["temp"])
        assert m["label"]
    return body["markers"]


def test_rail_is_empty_on_a_fresh_install(empty_client):
    assert _markers(empty_client) == []


@pytest.fixture(autouse=True)
def _dates_are_current(monkeypatch):
    monkeypatch.setattr(engine, "_future", lambda: 2**62)  # the stored dates are this test's "now"


def _save_balance(path, **details):
    """Store a fitted heating baseline whose balance point is 42.5 °F (newest row for cp_heat)."""
    result = AnalysisResult(kind="cp_heat", ok=True, n=details.get("days_have", 30), grade="C" if details else "A",
                            values={"heat_loss_index": 24.1, "balance_point": 42.5}, details=details)
    end = int(NOW.timestamp()) + 3600
    conn = db.connect(path)
    try:
        engine._save(conn, "cp_heat", result, end - 30 * 86400, end, end)
        conn.commit()
    finally:
        conn.close()


def test_rail_has_defaults_on_a_filled_house(filled_copy):
    _save_balance(filled_copy)
    markers = {m["kind"]: m for m in _markers(make_client(filled_copy, FakeCollector()))}
    assert markers["balance"] == {"temp": 42.5, "label": "heating starts", "kind": "balance"}
    assert "now" in markers


def test_rail_design_low_comes_from_the_typical_year(filled_copy):
    conn = db.connect(filled_copy)
    try:
        config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 15.8}))
    finally:
        conn.close()
    markers = {m["kind"]: m for m in _markers(make_client(filled_copy, FakeCollector()))}
    assert markers["design"]["temp"] == 15.8


def test_rail_marks_an_early_balance_point_as_approximate(filled_copy):
    _save_balance(filled_copy, early=True, days_have=7, days_needed=21)
    markers = {m["kind"]: m for m in _markers(make_client(filled_copy, FakeCollector()))}
    assert markers["balance"]["approx"] is True
    assert "early" in markers["balance"]["label"]


def test_render_result_carries_the_early_progress():
    early = AnalysisResult(kind="cp_heat", ok=True, n=7, grade="C", values={"slope": 24.1},
                           details={"early": True, "days_have": 7, "days_needed": 21})
    assert webapp.render_result(early)["early"] == {"days_have": 7, "days_needed": 21}
    full = AnalysisResult(kind="cp_heat", ok=True, n=30, grade="A", values={"slope": 24.1})
    assert webapp.render_result(full)["early"] is None
    assert webapp.render_result(None)["early"] is None
