"""The Power and cost page and API, and the power line on the Now page."""
from datetime import datetime, timedelta, timezone

import pytest

import synth_power as sp
from hvac import config, db
from hvac.analysis import engine, power
from hvac.web import app as webapp
from test_web_core import FakeCollector, make_client

T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
NOON = int(T0.timestamp()) + 17 * 3600
NOW = datetime.fromtimestamp(NOON + 3660, timezone.utc)


def client(tmp_path, *, rows=True):
    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        if rows:
            sp.insert(conn, "heat_pump", [(NOON + i, 1500.0) for i in range(0, 3601, 60)])
            config.set_setting(conn, "electricity_price", "0.20")
    finally:
        conn.close()
    return make_client(path, FakeCollector(), now=NOW), path


def test_without_a_monitor_everything_says_so_and_nothing_else_changes(tmp_path):
    c, path = client(tmp_path, rows=False)
    assert ("/power", "Power and cost") in webapp.registered_pages()
    page = c.get("/power")
    assert page.status_code == 200 and "No power monitor yet" in page.text and 'href="/setup"' in page.text
    assert "power.js" not in page.text
    assert c.get("/api/power").json() == {"monitor": False, "message": "No power monitor yet.", "tz": "America/New_York"}
    assert "power" not in c.get("/api/now").json()
    conn = db.connect(path)
    try:
        engine.run_nightly(conn, NOW)
    finally:
        conn.close()
    assert power.KIND not in [x["kind"] for x in c.get("/api/performance").json()["cards"]]
    assert power.KIND not in [m["kind"] for m in c.get("/api/health").json()["models"]]
    assert 'id="now-power" hidden' in c.get("/").text


def test_with_readings_before_any_nightly_run(tmp_path):
    c, path = client(tmp_path)
    r = c.get("/api/power")
    assert r.status_code == 200 and "NaN" not in r.text
    j = r.json()
    assert j["monitor"] is True and j["recent"]["headline"]["kwh"] == pytest.approx(1.5)
    assert j["recent"]["headline"]["cost"] == pytest.approx(0.30)
    assert j["baseline"]["ok"] is False and "of the 14 needed" in j["baseline"]["message"]
    assert j["rising"]["ok"] is False and j["load"]["ok"] is False
    page = c.get("/power")
    assert "power.js" in page.text and "power.css" in page.text and "No power monitor yet" not in page.text
    assert c.get("/static/power.js").status_code == 200 and c.get("/static/power.css").status_code == 200


def test_after_a_nightly_run_and_on_the_now_page(tmp_path):
    c, path = client(tmp_path)
    conn = db.connect(path)
    try:
        engine.run_nightly(conn, NOW)
    finally:
        conn.close()
    assert c.get("/api/power").json()["months"][0]["kwh"]["heat_pump"] == pytest.approx(1.5)
    p = c.get("/api/now").json()["power"]
    assert p["today_kwh"] == pytest.approx(1.5) and p["today_cost"] == pytest.approx(0.30) and p["watts"] == 1500.0
    assert power.KIND not in [x["kind"] for x in c.get("/api/performance").json()["cards"]]   # it has its own page
    assert power.KIND in [m["kind"] for m in c.get("/api/health").json()["models"]]


def test_a_monitor_silent_for_over_a_year(tmp_path):
    c, path = client(tmp_path)
    late = make_client(path, FakeCollector(), now=NOW + timedelta(days=400))
    j = late.get("/api/power").json()
    assert j["monitor"] is True and j["recent"]["headline"] is None and j["months"] == []
