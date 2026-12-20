"""Demo mode: made-up data in a temporary folder, a clear banner, no collector and nothing sent anywhere."""
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hvac import cli, config, db, demo, runner
from hvac.web import app as webapp

NOW = datetime(2027, 1, 20, 18, 30, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    demo.build(folder, NOW, days=30)
    return folder


def test_the_made_up_home(home):
    conn = db.connect(home / "hvac.sqlite3")
    try:
        count, last = conn.execute("SELECT COUNT(*), MAX(ts) FROM sample").fetchone()
        assert count > 500 and 0 <= NOW.timestamp() - last <= 120
        assert config.get_setting(conn, "thermostat_source") == "csv" and config.get_setting(conn, "ntfy_topic") == ""
        assert "example" in config.get_setting(conn, "location_name").lower()
        for table in ("weather", "typical_year", "day", "model_fit", "power", "bill", "room_sample", "log_entry"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0, table
    finally:
        conn.close()
    assert not (home / "session.json").exists() and not (home / "ha_token").exists()


def test_pages_say_it_is_example_data(home, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(home))
    client = TestClient(demo.create_demo_app(NOW), raise_server_exceptions=False)
    for path in ("/", "/setup", "/settings", "/house"):
        r = client.get(path)
        assert r.status_code == 200 and "Example data" in r.text, path
    for path in ("/api/now", "/api/days", "/api/performance", "/api/rail", "/api/health"):
        assert client.get(path).status_code == 200, path


def test_nothing_that_would_reach_out_is_allowed(home, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(home))
    client = TestClient(demo.create_demo_app(NOW), raise_server_exceptions=False)
    for path in ("/api/setup/find", "/api/setup/test", "/api/sensors/find", "/api/house/locate", "/api/house/buildings",
                 "/api/house/horizon", "/api/heatpump/lookup", "/api/heatpump/apply", "/api/alerts/test"):
        r = client.post(path, json={})
        assert r.status_code == 403 and "example data" in r.json()["detail"], path
    assert client.post("/api/setup/find", json={}, headers={"Host": "elsewhere.example"}).status_code == 403


def test_the_normal_app_has_no_banner(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    assert "Example data" not in TestClient(webapp.create_app()).get("/").text


def test_demo_command_uses_a_temporary_folder_and_never_the_real_one(tmp_path, monkeypatch):
    real = tmp_path / "real"
    monkeypatch.setenv("HVAC_DATA", str(real))
    seen = {}

    def serve(app, **kwargs):
        seen.update(kwargs, folder=Path(os.environ["HVAC_DATA"]))
        assert (seen["folder"] / "hvac.sqlite3").exists()

    def forbidden(*args, **kwargs):
        raise AssertionError("the demo must not start the app's jobs")

    monkeypatch.setattr(demo, "DAYS", 12)
    monkeypatch.setattr(demo.uvicorn, "run", serve)
    monkeypatch.setattr(runner, "run_all", forbidden)
    assert cli.main(["demo"]) == 0
    assert seen["host"] == "127.0.0.1" and seen["folder"] != real
    assert not seen["folder"].exists() and not real.exists()
    assert os.environ["HVAC_DATA"] == str(real)
