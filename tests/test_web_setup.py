"""The Setup page and its API, against a fake Home Assistant and a fake Shelly."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from hvac import config, db, runner
from hvac.sources import factory, home_assistant as ha
from hvac.web import app as webapp
from tests.fakes_sources import HA, TOKEN, FakeHTTP, climate, ha_routes


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    db.connect(p).close()
    return p


def client(path, http=None, collector=None, connections=None):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=http, collector=collector, stop=asyncio.Event(),
                            connections=connections)
    return TestClient(webapp.create_app(ctx), raise_server_exceptions=False)


def setting(path, key):
    conn = db.connect(path)
    try:
        return config.get_setting(conn, key)
    finally:
        conn.close()


HA_CHOICE = {"thermostat_source": "home_assistant", "power_source": "home_assistant", "ha_url": HA,
             "ha_climate_entity": "climate.hall", "ha_power_heat_pump": "sensor.hp_power",
             "ha_power_air_handler": "", "ha_power_whole_home": ""}


def test_page_is_in_the_nav_and_says_how_to_sign_in_without_a_password_form(path):
    r = client(path).get("/setup")
    assert r.status_code == 200 and 'href="/setup"' in r.text and ">Setup</a>" in r.text
    assert "python -m hvac login" in r.text and "/static/setup.js" in r.text and "/static/setup.css" in r.text
    assert r.text.count('type="password"') == 1 and 'name="ha_token"' in r.text   # the Home Assistant token only
    for name in ("setup.js", "setup.css"):
        assert client(path).get(f"/static/{name}").status_code == 200


def test_current_setup(path, tmp_path):
    j = client(path).get("/api/setup").json()
    assert j["saved"]["thermostat_source"] == "smarthvac" and j["saved"]["power_source"] == "none"
    assert j["token_saved"] is False and j["smarthvac_signed_in"] is False and j["restart_needed"] is False
    assert "SmartHVAC" in j["answer"]
    assert j["checklist"] == {
        "thermostat_ok": False,
        "ntfy_set": False,
        "power_configured": False,
        "bills_count": 0,
        "rooms_count": 0,
    }
    (tmp_path / "session.json").write_text("{}", encoding="utf-8")
    j2 = client(path).get("/api/setup").json()
    assert j2["smarthvac_signed_in"] is True
    assert j2["checklist"]["thermostat_ok"] is True


def test_find_devices_lists_thermostats_and_power_sensors(path):
    http = FakeHTTP(ha_routes())
    r = client(path, http).post("/api/setup/find", json={"ha_url": HA, "ha_token": TOKEN})
    assert r.status_code == 200
    assert [c["entity_id"] for c in r.json()["climate"]] == ["climate.hall"]
    assert [p["entity_id"] for p in r.json()["power"]] == ["sensor.ah_power", "sensor.house_power", "sensor.hp_power"]
    assert TOKEN not in r.text
    assert not (path.parent / "ha_token").exists()   # looking is not saving


def test_save_keeps_the_token_in_a_file_and_never_gives_it_back(path, caplog):
    c = client(path, FakeHTTP(ha_routes()), connections=None)
    r = c.post("/api/setup/save", json={**HA_CHOICE, "ha_token": TOKEN})
    assert r.status_code == 200 and r.json()["token_saved"] is True
    assert setting(path, "thermostat_source") == "home_assistant" and setting(path, "ha_climate_entity") == "climate.hall"
    assert ha.load_token(HA) == TOKEN
    for url in ("/api/setup", "/api/settings", "/setup", "/api/health"):
        assert TOKEN not in c.get(url).text, url
    assert TOKEN not in r.text and TOKEN not in caplog.text
    conn = db.connect(path)
    assert all(TOKEN not in str(row[1]) for row in conn.execute("SELECT key, value FROM setting"))
    conn.close()
    again = c.post("/api/setup/save", json=HA_CHOICE)   # the token box left empty: keep the stored one
    assert again.status_code == 200


def test_a_restart_is_asked_for_when_the_running_connections_differ(path):
    conn = db.connect(path)
    running = factory.snapshot(conn)
    conn.close()
    c = client(path, FakeHTTP(ha_routes()), connections=running)
    assert c.get("/api/setup").json()["restart_needed"] is False
    assert c.post("/api/setup/save", json={**HA_CHOICE, "ha_token": TOKEN}).json()["restart_needed"] is True
    assert c.get("/api/setup").json()["restart_needed"] is True


def test_the_saved_token_is_not_sent_to_another_address(path):
    http = FakeHTTP(ha_routes())
    c = client(path, http)
    assert c.post("/api/setup/save", json={**HA_CHOICE, "ha_token": TOKEN}).status_code == 200
    for url, body in (("/api/setup/find", {}), ("/api/setup/test", HA_CHOICE), ("/api/setup/save", HA_CHOICE)):
        r = c.post(url, json={**body, "ha_url": "http://evil.example"})
        assert r.status_code == 422 and "token" in r.json()["detail"], url
    assert c.put("/api/settings", json={"ha_url": "http://evil.example"}).status_code == 200
    assert c.post("/api/setup/find", json={"ha_url": "http://evil.example"}).status_code == 422
    assert not any("evil" in u for u in http.urls)


@pytest.mark.parametrize("change,words", [
    ({"ha_url": ""}, "address"), ({"ha_url": "ftp://x"}, "ha_url"), ({"ha_climate_entity": ""}, "thermostat"),
    ({"ha_token": "two words"}, "token"), ({"ha_token": ""}, "token"), ({"ha_power_heat_pump": ""}, "power sensor"),
    ({"thermostat_source": "nest"}, "thermostat_source"), ({"web_host": "0.0.0.0"}, "web_host"),
    ({"thermostat_source": "csv", "power_source": "shelly"}, "Shelly"),
    ({"thermostat_source": "csv", "power_source": "shelly", "shelly_host": "10.0.0.2"}, "channel"),
])
def test_incomplete_or_bad_choices_are_refused_and_nothing_is_stored(path, change, words):
    body = {**HA_CHOICE, "ha_token": TOKEN, **change}
    r = client(path, FakeHTTP(ha_routes())).post("/api/setup/save", json=body)
    assert r.status_code == 422 and words in r.json()["detail"]
    assert setting(path, "thermostat_source") == "smarthvac" and not (path.parent / "ha_token").exists()


def test_connection_test_reads_without_saving(path):
    r = client(path, FakeHTTP(ha_routes())).post("/api/setup/test", json={**HA_CHOICE, "ha_token": TOKEN})
    j = r.json()
    assert j["ok"] is True
    text = " ".join(line["text"] for line in j["lines"])
    assert "68.5" in text and "running" in text and "1500" in text and TOKEN not in r.text
    assert setting(path, "thermostat_source") == "smarthvac"


def test_connection_test_warns_when_running_is_not_reported(path):
    http = FakeHTTP(ha_routes(climate(hvac_action=None)))
    j = client(path, http).post("/api/setup/test", json={**HA_CHOICE, "ha_token": TOKEN}).json()
    assert j["ok"] is False and any("runtime" in line["text"] for line in j["lines"])


def test_connection_test_reports_failure_plainly(path):
    http = FakeHTTP({f"{HA}/api/config": (401, {})})
    j = client(path, http).post("/api/setup/test", json={**HA_CHOICE, "ha_token": TOKEN}).json()
    assert j["ok"] is False and any("refused" in line["text"] for line in j["lines"])


def test_connection_test_for_shelly_and_smarthvac(path, tmp_path):
    (tmp_path / "session.json").write_text("{}", encoding="utf-8")
    http = FakeHTTP({"http://10.0.0.2/shelly": {"gen": 2}, "http://10.0.0.2/rpc/Shelly.GetStatus": {"switch:0": {"apower": 12}}})
    body = {"thermostat_source": "smarthvac", "power_source": "shelly", "shelly_host": "10.0.0.2",
            "shelly_heat_pump_channel": "0", "shelly_air_handler_channel": ""}
    j = client(path, http).post("/api/setup/test", json=body).json()
    assert j["ok"] is True and any("12 W" in line["text"] for line in j["lines"])


def test_cross_site_writes_are_refused(path):
    c = client(path, FakeHTTP(ha_routes()))
    r = c.post("/api/setup/save", json=HA_CHOICE, headers={"origin": "http://elsewhere.example"})
    assert r.status_code == 403


CSV = "timestamp,Room\n2026-01-04T12:00:00Z,68\n2026-01-04T12:05:00Z,69\n"


def upload(c, text=CSV, **data):
    return c.post("/api/setup/import-csv", files={"file": ("a.csv", text.encode(), "text/csv")}, data=data)


def test_csv_upload(path):
    c = client(path)
    r = upload(c, mapping="indoor_temp=Room")
    assert r.status_code == 200 and r.json()["added"] == 2 and "2 added" in r.json()["message"]
    assert upload(c, mapping="indoor_temp=Room").json()["added"] == 0
    assert c.get("/api/health").json()["samples"]["count"] == 2
    assert upload(c).status_code == 422                              # no temperature column without the mapping
    assert upload(c, mapping="rubbish").status_code == 422
    assert upload(c, preset="nest").status_code == 422


def test_a_file_bigger_than_the_json_limit_is_accepted(path):
    text = "timestamp,indoor_temp,note\n2026-01-04T12:00:00Z,68," + "x" * (2 * 1024 * 1024) + "\n"
    r = upload(client(path), text)
    assert r.status_code in (200, 422) and r.status_code != 413
