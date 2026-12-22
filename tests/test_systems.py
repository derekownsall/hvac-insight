"""More than one heat pump: separate systems, zone thermostats, backup heat, unseen heat and twinned units."""
import json
from datetime import date, datetime, timedelta, timezone

import pytest
from fakes_sources import HA, TOKEN, FakeHTTP, climate
from fastapi.testclient import TestClient

from hvac import config, db, systems
from hvac.analysis import engine, rc_model
from hvac.analysis.frames import load_days
from hvac.sources import home_assistant as ha
from hvac.sources import rooms
from hvac.web import app as webapp

NOW = datetime(2027, 2, 2, 12, 0, tzinfo=timezone.utc)
T = int(NOW.timestamp())


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    c = db.connect(p)
    config.set_setting(c, "tz", "UTC")
    c.close()
    return p


@pytest.fixture
def conn(path):
    c = db.connect(path)
    yield c
    c.close()


@pytest.fixture
def client(path):
    return TestClient(webapp.create_app(now=lambda: NOW), raise_server_exceptions=False)


def add_days(conn, runtime, outs, indoor=68.0):
    start = date(2027, 1, 1)
    with conn:
        for i, (run, out) in enumerate(zip(runtime, outs)):
            data = {"runtime_heat_min": run, "runtime_cool_min": 0, "out_mean": out, "indoor_mean": indoor,
                    "season": "heating", "wind_mean": 5.0, "sun_kwh": 1.0}
            conn.execute("INSERT OR REPLACE INTO day(date, data_json, coverage_pct) VALUES (?,?,100)",
                         ((start + timedelta(days=i)).isoformat(), json.dumps(data)))


OUTS = [20 + (i * 7) % 25 for i in range(30)]


def second(conn, **kw):
    return systems.add(conn, **({"name": "Upstairs", "source": "csv"} | kw))


def test_there_is_one_heat_pump_to_begin_with(conn):
    [one] = systems.all_systems(conn)
    assert (one["id"], one["name"], one["units"], one["backup"]) == (1, "Heat pump 1", 1, "none")


def test_a_second_heat_pump_gets_its_own_readings(conn, tmp_path):
    new = second(conn)
    assert new["id"] == 2
    other = systems.open_system(conn, 2)
    with other:
        other.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 71)", (T,))
    assert conn.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 0
    assert config.get_setting(other, "tz") == "UTC" and (tmp_path / "system-2.sqlite3").exists()
    other.close()


def test_the_weather_is_shared_but_the_model_and_connection_are_not(conn):
    config.set_setting(conn, "rated_btuh_47", "36000")
    config.set_setting(conn, "ha_climate_entity", "climate.downstairs")
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, fetched_at, temp) VALUES (?,?,?,?,?)", (T, "1h", "obs", T, 30.0))
    second(conn, source="home_assistant", entities="climate.upstairs")
    other = systems.open_system(conn, 2)
    assert other.execute("SELECT temp FROM weather").fetchone()[0] == 30.0
    assert config.get_setting(other, "rated_btuh_47") == ""
    assert config.get_setting(other, "ha_climate_entity") == "climate.upstairs"
    other.close()


@pytest.mark.parametrize("kw", [{"name": ""}, {"source": "pigeon"}, {"units": 9}, {"tons": 80}, {"backup": "coal"},
                                {"source": "home_assistant"}, {"source": "smarthvac"}])
def test_a_bad_heat_pump_is_refused(conn, kw):
    with pytest.raises(ValueError):
        second(conn, **kw)


def test_removing_a_heat_pump_keeps_its_file_and_never_reuses_its_number(conn, tmp_path):
    second(conn)
    systems.open_system(conn, 2).close()
    systems.remove(conn, 2)
    assert [s["id"] for s in systems.all_systems(conn)] == [1] and (tmp_path / "system-2.sqlite3").exists()
    assert second(conn)["id"] == 3
    with pytest.raises(ValueError):
        systems.remove(conn, 1)


def test_the_whole_home_adds_the_runtimes_weighted_by_size(conn):
    second(conn, tons=3)
    systems.update(conn, 1, name="Downstairs", units=1, tons=1, backup="none")
    add_days(conn, [400] * 30, OUTS)
    other = systems.open_system(conn, 2)
    add_days(other, [200] * 30, OUTS)
    other.close()
    home = systems.home(conn, NOW)
    assert home["basis"] == "capacity" and home["equal_weights"] is False
    assert home["days"]["runtime_heat_min"].iloc[0] == pytest.approx((400 * 1 + 200 * 3) / 4)
    assert home["shares"] == {1: pytest.approx(0.4), 2: pytest.approx(0.6)}


def test_the_whole_home_figure_is_fitted_from_the_combined_days(conn):
    second(conn)
    add_days(conn, [max(0, (55 - o) * 8) for o in OUTS], OUTS)
    other = systems.open_system(conn, 2)
    add_days(other, [max(0, (55 - o) * 4) for o in OUTS], OUTS)
    other.close()
    home = systems.home(conn, NOW)
    assert home["equal_weights"] is True
    assert home["heat"].values["heat_loss_index"] == pytest.approx(6, abs=0.6)


def test_the_whole_home_is_refused_without_data_from_every_heat_pump(conn):
    second(conn)
    add_days(conn, [400] * 30, OUTS)
    home = systems.home(conn, NOW)
    assert home["heat"] is None and "Upstairs" in home["why"]


def test_a_heat_source_the_app_cannot_see_turns_the_heat_loss_off(conn):
    add_days(conn, [max(0, (55 - o) * 8) for o in OUTS], OUTS)
    systems.set_unseen(conn, "wood stove")
    home = systems.home(conn, NOW)
    assert home["heat"] is None and "wood stove" in home["why"]
    result = engine.unseen_refusal(conn, "cp_heat")
    assert "wood stove" in result.refusal
    assert engine.unseen_refusal(conn, "cp_cool") is None


def test_days_a_backup_furnace_ran_are_left_out(conn):
    add_days(conn, [400] * 3, OUTS[:3])
    with conn:
        conn.execute("INSERT INTO cycle(start_ts, end_ts, mode, aux) VALUES (?,?,?,1)",
                     (int(datetime(2027, 1, 2, 5, tzinfo=timezone.utc).timestamp()),
                      int(datetime(2027, 1, 2, 6, tzinfo=timezone.utc).timestamp()), "heat"))
    span = (datetime(2027, 1, 1, tzinfo=timezone.utc), NOW)
    assert load_days(conn, *span)["excluded_reason"].isna().all()
    systems.update(conn, 1, name="Heat pump 1", units=1, tons=None, backup="furnace")
    assert list(load_days(conn, *span)["excluded_reason"]) == [None, "backup furnace", None]


def test_twinned_units_multiply_the_rated_capacity():
    assert rc_model.rated_from_settings({"rated_btuh_47": "36000", "units": "2"}) == {47.0: 72000.0}


def test_each_room_belongs_to_one_heat_pump(conn):
    second(conn)
    rooms.add(conn, "Office", "inside", "push", system=2)
    rooms.add(conn, "Den", "inside", "push")
    assert {s["name"]: s["system"] for s in rooms.sensors(conn)} == {"Office": 2, "Den": 1}
    with pytest.raises(ValueError):
        rooms.add(conn, "Attic", "inside", "push", system=7)


async def test_several_zone_thermostats_count_as_one_heat_pump(conn):
    up = climate(current_temperature=66, hvac_action="heating", temperature=68)
    down = climate(current_temperature=70, hvac_action="idle", temperature=70)
    http = FakeHTTP({f"{HA}/api/config": {"unit_system": {"temperature": "°F"}},
                     f"{HA}/api/states/climate.up": up, f"{HA}/api/states/climate.down": down})
    source = ha.HomeAssistantThermostat(conn, http, HA, TOKEN, "climate.up,climate.down", now=lambda: T)
    assert await source.poll_once()
    row = conn.execute("SELECT indoor_temp, equipment_status, heat_sp FROM sample").fetchone()
    assert tuple(row) == (68.0, 1, 69.0)


def test_the_entity_setting_accepts_a_list():
    from hvac.sources.factory import clean_setting

    assert clean_setting("ha_climate_entity", "climate.a, climate.b") == "climate.a,climate.b"
    with pytest.raises(ValueError):
        clean_setting("ha_climate_entity", "climate.a,sensor.b")


def test_the_page_adds_a_heat_pump_and_shows_either_one(client, conn):
    assert "Heat pumps" in client.get("/systems").text
    body = {"name": "Upstairs", "source": "csv", "units": 1, "backup": "none"}
    assert client.post("/api/systems/add", json=body).status_code == 200
    got = client.get("/api/systems").json()
    assert [s["name"] for s in got["systems"]] == ["Heat pump 1", "Upstairs"] and got["home"]["why"]
    csv = "Timestamp,Indoor Temperature,Mode,Running\n2026-12-01 10:00,68,heat,1\n2026-12-01 10:05,68,heat,0\n"
    up = client.post("/api/systems/2/import", files={"file": ("a.csv", csv, "text/csv")})
    assert up.status_code == 200, up.text
    other = systems.open_system(conn, 2)
    assert other.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 2
    other.close()
    assert client.get("/api/days", params={"month": "2026-12"}).status_code == 200
    client.cookies.set("system", "2")
    assert client.get("/api/settings").status_code == 200
    html = client.get("/").text
    assert 'id="system-pick"' in html and '<option value="2" selected' in html
    assert client.get("/api/now").json() != TestClient(client.app).get("/api/now").json()


async def test_the_mrcool_thermostats_are_listed_for_the_page(conn):
    from hvac.collector import Collector

    class Cloud:
        async def devices_raw(self):
            return {"data": {"listDevices": [{"macAddress": "AABBCCDDEE00", "deviceName": "Home"},
                                             {"macAddress": "AABBCCDDEE11", "deviceName": "Upstairs"}]}}

    await Collector(conn, Cloud(), "AABBCCDDEE00", now=lambda: T).poll_once()
    assert json.loads(config.get_setting(conn, "mrcool_devices")) == [
        {"mac": "AABBCCDDEE00", "name": "Home"}, {"mac": "AABBCCDDEE11", "name": "Upstairs"}]


def test_one_heat_pump_never_inherits_anothers_ratings(conn):
    for key, value in (("seer2", "16"), ("rated_cooling_btuh", "36000"), ("heat_pump_name", "Main"),
                       ("cold_outlook", "{}"), ("lat", "40")):
        config.set_setting(conn, key, value)
    second(conn)
    other = systems.open_system(conn, 2)
    stored = {r[0] for r in other.execute("SELECT key FROM setting")}
    assert "lat" in stored and not stored & {"seer2", "rated_cooling_btuh", "heat_pump_name", "cold_outlook"}
    other.close()


def test_slow_results_are_not_shared_between_heat_pumps(conn):
    from hvac.web import jobs

    second(conn)
    other = systems.open_system(conn, 2)
    assert jobs.data_version(conn) != jobs.data_version(other)
    other.close()


def pump2(conn):
    return systems.open_system(conn, 2)


def test_tags_and_the_house_log_reach_every_heat_pump(client, conn):
    second(conn)
    other = pump2(conn)
    add_days(other, [100] * 3, OUTS[:3])
    other.close()
    client.cookies.set("system", "2")
    assert client.post("/api/tags", json={"date": "2027-01-02", "tag": "away"}).status_code == 201
    with conn:
        conn.execute("INSERT INTO log_entry(id, date, category, title, details, auto) VALUES (5,'2027-01-01','other','Seal','',0)")
    other = pump2(conn)
    assert other.execute("SELECT excluded_reason FROM day WHERE date='2027-01-02'").fetchone()[0]
    assert other.execute("SELECT title FROM log_entry WHERE id = 5").fetchone()[0] == "Seal"
    other.close()
    assert client.delete("/api/tags/2027-01-02/away").status_code == 200
    other = pump2(conn)
    assert other.execute("SELECT excluded_reason FROM day WHERE date='2027-01-02'").fetchone()[0] is None
    other.close()


def test_changed_weather_and_assigned_thermometers_reach_a_heat_pump(conn):
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, fetched_at, temp) VALUES (?,?,?,?,?)", (T, "1h", "obs", T, 30.0))
    second(conn)
    rooms.add(conn, "Office", "inside", "push", system=2)
    rooms.add(conn, "Den", "inside", "push")
    with conn:
        conn.execute("INSERT INTO room_sample(ts, sensor_id, temp) VALUES (?, 'office', 66)", (T,))
    pump2(conn).close()
    with conn:
        conn.execute("UPDATE weather SET temp = 41")
        conn.execute("INSERT INTO room_sample(ts, sensor_id, temp) VALUES (?, 'office', 60)", (T - 600,))
    other = pump2(conn)
    assert other.execute("SELECT temp FROM weather").fetchone()[0] == 41
    assert [r[0] for r in other.execute("SELECT id FROM room_sensor")] == ["office"]
    assert other.execute("SELECT COUNT(*) FROM room_sample").fetchone()[0] == 2
    other.close()


def test_a_large_file_can_be_uploaded_for_a_further_heat_pump(client, conn):
    second(conn)
    csv = "Timestamp,Indoor Temperature,Mode,Running\n2026-12-01 10:00,68,heat,1\n" + "#" * (2 * 1024 * 1024)
    assert client.post("/api/systems/2/import", files={"file": ("a.csv", csv, "text/csv")}).status_code != 413


def test_unseen_heat_hides_stored_results_until_it_is_cleared(client, conn):
    second(conn)
    add_days(conn, [max(0, (55 - o) * 8) for o in OUTS], OUTS)
    with conn:
        conn.execute("INSERT INTO model_fit(kind, window_start, window_end, created_at, metrics_json) VALUES ('cp_heat',0,?,?,'{}')", (T, T))
    systems.set_unseen(conn, "wood stove")
    assert "wood stove" in engine.latest(conn, "cp_heat").refusal
    assert "wood stove" in client.get("/api/systems").json()["systems"][0]["fit"]["why"]


def test_the_power_page_and_now_page_follow_the_picked_heat_pump(client, conn):
    second(conn)
    with conn:
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?, 'heat_pump', 900)", (T,))
    client.cookies.set("system", "2")
    assert "power.js" not in client.get("/power").text
    assert client.get("/api/power").json()["monitor"] is False
    assert "Connection down" not in client.get("/api/now").text


def test_units_count_in_the_rough_power_estimate(conn):
    from hvac import cost

    for key, value in (("rated_btuh_47", "36000"), ("hspf2", "9"), ("units", "2")):
        config.set_setting(conn, key, value)
    assert cost._rated(conn)["kw"] == pytest.approx(8.0)


def test_the_runner_reads_every_heat_pump():
    from hvac import runner

    assert "systems" in runner._builtin_jobs()


def test_systems_sync_skips_attach_when_unchanged_and_resyncs_on_change(conn, monkeypatch):
    second(conn)
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, fetched_at, temp) VALUES (?,?,?,?,?)", (T, "1h", "obs", T, 35.0))
    systems.open_system(conn, 2).close()

    copies = []
    real_copy = systems._copy_weather
    monkeypatch.setattr(systems, "_copy_weather", lambda other: (copies.append(1), real_copy(other))[1])

    # Unchanged home DB -> cached signature hits, skipping ATTACH + _copy_weather
    systems.open_system(conn, 2).close()
    assert copies == []

    # Mutating weather invalidates signature -> full sync runs
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, fetched_at, temp) VALUES (?,?,?,?,?)", (T + 3600, "1h", "obs", T + 3600, 36.0))
    other = systems.open_system(conn, 2)
    try:
        assert len(copies) == 1
        assert other.execute("SELECT COUNT(*) FROM weather").fetchone()[0] == 2
    finally:
        other.close()
