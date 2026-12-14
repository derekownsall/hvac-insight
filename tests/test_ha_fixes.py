"""Defects found connecting an ecobee and an Emporia Vue through Home Assistant: auto mode, a new token, ecobee
equipment names, power sensor status, range checks, presets, units, zones and HomeKit Device thermostats."""
import asyncio
import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hvac import config, db, runner
from hvac.analysis import coldlimit, cycles, frames, hotlimit, rc_model, setbacks
from hvac.sources import base, csv_import, factory, shelly
from hvac.sources import home_assistant as ha
from hvac.web import app as webapp
from tests.fakes_sources import HA, TOKEN, FakeHTTP, climate, ha_routes, power

T0 = int(datetime(2027, 1, 4, 12, 0, tzinfo=timezone.utc).timestamp())
NEW_TOKEN = "a-brand-new-token"
APP_JS = Path(webapp.__file__).parent / "static" / "app.js"


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture
def path(data):
    p = data / "hvac.sqlite3"
    db.connect(p).close()
    return p


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def ecobee(state="heat_cool", action="idle", running="", **attributes):
    """A climate state as the ecobee integration sends it."""
    a = {"temperature": None, "target_temp_low": 62, "target_temp_high": 78, "current_temperature": 67,
         "hvac_action": action, "equipment_running": running, "preset_mode": "home"}
    a.update(attributes)
    return climate(state, **a)


def homekit(state="heat_cool", action="idle", **attributes):
    """A climate state as HomeKit Device sends it: no equipment_running and no presets."""
    a = {"current_temperature": 67.1, "temperature": None, "target_temp_low": 62, "target_temp_high": 78,
         "hvac_action": action, "fan_mode": "auto", "current_humidity": 40, "friendly_name": "Hall"}
    a.update(attributes)
    return {"entity_id": "climate.hall", "state": state, "attributes": a, "last_updated": "2027-01-04T12:00:00+00:00"}


def poller(conn, http, clock, entity="climate.hall", token=TOKEN):
    return ha.HomeAssistantThermostat(conn, http, HA, token, entity, now=clock)


async def feed(conn, states, clock=None, source=None, step=300):
    """Poll once per state, ``step`` seconds apart."""
    clock = clock or Clock()
    http = FakeHTTP(ha_routes())
    source = source or poller(conn, http, clock)
    source.api.http = http
    for state in states:
        http.routes[f"{HA}/api/states/climate.hall"] = state
        assert await source.poll_once(), source.status["last_error"]
        clock.t += step
    return source, clock, http


def modes(conn, end):
    s = frames.load_samples(conn, datetime.fromtimestamp(T0, timezone.utc), datetime.fromtimestamp(end, timezone.utc))
    return s["mode_name"].tolist()


def client(path, http=None, now=None, connections=None):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=http, collector=None, stop=asyncio.Event(),
                            connections=connections)
    stamp = None if now is None else (lambda: datetime.fromtimestamp(now, timezone.utc))
    return TestClient(webapp.create_app(ctx, now=stamp), raise_server_exceptions=False)


# ---- 1. auto (heat_cool) mode -----------------------------------------------------------------------------------------
HEAT_RUN = ecobee(action="heating", running="heatPump,fan")
COOL_RUN = ecobee(action="cooling", running="compCool1,fan", current_temperature=79)


async def test_auto_takes_its_direction_from_the_equipment_and_keeps_it_while_idle(conn):
    source, clock, _ = await feed(conn, [ecobee(), HEAT_RUN, ecobee(), COOL_RUN, ecobee()])
    assert modes(conn, clock.t) == ["auto", "heat", "heat", "cool", "cool"]
    assert [r[0] for r in conn.execute("SELECT mode FROM sample ORDER BY ts")] == [3] * 5   # what was reported is kept


async def test_the_direction_survives_a_restart(conn):
    _, clock, _ = await feed(conn, [HEAT_RUN])
    again = poller(conn, FakeHTTP(ha_routes()), clock)
    await feed(conn, [ecobee(current_temperature=68)], clock, again)
    assert modes(conn, clock.t) == ["heat", "heat"]


async def test_a_heating_cycle_above_the_heat_setpoint_is_not_recorded_as_cooling(conn):
    _, clock, _ = await feed(conn, [ecobee(), HEAT_RUN, HEAT_RUN, ecobee()])   # 67 F, heat set point 62: smart recovery
    cycles.refresh_recent_cycles(conn, datetime.fromtimestamp(clock.t, timezone.utc))
    assert [tuple(r) for r in conn.execute("SELECT mode, setpoint FROM cycle")] == [("heat", 62.0)]


async def test_hourly_analyses_see_auto_data(conn):
    states = [HEAT_RUN] + [ecobee()] * 11 + [ecobee(target_temp_low=56)] * 24 + [ecobee()] * 2
    _, clock, _ = await feed(conn, states)
    start, end = (datetime.fromtimestamp(t, timezone.utc) for t in (T0, clock.t))
    samples = frames.load_samples(conn, start, end)
    x = rc_model.build_inputs(samples, pd.DataFrame(), start, end, "America/New_York", "heat")
    assert x.run[~pd.isna(x.run)].size >= len(x.run) - 2
    assert [(e.from_sp, e.to_sp) for e in setbacks.detect_events(samples).itertuples()] == [(62.0, 56.0)]


async def test_forecasts_treat_auto_by_the_direction_it_last_ran(conn, monkeypatch):
    _, clock, _ = await feed(conn, [HEAT_RUN, ecobee()])
    now = datetime.fromtimestamp(clock.t, timezone.utc)
    monkeypatch.setattr(coldlimit.rc_model, "fit_from_result", lambda *a: object())
    assert "not in heat mode" not in str(coldlimit.build_forecast(conn, now)[1])
    assert hotlimit.cooling_weather(conn, now) is False
    _, clock, _ = await feed(conn, [COOL_RUN, ecobee()], clock)
    now = datetime.fromtimestamp(clock.t, timezone.utc)
    assert hotlimit.cooling_weather(conn, now) is True
    assert "not in heat mode" in coldlimit.build_forecast(conn, now)[1]
    monkeypatch.setattr(hotlimit, "_stored_fit", lambda conn: (object(), None))
    assert "not in cool mode" not in str(hotlimit.build_forecast(conn, now)[1])


async def test_the_now_api_words_auto_by_its_direction(path, conn):
    conn = db.connect(path)
    _, clock, _ = await feed(conn, [ecobee()])
    state = client(path, now=clock.t).get("/api/now").json()["state"]
    assert (state["auto"], state["mode_name"], state["setpoint"]) == (True, "auto", None)
    assert (state["heat_sp"], state["cool_sp"]) == (62.0, 78.0)
    _, clock, _ = await feed(conn, [COOL_RUN], clock)
    state = client(path, now=clock.t).get("/api/now").json()["state"]
    assert (state["auto"], state["mode_name"], state["setpoint"], state["running"]) == (True, "cool", 78.0, True)


def test_recorded_heat_mode_data_is_untouched(conn):
    s = ha.parse_climate(climate(), "°F", T0)
    s = s.__class__(**{**s.__dict__, "action_source": "iOS"})   # the SmartHVAC cloud's own use of the column
    base.store_sample(conn, "smarthvac", s, T0)
    assert modes(conn, T0 + 60) == ["heat"]


def test_an_ecobee_report_in_auto_takes_the_direction_from_the_runtime_columns(conn):
    lines = ["Date,Time,System Setting,Current Temp (F),Heat Set Temp (F),Cool Set Temp (F),Cool Stage 1 (sec),"
             "Heat Stage 1 (sec),Aux Heat 1 (sec),Fan (sec)"]
    for minute, cool, heat, aux in ((0, 0, 0, 0), (5, 0, 300, 0), (10, 0, 0, 0), (15, 300, 0, 0), (20, 0, 0, 0),
                                    (25, 0, 0, 300), (30, 0, 0, 0)):
        lines.append(f"2026-01-04,07:{minute:02d}:00,auto,67,62,78,{cool},{heat},{aux},{cool + heat + aux}")
    csv_import.import_text(conn, "\n".join(lines) + "\n")
    got = [r[0] for r in conn.execute("SELECT action_source FROM sample ORDER BY ts, rowid")]
    assert [None if g is None else g.split(":")[1] for g in got] == [None, "heat", "heat", "cool", "cool", "heat", "heat"]
    cycles.rebuild_cycles(conn, datetime(2026, 1, 4, tzinfo=timezone.utc), datetime(2026, 1, 5, tzinfo=timezone.utc))
    assert [r[0] for r in conn.execute("SELECT mode FROM cycle ORDER BY start_ts")] == ["heat", "cool", "heat"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_now_page_words():
    source = APP_JS.read_text(encoding="utf-8")
    words = source[source.index("function nowWords("):source.index("// end nowWords")]
    cases = [
        {"running": True, "mode_name": "cool", "auto": True, "setpoint": 78, "heat_sp": 62, "cool_sp": 78},
        {"running": False, "mode_name": "auto", "auto": True, "setpoint": None, "heat_sp": 62, "cool_sp": 78},
        {"running": None, "mode_name": "heat", "auto": False, "setpoint": 68, "heat_sp": 68, "cool_sp": None},
        {"running": True, "mode_name": "auto", "auto": True, "setpoint": None, "heat_sp": 62, "cool_sp": 78},
    ]
    script = ("const num=(v,d)=>v==null?'–':v.toFixed(d);\n" + words
              + f"console.log(JSON.stringify({json.dumps(cases)}.map(nowWords)))")
    got = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8",
                                    check=True).stdout)
    assert got[0] == {"status": "cooling", "setting": "Set to 78 °F for cooling (auto mode)"}
    assert got[1] == {"status": "No, it is idle.",
                      "setting": "Set to 62 °F for heating and 78 °F for cooling (auto mode)"}
    assert got[2]["status"].startswith("Not known.") and got[2]["setting"] == "Set to 68 °F for heating"
    assert got[3]["status"] == "running"


# ---- 2. a new access token --------------------------------------------------------------------------------------------
async def test_a_new_token_is_used_without_a_restart(conn):
    ha.save_token(TOKEN, HA)
    http = FakeHTTP(ha_routes())
    thermostat = poller(conn, http, Clock())
    meter = ha.HomeAssistantPower(conn, ha.HomeAssistantClient(http, HA, TOKEN), {"heat_pump": "sensor.hp_power"})
    await thermostat.poll_once(), await meter.poll_once()
    ha.save_token(NEW_TOKEN, HA)
    await thermostat.poll_once(), await meter.poll_once()
    assert [k["headers"]["Authorization"] for _, k in http.calls[-3:]] == [f"Bearer {NEW_TOKEN}"] * 3
    ha.save_token("for-somewhere-else", "http://other.local:8123")
    await thermostat.poll_once()
    assert http.calls[-1][1]["headers"]["Authorization"] == f"Bearer {NEW_TOKEN}"   # never sent to another address


async def test_pollers_built_before_any_token_start_once_one_is_saved(conn):
    config.set_setting(conn, "thermostat_source", "home_assistant")
    config.set_setting(conn, "power_source", "home_assistant")
    config.set_setting(conn, "ha_url", HA)
    config.set_setting(conn, "ha_climate_entity", "climate.hall")
    config.set_setting(conn, "ha_power_heat_pump", "sensor.hp_power")
    http = FakeHTTP(ha_routes())
    thermostat, meter = factory.build_thermostat(conn, http), factory.build_power(conn, http)
    thermostat.poll_s = meter.poll_s = 0.01
    stop = asyncio.Event()
    tasks = [asyncio.create_task(thermostat.run(stop)), asyncio.create_task(meter.run(stop))]
    await asyncio.sleep(0.05)
    assert not http.calls and "token" in thermostat.status["last_error"]
    ha.save_token(TOKEN, HA)
    await asyncio.sleep(0.3)
    stop.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert thermostat.status["connected"] and conn.execute("SELECT COUNT(*) FROM power").fetchone()[0] > 0


async def test_a_new_token_cuts_short_the_wait_after_failures():
    from hvac.sources.poll import poll_forever

    stop, calls, changed = asyncio.Event(), [], []

    async def once():
        calls.append(1)
        if len(calls) == 4:   # the wait after this one would be 1.6 s
            changed.append(True)
        if len(calls) == 5:
            stop.set()
        return False

    started = asyncio.get_running_loop().time()
    await asyncio.wait_for(poll_forever(stop, once, 0.1, changed=lambda: bool(changed and changed.pop())), 5)
    assert len(calls) == 5 and asyncio.get_running_loop().time() - started < 2.4   # without the check: 3 s


# ---- 3. ecobee equipment names ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("action,running,status,aux", [
    ("drying", "dehumidifier,fan", 0, False), ("idle", "humidifier,fan", 0, False), ("idle", "auxHotWater", 0, False),
    ("idle", "compHotWater", 0, False), ("idle", "compWaterHeater", 0, False), ("fan", "ventilator", 0, False),
    ("heating", "heatPump,fan", 1, False), ("heating", "heatPump2,dehumidifier", 1, False),
    ("cooling", "compCool1,dehumidifier,fan", 1, False), ("cooling", "compCool2", 1, False),
    ("heating", "heatPump,auxHeat1,fan", 1, True), ("heating", "auxHeat3", 1, True), ("idle", "", 0, False),
])
def test_only_the_compressor_and_backup_heat_count_as_runtime(action, running, status, aux):
    s = ha.parse_climate(ecobee("heat", action, running, temperature=68), "°F", 1)
    assert (s.equipment_status, s.aux_power) == (status, aux)
    assert s.fan_running is (status == 1 or "fan" in running or action == "fan")


def test_drying_without_equipment_names_still_counts():
    assert ha.parse_climate(climate("heat", hvac_action="drying"), "°F", 1).equipment_status == 1


# ---- 4. power sensor status -------------------------------------------------------------------------------------------
def power_setup(conn, **entities):
    config.set_setting(conn, "power_source", "home_assistant")
    config.set_setting(conn, "ha_url", HA)
    for circuit, entity in entities.items():
        config.set_setting(conn, factory.HA_POWER_KEYS[circuit], entity)


async def test_every_power_circuit_has_a_status(path):
    conn = db.connect(path)
    entities = {"heat_pump": "sensor.hp_power", "air_handler": "sensor.gone", "whole_home": "sensor.house_power"}
    power_setup(conn, **entities)
    meter = ha.HomeAssistantPower(conn, ha.HomeAssistantClient(FakeHTTP(ha_routes()), HA, TOKEN), entities,
                                  now=Clock())
    await meter.poll_once()
    c = client(path, now=T0 + 10)
    for url, key in (("/api/setup", "power_status"), ("/api/health", "power_status"), ("/api/power", "sensors")):
        rows = {r["circuit"]: r for r in c.get(url).json()[key]}
        assert rows["heat_pump"]["ok"] and "1500 W" in rows["heat_pump"]["message"]
        assert not rows["air_handler"]["ok"] and "no entity sensor.gone" in rows["air_handler"]["message"]
        assert not rows["whole_home"]["ok"] and "unavailable" in rows["whole_home"]["message"]
    page = c.get("/power").text
    assert "sensor.gone" in page and "unavailable" in page


async def test_a_power_monitor_that_never_answered_still_says_why(path):
    conn = db.connect(path)
    power_setup(conn, heat_pump="sensor.house_power")
    meter = ha.HomeAssistantPower(conn, ha.HomeAssistantClient(FakeHTTP(ha_routes()), HA, TOKEN),
                                  {"heat_pump": "sensor.house_power"}, now=Clock())
    await meter.poll_once()
    c = client(path, now=T0 + 10)
    assert c.get("/api/power").json()["monitor"] is False
    assert "unavailable" in c.get("/power").text
    later = client(path, now=T0 + 3600).get("/api/health").json()["power_status"]
    assert not later[0]["ok"] and "not been checked" in later[0]["message"]


async def test_shelly_circuits_have_a_status_too(path):
    conn = db.connect(path)
    routes = {"http://shelly/shelly": {"gen": 1}, "http://shelly/status": {"emeters": [{"power": 900}]}}
    meter = shelly.ShellyPower(conn, shelly.ShellyClient(FakeHTTP(routes), "shelly"),
                               {"heat_pump": "0", "air_handler": "1"}, now=Clock())
    await meter.poll_once()
    rows = {r["circuit"]: r for r in client(path, now=T0).get("/api/health").json()["power_status"]}
    assert rows["heat_pump"]["ok"] and not rows["air_handler"]["ok"]


def test_switching_the_power_monitor_off_forgets_its_status(path):
    conn = db.connect(path)
    base.set_power_status(conn, T0, {"heat_pump": {"entity": "sensor.x", "ok": False, "message": "gone"}})
    assert factory.build_power(conn, None) is None
    assert base.power_status(conn, T0) == []


# ---- 5. the smaller ones ----------------------------------------------------------------------------------------------
async def test_the_banner_says_why_the_thermostat_gives_nothing(path):
    conn = db.connect(path)
    source = poller(conn, FakeHTTP(ha_routes()), Clock(T0))
    await source.poll_once()
    source.api.http.routes[f"{HA}/api/states/climate.hall"] = climate("unavailable")
    await source.poll_once()
    c = client(path, now=T0 + 60)
    c.app.state.ctx.collector = source
    text = c.get("/api/now").json()["banner"]["text"]
    assert "climate.hall is unavailable" in text and "not answering" not in text


@pytest.mark.parametrize("key,value,field,expected", [
    ("current_temperature", -999, "indoor_temp", None), ("current_temperature", 1e308, "indoor_temp", None),
    ("current_temperature", -60, "indoor_temp", -60.0), ("current_temperature", 161, "indoor_temp", None),
    ("temperature", 500, "heat_sp", None), ("current_humidity", 900, "indoor_rh", None),
    ("current_humidity", -1, "indoor_rh", None), ("current_humidity", 100, "indoor_rh", 100.0),
])
def test_readings_outside_any_real_range_are_dropped(key, value, field, expected):
    assert getattr(ha.parse_climate(climate(**{key: value}), "°F", 1), field) == expected


@pytest.mark.parametrize("value,unit,watts", [
    (-120, "W", None), (-2, "W", 0.0), (1e9, "W", None), (250, "kW", None), (0, "W", 0.0), (24000, "W", 24000.0),
])
def test_power_outside_any_real_range_is_dropped(value, unit, watts):
    assert ha.parse_power(power("sensor.x", value, unit)) == watts


@pytest.mark.parametrize("preset,held", [
    ("temp", True), ("away_indefinitely", True), ("vacation", True), ("Permanent Hold", True), ("home", None),
    ("away", None),
])
def test_ecobee_holds(preset, held):
    assert ha.parse_climate(climate(preset_mode=preset), "°F", 1).hold_active is held


async def test_presets_are_shown_by_name(path):
    conn = db.connect(path)
    low = dict(temperature=60, preset_mode="Cabin Away")
    home = ecobee("heat", temperature=68)
    states = [home] + [ecobee("heat", **low)] * 30 + [home]
    _, clock, _ = await feed(conn, states)
    j = client(path, now=clock.t).get("/api/setbacks").json()
    assert [j["preset_names"][e["preset"]] for e in j["events"]] == ["Cabin Away"]
    assert "home" in j["preset_names"].values()


async def test_switching_home_assistant_to_celsius_is_seen_at_once(conn):
    _, clock, http = await feed(conn, [climate()])
    source = poller(conn, http, clock)
    await source.poll_once()
    http.routes[f"{HA}/api/config"] = {"unit_system": {"temperature": "°C"}}
    http.routes[f"{HA}/api/states/climate.hall"] = climate(current_temperature=20, temperature=21)
    clock.t += 30
    await source.poll_once()
    assert conn.execute("SELECT indoor_temp FROM sample ORDER BY rowid DESC").fetchone()[0] == 68.0


def test_zones_in_different_modes():
    def parse(state):
        return ha.parse_climate(state, "°F", 1)

    cool_idle = parse(ecobee("cool", temperature=80))
    heat_run = parse(ecobee("heat", "heating", "heatPump,fan", temperature=70))
    m = ha.merge_zones([cool_idle, heat_run])
    assert (m.mode, m.equipment_status, m.heat_sp, m.cool_sp) == (1, 1, 70.0, 80.0)
    m = ha.merge_zones([heat_run, parse(ecobee("cool", "cooling", "compCool1", temperature=75))])
    assert m.mode == 1 and m.action_source == "direction:heat"
    idle = ha.merge_zones([cool_idle, parse(ecobee("heat", temperature=68))])
    assert (idle.mode, idle.equipment_status) == (3, 0)
    assert ha.merge_zones([parse(ecobee("off")), parse(ecobee("heat", temperature=68))]).mode == 1


# ---- HomeKit Device ----------------------------------------------------------------------------------------------------
async def test_an_ecobee_through_homekit_device(conn):
    states = [homekit(), homekit(action="heating"), homekit(action="fan"), homekit(action="cooling"), homekit()]
    _, clock, _ = await feed(conn, states)
    assert modes(conn, clock.t) == ["auto", "heat", "heat", "cool", "cool"]
    rows = [dict(r) for r in conn.execute("SELECT * FROM sample ORDER BY ts")]
    assert [r["equipment_status"] for r in rows] == [0, 1, 0, 1, 0]
    assert [r["fan_running"] for r in rows] == [0, 1, 1, 1, 0]
    assert all((r["heat_sp"], r["cool_sp"], r["preset_id"], r["indoor_rh"]) == (62, 78, None, 40) for r in rows)
    cycles.refresh_recent_cycles(conn, datetime.fromtimestamp(clock.t, timezone.utc))
    assert [r[0] for r in conn.execute("SELECT mode FROM cycle ORDER BY start_ts")] == ["heat", "cool"]
