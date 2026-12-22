"""The Home Assistant source against a fake HA (no network)."""
import asyncio
from datetime import datetime, timezone

import pytest

from hvac import config, db
from hvac.sources import home_assistant as ha
from tests.fakes_sources import HA, TOKEN, FakeHTTP, climate, ha_routes, power

T0 = int(datetime(2027, 1, 4, 12, 0, tzinfo=timezone.utc).timestamp())


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def thermostat(conn, http, clock=None, **kw):
    return ha.HomeAssistantThermostat(conn, http, HA, TOKEN, "climate.hall", now=clock or Clock(), **kw)


def rows(conn, table="sample"):
    return [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]


# ---- mapping ----------------------------------------------------------------------------------------------------------
def test_heating_climate_maps_to_a_sample():
    s = ha.parse_climate(climate(), "°F", 100)
    assert (s.ts, s.indoor_temp, s.indoor_rh, s.mode, s.equipment_status) == (100, 68.5, 41.0, 1, 1)
    assert (s.heat_sp, s.cool_sp, s.fan_running, s.aux_power) == (70.0, None, True, None)


def test_celsius_is_converted():
    s = ha.parse_climate(climate("cool", current_temperature=20, temperature=24, hvac_action="cooling"), "°C", 1)
    assert s.indoor_temp == 68.0 and s.cool_sp == 75.2 and s.heat_sp is None and s.mode == 2 and s.equipment_status == 1


def test_two_setpoints_in_heat_cool_mode():
    s = ha.parse_climate(climate("heat_cool", temperature=None, target_temp_low=66, target_temp_high=76,
                                 hvac_action="idle"), "°F", 1)
    assert (s.mode, s.heat_sp, s.cool_sp, s.equipment_status, s.fan_running) == (3, 66.0, 76.0, 0, False)


@pytest.mark.parametrize("state,action,expected", [
    ("off", "off", 0), ("heat", "idle", 0), ("off", None, 0), ("heat", None, None), ("heat", "defrosting", 1),
    ("heat", "preheating", 1), ("fan_only", "fan", 0), ("heat", "something_new", None),
])
def test_running_comes_from_hvac_action(state, action, expected):
    assert ha.parse_climate(climate(state, hvac_action=action), "°F", 1).equipment_status == expected


@pytest.mark.parametrize("attributes,expected", [
    ({"aux_heat": "on"}, True), ({"aux_heat": "off"}, False), ({"equipment_running": "heatPump,auxHeat1,fan"}, True),
    ({"equipment_running": "heatPump,fan"}, False), ({}, None),
])
def test_aux_heat_when_home_assistant_says(attributes, expected):
    assert ha.parse_climate(climate(**attributes), "°F", 1).aux_power is expected


def test_presets_get_stable_numbers_and_holds_are_noticed():
    a = ha.parse_climate(climate(preset_mode="away"), "°F", 1)
    assert a.preset_id is not None and a.preset_id == ha.parse_climate(climate(preset_mode="away"), "°F", 2).preset_id
    assert a.preset_id != ha.parse_climate(climate(preset_mode="Cabin"), "°F", 1).preset_id
    assert ha.parse_climate(climate(preset_mode="Permanent Hold"), "°F", 1).hold_active is True
    assert ha.parse_climate(climate(preset_mode=None), "°F", 1).preset_id is None


def test_unknown_values_become_none_and_an_unavailable_thermostat_gives_no_sample():
    s = ha.parse_climate(climate("unknown", current_temperature="unavailable", current_humidity=None,
                                 temperature="unknown", hvac_action="unknown", fan_mode=None), "°F", 1)
    assert (s.mode, s.indoor_temp, s.indoor_rh, s.heat_sp, s.equipment_status, s.fan_running) == (None,) * 6
    assert ha.parse_climate(climate("unavailable"), "°F", 1) is None
    for junk in (None, [], "x", {}, {"state": "heat", "attributes": "nonsense"}):
        ha.parse_climate(junk, "°F", 1)  # never raises


@pytest.mark.parametrize("value,unit,watts", [
    (1.5, "kW", 1500.0), (120, "W", 120.0), ("unavailable", "W", None), ("unknown", "kW", None), ("nan", "W", None),
    (3, "kWh", None), (3, None, None),
])
def test_power_in_watts(value, unit, watts):
    assert ha.parse_power(power("sensor.x", value, unit)) == watts


# ---- polling ----------------------------------------------------------------------------------------------------------
async def test_poll_records_raw_then_sample_with_only_gets(conn):
    http = FakeHTTP(ha_routes())
    source = thermostat(conn, http)
    await source.poll_once()
    assert source.status["connected"] and source.status["last_event_ts"] == T0 and source.status["last_error"] is None
    assert len(rows(conn, "raw_event")) == 1 and rows(conn)[0]["indoor_temp"] == 68.5
    assert http.urls == [f"{HA}/api/config", f"{HA}/api/states/climate.hall"]
    for _, kwargs in http.calls:
        assert kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}" and kwargs["allow_redirects"] is False
    await source.poll_once()
    assert len(rows(conn)) == 1 and http.urls[-1] == f"{HA}/api/states/climate.hall"   # config asked only once


async def test_the_status_change_time_is_remembered_across_polls_and_restarts(conn):
    clock = Clock()
    http = FakeHTTP(ha_routes(climate(hvac_action="idle")))
    source = thermostat(conn, http, clock)
    await source.poll_once()
    assert rows(conn)[-1]["status_changed_ts"] is None          # the first reading: nobody knows since when
    http.routes[f"{HA}/api/states/climate.hall"] = dict(climate(), last_updated="2027-01-04T12:00:20+00:00")
    clock.t = T0 + 30
    await source.poll_once()
    assert rows(conn)[-1]["status_changed_ts"] == T0 + 20       # Home Assistant's own time for the change
    http.routes[f"{HA}/api/states/climate.hall"] = climate(current_temperature=69)
    clock.t = T0 + 60
    await source.poll_once()
    assert rows(conn)[-1]["status_changed_ts"] == T0 + 20
    again = thermostat(conn, http, clock)
    clock.t = T0 + 90
    await again.poll_once()
    assert rows(conn)[-1]["status_changed_ts"] == T0 + 20 and len(rows(conn)) == 3


async def test_an_unavailable_thermostat_is_not_counted_as_heard_and_leaves_a_gap(conn):
    clock = Clock()
    http = FakeHTTP(ha_routes())
    source = thermostat(conn, http, clock)
    await source.poll_once()
    http.routes[f"{HA}/api/states/climate.hall"] = climate("unavailable")
    clock.t = T0 + 300
    await source.poll_once()
    assert not source.status["connected"] and "unavailable" in source.status["last_error"]
    assert len(rows(conn, "raw_event")) == 1
    http.routes[f"{HA}/api/states/climate.hall"] = climate()
    clock.t = T0 + 1200
    await source.poll_once()
    assert [(g["start_ts"], g["end_ts"]) for g in rows(conn, "gap")] == [(T0, T0 + 1200)]


@pytest.mark.parametrize("answer,auth,words", [
    ((401, {}), True, "token"), ((403, {}), True, "token"), ((301, {}), False, "redirect"),
    ((404, {}), False, "climate.hall"), ((500, {}), False, "500"), ((200, ValueError("not json")), False, "understand"),
    (OSError("boom " + TOKEN), False, "reach"),
])
async def test_failures_are_reported_without_the_token(conn, caplog, answer, auth, words):
    routes = ha_routes()
    routes[f"{HA}/api/states/climate.hall"] = answer
    source = thermostat(conn, FakeHTTP(routes))
    assert await source.poll_once() is False
    assert source.status["auth_failed"] is auth and words in source.status["last_error"]
    assert TOKEN not in source.status["last_error"] and TOKEN not in caplog.text
    assert rows(conn, "raw_event") == []


async def test_run_polls_until_stopped(conn):
    http = FakeHTTP(ha_routes())
    source = thermostat(conn, http, poll_s=0.01)
    stop = asyncio.Event()
    task = asyncio.create_task(source.run(stop))
    await asyncio.sleep(0.08)
    stop.set()
    await asyncio.wait_for(task, 2)
    assert http.urls.count(f"{HA}/api/states/climate.hall") >= 2


async def test_an_unconfigured_source_waits_and_says_so(conn):
    source = ha.HomeAssistantThermostat(conn, FakeHTTP({}), "", None, "")
    stop = asyncio.Event()
    task = asyncio.create_task(source.run(stop))
    await asyncio.sleep(0.02)
    assert not task.done() and "Setup" in source.status["last_error"]
    stop.set()
    await asyncio.wait_for(task, 2)


async def test_power_sensors_are_written_per_circuit(conn):
    http = FakeHTTP(ha_routes())
    api = ha.HomeAssistantClient(http, HA, TOKEN)
    meter = ha.HomeAssistantPower(conn, api, {"heat_pump": "sensor.hp_power", "air_handler": "sensor.ah_power",
                                              "whole_home": "sensor.house_power"}, now=Clock())
    assert await meter.poll_once() == {"heat_pump": 1500.0, "air_handler": 120.0}
    assert [(r["ts"], r["circuit"], r["watts"]) for r in rows(conn, "power")] == [
        (T0, "heat_pump", 1500.0), (T0, "air_handler", 120.0)]
    assert rows(conn, "raw_event") == []   # power is not a sign that the thermostat was heard


async def test_one_missing_power_sensor_does_not_lose_the_others(conn):
    api = ha.HomeAssistantClient(FakeHTTP(ha_routes()), HA, TOKEN)
    meter = ha.HomeAssistantPower(conn, api, {"heat_pump": "sensor.gone", "air_handler": "sensor.ah_power"}, now=Clock())
    assert await meter.poll_once() == {"air_handler": 120.0}
    assert "sensor.gone" in meter.status["last_error"]


# ---- the address and the token ----------------------------------------------------------------------------------------
def test_addresses():
    assert ha.clean_url(" http://ha.local:8123/ ") == "http://ha.local:8123"
    assert ha.clean_url("https://example.test/ha/") == "https://example.test/ha"
    for bad in ("", "ha.local:8123", "ftp://x", "file:///etc/passwd", "http://", "http://user:pw@host",
                "http://host/?a=1", "http://host#x", "http://ho st", "http://host:99999"):
        with pytest.raises(ValueError):
            ha.clean_url(bad)


def test_token_is_a_file_bound_to_the_address_it_was_given_for(data, conn):
    ha.save_token(TOKEN, HA)
    assert TOKEN in (data / "ha_token").read_text(encoding="utf-8")
    assert ha.load_token(HA + "/") == TOKEN
    assert ha.load_token("http://elsewhere:8123") is None
    assert ha.load_token("https://ha.local:8123") is None
    assert all(TOKEN not in str(r["value"]) for r in conn.execute("SELECT value FROM setting"))
    for bad in ("", "two words", "line\nbreak", "é" * 3):
        with pytest.raises(ValueError):
            ha.save_token(bad, HA)


def test_a_hand_made_token_file_is_used_for_the_saved_address_only(data, conn):
    (data / "ha_token").write_text(TOKEN + "\n", encoding="utf-8")
    assert ha.load_token(HA) is None
    config.set_setting(conn, "ha_url", HA)
    db.connect().close()
    assert ha.load_token(HA, saved_url=config.get_setting(conn, "ha_url")) == TOKEN
    assert ha.load_token("http://elsewhere", saved_url=HA) is None


async def test_stage2_parsing_1h_unit_cache_and_300s_heartbeat_dedup(conn):
    from hvac.sources import base

    assert ha.parse_climate(climate(equipment_running="heatPump,fan"), "°F", 1).stage == 1
    assert ha.parse_climate(climate(equipment_running="heatPump2,fan"), "°F", 1).stage == 2
    assert ha.parse_climate(climate("cool", hvac_action="cooling", equipment_running="compCool2"), "°F", 1).stage == 2
    assert ha.parse_climate(climate(equipment_running="heatPump,auxHeat2"), "°F", 1).stage == 2

    clock = Clock()
    http = FakeHTTP(ha_routes())
    source = thermostat(conn, http, clock)
    # Poll 12 times at 30-second intervals (0 .. 330s) with unchanged state:
    for i in range(12):
        clock.t = T0 + i * 30
        assert await source.poll_once()
    # /api/config cached for 1 hour -> fetched only once across all 12 polls!
    assert http.urls.count(f"{HA}/api/config") == 1
    # raw_event written at t=0 and t=300 (never > 300s apart, 30s duplicates skipped!)
    raw_times = [r["received_at"] for r in rows(conn, "raw_event")]
    assert raw_times == [T0, T0 + 300]

    # After 1 hour (3600s), /api/config is refreshed
    clock.t = T0 + 3600
    assert await source.poll_once()
    assert http.urls.count(f"{HA}/api/config") == 2

    # write_power deduplicates unchanged 30s readings while writing at <= 300s
    for i in range(12):
        base.write_power(conn, T0 + i * 30, "heat_pump", 1500.0 + (i % 2) * 5.0)  # < max(10 W, 2% = 30 W)
    p_times = [r["ts"] for r in rows(conn, "power")]
    assert p_times == [T0, T0 + 300]
    # Immediate write on >2% power change
    base.write_power(conn, T0 + 330, "heat_pump", 1800.0)
    assert [r["ts"] for r in rows(conn, "power")] == [T0, T0 + 300, T0 + 330]
