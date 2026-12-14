"""The runner builds the connections the settings ask for; pages and alerts cope with each."""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from hvac import alerts, config, db, runner
from hvac.cli import main
from hvac.collector import Collector
from hvac.sources import factory, home_assistant as ha, shelly
from hvac.web import api_core
from tests.fakes_sources import HA, TOKEN, FakeHTTP, ha_routes

NOW = datetime(2027, 1, 4, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path


def settings(conn, **values):
    for key, value in values.items():
        config.set_setting(conn, key, value)


def test_the_default_is_the_smarthvac_collector_and_no_power(conn):
    assert isinstance(factory.build_thermostat(conn, None), Collector)
    assert factory.build_power(conn, None) is None


def test_the_settings_choose_the_sources(conn):
    ha.save_token(TOKEN, HA)
    settings(conn, thermostat_source="home_assistant", ha_url=HA, ha_climate_entity="climate.hall",
             power_source="home_assistant", ha_power_heat_pump="sensor.hp_power")
    source = factory.build_thermostat(conn, FakeHTTP({}))
    assert isinstance(source, ha.HomeAssistantThermostat) and source.api is not None and source.entity == "climate.hall"
    assert not hasattr(source, "client")   # the runner must not hand it a cloud sign-in
    meter = factory.build_power(conn, FakeHTTP({}))
    assert meter.entities == {"heat_pump": "sensor.hp_power"}
    settings(conn, thermostat_source="csv", power_source="shelly", shelly_host="192.168.1.5", shelly_heat_pump_channel="0")
    assert factory.build_thermostat(conn, None).status["live"] is False
    assert isinstance(factory.build_power(conn, None), shelly.ShellyPower)


async def test_run_all_records_from_home_assistant_with_power(data, monkeypatch):
    conn = db.connect()
    ha.save_token(TOKEN, HA)
    settings(conn, thermostat_source="home_assistant", ha_url=HA, ha_climate_entity="climate.hall",
             power_source="home_assistant", ha_power_heat_pump="sensor.hp_power")
    http = FakeHTTP(ha_routes())
    real = factory.build_thermostat, factory.build_power
    monkeypatch.setattr(factory, "build_thermostat", lambda c, _: real[0](c, http))
    monkeypatch.setattr(factory, "build_power", lambda c, _: real[1](c, http))
    monkeypatch.setattr(runner, "_JOBS", {})
    builtin = runner._builtin_jobs
    monkeypatch.setattr(runner, "_builtin_jobs", lambda: {k: v for k, v in builtin().items() if k in ("collector", "power")})
    seen = {}

    async def watch(ctx):
        for _ in range(200):
            await asyncio.sleep(0.02)
            if ctx.collector.status["connected"] and conn.execute("SELECT COUNT(*) FROM power").fetchone()[0]:
                break
        seen.update(ctx.connections, status=dict(ctx.collector.status))
        ctx.stop.set()

    runner.register_job("watch", watch)
    await asyncio.wait_for(runner.run_all(with_web=False, install_signals=False), 10)
    assert seen["thermostat_source"] == "home_assistant" and seen["status"]["connected"]
    assert conn.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 1
    assert conn.execute("SELECT watts FROM power").fetchone()[0] == 1500.0
    conn.close()


# ---- what alerts and pages say ----------------------------------------------------------------------------------------
def old_reading(conn, hours=50):
    from hvac.cloud.parse import Sample
    from hvac.sources import base

    ts = int((NOW - timedelta(hours=hours)).timestamp())
    base.store_sample(conn, "csv", Sample(ts, 68.0, None, 1, 70.0, None, 0, None, None, None, None, None, None, None), ts)


def test_no_live_source_is_never_an_outage(conn):
    old_reading(conn)
    status = factory.NoLiveSource().status
    context = alerts.build_context(conn, NOW, status)
    assert alerts.connection_down(context) == [] and alerts.connection_restored(context) is None
    page = api_core.build_health(conn, factory.NoLiveSource(), __import__("pandas").Timestamp(NOW))
    assert page["connection"]["live"] is False and page["connection"]["ongoing_outage"] is False
    assert page["connection"]["connected"] is None and page["banner"] is None


def test_a_refused_home_assistant_token_is_not_blamed_on_the_cloud_login(conn):
    source = ha.HomeAssistantThermostat(conn, None, HA, TOKEN, "climate.hall")
    source.note_error("Home Assistant refused the access token", auth=True)
    text = alerts.connection_down(alerts.build_context(conn, NOW, source.status))[0].message
    assert "Setup page" in text and "hvac login" not in text
    banner = api_core.build_health(conn, source, __import__("pandas").Timestamp(NOW))["banner"]
    assert "Setup page" in banner["text"] and "hvac login" not in banner["text"]


def test_connection_settings_are_checked_everywhere(conn, capsys):
    for key, value in (("thermostat_source", "nest"), ("power_source", "x"), ("ha_url", "file:///x"),
                       ("ha_climate_entity", "sensor.x"), ("ha_power_whole_home", "climate.x"),
                       ("shelly_host", "a/b"), ("shelly_heat_pump_channel", "z")):
        assert main(["settings", "set", key, value]) == 2, key
    assert main(["settings", "set", "ha_url", "http://ha.local:8123/"]) == 0
    assert "ha_url = http://ha.local:8123" in capsys.readouterr().out
