"""Stress findings, load test: things that stall or bloat the app once a database has grown."""
import gc
import json
import threading
import weakref
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from hvac import alerts, config, db, systems
from hvac.analysis import engine
from hvac.analysis.stats import AnalysisResult
from hvac.weather import fetcher


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path / "hvac.sqlite3"


@pytest.fixture
def conn(path):
    c = db.connect(path)
    yield c
    c.close()


def plan(conn, sql):
    return " | ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))


# ---- the raw_event indexes ----------------------------------------------------------------------------------------
def test_an_existing_database_gains_the_time_index(path):
    old = db.connect(path)
    for r in old.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'raw_event' AND sql IS NOT NULL").fetchall():
        old.execute(f"DROP INDEX {r[0]}")
    old.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (1, 'live', '{}')")
    old.commit()
    old.close()
    conn = db.connect(path)
    assert "INDEX" in plan(conn, "SELECT MAX(received_at) FROM raw_event")
    assert "INDEX" in plan(conn, "SELECT MIN(received_at) FROM raw_event WHERE received_at > 5")
    assert "INDEX" in plan(conn, "SELECT MAX(received_at) FROM raw_event WHERE source IN ('live', 'record')")
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 1
    conn.close()


def test_every_heat_pumps_database_has_the_index(conn):
    other = systems.add(conn, "Up", "csv")
    c = systems.open_system(conn, other["id"])
    try:
        assert "INDEX" in plan(c, "SELECT MAX(received_at) FROM raw_event")
    finally:
        c.close()


def test_looking_for_a_device_record_does_not_read_every_event(conn):
    sql = "SELECT payload_json FROM raw_event WHERE source IN ('record', 'import') ORDER BY id DESC LIMIT 50"
    assert "idx_raw_event_device" in plan(conn, sql)


async def test_a_known_location_needs_no_device_record(conn, monkeypatch):
    config.set_setting(conn, "lat", "40.0")
    config.set_setting(conn, "lon", "-75.0")
    monkeypatch.setattr(fetcher, "latest_device_record", lambda c: pytest.fail("searched the raw events"))
    assert await fetcher.WeatherJobs(conn, None)._location() == (40.0, -75.0)


# ---- alerts ---------------------------------------------------------------------------------------------------------
async def test_the_alert_check_reads_nothing_on_the_event_loop(path, conn, monkeypatch):
    built_on = []
    real = alerts.build_context

    def recording(*args):
        built_on.append(threading.current_thread() is threading.main_thread())
        return real(*args)

    monkeypatch.setattr(alerts, "build_context", recording)
    await alerts.run_once(conn, None, {}, now=datetime(2027, 1, 4, tzinfo=timezone.utc), conn_factory=lambda: db.connect(path))
    assert built_on == [False]


# ---- the other heat pump's weather ------------------------------------------------------------------------------------
def _weather(conn, hour, source, temp=30.0, fetched=1000):
    conn.execute("INSERT OR REPLACE INTO weather(ts, resolution, source, temp, fetched_at) VALUES (?, '1h', ?, ?, ?)",
                 (1_800_000_000 + hour * 3600, source, temp + hour * 0.1, fetched))
    conn.commit()


def test_pruned_forecasts_do_not_recopy_the_whole_weather_table(conn, monkeypatch):
    for h in range(50):
        _weather(conn, h, "archive")
    for h in range(50, 60):
        _weather(conn, h, "forecast")
    other = systems.add(conn, "Up", "csv")
    systems.open_system(conn, other["id"]).close()

    with conn:
        conn.execute("DELETE FROM weather WHERE source = 'forecast' AND ts < ?", (1_800_000_000 + 55 * 3600,))
    for h in range(60, 62):
        _weather(conn, h, "forecast", fetched=2000)
    replaced = []
    real = systems._replace_table
    monkeypatch.setattr(systems, "_replace_table", lambda c, t: (replaced.append(t), real(c, t))[1])
    c = systems.open_system(conn, other["id"])
    try:
        sql = "SELECT ts, source, temp FROM weather ORDER BY ts, source"
        assert [tuple(r) for r in c.execute(sql)] == [tuple(r) for r in conn.execute(sql)]
    finally:
        c.close()
    assert "weather" not in replaced


def test_a_weather_row_changed_in_place_still_reaches_the_other_heat_pump(conn):
    for h in range(5):
        _weather(conn, h, "archive")
    other = systems.add(conn, "Up", "csv")
    systems.open_system(conn, other["id"]).close()
    with conn:
        conn.execute("UPDATE weather SET wall_s = 123.5 WHERE ts = ?", (1_800_000_000,))
    c = systems.open_system(conn, other["id"])
    try:
        assert c.execute("SELECT wall_s FROM weather WHERE ts = ?", (1_800_000_000,)).fetchone()[0] == 123.5
    finally:
        c.close()


# ---- analysis inputs --------------------------------------------------------------------------------------------------
def test_a_run_keeps_only_a_few_inputs_in_memory(conn, monkeypatch):
    start = int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp())
    conn.execute("INSERT INTO sample(ts, indoor_temp, equipment_status, mode) VALUES (?, 68, 0, 1)", (start,))
    conn.commit()
    alive, most = [], []
    real = engine._make_input

    def tracked(*args):
        built = real(*args)
        alive.append(weakref.ref(built))
        gc.collect()
        most.append(sum(r() is not None for r in alive))
        return built

    def quiet(inp):
        return AnalysisResult.refuse("x", "not run in this test")

    kinds = {f"k{n}": engine._Spec(10 + n, 10) for n in range(6)}
    monkeypatch.setattr(engine, "_make_input", tracked)
    monkeypatch.setattr(engine, "_refresh_derived", lambda *a: None)
    monkeypatch.setattr(engine, "_SPECS", kinds)
    monkeypatch.setattr(engine, "ANALYSES", {k: quiet for k in kinds})
    engine.run_nightly(conn, datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(days=200))
    assert len(alive) > 20
    assert max(most) <= engine.MAX_CACHED_INPUTS + 1
