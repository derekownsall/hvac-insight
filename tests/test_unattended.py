"""Faults an unattended app meets over years: killed rebuilds, wrong clocks, an offline thermostat, cloud
maintenance pages, an unreachable ntfy or weather service, a stop during the nightly run."""
import asyncio
import copy
import json
import logging
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from hvac import alerts, cli, collector, config, db, runner, systems
from hvac.analysis import engine
from hvac.analysis.stats import AnalysisResult
from hvac.cloud import client
from hvac.collector import Collector, replay
from hvac.web import api_core
from hvac.weather import fetcher

FIX = Path(__file__).parent / "fixtures"
MAC = "AABBCCDDEE00"
T = int(datetime(2026, 12, 1, 12, tzinfo=timezone.utc).timestamp())
YEAR = 365 * 86400


def rec(status=1, temp=68.0, online=1, stages=None, changed=1):
    d = json.loads((FIX / "device_record.json").read_text(encoding="utf-8"))
    d["deviceStatus"] = online
    d["latEnv"]["temp"] = temp
    d["preferences"]["equipmentStatus"] = status
    d["preferences"]["equipmentStatusTimestamp"] = changed
    if stages is not None:
        d["equipmentSettings"]["heatPumpStages"] = stages
    return d


class Feed:
    def __init__(self, conn, t=T):
        self.t = t
        self.col = Collector(conn, None, MAC, now=lambda: self.t)

    def at(self, t, **kw):
        self.t = t
        kw.setdefault("temp", 66 + (t // 300) % 7 * 0.1)
        self.col.handle("record", rec(**kw))


def gaps(conn):
    return [(r["start_ts"], r["end_ts"], r["cause"]) for r in conn.execute("SELECT * FROM gap ORDER BY start_ts, id")]


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---- 1: an interrupted replay ----------------------------------------------------------------------------
def test_a_replay_killed_partway_leaves_the_old_samples(conn, monkeypatch):
    feed = Feed(conn)
    for i in range(20):
        feed.at(T + i * 300, stages="2" if i > 10 else "1")
    before = [tuple(r) for r in conn.execute("SELECT * FROM sample ORDER BY ts")]
    real = collector.ingest
    calls = []

    def die(*args):
        calls.append(1)
        if len(calls) > 8:
            raise KeyboardInterrupt
        real(*args)

    monkeypatch.setattr(collector, "ingest", die)
    with pytest.raises(KeyboardInterrupt):
        replay(conn)
    other = db.connect(Path(conn.execute("PRAGMA database_list").fetchone()[2]))
    assert [tuple(r) for r in other.execute("SELECT * FROM sample ORDER BY ts")] == before
    assert count(other, "config_change") == 1


def test_an_interrupted_rebuild_is_finished_by_the_next_nightly_run(conn, monkeypatch):
    Feed(conn).at(T)
    replay(conn)   # the command is killed before the analysis part runs
    seen = []
    monkeypatch.setattr(engine, "_refresh_derived", lambda c, now, tz, rebuild, first: seen.append(rebuild))
    engine.run_nightly(conn, datetime.fromtimestamp(T + 86400, timezone.utc))
    engine.run_nightly(conn, datetime.fromtimestamp(T + 86400, timezone.utc))
    assert seen == [True, False]


# ---- 2: a wrong PC clock ----------------------------------------------------------------------------------
def test_clock_a_year_ahead_leaves_no_future_gap_after_correction(conn):
    feed = Feed(conn)
    for i in range(12):
        feed.at(T + i * 300)
    for i in range(12, 24):
        feed.at(T + i * 300 + YEAR)
    for i in range(24, 36):
        feed.at(T + i * 300)
    assert all(end <= T + 36 * 300 for _, end, _ in gaps(conn))
    assert [(a, b) for a, b, _ in gaps(conn)] == [(T + 11 * 300, T + 24 * 300)]


def test_a_restart_after_the_wrong_clock_also_removes_the_future_gap(conn):
    def restarted(t):
        feed = Feed(conn)
        feed.col._last_event = conn.execute("SELECT MAX(received_at) FROM raw_event").fetchone()[0]   # as run() does
        feed.at(t)

    restarted(T)
    restarted(T + YEAR)
    assert gaps(conn)
    restarted(T + 3600)
    assert [(a, b) for a, b, _ in gaps(conn)] == [(T, T + 3600)]


@pytest.mark.parametrize("wrong", [int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()), T - 3 * 3600])
def test_a_clock_put_back_makes_no_long_gap(conn, wrong):
    feed = Feed(conn)
    for i in range(48):
        feed.at(T - 4 * 3600 + i * 300)
    for i in range(4):
        feed.at(wrong + i * 300)
    for i in range(4, 10):
        feed.at(T + i * 300)
    assert all(end - start <= 3600 for start, end, _ in gaps(conn)), gaps(conn)


def test_connection_alert_ignores_future_stamps(conn):
    Feed(conn).at(T + YEAR)
    feed = Feed(conn)
    feed.at(T + 3600)
    now = datetime.fromtimestamp(T + 2 * 86400, timezone.utc)
    ctx = alerts.build_context(conn, now, {"last_event_ts": T + YEAR})
    assert alerts.heard_ts(ctx) == T + 3600
    assert alerts._connection_problem(ctx)


def test_rebuild_removes_bad_gaps_and_adds_missing_ones(conn):
    feed = Feed(conn)
    for t in (T, T + 300, T + 600, T + 4200, T + 4500):
        feed.at(t)
    conn.execute("DELETE FROM gap")
    conn.executemany("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)",
                     [(T, T + YEAR, "unknown"), (T + 100, T + 4300, "network")])
    conn.commit()
    replay(conn)
    assert gaps(conn) == [(T + 600, T + 4200, "network")]


def test_future_dated_results_are_ignored_and_cleared(conn):
    real = int(time.time())
    engine._save(conn, "cp_heat", AnalysisResult.refuse("cp_heat", "FUTURE"), real + YEAR - 100, real + YEAR,
                 real + YEAR, rolling=False)
    engine._save(conn, "cp_heat", AnalysisResult.refuse("cp_heat", "TODAY"), real - 100, real, real, rolling=False)
    assert engine.latest(conn, "cp_heat").refusal == "TODAY"
    assert engine.latest_window(conn, "cp_heat")[2].refusal == "TODAY"
    engine.run_nightly(conn, datetime.now(timezone.utc))
    assert conn.execute("SELECT COUNT(*) FROM model_fit WHERE created_at > ?", (real + 86400,)).fetchone()[0] == 0


# ---- 3: an offline thermostat ------------------------------------------------------------------------------
def test_an_offline_thermostat_is_a_gap_not_a_running_heat_pump(conn):
    feed = Feed(conn)
    feed.at(T, temp=66.0)
    for i in range(1, 13):
        feed.at(T + i * 300, temp=66.0, online=0)
    assert count(conn, "sample") == 1 and count(conn, "raw_event") == 13
    assert gaps(conn) == [(T + 300, None, "thermostat offline")]
    now = datetime.fromtimestamp(T + 3600, timezone.utc)
    ctx = alerts.build_context(conn, now, feed.col.status)
    assert "offline" in alerts._connection_problem(ctx)
    assert alerts.connection_restored(ctx) is None
    assert api_core._heard(conn, feed.col, T + 3600) == T + 300
    feed.at(T + 3900, temp=66.0)
    assert gaps(conn) == [(T + 300, T + 3900, "thermostat offline")]
    before = gaps(conn)
    replay(conn)
    assert gaps(conn) == before and count(conn, "sample") == 1


def test_offline_websocket_message(conn):
    live = json.loads((FIX / "live_state_update.json").read_text(encoding="utf-8"))
    live["device_status"] = 0
    feed = Feed(conn)
    feed.col.handle("live", live)
    assert count(conn, "sample") == 0 and gaps(conn)[0][2] == "thermostat offline"


# ---- 4: sign-in --------------------------------------------------------------------------------------------
async def _cloud(monkeypatch, tmp_path, reply):
    app = web.Application()
    app.router.add_post("/user/token/refresh", reply)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(client, "API", str(server.make_url("")).rstrip("/"))
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "session_id": "s", "token_time": 0}),
                    encoding="utf-8")
    return server, path


@pytest.mark.parametrize("reply", [
    lambda: web.Response(text="<html>back soon</html>", content_type="text/html"),
    lambda: web.json_response({"status": 429, "message": "Too many requests"}),
    lambda: web.Response(status=429),
    lambda: web.json_response({"status": 200, "data": {}}),
])
async def test_maintenance_and_rate_limits_do_not_block_sign_in(monkeypatch, tmp_path, reply):
    calls = []

    async def handler(request):
        calls.append(1)
        return reply()

    server, path = await _cloud(monkeypatch, tmp_path, handler)
    try:
        async with aiohttp.ClientSession() as http:
            c = client.CieloClient(http, path)
            for _ in range(2):
                with pytest.raises(client.CloudError) as info:
                    await c.ensure_fresh()
                assert type(info.value) is client.CloudError
            assert len(calls) == 2
    finally:
        await server.close()


async def test_a_rejected_sign_in_is_tried_again_after_some_hours(monkeypatch, tmp_path):
    calls = []

    async def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return web.json_response({"status": 401}, status=401)
        return web.json_response({"status": 200, "data": {"accessToken": "a2"}})

    server, path = await _cloud(monkeypatch, tmp_path, handler)
    clock = {"t": 1000.0}
    monkeypatch.setattr(client, "_monotonic", lambda: clock["t"])
    try:
        async with aiohttp.ClientSession() as http:
            c = client.CieloClient(http, path)
            for wait in (0, 60, client.AUTH_RETRY_S - 120):
                clock["t"] += wait
                with pytest.raises(client.AuthError):
                    await c.ensure_fresh()
            assert len(calls) == 1
            clock["t"] += 120
            await c.ensure_fresh()
            assert len(calls) == 2 and c.s["access_token"] == "a2"
    finally:
        await server.close()


# ---- 5: ntfy unreachable -----------------------------------------------------------------------------------
@pytest.fixture
def phone(conn, monkeypatch):
    """Alerts with ntfy replaced by a list: ``up`` says whether it can be reached."""
    state = {"up": True, "got": []}

    async def send(http, server, topic, alert, dashboard_url):
        if state["up"]:
            state["got"].append((alert.title, alert.message))
        return state["up"]

    monkeypatch.setattr(alerts, "send_ntfy", send)
    monkeypatch.setattr(alerts, "RULES", {"connection_down": alerts.RULES["connection_down"]})
    config.set_setting(conn, "ntfy_topic", "t")

    async def check(t, heard):
        now = datetime.fromtimestamp(t, timezone.utc)
        await alerts.run_once(conn, None, {"last_event_ts": heard}, now=now)
        return [title for title, _ in state["got"]]

    state["check"] = check
    return state


async def test_an_outage_that_ended_before_ntfy_was_reachable_is_still_reported(phone):
    phone["up"] = False
    for m in range(30, 120, 5):
        await phone["check"](T + m * 60, T)
    phone["up"] = True
    later = T + 3 * 3600
    assert await phone["check"](later, later - 10) == ["Data connection was down"]
    assert "delivered late" in phone["got"][0][1]
    assert await phone["check"](later + 300, later + 290) == ["Data connection was down"]


async def test_a_lost_all_clear_does_not_silence_the_next_outage(phone):
    down, restored = "Thermostat data connection down", "Data connection restored"
    assert await phone["check"](T + 1800, T) == [down]
    phone["up"] = False
    await phone["check"](T + 2 * 3600, T + 2 * 3600 - 10)
    phone["up"] = True
    assert await phone["check"](T + 4 * 3600, T + 2 * 3600) == [down, down]
    assert await phone["check"](T + 5 * 3600, T + 5 * 3600 - 10) == [down, down, restored]


# ---- 6: weather --------------------------------------------------------------------------------------------
def _weather(conn, start):
    config.set_setting(conn, "lat", "38.45")
    config.set_setting(conn, "lon", "-84.94")
    clock = {"t": start}
    return fetcher.WeatherJobs(conn, None, now_fn=lambda: clock["t"]), clock


async def _run_steps(jobs, monkeypatch, step):
    """Run the job loop, calling ``step`` instead of waiting; stop when it returns False."""
    stop = asyncio.Event()

    async def wait_for(awaitable, timeout):
        awaitable.close()
        if not step():
            stop.set()
        raise TimeoutError

    monkeypatch.setattr(fetcher.asyncio, "wait_for", wait_for)
    await jobs.run(stop)


async def test_the_archive_is_fetched_from_the_last_stored_day(conn, monkeypatch):
    conn.execute("INSERT INTO weather(ts, resolution, source, temp) VALUES (?, '1h', 'archive', 30)", (T - 30 * 86400,))
    conn.commit()
    jobs, clock = _weather(conn, T)
    asked = []

    async def archive(start, end):
        asked.append((start, end))

    async def recent():
        return {}

    monkeypatch.setattr(jobs, "refresh_archive", archive)
    monkeypatch.setattr(jobs, "refresh_recent", recent)
    await _run_steps(jobs, monkeypatch, lambda: False)
    assert asked == [(date(2026, 11, 1), date(2026, 11, 26))]


async def test_retry_after_is_honoured_and_success_is_shown_on_health(conn, monkeypatch):
    jobs, clock = _weather(conn, T)
    calls = []

    async def recent():
        calls.append(clock["t"])
        if len(calls) == 2:
            raise aiohttp.ClientResponseError(SimpleNamespace(real_url="http://x"), (), status=429, headers={"Retry-After": "7200"})
        return {}

    async def archive(start, end):
        return 0

    monkeypatch.setattr(jobs, "refresh_recent", recent)
    monkeypatch.setattr(jobs, "refresh_archive", archive)

    def step():
        clock["t"] += 900
        return clock["t"] <= T + 3 * 3600

    await _run_steps(jobs, monkeypatch, step)
    assert calls[:4] == [T, T + 900, T + 900 + 7200, T + 900 + 7200 + 900]
    health = api_core.build_health(conn, None, __import__("pandas").Timestamp(clock["t"], unit="s", tz="UTC"))
    assert health["weather"]["last_success"] == calls[-1] * 1000
    late = api_core.build_health(conn, None, __import__("pandas").Timestamp(clock["t"] + 86400, unit="s", tz="UTC"))
    assert "weather" in late["weather"]["problem"]


# ---- 7: rebuild and the house log --------------------------------------------------------------------------
def test_rebuild_keeps_edits_and_attachments_on_automatic_entries(conn):
    feed = Feed(conn)
    feed.at(T, stages="1")
    feed.at(T + 300, stages="2")
    eid = conn.execute("SELECT id FROM log_entry WHERE auto = 1").fetchone()[0]
    conn.execute("UPDATE log_entry SET title = 'Installer visit', details = 'Invoice 123' WHERE id = ?", (eid,))
    conn.execute("INSERT INTO attachment(log_entry_id, filename, path, content_type, size, uploaded_at)"
                 " VALUES (?, 'a.pdf', 'x', 'application/pdf', 1, 1)", (eid,))
    conn.commit()
    replay(conn)
    replay(conn)
    rows = [tuple(r) for r in conn.execute("SELECT id, title, details FROM log_entry")]
    assert rows == [(eid, "Installer visit", "Invoice 123")]
    assert count(conn, "attachment") == 1


# ---- 8: stopped during the nightly run ----------------------------------------------------------------------
async def test_a_run_stopped_partway_is_caught_up_at_the_next_start(tmp_path, monkeypatch):
    path = tmp_path / "job.sqlite3"
    conn = db.connect(path)
    Feed(conn).at(int(time.time()) - 3 * 86400)
    calls = []
    engine.run_nightly(conn, datetime.now(timezone.utc), should_stop=lambda: calls.append(1) or len(calls) > 3)
    age, _ = engine._prepare(lambda: db.connect(path))
    assert age is None
    engine.run_nightly(conn, datetime.now(timezone.utc))
    age, _ = engine._prepare(lambda: db.connect(path))
    assert age is not None and age < 600


# ---- 9: log rotation, rebuild of further heat pumps --------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename an open file")
def test_log_lines_survive_while_another_program_has_the_log_open(tmp_path, monkeypatch):
    import os

    clock = {"t": 1000.0}
    monkeypatch.setattr(runner, "_monotonic", lambda: clock["t"])
    monkeypatch.setattr(runner, "LOG_MAX_BYTES", 2000)
    replace_calls = []
    real_replace = os.replace
    monkeypatch.setattr(runner.os, "replace", lambda a, b: (replace_calls.append(1), real_replace(a, b))[1])
    handler = runner.setup_logging(tmp_path)
    log = logging.getLogger("rot")
    try:
        for i in range(100):
            log.info("line %04d %s", i, "x" * 60)
        with open(tmp_path / "hvac.log", encoding="utf-8"):
            before_locked = len(replace_calls)
            for i in range(100, 200):
                log.info("line %04d %s", i, "x" * 60)
            # Cooldown prevents retrying os.replace on every single line while locked:
            assert len(replace_calls) - before_locked == 1
            kept = (tmp_path / "hvac.log").read_text(encoding="utf-8")
        assert all(f"line {i:04d}" in kept for i in range(100, 200))
        clock["t"] += runner.ROLLOVER_COOLDOWN_S + 1.0
        log.info("line after %s", "x" * 60)
        assert (tmp_path / "hvac.log").stat().st_size <= 2000
        backups = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("hvac.log.*"))
        assert "line 0199" in backups
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def test_rebuild_covers_every_heat_pump(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    main = db.connect()
    system = systems.add(main, "Upstairs", "smarthvac", device_mac=MAC)
    other = systems.open_system(main, system["id"])
    Feed(other).at(T)
    other.execute("DELETE FROM sample")
    other.commit()
    assert cli.main(["rebuild"]) == 0
    assert count(other, "sample") == 1
    assert "Upstairs" in capsys.readouterr().out
