"""Task 14: alert rules, de-duplication, cooldowns, muting and the ntfy request. No real network: ntfy is a
local aiohttp server."""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

import aiohttp
import pandas as pd
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi.testclient import TestClient

from hvac import alerts, config, db, runner
from hvac.alerts import Alert, RuleContext, evaluate
from hvac.analysis.frames import samples_frame
from hvac.web import app as webapp

NOW = datetime(2027, 1, 20, 12, 0, tzinfo=timezone.utc)
T = int(NOW.timestamp())


class FakeNtfy:
    """A local stand-in for the ntfy server; records every request."""

    def __init__(self, status=200):
        self.requests = []
        self.status = status

    async def handler(self, request):
        self.requests.append({"path": request.path, "headers": dict(request.headers), "body": (await request.read()).decode()})
        return web.Response(status=self.status, text="{}")


@pytest.fixture
async def ntfy():
    fake = FakeNtfy()
    app = web.Application()
    app.router.add_post("/{topic}", fake.handler)
    server = TestServer(app)
    await server.start_server()
    fake.url = f"http://127.0.0.1:{server.port}"
    yield fake
    await server.close()


@pytest.fixture
async def http():
    async with aiohttp.ClientSession() as session:
        yield session


def state_rows(rows):
    """rows: (ts, indoor_temp, indoor_rh, mode, heat_sp, equipment_status)"""
    full = [(t, temp, rh, mode, sp, 78.0, eq, 1, 0, 0, None, 0, "x", None) for t, temp, rh, mode, sp, eq in rows]
    return samples_frame([r[0] for r in full], [r[1:] for r in full])


def heating_frame(temps, minutes=45, setpoint=70.0):
    """Heat on and indoor temps (one reading every few minutes) ending at NOW; the first row is before the window."""
    start = T - minutes * 60 - 60
    step = (minutes * 60 + 60) // (len(temps) - 1)
    return state_rows([(start + i * step, t, 40.0, 1, setpoint, 1) for i, t in enumerate(temps)])


def make_ctx(conn, frame, status=None, settings=None, now=NOW, frame48=None):
    s = {k: config.get_setting(conn, k) for k in config.DEFAULTS}
    s.update(settings or {})
    st = {"connected": True, "last_event_ts": int(now.timestamp()) - 30, "auth_failed": False, "parse_error_ts": []}
    st.update(status or {})
    return RuleContext(conn=conn, now=now, samples_24h=frame, collector_status=st, settings=s, samples_48h=frame48)


def only(kind, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {kind: alerts.RULES[kind]})


def rows(conn, kind=None):
    q = "SELECT kind, ts, message, sent, muted FROM alert" + (" WHERE kind = ?" if kind else "") + " ORDER BY id"
    return conn.execute(q, (kind,) if kind else ()).fetchall()


CONFIGURED = {"ntfy_topic": "house-test"}


# ---- falling behind ------------------------------------------------------------------------------------
async def test_falling_behind_fires_once_then_cooldown(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    frame = heating_frame([67.5, 67.0, 66.5, 66.0, 65.8])

    first = await evaluate(conn, make_ctx(conn, frame, settings=cfg), http)
    assert [a.kind for a in first] == ["falling_behind"] and len(ntfy.requests) == 1
    assert "below" in first[0].message and "nan" not in first[0].message.lower()

    # the same condition ten minutes later is the same episode: nothing more is sent
    later = NOW + timedelta(minutes=10)
    again = await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=later, status={"last_event_ts": int(later.timestamp())}), http)
    assert again == [] and len(ntfy.requests) == 1

    # it clears (the house warms up), then falls behind again within the 3 h cooldown: still quiet
    recovered = state_rows([(T - 3000, 70.0, 40.0, 1, 70.0, 0)])
    t2 = NOW + timedelta(minutes=30)
    await evaluate(conn, make_ctx(conn, recovered, settings=cfg, now=t2, status={"last_event_ts": int(t2.timestamp())}), http)
    t3 = NOW + timedelta(hours=2)
    f3 = heating_frame([67.5, 67.0, 66.5, 66.0, 65.8])
    f3.index = f3.index + pd.Timedelta(hours=2)
    assert await evaluate(conn, make_ctx(conn, f3, settings=cfg, now=t3, status={"last_event_ts": int(t3.timestamp())}), http) == []
    assert len(ntfy.requests) == 1

    # after the cooldown a new episode is announced
    t4 = NOW + timedelta(hours=4)
    f4 = heating_frame([67.5, 67.0, 66.5, 66.0, 65.8])
    f4.index = f4.index + pd.Timedelta(hours=4)
    assert len(await evaluate(conn, make_ctx(conn, f4, settings=cfg, now=t4, status={"last_event_ts": int(t4.timestamp())}), http)) == 1
    assert len(ntfy.requests) == 2
    assert [r["sent"] for r in rows(conn, "falling_behind")] == [1, 1]


async def test_falling_behind_not_when_recovering(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    frame = heating_frame([66.0, 66.3, 66.7, 67.1, 67.5])  # more than 2 below the 70 setpoint, but warming
    out = await evaluate(conn, make_ctx(conn, frame, settings={**CONFIGURED, "ntfy_server": ntfy.url}), http)
    assert out == [] and ntfy.requests == [] and rows(conn) == []


async def test_falling_behind_needs_the_whole_window(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    # the equipment was off 20 minutes ago
    f = heating_frame([67.0, 66.5, 66.0, 65.8, 65.5])
    f.iloc[2, f.columns.get_loc("equipment_status")] = 0
    assert await evaluate(conn, make_ctx(conn, f, settings=cfg), http) == []
    # within 2 degrees of the setpoint
    assert await evaluate(conn, make_ctx(conn, heating_frame([68.5, 68.3, 68.2, 68.1, 68.0]), settings=cfg), http) == []
    # a gap inside the window means we cannot say it ran continuously
    conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (T - 1500, T - 900, "cloud"))
    assert await evaluate(conn, make_ctx(conn, heating_frame([67.0, 66.5, 66.0, 65.8, 65.5]), settings=cfg), http) == []
    assert ntfy.requests == []


async def test_falling_behind_ignores_a_stale_connection(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    ctx = make_ctx(conn, heating_frame([67.0, 66.5, 66.0, 65.8, 65.5]), settings={**CONFIGURED, "ntfy_server": ntfy.url},
                   status={"last_event_ts": T - 3600})
    assert await evaluate(conn, ctx, http) == []  # the cloud has been silent: that is the other alert's job


# ---- connection --------------------------------------------------------------------------------------------
async def test_connection_down_and_restored(conn, http, ntfy, monkeypatch):
    only("connection_down", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    frame = state_rows([(T - 7200, 70.0, 40.0, 1, 70.0, 0)])

    silent = make_ctx(conn, frame, settings=cfg, status={"last_event_ts": T - 25 * 60})
    out = await evaluate(conn, silent, http)
    assert [a.kind for a in out] == ["connection_down"] and "25 minutes" in out[0].message

    # still down 5 minutes later: no second notification
    t2 = NOW + timedelta(minutes=5)
    assert await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=t2, status={"last_event_ts": T - 25 * 60}), http) == []
    assert len(ntfy.requests) == 1

    # data flows again: "restored" goes out once
    t3 = NOW + timedelta(minutes=10)
    back = await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=t3, status={"last_event_ts": int(t3.timestamp()) - 5}), http)
    assert [a.title for a in back] == ["Data connection restored"]
    assert ntfy.requests[1]["headers"]["Title"] == "Data connection restored"
    t4 = NOW + timedelta(minutes=15)
    assert await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=t4, status={"last_event_ts": int(t4.timestamp()) - 5}), http) == []
    assert len(ntfy.requests) == 2


async def test_connection_down_for_auth_failure_and_parse_errors(conn, http, ntfy, monkeypatch):
    only("connection_down", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    frame = state_rows([(T - 7200, 70.0, 40.0, 1, 70.0, 0)])
    a = await evaluate(conn, make_ctx(conn, frame, settings=cfg, status={"auth_failed": True}), http)
    assert a and "sign-in" in a[0].message
    conn.execute("DELETE FROM setting")
    conn.execute("DELETE FROM alert")
    errors = [T - 60 * i for i in range(1, 12)]
    b = await evaluate(conn, make_ctx(conn, frame, settings=cfg, status={"parse_error_ts": errors}), http)
    assert b and "11 messages" in b[0].message
    conn.execute("DELETE FROM setting")
    few = await evaluate(conn, make_ctx(conn, frame, settings=cfg, status={"parse_error_ts": errors[:10] + [T - 4000]}), http)
    assert few == []  # 10 in the hour is not more than 10; older ones do not count


async def test_connection_down_when_never_heard_is_quiet(conn, http, ntfy, monkeypatch):
    only("connection_down", monkeypatch)
    ctx = make_ctx(conn, state_rows([]), settings={**CONFIGURED, "ntfy_server": ntfy.url}, status={"last_event_ts": None})
    assert await evaluate(conn, ctx, http) == []


def test_collector_records_parse_errors(conn, monkeypatch):
    import hvac.collector as col

    c = col.Collector(conn, client=None, mac="aa:bb", now=lambda: 5000.0)
    assert c.status["parse_error_ts"] == []
    monkeypatch.setattr(col, "ingest", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    c.handle("live", {"message_type": "StateUpdate", "x": 1})
    c.now = lambda: 5100.0
    c.handle("live", {"message_type": "StateUpdate", "x": 2})
    c.now = lambda: 9000.0  # more than an hour later: the old ones drop out
    c.handle("live", {"message_type": "StateUpdate", "x": 3})
    assert c.status["parse_error_ts"] == [9000] and "parse" in c.status["last_error"]
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 3  # the raw events are kept


# ---- humidity ------------------------------------------------------------------------------------------------
def humid_frame(rh_values, hours, start_off_h):
    t0 = T - int(hours * 3600) - 600
    step = int((hours * 3600 + 600) / (len(rh_values) - 1))
    return state_rows([(t0 + i * step, 70.0, rh, 1, 70.0, 0) for i, rh in enumerate(rh_values)])


async def test_humidity_high_for_24h(conn, http, ntfy, monkeypatch):
    only("humidity", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    long = humid_frame([62, 65, 63, 61, 64], 24, 0)
    out = await evaluate(conn, make_ctx(conn, long, settings=cfg, frame48=long), http)
    assert [a.kind for a in out] == ["humidity"] and "above 60%" in out[0].message
    # one dip below 60 inside the window means it did not stay high
    conn.execute("DELETE FROM setting")
    conn.execute("DELETE FROM alert")
    dip = humid_frame([62, 65, 55, 61, 64], 24, 0)
    assert await evaluate(conn, make_ctx(conn, dip, settings=cfg, frame48=dip), http) == []
    # high for only 10 hours
    short = humid_frame([62, 65, 63, 61, 64], 10, 0)
    assert await evaluate(conn, make_ctx(conn, short, settings=cfg, frame48=short), http) == []


async def test_humidity_low_needs_48h(conn, http, ntfy, monkeypatch):
    only("humidity", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    dry30 = humid_frame([22, 20, 23, 21, 22], 30, 0)
    assert await evaluate(conn, make_ctx(conn, dry30, settings=cfg, frame48=dry30), http) == []
    dry48 = humid_frame([22, 20, 23, 21, 22], 48, 0)
    out = await evaluate(conn, make_ctx(conn, dry48[dry48.index >= dry48.index[2]], settings=cfg, frame48=dry48), http)
    assert len(out) == 1 and "below 25%" in out[0].message and "dry" in out[0].title


async def test_humidity_with_missing_readings_is_quiet(conn, http, ntfy, monkeypatch):
    only("humidity", monkeypatch)
    f = humid_frame([62, float("nan"), 63, 61, 64], 24, 0)
    out = await evaluate(conn, make_ctx(conn, f, settings={**CONFIGURED, "ntfy_server": ntfy.url}, frame48=f), http)
    assert out == []


# ---- muting, no topic, failures ---------------------------------------------------------------------------------
async def test_muted_alert_recorded_not_sent(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url, "alerts_muted": "humidity, falling_behind"}
    out = await evaluate(conn, make_ctx(conn, heating_frame([67.0, 66.5, 66.0, 65.8, 65.5]), settings=cfg), http)
    assert len(out) == 1 and ntfy.requests == []
    r = rows(conn)
    assert len(r) == 1 and (r[0]["sent"], r[0]["muted"]) == (0, 1)
    # muted episodes are still de-duplicated
    later = NOW + timedelta(minutes=5)
    assert await evaluate(conn, make_ctx(conn, heating_frame([67.0, 66.5, 66.0, 65.8, 65.5]), settings=cfg, now=later,
                                         status={"last_event_ts": int(later.timestamp())}), http) == []
    assert len(rows(conn)) == 1


async def test_no_topic_records_once_and_logs_once(conn, http, monkeypatch, caplog):
    only("falling_behind", monkeypatch)
    monkeypatch.setattr(alerts, "_warned_no_topic", False)
    frame = heating_frame([67.0, 66.5, 66.0, 65.8, 65.5])
    with caplog.at_level(logging.WARNING, logger="hvac.alerts"):
        await evaluate(conn, make_ctx(conn, frame, settings={"ntfy_topic": ""}), http)
        later = NOW + timedelta(minutes=5)
        await evaluate(conn, make_ctx(conn, frame, settings={"ntfy_topic": ""}, now=later, status={"last_event_ts": int(later.timestamp())}), http)
    assert [(r["sent"], r["muted"]) for r in rows(conn)] == [(0, 0)]
    assert sum("no ntfy topic" in m for m in caplog.messages) == 1


async def test_failed_send_is_retried_next_run(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    frame = heating_frame([67.0, 66.5, 66.0, 65.8, 65.5])
    ntfy.status = 500
    assert await evaluate(conn, make_ctx(conn, frame, settings=cfg), http) == []
    ntfy.status = 200
    later = NOW + timedelta(minutes=5)
    out = await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=later, status={"last_event_ts": int(later.timestamp())}), http)
    assert len(out) == 1
    assert [r["sent"] for r in rows(conn)] == [0, 1]


async def test_unreachable_server_does_not_raise(http):
    gone = await send_to("http://127.0.0.1:1", http)
    assert gone is False


async def send_to(server, http):
    return await alerts.send_ntfy(http, server, "t", Alert("test", "T", "m"), "http://x")


async def test_a_crashing_rule_does_not_stop_the_others(conn, http, ntfy, monkeypatch):
    def boom(ctx):
        raise RuntimeError("bad rule")

    monkeypatch.setattr(alerts, "RULES", {"boom": alerts.Rule("boom", boom, 60), "falling_behind": alerts.RULES["falling_behind"]})
    out = await evaluate(conn, make_ctx(conn, heating_frame([67.0, 66.5, 66.0, 65.8, 65.5]), settings={**CONFIGURED, "ntfy_server": ntfy.url}), http)
    assert [a.kind for a in out] == ["falling_behind"]


# ---- ntfy ------------------------------------------------------------------------------------------------------
async def test_ntfy_request_shape(http, ntfy):
    alert = Alert("falling_behind", "House is falling behind", "It is cold.", priority=4, click_path="/health")
    ok = await alerts.send_ntfy(http, ntfy.url + "/", "my-topic", alert, "http://dash:8765/")
    assert ok is True
    (req,) = ntfy.requests
    assert req["path"] == "/my-topic"
    assert req["body"] == "It is cold."
    assert req["headers"]["Title"] == "House is falling behind"
    assert req["headers"]["Click"] == "http://dash:8765/health"
    assert req["headers"]["Priority"] == "4"
    assert req["headers"]["Tags"]


async def test_ntfy_without_topic_returns_false(http, ntfy):
    assert await alerts.send_ntfy(http, ntfy.url, "", Alert("x", "T", "m"), "http://x") is False
    assert ntfy.requests == []


async def test_ntfy_error_status_is_false(http, ntfy):
    ntfy.status = 503
    assert await alerts.send_ntfy(http, ntfy.url, "t", Alert("x", "T", "m"), "http://x") is False


# ---- context, job, registry -------------------------------------------------------------------------------------------
def test_rules_registered():
    assert {"falling_behind", "connection_down", "humidity"} <= set(alerts.RULES)
    assert alerts.RULES["falling_behind"].cooldown_s == 3 * 3600
    assert alerts.RULES["connection_down"].cooldown_s == 3600 and alerts.RULES["connection_down"].resolve_fn
    assert alerts.RULES["humidity"].cooldown_s == 24 * 3600


async def test_run_once_on_an_empty_database_is_quiet(conn, http, ntfy):
    config.set_setting(conn, "ntfy_topic", "t")
    config.set_setting(conn, "ntfy_server", ntfy.url)
    assert await alerts.run_once(conn, http, {"connected": False, "last_event_ts": None, "auth_failed": False}, NOW) == []
    assert ntfy.requests == []


def test_alerts_job_is_a_builtin_job():
    assert "alerts" in runner._builtin_jobs()


# ---- web ------------------------------------------------------------------------------------------------------------------
def make_client(tmp_path, http=None):
    path = tmp_path / "w.sqlite3"
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=http, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx, now=lambda: NOW), raise_server_exceptions=False), path


def test_api_alerts_empty_and_recent(tmp_path):
    c, path = make_client(tmp_path)
    j = c.get("/api/alerts").json()
    assert j == {"topic_set": False, "alerts": []}
    conn = db.connect(path)
    for i in range(60):
        conn.execute("INSERT INTO alert(kind, ts, message, sent, muted) VALUES ('humidity', ?, ?, ?, ?)", (T - 60 * i, f"m{i}", i % 2, 0))
    conn.execute("INSERT INTO alert(kind, ts, message, sent, muted) VALUES ('humidity', ?, 'muted one', 0, 1)", (T + 5,))
    conn.commit()
    conn.close()
    j = c.get("/api/alerts").json()
    assert len(j["alerts"]) == 50 and j["alerts"][0]["state"] == "muted" and j["alerts"][0]["ts"] == (T + 5) * 1000
    assert j["alerts"][1]["message"] == "m0" and j["alerts"][1]["state"] == "not_sent"


class PerCallHttp:
    """The web app runs in its own event loop, so it cannot share the test's aiohttp session."""

    def post(self, *args, **kwargs):
        outer = self

        class Ctx:
            async def __aenter__(self):
                self.session = aiohttp.ClientSession()
                self.resp = await self.session.post(*args, **kwargs)
                return self.resp

            async def __aexit__(self, *exc):
                self.resp.release()
                await self.session.close()

        return Ctx()


async def test_api_alerts_test_sends_via_ntfy(tmp_path, ntfy):
    c, path = make_client(tmp_path, PerCallHttp())
    conn = db.connect(path)
    r = await asyncio.to_thread(c.post, "/api/alerts/test")
    assert r.status_code == 200 and r.json()["sent"] is False and "No ntfy topic" in r.json()["message"]
    config.set_setting(conn, "ntfy_topic", "my-topic")
    config.set_setting(conn, "ntfy_server", ntfy.url)
    conn.close()
    r = await asyncio.to_thread(c.post, "/api/alerts/test")
    assert r.json()["sent"] is True and "my-topic" not in r.json()["message"] and "ntfy" in r.json()["message"]
    assert ntfy.requests[0]["path"] == "/my-topic" and ntfy.requests[0]["headers"]["Click"] == "http://localhost:8765/"
    shown = c.get("/api/alerts").json()
    assert shown["topic_set"] is True and shown["alerts"][0]["state"] == "sent"
    ntfy.status = 500
    r = await asyncio.to_thread(c.post, "/api/alerts/test")
    assert r.json()["sent"] is False and "did not accept" in r.json()["message"]


def test_settings_page_has_the_test_button(tmp_path):
    c, _ = make_client(tmp_path)
    page = c.get("/settings")
    assert page.status_code == 200 and "Send test alert" in page.text and 'id="alert-list"' in page.text


# ---- final fix wave ------------------------------------------------------------------------------------------
async def test_episode_recorded_with_no_topic_is_announced_once_a_topic_is_set(conn, http, ntfy, monkeypatch):
    only("falling_behind", monkeypatch)
    monkeypatch.setattr(alerts, "_warned_no_topic", False)
    frame = heating_frame([67.0, 66.5, 66.0, 65.8, 65.5])
    await evaluate(conn, make_ctx(conn, frame, settings={"ntfy_topic": ""}), http)
    assert [(r["sent"], r["muted"]) for r in rows(conn)] == [(0, 0)] and ntfy.requests == []
    later = NOW + timedelta(minutes=10)
    status = {"last_event_ts": int(later.timestamp())}
    cfg = {**CONFIGURED, "ntfy_server": ntfy.url}
    # still no topic: nothing more
    await evaluate(conn, make_ctx(conn, frame, settings={"ntfy_topic": ""}, now=later, status=status), http)
    assert len(rows(conn)) == 1
    # the owner saves a topic: the still-true condition is announced
    out = await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=later, status=status), http)
    assert [a.kind for a in out] == ["falling_behind"] and len(ntfy.requests) == 1
    assert [r["sent"] for r in rows(conn)] == [0, 1]
    # and is not repeated while it lasts
    assert await evaluate(conn, make_ctx(conn, frame, settings=cfg, now=later + timedelta(minutes=5), status=status), http) == []


async def test_run_once_computes_the_rules_in_a_worker_thread(tmp_path, http, ntfy, monkeypatch):
    import threading

    path = tmp_path / "t.sqlite3"
    conn = db.connect(path)
    config.set_setting(conn, "ntfy_topic", "t")
    config.set_setting(conn, "ntfy_server", ntfy.url)
    seen = []

    def spy(ctx):
        seen.append(threading.current_thread() is threading.main_thread())
        return [Alert("spy", "t", "m", priority=3)]

    monkeypatch.setattr(alerts, "RULES", {"spy": alerts.Rule("spy", spy, 3600, None)})
    out = await alerts.run_once(conn, http, {}, conn_factory=lambda: db.connect(path))
    assert [a.kind for a in out] == ["spy"] and seen == [False] and len(ntfy.requests) == 1
    conn.close()


@pytest.mark.parametrize("flag,expect", [("high", 1), ("low", 0)])
def test_unusual_day_pushes_only_days_that_ran_more_than_expected(conn, monkeypatch, flag, expect):
    from hvac.analysis import engine
    from hvac.analysis.stats import AnalysisResult

    morning = datetime(2027, 2, 19, 13, 0, tzinfo=timezone.utc)  # 08:00 in New York
    day = {"date": "2027-02-18", "flag": flag, "actual": 400.0, "expected": 300.0, "lo": 250.0, "hi": 350.0}
    result = AnalysisResult(kind="expected", ok=True, n=10, grade="B", values={}, details={"days": [day], "mode": "heat"})
    monkeypatch.setattr(engine, "latest", lambda c, kind: result)
    ctx = make_ctx(conn, state_rows([(int(morning.timestamp()) - 600, 68.0, 40.0, 1, 68.0, 0)]), now=morning)
    assert len(alerts.unusual_day(ctx)) == expect


def test_idle_power_is_worked_out_once_a_day_even_when_it_cannot_be_judged(conn, monkeypatch):
    from datetime import date
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from hvac import alerts

    calls = []
    monkeypatch.setattr(alerts, "_idle_figures", lambda *a: calls.append(1) or [])
    for _ in range(2):
        assert alerts._standby_rise(SimpleNamespace(conn=conn), ZoneInfo("UTC"), date(2026, 1, 5), False) is None
    assert len(calls) == 1


def test_falling_behind_suppressed_during_90m_setpoint_recovery_and_defrost_dip(conn):
    # 1. Setpoint rose from 62 to 68 sixty minutes ago, integer 1 F thermostat sitting at 65 F: suppressed!
    rows_rec = [
        (T - 70 * 60, 62.0, 40.0, 1, 62.0, 0),
        (T - 60 * 60, 63.0, 40.0, 1, 68.0, 1),
        (T - 45 * 60, 65.0, 40.0, 1, 68.0, 1),
        (T - 20 * 60, 65.0, 40.0, 1, 68.0, 1),
        (T - 5 * 60, 65.0, 40.0, 1, 68.0, 1),
    ]
    assert alerts.falling_behind(make_ctx(conn, state_rows(rows_rec))) == []

    # 2. Constant setpoint 70, brief V-shaped mid-window defrost dip (66.0 -> 64.8 -> 66.0): suppressed!
    dip = heating_frame([66.0, 66.0, 64.8, 65.8, 66.0], setpoint=70.0)
    assert alerts.falling_behind(make_ctx(conn, dip)) == []


def test_weather_stale_and_analysis_stale_rules(conn):
    # Without location, weather_stale stays quiet
    assert alerts.weather_stale(make_ctx(conn, state_rows([]))) == []

    # Location set and only an 8-hour-old weather row -> fires
    cfg = {"lat": "41.98", "lon": "-87.90"}
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, temp) VALUES (?, '1h', 'obs', 32.0)", (T - 8 * 3600,))
    got_wx = alerts.weather_stale(make_ctx(conn, state_rows([]), settings=cfg))
    assert len(got_wx) == 1 and got_wx[0].kind == "weather_stale"

    # Fresh obs within 6h -> clears
    with conn:
        conn.execute("INSERT INTO weather(ts, resolution, source, temp) VALUES (?, '1h', 'obs', 33.0)", (T - 3600,))
    assert alerts.weather_stale(make_ctx(conn, state_rows([]), settings=cfg)) == []

    # analysis_stale: < 3 days of samples -> quiet
    with conn:
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68.0)", (T - 2 * 86400,))
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68.0)", (T - 60,))
    assert alerts.analysis_stale(make_ctx(conn, state_rows([]))) == []

    # > 3 days of samples and last_analysis_run 48h ago -> fires
    with conn:
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68.0)", (T - 5 * 86400,))
    config.set_setting(conn, "last_analysis_run", f'{{"at": {T - 48 * 3600}}}')
    got_an = alerts.analysis_stale(make_ctx(conn, state_rows([])))
    assert len(got_an) == 1 and got_an[0].kind == "analysis_stale"

    # Fresh last_analysis_run 2h ago -> clears
    config.set_setting(conn, "last_analysis_run", f'{{"at": {T - 2 * 3600}}}')
    assert alerts.analysis_stale(make_ctx(conn, state_rows([]))) == []


async def test_heartbeat_ping_and_secondary_system_alerts(tmp_path, monkeypatch, http, ntfy):
    from hvac import systems

    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    main_conn = db.connect(tmp_path / "hvac.sqlite3")
    pings = []

    async def hb_handler(request):
        pings.append(request.path)
        return web.Response(status=200, text="ok")

    hb_app = web.Application()
    hb_app.router.add_get("/ping", hb_handler)
    hb_srv = TestServer(hb_app)
    await hb_srv.start_server()
    try:
        hb_url = f"http://127.0.0.1:{hb_srv.port}/ping"
        config.set_setting(main_conn, "heartbeat_url", hb_url)
        assert await alerts.maybe_ping_heartbeat(main_conn, http) is True
        assert len(pings) == 1

        # Suppressed when connection_down or weather_stale is active
        alerts._set_active(main_conn, "weather_stale", True)
        assert await alerts.maybe_ping_heartbeat(main_conn, http) is False
        assert len(pings) == 1
        alerts._set_active(main_conn, "weather_stale", False)

        # Secondary system alert check
        config.set_setting(main_conn, "ntfy_server", ntfy.url)
        config.set_setting(main_conn, "ntfy_topic", "sec-topic")
        sys2 = systems.add(main_conn, "Upstairs", "smarthvac", device_mac="AABBCCDDEE11")
        other = systems.open_system(main_conn, sys2["id"])
        with other:
            other.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?, 'live', '{}')", (T - 3600,))
        other.close()
        ctx_stub = runner.AppContext(conn_factory=lambda: db.connect(tmp_path / "hvac.sqlite3"), http=http, collector=None, stop=asyncio.Event())
        ctx_stub.system_statuses = {sys2["id"]: {"last_event_ts": T - 3600}}
        announced = await alerts.check_secondary_systems(main_conn, http, ctx=ctx_stub, now=NOW)
        assert any(a.kind == "connection_down" and "Upstairs:" in a.title for a in announced)
    finally:
        main_conn.close()
        await hb_srv.close()
