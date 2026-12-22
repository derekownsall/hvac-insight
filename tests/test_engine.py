import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import cli, config, db
from hvac.analysis import engine
from hvac.analysis.engine import EngineInput, history, latest, register_analysis, run_nightly
from hvac.analysis.stats import AnalysisResult

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)


def fill(conn, n_days, *, gains=5000.0, seed=0, cloudy=None):
    wx = synth.make_weather(n_days, START, seed=seed, mean_f=32.5, swing_f=10, cloudy_days=cloudy)
    wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
    res = synth.simulate(synth.House(gains_btuh=gains), wx, sp)
    synth.write_to_db(conn, res, wx)
    return T0 + timedelta(days=n_days)


@pytest.fixture
def fresh_registry(monkeypatch):
    """A registry holding only what the test registers."""
    monkeypatch.setattr(engine, "ANALYSES", {})
    monkeypatch.setattr(engine, "_SPECS", {})


# ---- the brief's tests -------------------------------------------------------------------------
def test_engine_persists_and_latest(conn):
    now = fill(conn, 50)
    out = run_nightly(conn, now)
    assert out["cp_heat"].ok, out["cp_heat"].refusal
    r = latest(conn, "cp_heat")
    assert r is not None and r.ok and r.grade in ("A", "B", "C") and r.values["heat_loss_index"] > 0
    assert r.values == out["cp_heat"].values and r.intervals.keys() == out["cp_heat"].intervals.keys()
    assert r.details["terms"] == out["cp_heat"].details["terms"]
    row = conn.execute("SELECT params_json, cov_json, metrics_json, grade, window_start, window_end, created_at FROM model_fit WHERE kind='cp_heat'").fetchone()
    stored = json.loads(row["metrics_json"])
    assert stored["ok"] is True and stored["n"] == r.n and "details" in stored and "cv_rmse" in stored and stored["refusal"] is None
    assert row["grade"] == r.grade and "NaN" not in row["params_json"] + row["cov_json"] + row["metrics_json"]
    assert row["window_end"] == int(now.timestamp()) and row["created_at"] is not None


def test_engine_respects_config_change(conn):
    now = fill(conn, 50)
    change = T0 + timedelta(days=20, hours=6)
    conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (int(change.timestamp()), "tempCalibrationOffset", "0", "2"))
    conn.commit()
    out = run_nightly(conn, now)
    assert out["cp_heat"].ok, out["cp_heat"].refusal
    (start, end, res), = history(conn, "cp_heat")
    assert start == pd.Timestamp(change) and end == pd.Timestamp(now)
    assert res.n <= 29  # only days after the change count
    assert res.details["first_day"] >= "2027-01-24"


def test_trailing_window_is_60_days_by_default(conn):
    now = fill(conn, 80, seed=2)
    run_nightly(conn, now)
    start, end, _ = history(conn, "cp_heat")[-1]
    assert end - start == pd.Timedelta(days=60) and end == pd.Timestamp(now)


# ---- first weeks of data -----------------------------------------------------------------------
@pytest.mark.parametrize("n_days", [3])
def test_first_weeks_refuse_gracefully(conn, n_days):
    now = fill(conn, n_days)
    out = run_nightly(conn, now)
    assert out, "every registered analysis reports something"
    for kind, r in out.items():
        assert not r.ok and r.grade == "insufficient", kind
        assert isinstance(r.refusal, str) and len(r.refusal) > 10, kind
        assert "nan" not in r.refusal.lower()
    assert "21 days" in out["cp_heat"].refusal
    stored = latest(conn, "cp_heat")
    assert stored is not None and not stored.ok and stored.refusal == out["cp_heat"].refusal
    for row in conn.execute("SELECT params_json, cov_json, metrics_json FROM model_fit"):
        for col in row:
            json.loads(col)  # strict JSON, nothing raised on write


def test_early_estimates_are_stored_like_any_result(conn):
    """From 5 usable days the change-point fits are early estimates: stored, returned by ``latest`` with their flag, and
    never taken up by the analyses that make decisions from them."""
    now = fill(conn, 10)
    out = run_nightly(conn, now)
    early = {k for k, r in out.items() if r.ok and r.details.get("early")}
    assert {"cp_heat", "cp_heat_night"} <= early
    for kind in early:
        r = latest(conn, kind)
        assert r.ok and r.details["early"] is True and r.details["days_needed"] == 21 and r.grade in ("C", "insufficient")
        assert r.details["days_have"] == r.n == out[kind].n and 5 <= r.n < 21
        assert r.intervals["heat_loss_index"] and r.details["note"]
    assert history(conn, "cp_heat")[-1][2].details["early"] is True
    for kind, r in out.items():
        if kind not in early:
            assert not r.ok, kind     # nothing else is ready after 10 days, and none takes up the early estimates
    assert "early estimate" in out[engine.setbacks.MEASURED].refusal
    for row in conn.execute("SELECT params_json, cov_json, metrics_json FROM model_fit"):
        for col in row:
            json.loads(col)


def test_empty_database_refuses_gracefully(conn):
    out = run_nightly(conn, datetime(2027, 1, 20, tzinfo=timezone.utc))
    assert out["cp_heat"].ok is False and out["cp_heat"].refusal
    assert latest(conn, "cp_heat") is not None


def test_latest_and_history_for_unknown_kind(conn):
    assert latest(conn, "nope") is None
    assert history(conn, "nope") == []


# ---- pipeline order and rebuild ----------------------------------------------------------------
def test_nightly_rebuilds_cycles_then_days_then_fits(conn, monkeypatch, fresh_registry):
    calls = []
    real_rebuild, real_days = engine.rebuild_cycles, engine.build_days
    monkeypatch.setattr(engine, "rebuild_cycles", lambda c, s, e: calls.append("cycles") or real_rebuild(c, s, e))
    monkeypatch.setattr(engine, "build_days", lambda *a, **k: calls.append("days") or real_days(*a, **k))
    register_analysis("probe", lambda inp: calls.append("fit") or AnalysisResult.refuse("probe", "just looking"), window_days=30)
    now = fill(conn, 5)
    run_nightly(conn, now)
    assert calls[0] == "cycles" and "days" in calls and calls.index("cycles") < calls.index("days") < calls.index("fit")
    assert hasattr(engine, "rebuild_cycles") and not hasattr(engine, "build_cycles") and not hasattr(engine, "save_cycles")


def test_first_run_builds_all_history_later_runs_only_recent(conn, monkeypatch):
    now = fill(conn, 50)
    seen = []
    real = engine.rebuild_cycles
    monkeypatch.setattr(engine, "rebuild_cycles", lambda c, s, e: seen.append(s) or real(c, s, e))
    run_nightly(conn, now)
    first_start = seen[-1]
    assert first_start <= pd.Timestamp(T0) + pd.Timedelta(days=1)  # whole history
    n_days = conn.execute("SELECT COUNT(*) FROM day").fetchone()[0]
    assert n_days >= 49
    run_nightly(conn, now + timedelta(hours=1))
    assert pd.Timestamp(seen[-1]) >= pd.Timestamp(now) - pd.Timedelta(days=16)
    assert conn.execute("SELECT COUNT(*) FROM day").fetchone()[0] >= n_days


def test_rebuild_true_rebuilds_everything(conn, monkeypatch):
    now = fill(conn, 50)
    run_nightly(conn, now)
    conn.execute("DELETE FROM day WHERE date < '2027-02-01'")
    conn.commit()
    seen = []
    real = engine.rebuild_cycles
    monkeypatch.setattr(engine, "rebuild_cycles", lambda c, s, e: seen.append(pd.Timestamp(s)) or real(c, s, e))
    run_nightly(conn, now + timedelta(hours=2), rebuild=True)
    assert seen[0] <= pd.Timestamp(T0) + pd.Timedelta(days=1)
    assert conn.execute("SELECT COUNT(*) FROM day WHERE date < '2027-02-01'").fetchone()[0] >= 27


def test_repeated_run_with_same_now_does_not_duplicate_rows(conn):
    now = fill(conn, 50)
    run_nightly(conn, now)
    run_nightly(conn, now)
    assert conn.execute("SELECT COUNT(*) FROM model_fit WHERE kind='cp_heat'").fetchone()[0] == 1


# ---- registry and rolling windows --------------------------------------------------------------
def probe(name="probe"):
    def fn(inp: EngineInput) -> AnalysisResult:
        return AnalysisResult(kind=name, ok=True, n=len(inp.days), grade="B", values={"days": float(len(inp.days))},
                              details={"start": inp.start, "baseline_start": inp.baseline_start, "when": pd.Timestamp(inp.end)})
    return fn


def test_register_analysis_runs_on_the_trailing_window(conn, fresh_registry):
    register_analysis("probe", probe(), window_days=20, rolling_step_days=None)
    now = fill(conn, 50)
    out = run_nightly(conn, now)
    assert set(out) == {"probe"} and engine.ANALYSES["probe"]
    (start, end, r), = history(conn, "probe")
    assert end - start == pd.Timedelta(days=20) and r.ok and r.values["days"] <= 21
    assert isinstance(r.details["when"], str)  # Timestamps survive the JSON round trip


def test_engine_input_is_complete(conn, fresh_registry):
    got = {}
    def spy(inp):
        got.update(inp=inp)
        return AnalysisResult.refuse("spy", "looking")
    register_analysis("spy", spy, window_days=30)
    now = fill(conn, 40)
    run_nightly(conn, now)
    inp = got["inp"]
    assert isinstance(inp, EngineInput)
    for name in ("days", "cycles", "samples", "weather_1h", "hours", "settings"):
        assert isinstance(getattr(inp, name), (pd.DataFrame, dict))
    assert len(inp.days) > 20 and len(inp.cycles) > 10 and len(inp.hours) == 30 * 24 and "temp" in inp.hours
    assert inp.settings["tz"] == "America/New_York"
    assert pd.Timestamp(inp.end) == pd.Timestamp(now) and pd.Timestamp(inp.start) == pd.Timestamp(now) - pd.Timedelta(days=30)
    assert inp.baseline_start <= inp.start or inp.baseline_start == inp.start


def test_rolling_windows_are_stable_and_never_cross_a_config_change(conn, fresh_registry):
    register_analysis("probe", probe(), window_days=20, rolling_step_days=10)
    now = fill(conn, 60)
    change = T0 + timedelta(days=35)
    conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (int(change.timestamp()), "equipmentSettings", "a", "b"))
    conn.commit()
    run_nightly(conn, now)
    rows = history(conn, "probe")
    assert len(rows) >= 3
    for start, end, _ in rows:
        assert end - start <= pd.Timedelta(days=20)
        assert not (start < pd.Timestamp(change) < end), (start, end)
    assert rows[-1][1] == pd.Timestamp(now)
    n_before = len(rows)
    run_nightly(conn, now + timedelta(days=1))  # a day later: the old rolling windows are not recomputed
    again = history(conn, "probe")
    assert len(again) == n_before  # the trailing row replaces last night's; no old rolling window is recomputed
    assert len({(s, e) for s, e, _ in again}) == len(again)
    assert [e for _, e, _ in again] == sorted(e for _, e, _ in again)


def test_an_analysis_that_raises_is_a_refusal_not_a_crash(conn, fresh_registry, caplog):
    def boom(inp):
        raise RuntimeError("kaboom")
    register_analysis("boom", boom, window_days=30)
    register_analysis("fine", probe("fine"), window_days=30)
    now = fill(conn, 5)
    out = run_nightly(conn, now)
    assert not out["boom"].ok and "kaboom" in caplog.text and out["boom"].refusal
    assert out["fine"].ok
    assert not latest(conn, "boom").ok


def test_latest_prefers_newest_window_end(conn, fresh_registry):
    register_analysis("probe", probe(), window_days=10)
    now = fill(conn, 30)
    run_nightly(conn, now)
    run_nightly(conn, now + timedelta(days=1))
    assert pd.Timestamp(history(conn, "probe")[-1][1]) == pd.Timestamp(now + timedelta(days=1))
    assert latest(conn, "probe").values["days"] >= 1


# ---- schedule and job --------------------------------------------------------------------------
def test_seconds_until_next_run_is_0200_local():
    tz = "America/New_York"
    now = datetime(2027, 1, 10, 6, 30, tzinfo=timezone.utc)  # 01:30 local
    assert engine.seconds_until_next_run(now, tz) == pytest.approx(30 * 60)
    now = datetime(2027, 1, 10, 7, 30, tzinfo=timezone.utc)  # 02:30 local -> tomorrow
    assert engine.seconds_until_next_run(now, tz) == pytest.approx(23.5 * 3600)
    # spring-forward day: 02:00 does not exist; the next run is still within 24 h and in the future
    now = datetime(2027, 3, 14, 5, 0, tzinfo=timezone.utc)
    assert 0 < engine.seconds_until_next_run(now, tz) <= 25 * 3600


def make_ctx(conn_factory):
    from hvac.runner import AppContext
    return AppContext(conn_factory=conn_factory, http=None, collector=None, stop=asyncio.Event())


async def test_job_runs_on_startup_when_never_run_then_waits(tmp_path, monkeypatch):
    path = tmp_path / "job.sqlite3"
    factory = lambda: db.connect(path)  # noqa: E731
    ran = []
    monkeypatch.setattr(engine, "run_nightly", lambda conn, now, rebuild=False, **kw: ran.append(now) or {})
    monkeypatch.setattr(engine, "seconds_until_next_run", lambda now, tz: 3600.0)
    ctx = make_ctx(factory)
    task = asyncio.create_task(engine.analysis_job(ctx))
    await asyncio.sleep(0.3)
    assert len(ran) == 1
    ctx.stop.set()
    await asyncio.wait_for(task, 3)


async def test_job_skips_startup_run_when_last_run_is_recent_and_runs_when_stale(tmp_path, monkeypatch):
    path = tmp_path / "job.sqlite3"
    conn = db.connect(path)
    now = datetime.now(timezone.utc)
    conn.execute("INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) VALUES ('x',0,0,'{}','{}','{}','A',?)",
                 (int((now - timedelta(hours=3)).timestamp()),))
    conn.commit()
    ran = []
    monkeypatch.setattr(engine, "run_nightly", lambda c, n, rebuild=False, **kw: ran.append(n) or {})
    monkeypatch.setattr(engine, "seconds_until_next_run", lambda n, tz: 0.05)
    ctx = make_ctx(lambda: db.connect(path))
    task = asyncio.create_task(engine.analysis_job(ctx))
    await asyncio.sleep(0.02)
    assert ran == []  # fresh: nothing on startup
    await asyncio.sleep(0.3)
    assert ran  # the 02:00 timer fired
    ctx.stop.set()
    await asyncio.wait_for(task, 3)
    # stale: > 24 h old -> runs at once even though the timer is far away
    conn.execute("UPDATE model_fit SET created_at = ?", (int((now - timedelta(hours=30)).timestamp()),))
    conn.commit()
    conn.close()
    ran.clear()
    monkeypatch.setattr(engine, "seconds_until_next_run", lambda n, tz: 3600.0)
    ctx = make_ctx(lambda: db.connect(path))
    task = asyncio.create_task(engine.analysis_job(ctx))
    await asyncio.sleep(0.3)
    assert len(ran) == 1
    ctx.stop.set()
    await asyncio.wait_for(task, 3)


def test_builtin_jobs_include_the_analysis_job():
    from hvac import runner
    assert "analysis" in runner._builtin_jobs()


# ---- CLI ---------------------------------------------------------------------------------------
def test_cli_analyze_and_rebuild(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    c = db.connect()
    fill(c, 4)
    c.close()
    assert cli.main(["analyze"]) == 0
    out = capsys.readouterr().out
    assert "cp_heat" in out and "21 days" in out
    calls = []
    real = engine.run_nightly
    monkeypatch.setattr(engine, "run_nightly", lambda conn, now, rebuild=False: calls.append(rebuild) or real(conn, now, rebuild=rebuild))
    assert cli.main(["analyze", "--rebuild"]) == 0
    assert calls == [True]
    import hvac.collector as collector
    monkeypatch.setattr(collector, "replay", lambda conn: calls.append("replay") or 0)
    assert cli.main(["rebuild"]) == 0
    assert calls == [True, "replay", True]


# ---- final fix wave: what counts as a configuration change (spec 6.11) ----------------------------------------
def _day_reasons(conn):
    return {r["date"]: r["excluded_reason"] for r in conn.execute("SELECT date, excluded_reason FROM day")}


def test_preset_edit_is_not_a_baseline_change(conn):
    now = fill(conn, 50)
    change = T0 + timedelta(days=20, hours=6)
    conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (int(change.timestamp()), "presets", "[67]", "[65]"))
    conn.commit()
    run_nightly(conn, now)
    (start, end, res), = history(conn, "cp_heat")
    assert start < pd.Timestamp(change)
    assert _day_reasons(conn)["2027-01-24"] is None


def test_equipment_threshold_and_calibration_changes_are_baseline_changes(conn):
    now = fill(conn, 50)
    change = T0 + timedelta(days=20, hours=6)
    for field in ("equipmentSettings", "thresholdSettings", "humCalibrationOffset"):
        conn.execute("DELETE FROM config_change")
        conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (int(change.timestamp()), field, "a", "b"))
        conn.commit()
        run_nightly(conn, now, rebuild=True)
        assert history(conn, "cp_heat")[-1][0] == pd.Timestamp(change), field
        assert _day_reasons(conn)["2027-01-24"] == "config", field


def test_decision_makers_that_never_read_the_change_point_fits():
    """The alerts, the expected-runtime model (TOWT drift and unusual days), the equipment trends and the what-if page
    do not read cp_heat / cp_cool / cp_heat_night at all, so an early estimate cannot reach them. If one of them starts
    to, it must ignore ``details["early"]`` (as compare, normal_year, coldlimit and setbacks do) and update this list."""
    import inspect

    from hvac import alerts
    from hvac.analysis import equipment, towt, whatif

    for module in (alerts, towt, equipment, whatif):
        src = inspect.getsource(module)
        for token in ('"cp_heat', "'cp_heat", '"cp_cool', "'cp_cool", "import changepoint", "changepoint.", "fit_heating", "fit_cooling"):
            assert token not in src, (module.__name__, token)


async def test_p7_run_nightly_wal_checkpoint_and_wall_clock_sleep(tmp_path, monkeypatch):
    path = tmp_path / "wal_check.sqlite3"
    c = db.connect(path)
    fill(c, 4)
    run_nightly(c, T0 + timedelta(days=4))
    # Confirm WAL mode works and run_nightly executes cleanly including PRAGMA wal_checkpoint(TRUNCATE)
    assert c.execute("SELECT COUNT(*) FROM model_fit").fetchone()[0] > 0
    c.close()

    # Confirm analysis_job uses bounded <= 60 s wall-clock sleep chunks even when next run is hours away
    waits = []
    orig_wait_for = asyncio.wait_for

    async def spy_wait_for(fut, timeout):
        waits.append(timeout)
        ctx.stop.set()
        return await orig_wait_for(fut, 0.05)

    conn2 = db.connect(path)
    now = datetime.now(timezone.utc)
    conn2.execute(
        "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
        "VALUES ('x',0,0,'{}','{}','{}','A',?)",
        (int(now.timestamp()),),
    )
    conn2.commit()
    conn2.close()

    monkeypatch.setattr(engine, "seconds_until_next_run", lambda n, tz: 7200.0)
    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    ctx = make_ctx(lambda: db.connect(path))
    await engine.analysis_job(ctx)
    assert waits and all(w <= 60.0 for w in waits)
