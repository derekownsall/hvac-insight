"""Final fix wave, fixer F1: the data pipeline (engine storage, tags, exclusions, build_days speed, rolling windows)."""
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from hvac.analysis import frames
from hvac.analysis.daily import build_days
from hvac.analysis.cycles import build_cycles
from test_cycles_daily import NO_GAPS, T, empty_weather, samples_from, sec


def _random_cycles_and_gaps(n_days, per_day, n_gaps, seed=0):
    rng = np.random.default_rng(seed)
    t0 = T(2026, 1, 1)
    span = n_days * 86400
    starts = np.sort(rng.uniform(0, span - 3600, n_days * per_day))
    lens = rng.uniform(300, 2400, len(starts))
    ends = np.minimum(starts + lens, np.r_[starts[1:], span] - 60)
    mode = np.where(rng.random(len(starts)) < 0.7, "heat", "cool")
    cyc = pd.DataFrame({
        "start": pd.to_datetime(sec(t0) + starts, unit="s", utc=True),
        "end": pd.to_datetime(sec(t0) + ends, unit="s", utc=True),
        "mode": mode, "complete": True,
    })
    gstart = np.sort(rng.uniform(0, span - 7200, n_gaps))
    gaps = pd.DataFrame({
        "start": pd.to_datetime(sec(t0) + gstart, unit="s", utc=True),
        "end": pd.to_datetime(sec(t0) + gstart + rng.uniform(600, 7000, n_gaps), unit="s", utc=True),
        "cause": "outage",
    })
    s = samples_from([(t0, 0, None)], known_until=t0 + pd.Timedelta(seconds=span))
    return s, cyc, gaps


def _reference_runtime(s, cyc, gaps, tz):
    """The old O(days x cycles x gaps) attribution, as the oracle."""
    from hvac.analysis.cycles import known_until_secs
    from hvac.analysis.daily import _gap_before
    from hvac.analysis.frames import local_day_bounds, merged_gaps, secs

    ku, first = known_until_secs(s), float(secs(s.index)[0])
    gs, ge = merged_gaps(gaps, horizon=ku)
    days = pd.date_range(pd.Timestamp(first, unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize(),
                         pd.Timestamp(ku - 1, unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize(), freq="D")
    b = [local_day_bounds(d, tz) for d in days]
    a, e = np.array([x.timestamp() for x, _ in b]), np.array([y.timestamp() for _, y in b])
    cs = np.maximum(secs(pd.DatetimeIndex(cyc["start"])), first)
    ce = secs(pd.DatetimeIndex(cyc["end"]))
    out = {}
    for mode in ("heat", "cool"):
        sel = (cyc["mode"] == mode).to_numpy()
        mins = []
        for k in range(len(days)):
            lo, hi = np.maximum(cs[sel], a[k]), np.minimum(ce[sel], e[k])
            hi = np.maximum(hi, lo)
            mins.append(((hi - lo) - (_gap_before(hi, gs, ge) - _gap_before(lo, gs, ge))).sum() / 60)
        out[mode] = np.array(mins)
    return out


def test_build_days_runtime_matches_the_brute_force_oracle():
    s, cyc, gaps = _random_cycles_and_gaps(40, 10, 25, seed=3)
    days = build_days(s, cyc, gaps, empty_weather(), pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)}),
                      pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")}), "America/New_York")
    ref = _reference_runtime(s, cyc, gaps, "America/New_York")
    assert days["runtime_heat_min"].to_numpy() == pytest.approx(ref["heat"])
    assert days["runtime_cool_min"].to_numpy() == pytest.approx(ref["cool"])
    assert days["runtime_heat_min"].sum() > 0 and days["runtime_cool_min"].sum() > 0


def test_build_days_is_fast_on_more_than_a_year_with_many_gaps():
    s, cyc, gaps = _random_cycles_and_gaps(400, 40, 600, seed=5)  # 16 000 cycles, 600 gaps, 400 days
    tags = pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)})
    cfg = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")})
    t = time.perf_counter()
    days = build_days(s, cyc, gaps, empty_weather(), tags, cfg, "America/New_York")
    elapsed = time.perf_counter() - t
    assert len(days) >= 400
    assert elapsed < 10, f"build_days took {elapsed:.1f} s"  # the old loop needed minutes for this size


# ---- engine storage, tags, failures -------------------------------------------------------------------------------
import asyncio  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from hvac import db, runner  # noqa: E402
from hvac.analysis import engine  # noqa: E402
from hvac.analysis.engine import EngineInput, history, latest, register_analysis, run_nightly  # noqa: E402
from hvac.analysis.stats import AnalysisResult  # noqa: E402
from hvac.web import app as webapp  # noqa: E402
from test_engine import T0, fill  # noqa: E402


@pytest.fixture
def fresh_registry(monkeypatch):
    monkeypatch.setattr(engine, "ANALYSES", {})
    monkeypatch.setattr(engine, "_SPECS", {})


def counter(name, calls):
    def fn(inp: EngineInput) -> AnalysisResult:
        calls.append((name, pd.Timestamp(inp.start), pd.Timestamp(inp.end)))
        return AnalysisResult(kind=name, ok=True, n=len(inp.days), grade="B", values={"days": float(len(inp.days))})
    return fn


def web_client(path, now):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx, now=lambda: now), raise_server_exceptions=False)


@pytest.fixture(scope="module")
def tagged_db(tmp_path_factory):
    """70 synthetic days with days and cycles built (no analyses registered)."""
    path = tmp_path_factory.mktemp("f1") / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        now = fill(conn, 70)
        saved = (dict(engine.ANALYSES), dict(engine._SPECS))
        engine.ANALYSES.clear(), engine._SPECS.clear()
        try:
            run_nightly(conn, now)
        finally:
            engine.ANALYSES.update(saved[0]), engine._SPECS.update(saved[1])
    finally:
        conn.close()
    return path, now


def _reason(conn, date):
    return conn.execute("SELECT excluded_reason FROM day WHERE date = ?", (date,)).fetchone()[0]


def test_tag_endpoints_change_excluded_reason_at_once_and_mark_windows_stale(tagged_db, tmp_path):
    import shutil

    src, now = tagged_db
    path = tmp_path / "hvac.sqlite3"
    shutil.copy(src, path)
    c = web_client(path, now)
    conn = db.connect(path)
    day = "2027-01-25"  # 36 days before the end: far outside the 14 days a nightly run rebuilds
    assert _reason(conn, day) is None
    assert c.post("/api/tags", json={"date": day, "tag": "guests"}).status_code == 201
    assert _reason(conn, day) == "tag:guests"
    assert config_value(conn, engine.DIRTY_KEY) == day
    # a suggestion that the owner accepts, then dismisses
    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES ('2027-01-20','cooking','',1,NULL)")
    conn.commit()
    assert _reason(conn, "2027-01-20") is None
    assert c.post("/api/tags/2027-01-20/cooking/accept").status_code == 200
    assert _reason(conn, "2027-01-20") == "tag:cooking"
    assert engine._dirty_from(conn) == "2027-01-20"  # the earliest changed day
    assert engine._dirty_dates(conn) == ["2027-01-20", "2027-01-25"]  # both changed days stay marked
    assert c.post("/api/tags/2027-01-20/cooking/dismiss").status_code == 200
    assert _reason(conn, "2027-01-20") is None
    assert c.delete(f"/api/tags/{day}/guests").status_code == 200
    assert _reason(conn, day) is None
    conn.close()


def config_value(conn, key):
    row = conn.execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
    return None if row is None else row[0]


def test_coverage_beats_tag_beats_config_in_refresh_exclusion(conn):
    from hvac.analysis.daily import exclusion_reason, refresh_exclusion

    assert exclusion_reason(100.0, None, False) is None
    assert exclusion_reason(100.0, None, True) == "config"
    assert exclusion_reason(100.0, "guests", True) == "tag:guests"
    assert exclusion_reason(80.0, "guests", True) == "coverage"
    assert refresh_exclusion(conn, "2027-01-01") is False  # no such day: nothing to do


def test_dirty_mark_recomputes_only_the_rolling_windows_that_contain_the_day(conn, fresh_registry):
    calls = []
    register_analysis("probe", counter("probe", calls), window_days=20, rolling_step_days=10)
    now = fill(conn, 70)
    run_nightly(conn, now)
    rolling = [(s, e) for s, e, _ in history(conn, "probe", rolling_only=True)]
    assert len(rolling) >= 4
    calls.clear()
    run_nightly(conn, now)
    assert [c for c in calls if c[2] != pd.Timestamp(now)] == []  # nothing stale: rolling windows are kept as they are
    victim = rolling[2]
    day = (victim[0] + pd.Timedelta(days=3)).tz_convert("America/New_York").date().isoformat()
    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,0,1)", (day, "guests", ""))
    conn.commit()
    engine.day_changed(conn, day)
    calls.clear()
    run_nightly(conn, now)
    redone = {(c[1], c[2]) for c in calls if c[2] != pd.Timestamp(now)}
    day_a = pd.Timestamp(day, tz="America/New_York")
    expected = {w for w in rolling if w[0] <= day_a + pd.Timedelta(days=1) and w[1] > day_a}
    assert victim in redone and redone == expected and len(redone) < len(rolling)
    assert config_value(conn, engine.DIRTY_KEY) is None  # cleared
    calls.clear()
    run_nightly(conn, now)
    assert [c for c in calls if c[2] != pd.Timestamp(now)] == []


def test_history_rolling_only_and_trailing_rows_are_replaced(conn, fresh_registry):
    calls = []
    register_analysis("probe", counter("probe", calls), window_days=20, rolling_step_days=10)
    now = fill(conn, 70)
    for k in range(4):
        run_nightly(conn, now + timedelta(days=k))
    everything = history(conn, "probe")
    rolling = history(conn, "probe", rolling_only=True)
    trailing = [r for r in everything if r not in rolling]
    assert len(trailing) == 1 and trailing[0][1] == pd.Timestamp(now + timedelta(days=3))  # one trailing row, not four
    assert len(rolling) == len(everything) - 1 and all(w[1] <= trailing[0][1] for w in rolling)
    ends = [w[1] for w in rolling]
    assert ends == sorted(ends) and len(set(ends)) == len(ends)
    assert latest(conn, "probe").values == trailing[0][2].values
    n = conn.execute("SELECT COUNT(*) FROM model_fit").fetchone()[0]
    run_nightly(conn, now + timedelta(days=4))
    assert conn.execute("SELECT COUNT(*) FROM model_fit").fetchone()[0] <= n + 1  # at most one new rolling window


def test_a_failing_refresh_does_not_stop_the_nightly_run(conn, fresh_registry, monkeypatch, caplog):
    calls = []
    register_analysis("probe", counter("probe", calls), window_days=20)
    now = fill(conn, 40)

    def boom(*a, **k):
        raise RuntimeError("bad row")

    monkeypatch.setattr(engine, "build_days", boom)
    out = run_nightly(conn, now)
    assert out["probe"].ok and calls
    info = engine.last_run(conn)
    assert "bad row" in info["error"]
    assert "bad row" in caplog.text


def test_a_failing_input_is_a_refusal_for_each_kind_that_uses_it(conn, fresh_registry, monkeypatch):
    calls = []
    register_analysis("one", counter("one", calls), window_days=20)
    register_analysis("two", counter("two", calls), window_days=20)
    now = fill(conn, 40)

    def boom(*a, **k):
        raise ValueError("weird frame")

    monkeypatch.setattr(engine, "_make_input", boom)
    out = run_nightly(conn, now)
    assert not out["one"].ok and not out["two"].ok and "could not be prepared" in out["one"].refusal
    assert latest(conn, "one").refusal == out["one"].refusal and calls == []
    assert engine.last_run(conn)["input_errors"] == ["one", "two"]


def test_health_reports_analysis_trouble(tagged_db, tmp_path, monkeypatch):
    import shutil

    src, now = tagged_db
    path = tmp_path / "hvac.sqlite3"
    shutil.copy(src, path)
    conn = db.connect(path)
    engine._record_run(conn, {"at": 1_800_000_000, "error": "could not rebuild the daily tables (X)", "input_errors": ["rc_heat"]})
    engine.day_changed(conn, "2027-01-25")
    conn.close()
    j = web_client(path, now).get("/api/health").json()["analysis"]
    assert any("daily tables" in p for p in j["problems"]) and any("rc_heat" in p for p in j["problems"])
    assert j["pending_recompute_from"] == "2027-01-25" and j["last_run"] == 1_800_000_000_000


def test_rolling_windows_are_whole_local_days_across_a_dst_change(conn, fresh_registry):
    seen = []

    def fn(inp):
        seen.append((pd.Timestamp(inp.start), pd.Timestamp(inp.end), len(inp.days), list(inp.days.index)))
        return AnalysisResult(kind="probe", ok=True, n=len(inp.days), grade="B", values={})

    register_analysis("probe", fn, window_days=20, rolling_step_days=10)
    now = fill(conn, 90)  # 2027-01-04 .. 2027-04-04, DST starts 2027-03-14
    run_nightly(conn, now)
    rolling = history(conn, "probe", rolling_only=True)
    assert len(rolling) >= 6
    first_sample = pd.Timestamp(conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0], unit="s", tz="UTC")
    for ws, we, _ in rolling:
        for t in (we, ws) if ws > first_sample else (we,):  # the first window starts at the first sample, not at midnight
            t = t.tz_convert("America/New_York")
            assert (t.hour, t.minute) == (0, 0), (ws, we)  # never drifts to 23:00 or 01:00 after the clock change
    # the window holds exactly its own days: 20 (19 or 21 hours/ 23-25 h days included), not one more
    rolling_keys = {(ws, we) for ws, we, _ in rolling}
    for ws, we, n, idx in seen:
        if (ws, we) in rolling_keys:
            assert n <= 20 and idx[-1] < we.tz_convert("America/New_York").tz_localize(None).normalize()


def test_load_days_excludes_the_day_that_starts_at_the_window_end(conn):
    from hvac.analysis.frames import load_days

    for d in ("2027-02-01", "2027-02-02", "2027-02-03"):
        conn.execute("INSERT INTO day(date, data_json, coverage_pct, excluded_reason) VALUES (?, '{}', 100, NULL)", (d,))
    conn.commit()
    ny = "America/New_York"
    start, end = pd.Timestamp("2027-02-01", tz=ny), pd.Timestamp("2027-02-03", tz=ny)
    assert [d.date().isoformat() for d in load_days(conn, start, end).index] == ["2027-02-01", "2027-02-02"]
    # a window that ends in the middle of a day still includes that day
    assert len(load_days(conn, start, end + pd.Timedelta(hours=5))) == 3


def test_nightly_run_stops_between_analyses_when_asked(conn, fresh_registry):
    calls = []
    for name in ("a", "b", "c"):
        register_analysis(name, counter(name, calls), window_days=20)
    now = fill(conn, 40)
    stop = {"now": False}

    def should_stop():
        return stop["now"]

    def after_first(*_):
        stop["now"] = True

    engine.ANALYSES["a"] = lambda inp: (after_first(), counter("a", calls)(inp))[1]
    out = run_nightly(conn, now, should_stop=should_stop)
    assert set(out) == {"a"} and [c[0] for c in calls] == ["a"]


def test_daily_extremes_are_the_stored_readings_not_smoothed_hourly_averages():
    from test_cycles_daily import constant_weather

    day = T(2027, 1, 4)
    s = samples_from([(day, 0, None)], known_until=day + pd.Timedelta(days=1))
    wx = constant_weather(day, 24, temp=40.0)
    wx.loc[day + pd.Timedelta(hours=15), "temp"] = 55.0   # one warm reading at 15:00 UTC (10:00 local)
    wx.loc[day + pd.Timedelta(hours=8), "temp"] = 31.0
    tags = pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)})
    cfg = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")})
    row = build_days(s, build_cycles(s, NO_GAPS, wx), NO_GAPS, wx, tags, cfg, "UTC").iloc[0]
    assert row["out_max"] == 55.0 and row["out_min"] == 31.0   # hourly averages would give 47.5 and 35.5
