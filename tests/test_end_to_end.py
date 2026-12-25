"""Task 26: the whole pipeline on a synthetic 120-day heating season.

One synthetic house (infiltration per mph down 40% at day 70, logged as an air-sealing entry), two tagged guest days and a
3-hour data gap are written to a temp database with a typical year built from the same synthetic weather. The nightly run
is done once (``rebuild=True``) and the checks read what it stored. The thermal-model fits (rc_heat) are far too slow for a
test, so a double that answers with the true house parameters, shaped like a real fit, stands in for them (rc_cool keeps
the suite-wide refusal); everything else is real, including the Compare headline (the before model's counterfactual).
The weather is the plain synthetic season: no overcast days are placed to balance the sun between the two halves.
"""
import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import db
from hvac.analysis import compare, engine
from hvac.analysis.stats import AnalysisResult
from hvac.db import WEATHER_COLUMNS
from hvac.web import app as webapp
from hvac.weather.typical_year import store_typical_year
from test_compare import house_rc
from test_web_core import FakeCollector, make_client

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
N_DAYS, CHANGE_DAY = 120, 70
CHANGE = pd.Timestamp(START, tz="UTC") + pd.Timedelta(days=CHANGE_DAY)
NOW = T0 + timedelta(days=N_DAYS)
LOG_DATE = "2027-03-15"          # day 70, 19:00 local
GUEST_DAYS = ("2027-02-10", "2027-02-11")
OLD, NEW = synth.House(ua_inf_per_mph=15.0), synth.House(ua_inf_per_mph=9.0)   # k_inf -40%
MAX_SECONDS = 15 * 60


def true_rc(inp) -> AnalysisResult:
    """The true parameters of whichever house the window starts in (see test_compare.house_rc)."""
    return house_rc(NEW if pd.Timestamp(inp.start) >= CHANGE else OLD)


def season_weather(days, seed):
    wx = synth.make_weather(days, START, seed=seed, mean_f=30.0, swing_f=10, noise_f=2.0)
    wx["temp"] = wx["temp"] + 25.0 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 40)   # about 0-60 F over the season
    return wx


def typical_from(wx) -> pd.DataFrame:
    year = wx.iloc[:8760].copy()
    year.index = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    return year[WEATHER_COLUMNS]


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    path = tmp_path_factory.mktemp("season") / "hvac.sqlite3"
    patch = pytest.MonkeyPatch()
    patch.setitem(engine.ANALYSES, "rc_heat", true_rc)
    conn = db.connect(path)
    try:
        wx = season_weather(N_DAYS, seed=11)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        k = CHANGE_DAY * 24
        a = synth.simulate(OLD, wx.iloc[:k], sp)
        b = synth.simulate(NEW, wx.iloc[k:], sp)
        samples = pd.concat([a.samples.iloc[:-1], b.samples])
        synth.write_to_db(conn, synth.SynthResult(samples=samples, truth=a.truth, cycles_truth=a.cycles_truth), wx)
        store_typical_year(conn, typical_from(season_weather(365, seed=12)), {m: 2000 for m in range(1, 13)})
        gap_start = int(pd.Timestamp("2027-02-01 14:00", tz="UTC").timestamp())
        gap_end = gap_start + 3 * 3600
        with conn:
            conn.execute("DELETE FROM sample WHERE ts > ? AND ts < ?", (gap_start, gap_end))
            conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (gap_start, gap_end, "cloud"))
            conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,0)",
                         (LOG_DATE, "air_sealing", "Sealed the attic bypasses", ""))
            for d in GUEST_DAYS:
                conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,0,1)", (d, "guests", "visitors"))
        started = time.monotonic()
        results = engine.run_nightly(conn, NOW, rebuild=True)
        elapsed = time.monotonic() - started
    finally:
        conn.close()
        patch.undo()
    return {"path": path, "results": results, "elapsed": elapsed}


@pytest.fixture
def season_conn(season):
    c = db.connect(season["path"])
    yield c
    c.close()


@pytest.mark.slow
def test_full_pipeline_synthetic_season(season, season_conn):
    assert season["elapsed"] < MAX_SECONDS
    kinds = set(engine.ANALYSES)
    stored = {r["kind"] for r in season_conn.execute("SELECT DISTINCT kind FROM model_fit")}
    assert kinds <= stored, kinds - stored
    for kind in ("cp_heat", "rc_heat", "expected", "cold_limit_emp", "normal_year"):
        r = engine.latest(season_conn, kind)
        assert r is not None and r.ok, (kind, r and r.refusal)
    # the gap and the tagged guest days are known to the data
    assert season_conn.execute("SELECT COUNT(*) FROM gap").fetchone()[0] == 1
    excluded = {r["date"] for r in season_conn.execute("SELECT date FROM day WHERE excluded_reason IS NOT NULL")}
    assert set(GUEST_DAYS) <= excluded

    entry = season_conn.execute("SELECT id FROM log_entry").fetchone()[0]
    patch = pytest.MonkeyPatch()
    patch.setattr(compare, "N_MODEL_DRAWS", 20)
    patch.setitem(engine.ANALYSES, "rc_heat", true_rc)   # Compare fits its own before/after windows
    try:
        saving = compare.compare_log_entry(season_conn, entry, days_each_side=40)
    finally:
        patch.undo()
    assert saving.ok, saving.refusal
    assert saving.details["method"] == "thermal model", (saving.details.get("model_note"), saving.values)
    lo, hi = saving.intervals["savings_pct"]
    assert saving.values["savings_pct"] > 0 and lo < saving.values["savings_pct"] < hi
    json.loads(saving.to_json())

    client = make_client(season["path"], FakeCollector(), now=NOW)
    pages = [p for p, _ in webapp.registered_pages()]
    assert {"/", "/timeline", "/days", "/log", "/health", "/settings"} <= set(pages)
    for path in pages:
        r = client.get(path)
        assert r.status_code == 200 and "NaN" not in r.text and "Traceback" not in r.text, path
    api = sorted({route.path for router in webapp._ROUTERS for route in router.routes
                  if route.path.startswith("/api/") and "GET" in getattr(route, "methods", ()) and "{" not in route.path})
    assert {"/api/now", "/api/performance", "/api/cold", "/api/equipment", "/api/whatif", "/api/sun", "/api/setbacks"} <= set(api), api
    for path in api:
        url = "/api/events?once=1" if path == "/api/events" else path
        r = client.get(url)
        assert r.status_code == 200, (path, r.status_code, r.text[:200])
        assert "NaN" not in r.text and "Traceback" not in r.text, path
