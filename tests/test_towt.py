"""Task 19: expected vs actual (TOWT), drift detection and the unusual-day alert, on the synthetic house."""
import json
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import alerts, config, db
from hvac.analysis import engine, towt
from hvac.analysis.stats import AnalysisResult

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
LOCAL_MIDNIGHT_UTC_H = 5  # America/New_York in January
DRIFT_DAY = 75


def world(conn, n_days, houses, seed=3, trend_f_per_day=0.0, wobble_f=0.0):
    """Fill ``conn`` with ``n_days`` of synthetic data; ``houses`` is [(first_hour, House), ...] sorted by first
    hour: each house runs from its hour to the next one's (state restarts at the setpoint at each change).
    The weather warms by ``trend_f_per_day`` and swings +-``wobble_f`` over a 30-day cycle."""
    wx = synth.make_weather(n_days, START, seed=seed, mean_f=30, swing_f=12)
    k = np.arange(len(wx)) / 24
    wx["temp"] = wx["temp"] + trend_f_per_day * k + wobble_f * np.sin(2 * np.pi * k / 30)
    bounds = [h for h, _ in houses] + [len(wx)]
    parts = []
    for k, (house_start, house) in enumerate(houses):
        chunk = wx.iloc[house_start:bounds[k + 1]]
        sp = pd.Series([68.0], index=pd.DatetimeIndex([chunk.index[0] - pd.Timedelta(hours=1)]))
        s = synth.simulate(house, chunk, sp, seed=k).samples
        parts.append(s.iloc[:-1] if k < len(houses) - 1 else s)  # the next chunk's first row replaces the closing row
    merged = synth.SynthResult(samples=pd.concat(parts), truth=None, cycles_truth=None)
    synth.write_to_db(conn, merged, wx)
    return T0 + timedelta(days=n_days)


@pytest.fixture(scope="module")
def anomaly_db(tmp_path_factory):
    """70 days; local 2027-02-18 has 3000 BTU/h less internal gains (a window left open all day)."""
    path = tmp_path_factory.mktemp("towt_anomaly") / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        day = 45 * 24 + LOCAL_MIDNIGHT_UTC_H
        now = world(conn, 70, [(0, synth.House()), (day, synth.House(gains_btuh=-1500.0)), (day + 24, synth.House())],
                    wobble_f=15.0)
        out = engine.run_nightly(conn, now)
    finally:
        conn.close()
    return path, now, out


@pytest.fixture(scope="module")
def drift_db(tmp_path_factory):
    """110 days; the house loses 20 percent more heat per degree from day 75 on (after the drift reference: the
    first 21 days train the first rolling model, the next 49 residuals are the reference)."""
    path = tmp_path_factory.mktemp("towt_drift") / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        now = world(conn, 110, [(0, synth.House()), (DRIFT_DAY * 24, synth.House(ua=300.0))], seed=5, trend_f_per_day=0.15)
        out = engine.run_nightly(conn, now)
    finally:
        conn.close()
    return path, now, out


# ---- the brief's tests -----------------------------------------------------------------------
def test_expected_flags_injected_anomaly(anomaly_db):
    _, _, out = anomaly_db
    r = out["expected"]
    assert r.ok, r.refusal
    days = {d["date"]: d for d in r.details["days"]}
    odd = days["2027-02-18"]
    assert odd["flag"] == "high" and odd["actual"] > odd["hi"] > odd["expected"] > odd["lo"] >= 0
    others = [d for d in days.values() if d["date"] != "2027-02-18"]
    assert sum(d["flag"] is not None for d in others) <= 5   # empirical 95 percent bands: a few false flags at most
    assert r.details["mode"] == "heat" and r.n >= 28 and r.grade in ("A", "B", "C", "insufficient")
    assert np.isfinite(r.metrics["cv_rmse_hourly"]) and np.isfinite(r.metrics["nmbe_hourly"])
    assert "NaN" not in r.to_json()


def test_cusum_flags_drift(drift_db):
    _, _, out = drift_db
    r = out["expected"]
    assert r.ok, r.refusal
    change = pd.Timestamp(START) + pd.Timedelta(days=DRIFT_DAY)
    alarms = [pd.Timestamp(a) for a in r.details["cusum_alarms"]]
    assert alarms, "a 20 percent UA increase must raise a drift alarm"
    assert alarms[0] >= change - pd.Timedelta(days=1), f"false alarm before the change: {alarms}"
    assert alarms[0] <= change + pd.Timedelta(days=10), f"alarm came late: {alarms}"


def test_expected_refuses_short(tmp_path):
    conn = db.connect(tmp_path / "short.sqlite3")
    now = world(conn, 20, [(0, synth.House())])
    out = engine.run_nightly(conn, now)
    r = out["expected"]
    assert not r.ok and r.grade == "insufficient"
    assert "28" in r.refusal and "nan" not in r.refusal.lower()
    stored = engine.latest(conn, "expected")
    assert stored is not None and not stored.ok


# ---- the model itself -------------------------------------------------------------------------
def _hours(n_days=40, seed=0, scale=1.0):
    """Hourly frame with a known truth: runtime depends on local hour and cold."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2027-01-04 05:00", periods=n_days * 24, freq="1h", tz="UTC", name="ts")
    temp = 30 + 12 * np.sin(2 * np.pi * np.arange(len(idx)) / 24 - 2) + 8 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 9))
    local = idx.tz_convert("America/New_York")
    base = 6 + 14 * (local.hour.to_numpy() >= 22) + 14 * (local.hour.to_numpy() < 6)
    run = np.clip(scale * (base + 0.9 * np.clip(55 - temp, 0, None)) + rng.normal(0, 1.5, len(idx)), 0, 60)
    return pd.DataFrame({
        "run_frac": run / 60, "coverage": 1.0, "mode_name": "heat", "temp": temp, "ghi": 0.0,
        "wind": rng.uniform(2, 10, len(idx)),
    }, index=idx)


def test_fit_predicts_hourly_truth_and_forecast():
    hours = _hours()
    model = towt.fit(hours, "heat")
    pred = towt.predict_hours(model, hours)
    err = pred - hours["run_frac"] * 60
    assert abs(err.mean()) < 0.5 and err.std() < 3.0
    assert model.n_days >= 38 and model.rank > 40
    cold = hours.iloc[:24].assign(temp=5.0)
    warm = hours.iloc[:24].assign(temp=45.0)
    f = towt.forecast_runtime(model, pd.concat([cold, warm.set_axis(warm.index + pd.Timedelta(days=100))]))
    assert f["expected_min"].iloc[:24].sum() > f["expected_min"].iloc[24:].sum() + 100
    missing = hours.iloc[:3].assign(temp=np.nan)
    assert towt.forecast_runtime(model, missing)["expected_min"].isna().all()


def test_expected_days_band_and_dst_short_day():
    hours = _hours(n_days=45)
    model = towt.fit(hours, "heat")
    resid = np.linspace(-20, 20, 41)
    table = towt.expected_days(model, hours, resid)
    assert list(table.columns) == ["expected_min", "actual_min", "hours", "lo95", "hi95"]
    assert (table["hi95"] - table["expected_min"]).iloc[0] == pytest.approx(19.0, abs=0.01)
    assert (table["hours"] >= towt.MIN_HOURS_PER_DAY).all()
    # an incomplete day (hours with unknown runtime) is not judged at all
    broken = hours.copy()
    broken.loc[broken.index[:30], "run_frac"] = np.nan
    assert pd.Timestamp("2027-01-04") not in towt.expected_days(model, broken, resid).index


def test_fit_refuses_too_little():
    with pytest.raises(ValueError):
        towt.fit(_hours(n_days=3), "heat")
    with pytest.raises(ValueError):
        towt.fit(_hours(), "cool")


def test_evaluate_without_runtime_or_weather():
    empty = towt.evaluate(pd.DataFrame(), pd.DataFrame())
    assert not empty.ok and "28" in empty.refusal
    hours = _hours(n_days=40).assign(run_frac=0.0)
    r = towt.evaluate(hours, pd.DataFrame())
    assert not r.ok and "no heating or cooling runtime" in r.refusal


def test_excluded_days_do_not_count_toward_the_minimum():
    hours = _hours(n_days=40)
    dates = pd.date_range("2027-01-04", periods=45, freq="D", name="date")
    days = pd.DataFrame({"excluded_reason": ["coverage"] * 20 + [None] * 25}, index=dates)
    r = towt.evaluate(hours, days)
    assert not r.ok and r.n < 28


# ---- the alert -----------------------------------------------------------------------------------
def _ctx(conn, now):
    return alerts.RuleContext(
        conn=conn, now=now, samples_24h=pd.DataFrame(), collector_status={},
        settings={k: config.get_setting(conn, k) for k in config.DEFAULTS},
    )


def test_unusual_day_alert_skips_tagged_day(anomaly_db, tmp_path):
    src, _, _ = anomaly_db
    path = tmp_path / "copy.sqlite3"
    shutil.copy(src, path)
    conn = db.connect(path)
    morning = datetime(2027, 2, 19, 7, 30, tzinfo=timezone(timedelta(hours=-5))).astimezone(timezone.utc)
    ctx = _ctx(conn, morning)

    found = alerts.unusual_day(ctx)
    assert len(found) == 1
    a = found[0]
    assert a.kind == "unusual_day" and a.click_path == "/days" and "2027-02-18" in a.message and "more than expected" in a.message

    assert alerts.unusual_day(_ctx(conn, morning.replace(hour=5))) == [], "before 07:00 local: not yet"
    assert alerts.unusual_day(_ctx(conn, morning + timedelta(days=1))) == [], "a day later the flagged day is no longer 'yesterday'"

    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES ('2027-02-18','guests','',0,1)")
    conn.commit()
    assert alerts.unusual_day(ctx) == [], "an accepted tag explains the day"
    assert alerts.RULES["unusual_day"].cooldown_s == 20 * 3600
    conn.close()


async def test_unusual_day_is_announced_once_per_episode(anomaly_db, tmp_path):
    src, _, _ = anomaly_db
    path = tmp_path / "copy2.sqlite3"
    shutil.copy(src, path)
    conn = db.connect(path)
    morning = datetime(2027, 2, 19, 12, 30, tzinfo=timezone.utc)
    first = await alerts.evaluate(conn, _ctx(conn, morning), http=None)
    again = await alerts.evaluate(conn, _ctx(conn, morning + timedelta(minutes=5)), http=None)
    assert [a.kind for a in first if a.kind == "unusual_day"] == ["unusual_day"]
    assert not [a for a in again if a.kind == "unusual_day"]
    assert conn.execute("SELECT COUNT(*) FROM alert WHERE kind='unusual_day'").fetchone()[0] == 1
    conn.close()


def test_unusual_day_without_analysis(conn):
    now = datetime(2027, 2, 19, 12, 30, tzinfo=timezone.utc)
    assert alerts.unusual_day(_ctx(conn, now)) == []
    engine._save(conn, "expected", AnalysisResult.refuse("expected", "not enough data"), 0, 1, 1)
    assert alerts.unusual_day(_ctx(conn, now)) == []


# ---- the pages -------------------------------------------------------------------------------------
def test_days_api_carries_expected_flags_and_refusals(anomaly_db, tmp_path):
    from fastapi.testclient import TestClient
    import asyncio
    from hvac import runner
    from hvac.web import app as webapp

    src, now, _ = anomaly_db
    path = tmp_path / "web.sqlite3"
    shutil.copy(src, path)
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    client = TestClient(webapp.create_app(ctx, now=lambda: now), raise_server_exceptions=False)
    body = client.get("/api/days", params={"start": "2027-01-04"}).json()
    by = {d["date"]: d for d in body["days"]}
    assert body["expected"]["ok"] is True and body["expected"]["mode"] == "heat"
    assert any("more runtime than expected" in f for f in by["2027-02-18"]["flags"])
    assert by["2027-02-18"]["expected"]["actual"] > by["2027-02-18"]["expected"]["hi"]
    assert by["2027-01-05"]["expected"] is None and by["2027-01-05"]["flags"] == []
    assert "NaN" not in json.dumps(body)
    page = client.get("/days")
    assert page.status_code == 200 and "days-expected" in page.text


def test_days_api_when_never_run(tmp_path):
    from fastapi.testclient import TestClient
    import asyncio
    from hvac import runner
    from hvac.web import app as webapp

    path = tmp_path / "empty.sqlite3"
    db.connect(path).close()
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    body = TestClient(webapp.create_app(ctx), raise_server_exceptions=False).get("/api/days").json()
    assert body["expected"]["ok"] is False and body["expected"]["message"].startswith("not enough data yet")


# ---- final review C, I4: drift false alarms ------------------------------------------------------------------
def _ar(rng, n, rho, sd=20.0):
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + rng.normal() * np.sqrt(1 - rho**2)
    return e * sd


def test_drift_alarms_rare_without_change():
    """150 no-change days of residuals with lag-1 autocorrelation 0.5: the first version alarmed in ~95% of such
    seasons; now about 5% (1.8% for independent days)."""
    rng = np.random.default_rng(42)
    expect = np.full(150, 300.0)
    for rho, limit in ((0.0, 0.05), (0.5, 0.09)):
        rate = np.mean([len(towt.drift_alarms(_ar(rng, 150, rho), expect)) > 0 for _ in range(400)])
        assert rate <= limit, (rho, rate)


def test_drift_alarms_find_a_step_and_wait_for_the_reference():
    rng = np.random.default_rng(1)
    expect = np.full(150, 300.0)
    found = 0
    for _ in range(50):
        r = _ar(rng, 150, 0.0)
        r[100:] += 40.0  # two residual standard deviations
        hits = [i for i in towt.drift_alarms(r, expect) if i >= 100]
        found += bool(hits) and hits[0] < 120
    assert found >= 45
    assert towt.drift_alarms(np.r_[np.zeros(30), np.full(18, 500.0)], np.full(48, 300.0)) == []  # under 49 residuals


def test_p12_towt_irregular_ewm_extrapolation_and_cooling_wind():
    import math

    # 1. Time-aware _ewm_temp across an 18-hour timestamp gap decays toward new temp instead of treating 18 h as 1 step
    idx = pd.DatetimeIndex(["2027-01-04 00:00", "2027-01-04 01:00", "2027-01-04 19:00"], tz="UTC")
    ewm = towt._ewm_temp(np.array([40.0, 40.0, 10.0]), index=idx)
    w_decay = math.exp(-18.0 / towt.EWM_TAU_H)
    assert ewm[2] == pytest.approx(w_decay * 40.0 + (1.0 - w_decay) * 10.0, abs=0.05)

    # 2. Cold-snap linear extrapolation below outer knot predicts MORE runtime at knot_min - 20 F than at knot_min
    hours = _hours(n_days=35, seed=4)
    model = towt.fit(hours, "heat")
    t_lo = float(model.knots[0])
    at_min = hours.iloc[:24].assign(temp=t_lo)
    colder = hours.iloc[:24].assign(temp=t_lo - 20.0)
    assert towt.predict_hours(model, colder).mean() > towt.predict_hours(model, at_min).mean() + 5.0

    # 3. Cooling wind interaction operates above 65 F (wind * max(0, t - 65)) and extrapolates monotonically above knot_max
    rng = np.random.default_rng(8)
    c_idx = pd.date_range("2027-07-01 04:00", periods=35 * 24, freq="1h", tz="UTC", name="ts")
    c_temp = rng.uniform(68.0, 92.0, len(c_idx))
    c_wind = rng.uniform(1.0, 15.0, len(c_idx))
    c_run = np.clip(5.0 + 1.4 * np.maximum(0.0, c_temp - 68.0) + 0.08 * c_wind * np.maximum(0.0, c_temp - 65.0) + rng.normal(0, 1.0, len(c_idx)), 0, 60)
    c_hours = pd.DataFrame({"run_frac": c_run / 60.0, "coverage": 1.0, "mode_name": "cool", "temp": c_temp, "ghi": 100.0, "wind": c_wind}, index=c_idx)
    c_model = towt.fit(c_hours, "cool")
    calm85 = c_hours.iloc[:24].assign(temp=85.0, wind=1.0)
    windy85 = c_hours.iloc[:24].assign(temp=85.0, wind=14.0)
    assert towt.predict_hours(c_model, windy85).mean() > towt.predict_hours(c_model, calm85).mean() + 1.0
    t_hi = float(c_model.knots[-1])
    hotter = c_hours.iloc[:24].assign(temp=t_hi + 12.0, wind=5.0)
    at_max = c_hours.iloc[:24].assign(temp=t_hi, wind=5.0)
    assert towt.predict_hours(c_model, hotter).mean() >= towt.predict_hours(c_model, at_max).mean()
