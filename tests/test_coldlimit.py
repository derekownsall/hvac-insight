"""Task 20: cold limit (empirical and from the thermal model), hold time, the 7-day forecast, the Cold weather
page and the keep-up alert, on the synthetic house. The thermal fit is canned (the real fit takes minutes)."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import synth
from hvac import alerts, config, db, runner
from hvac.analysis import coldlimit, engine, rc_model
from hvac.analysis.frames import hourly_frame, samples_frame
from hvac.analysis.stats import AnalysisResult
from hvac.web import app as webapp
from hvac.weather.store import upsert_weather

START = "2027-01-04"
CA = 3000.0


def crossing_house() -> synth.House:
    """Heat pump output 24750 + 250 (To - 47) BTU/h: with no wind and 68 F inside it meets the load at 5 F."""
    return synth.House(q_hp=lambda to: 24750 + 250 * (to - 47))


def canned_fit(cov_scale: float = 0.03) -> rc_model.RCFit:
    """The thermal parameters of ``crossing_house`` (per unit of air capacitance), as a fit would report them."""
    h = crossing_house()
    th = rc_model.default_params("heat")
    p = {n: float(th[i]) for i, n in enumerate(rc_model.PARAM_NAMES)}
    p.update(
        k_ua=h.ua / CA, k_inf=h.ua_inf_per_mph / CA, r_m=h.cm / CA, k_m=1 / (h.rm * CA), c_off=0.0,
        q0=h.q_hp(32.0) / CA, q1=250.0 / CA, g_night=h.gains_btuh / CA, g_morning=h.gains_btuh / CA,
        g_day=h.gains_btuh / CA, g_evening=h.gains_btuh / CA,
    )
    for name, wall in zip(("a_n", "a_e", "a_s", "a_w", "a_roof"), ("n", "e", "s", "w", "roof")):
        p[name] = h.aperture[wall] * synth.BTUH_PER_FT2_PER_WM2 / CA
    cov = np.zeros((len(rc_model.PARAM_NAMES),) * 2)
    for name in ("k_ua", "q0", "q1"):
        cov[rc_model.P[name], rc_model.P[name]] = (cov_scale * abs(p[name])) ** 2
    nan = float("nan")
    return rc_model.RCFit(structure="2R2C", params=p, cov=cov, loglik=nan, bic=nan, n_obs=1000, holdout_rmse_1step=nan,
                          holdout_rmse_24h=nan, tau_h=12.0, converged=True)


def canned_result(fit=None) -> AnalysisResult:
    """What ``rc_heat`` stores for ``canned_fit``: values, 95 percent intervals and the structure."""
    fit = fit or canned_fit()
    values = {n: v for n, v in fit.params.items() if n != "log_qproc"}
    values["tau_h"] = fit.tau_h
    intervals = {n: (fit.params[n] - rc_model.CI_LEVEL * fit.sd(n), fit.params[n] + rc_model.CI_LEVEL * fit.sd(n))
                 for n in ("k_ua", "q0", "q1")}
    return AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values=values, intervals=intervals,
                          details={"structure": fit.structure, "log_qproc": fit.params["log_qproc"]})


# ---- synthetic hours ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cold_hours():
    """60 days of the crossing house in weather from about -6 to 46 F with no wind (so the limit is 5 F)."""
    wx = synth.make_weather(60, START, seed=2, mean_f=24, swing_f=16, noise_f=8.0, wind_mph=0.0)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([wx.index[0] - pd.Timedelta(hours=1)]))
    sim = synth.simulate(crossing_house(), wx, sp)
    return hourly_frame(sim.samples, wx, wx.index[0] - pd.Timedelta(hours=1), wx.index[-1], known_until=wx.index[-1])


# ---- empirical ---------------------------------------------------------------------------------------------
def test_empirical_limit_synth(cold_hours):
    assert cold_hours["temp"].min() < 0
    r = coldlimit.empirical(cold_hours, balance_point=60.0)
    assert r.ok and r.kind == "cold_limit_emp"
    assert r.values["limit_f"] == pytest.approx(5.0, abs=4.0)
    lo, hi = r.intervals["limit_f"]
    assert lo <= r.values["limit_f"] <= hi and hi - lo < 10
    assert r.values["slope_per_f"] < 0 and r.grade in ("B", "C")
    assert r.n >= 30, "n counts the days resampled"


def test_empirical_refusal_counts_hours():
    idx = pd.date_range("2027-01-04", periods=150, freq="1h", tz="UTC")
    frame = pd.DataFrame({"run_frac": 0.5, "temp": np.where(np.arange(150) < 5, 20.0, 40.0), "sun_elevation": -10.0, "mode_name": "heat"}, index=idx)
    r = coldlimit.empirical(frame, 60.0)
    assert not r.ok and "need 7 more hours below 30 °F" in r.refusal and r.n == 150
    few = coldlimit.empirical(frame.iloc[:60], 60.0)
    assert "need 40 more sun-free heating hours and 7 more hours below 30 °F" in few.refusal
    # daylight hours, other modes, unknown runtime and hours above the balance point do not count
    spoiled = frame.copy()
    spoiled.loc[spoiled.index[:50], "sun_elevation"] = 5.0
    spoiled.loc[spoiled.index[50:70], "mode_name"] = "cool"
    spoiled.loc[spoiled.index[70:80], "run_frac"] = np.nan
    assert coldlimit.empirical(spoiled, 60.0).n == 70
    assert coldlimit.empirical(frame, 35.0).n == 5
    assert not coldlimit.empirical(frame.iloc[0:0], 60.0).ok
    assert not coldlimit.empirical(pd.DataFrame(), 60.0).ok


def test_empirical_refuses_when_runtime_does_not_rise():
    idx = pd.date_range("2027-01-04", periods=300, freq="1h", tz="UTC")
    temp = np.tile(np.linspace(0.0, 50.0, 150), 2)
    frame = pd.DataFrame({"run_frac": 0.3, "temp": temp, "sun_elevation": -10.0, "mode_name": "heat"}, index=idx)
    r = coldlimit.empirical(frame, 60.0)
    assert not r.ok and "does not run more as it gets colder" in r.refusal


# ---- physical ----------------------------------------------------------------------------------------------
def test_physical_limit_synth():
    r = coldlimit.physical(canned_fit(), 68.0)
    assert r.ok and r.kind == "cold_limit_phys"
    assert r.values["limit_f"] == pytest.approx(5.0, abs=6.0)
    lo, hi = r.intervals["limit_f"]
    assert lo < r.values["limit_f"] < hi and hi - lo > 0.5, "parameter uncertainty widens the interval"
    assert r.values["limit_wind10_f"] > r.values["limit_f"], "wind raises the heat loss, so the limit is warmer"
    assert "colder" in r.details["note"] and "conservative" in r.details["note"]
    assert coldlimit.physical(canned_fit(), 62.0).values["limit_f"] < r.values["limit_f"], "a lower setting is held to a colder day"


def test_physical_agrees_with_empirical_on_the_same_house(cold_hours):
    emp = coldlimit.empirical(cold_hours, 60.0).values["limit_f"]
    assert abs(coldlimit.physical(canned_fit(), 68.0).values["limit_f"] - emp) < 6


def test_physical_refuses_without_a_limit():
    fit = canned_fit()
    fit.params["q1"] = -fit.params["k_ua"] - 0.01
    assert not coldlimit.physical(fit, 68.0).ok


# ---- hold time ---------------------------------------------------------------------------------------------
def test_hold_time_monotonic():
    fit = canned_fit()
    holds = [coldlimit.hold_time(fit, 68.0, to) for to in (45.0, 30.0, 15.0, 0.0, -15.0)]
    assert all(v is not None for v in holds)
    assert holds == sorted(holds, reverse=True) and len(set(holds)) == len(holds), "colder outside, shorter hold"
    assert 1.0 < holds[-1] < holds[0] < 72.0
    assert coldlimit.hold_time(fit, 68.0, -15.0, drop_f=5.0) < holds[-1], "a smaller drop is reached sooner"


def test_hold_time_none_when_never_reached():
    assert coldlimit.hold_time(canned_fit(), 68.0, 62.0) is None, "the internal gains keep it above a 10 degree drop"


# ---- forecast ----------------------------------------------------------------------------------------------
def weather_hours(temp, n=168, start="2027-01-20T00:00"):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq="1h", name="ts")
    out = pd.DataFrame({"temp": temp, "wind": 0.0, "ghi": 0.0, "wall_n": 0.0, "wall_e": 0.0, "wall_s": 0.0, "wall_w": 0.0}, index=idx)
    return out


def test_forecast_table_shows_the_deficit_in_a_cold_snap():
    temp = np.where(np.arange(168) >= 48, -15.0, 35.0)
    fh = weather_hours(temp)
    sched = pd.Series(68.0, index=fh.index)
    out = coldlimit.forecast(canned_fit(), None, fh, (68.0, 68.0), sched)
    assert list(out.index) == list(fh.index) and out["expected_min"].isna().all()
    assert {"temp", "sim_min", "setpoint_f", "sim_indoor_f", "deficit_f", "recovering"} <= set(out.columns)
    mild, snap = out.iloc[:48], out.iloc[72:]
    assert mild["deficit_f"].max() < 1.0 and snap["deficit_f"].max() > 5.0
    assert (snap["deficit_f"] >= 0).all() and snap["sim_min"].iloc[-24:].min() > 55, "flat out all day"
    assert snap["sim_indoor_f"].iloc[-1] < snap["sim_indoor_f"].iloc[0]


def test_forecast_setpoint_rise_is_a_recovery_not_a_shortfall():
    fh = weather_hours(30.0, n=72)
    sp = pd.Series(np.where(np.arange(72) % 24 < 8, 60.0, 68.0), index=fh.index)  # setback overnight, up at 08:00 UTC
    out = coldlimit.forecast(canned_fit(), None, fh, (60.0, 60.0), sp)
    rising = np.nonzero(np.diff(sp.to_numpy(), prepend=60.0) >= 1.0)[0]
    assert list(rising) == [8, 32, 56]
    for i in rising:
        assert out["recovering"].iloc[i:i + coldlimit.RECOVERY_GRACE_H].all() and not out["recovering"].iloc[i + coldlimit.RECOVERY_GRACE_H]
    assert out["deficit_f"].iloc[8] > 2.0, "the raw table does show the lag"


def test_forecast_needs_complete_weather():
    fh = weather_hours(30.0, n=48)
    fh.loc[fh.index[10], "temp"] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        coldlimit.forecast(canned_fit(), None, fh, (68.0, 68.0), pd.Series(68.0, index=fh.index))
    assert len(coldlimit._complete_prefix(fh)) == 10


def test_setpoint_from_history_takes_the_same_hours_a_week_earlier():
    idx = pd.date_range("2027-01-10", periods=7 * 24, freq="1h", tz="UTC")
    hours = pd.DataFrame({"heat_sp": np.where(idx.hour < 8, 62.0, 68.0)}, index=idx)
    future = pd.date_range("2027-01-17", periods=48, freq="1h", tz="UTC")
    got = coldlimit.setpoint_from_history(hours, future)
    assert list(got.iloc[:9]) == [62.0] * 8 + [68.0] and got.index.equals(future)
    assert coldlimit.setpoint_from_history(hours.iloc[0:0], future, current=66.0).eq(66.0).all()


# ---- the database-level forecast, the page, the Now line --------------------------------------------------
NOW_DB = datetime(2027, 2, 3, 0, 30, tzinfo=timezone.utc)


def make_db(path, future_temp, days_ahead=8):
    conn = db.connect(path)
    try:
        wx = synth.make_weather(30, START, seed=4, mean_f=30, swing_f=12, noise_f=3.0, wind_mph=0.0)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([wx.index[0] - pd.Timedelta(hours=1)]))
        synth.write_to_db(conn, synth.simulate(crossing_house(), wx, sp), wx)
        if future_temp is not None:
            fut = synth.make_weather(days_ahead, "2027-02-03", seed=5, mean_f=future_temp, swing_f=0.0, noise_f=0.0, wind_mph=0.0, sun=False)
            upsert_weather(conn, fut, "1h", "forecast")
        t = int(NOW_DB.timestamp())
        engine._save(conn, "rc_heat", canned_result(), t - 30 * 86400, t, t)
        engine._save(conn, "cold_limit_phys", coldlimit.physical(canned_fit(), 68.0), t - 30 * 86400, t, t)
    finally:
        conn.close()
    return path


@pytest.fixture(scope="module")
def db_snap(tmp_path_factory):
    return make_db(tmp_path_factory.mktemp("cold_snap") / "hvac.sqlite3", future_temp=-15.0)


@pytest.fixture(scope="module")
def db_mild(tmp_path_factory):
    return make_db(tmp_path_factory.mktemp("cold_mild") / "hvac.sqlite3", future_temp=34.0)


@pytest.fixture(scope="module")
def db_no_forecast(tmp_path_factory):
    return make_db(tmp_path_factory.mktemp("cold_none") / "hvac.sqlite3", future_temp=None)


def test_build_forecast_from_the_database(db_snap, db_mild):
    for path, cold in ((db_snap, True), (db_mild, False)):
        conn = db.connect(path)
        try:
            frame, why = coldlimit.build_forecast(conn, NOW_DB)
            assert why is None and len(frame) >= 160
            assert frame["expected_min"].notna().all(), "the expected-runtime model fits on 30 days of heating"
            out = coldlimit.keep_up_outlook(conn, NOW_DB)
            assert (out["max_deficit_f"] > coldlimit.DEFICIT_ALERT_F) is cold
            if cold:
                assert pd.Timestamp(out["when"]) > pd.Timestamp(NOW_DB) and out["to_f"] == pytest.approx(-15.0, abs=0.5)
        finally:
            conn.close()


def test_build_forecast_says_why_it_cannot(db_no_forecast, tmp_path):
    conn = db.connect(db_no_forecast)
    try:
        frame, why = coldlimit.build_forecast(conn, NOW_DB)
        assert frame is None and "forecast" in why and "hour" in why
        assert coldlimit.keep_up_outlook(conn, NOW_DB) is None
    finally:
        conn.close()
    empty = db.connect(tmp_path / "empty.sqlite3")
    frame, why = coldlimit.build_forecast(empty, NOW_DB)
    assert frame is None and "thermal model" in why
    assert coldlimit.keep_up_outlook(empty, NOW_DB) is None


def test_outlook_is_computed_once_an_hour(conn, monkeypatch):
    calls = []
    monkeypatch.setattr(coldlimit, "keep_up_outlook", lambda c, now, tz: calls.append(now) or {"max_deficit_f": 3.0})
    t = datetime(2027, 2, 3, 10, 5, tzinfo=timezone.utc)
    assert coldlimit.outlook_cached(conn, t) == {"max_deficit_f": 3.0}
    assert coldlimit.outlook_cached(conn, t + timedelta(minutes=20)) == {"max_deficit_f": 3.0}
    assert len(calls) == 1
    coldlimit.outlook_cached(conn, t + timedelta(hours=1))
    assert len(calls) == 2


def get_client(path, now=NOW_DB):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx, now=lambda: now), raise_server_exceptions=False)


def test_cold_page_and_api(db_snap):
    c = get_client(db_snap)
    j = c.get("/api/cold").json()
    assert j["physical"]["ok"] and j["physical"]["values"]["limit_f"] == pytest.approx(5.0, abs=6.0)
    assert not j["empirical"]["ok"] and j["empirical"]["message"].startswith("not enough data yet"), "never stored: says so"
    assert j["design_temp_f"] is None and j["design_note"]
    assert j["tonight"]["ok"] and j["tonight"]["low_f"] == pytest.approx(-15.0, abs=0.5) and 0 < j["tonight"]["hold_h"] < 12
    assert j["forecast"]["ok"] and len(j["forecast"]["days"]) >= 7 and j["forecast"]["days"][1]["max_deficit_f"] > 2
    assert j["scatter"]["line"] is None
    assert "NaN" not in c.get("/api/cold").text
    page = c.get("/cold")
    assert page.status_code == 200 and "cold-forecast" in page.text and "Hot and cold weather" in page.text


def test_cold_page_with_design_temperature_and_stored_empirical(db_mild, cold_hours):
    conn = db.connect(db_mild)
    try:
        t = int(NOW_DB.timestamp())
        config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 4.0}))
        engine._save(conn, "cold_limit_emp", coldlimit.empirical(cold_hours, 60.0), t - 365 * 86400, t, t)
    finally:
        conn.close()
    j = get_client(db_mild).get("/api/cold").json()
    assert j["design_temp_f"] == 4.0 and j["empirical"]["ok"] and j["empirical"]["intervals"]["limit_f"]
    assert j["scatter"]["line"]["limit_f"] == pytest.approx(j["empirical"]["values"]["limit_f"])
    assert j["forecast"]["days"] and max(d["max_deficit_f"] for d in j["forecast"]["days"]) < 2


def test_pages_with_empty_db(tmp_path):
    path = tmp_path / "empty.sqlite3"
    db.connect(path).close()
    c = get_client(path)
    j = c.get("/api/cold")
    assert j.status_code == 200
    body = j.json()
    assert not body["physical"]["ok"] and body["physical"]["message"].startswith("not enough data yet")
    assert not body["forecast"]["ok"] and "thermal model" in body["forecast"]["message"] and not body["tonight"]["ok"]
    assert c.get("/cold").status_code == 200
    now = c.get("/api/now").json()
    assert now["cold"]["limit"] is None and now["cold"]["tonight"]["ok"] is False


def test_now_api_carries_the_cold_line(db_snap, db_no_forecast):
    cold = get_client(db_snap).get("/api/now").json()["cold"]
    assert cold["tonight"]["low_f"] == pytest.approx(-15.0, abs=0.5) and cold["tonight"]["hold_h"] > 0
    assert cold["limit"]["kind"] == "cold_limit_phys" and cold["limit"]["limit_f"] == pytest.approx(5.0, abs=6.0)
    none = get_client(db_no_forecast).get("/api/now").json()["cold"]
    assert none["tonight"]["ok"] is False and "forecast" in none["tonight"]["message"]


def test_nav_has_the_cold_page(db_snap):
    assert ("/cold", "Hot and cold weather") in webapp.registered_pages()


# ---- engine hooks ------------------------------------------------------------------------------------------
def test_registered_with_engine():
    assert engine._SPECS["cold_limit_emp"].window_days == 365
    assert "cold_limit_phys" in engine.ANALYSES


def test_run_physical_uses_the_stored_thermal_model(db_mild):
    conn = db.connect(db_mild)
    try:
        t = pd.Timestamp(NOW_DB)
        inp = engine._make_input(conn, t - pd.Timedelta(days=30), t, t - pd.Timedelta(days=30), engine._settings(conn))
        r = coldlimit.run_physical(inp)
        assert r.ok and r.details["structure"] == "2R2C" and r.values["setpoint_f"] == 68.0
        assert r.values["limit_f"] == pytest.approx(coldlimit.physical(canned_fit(), 68.0).values["limit_f"], abs=0.5)
        emp = coldlimit.run_empirical(inp)
        assert emp.ok and emp.details["extrapolated"] and emp.values["limit_f"] < emp.values["coldest_f"], "these winter days never got as cold as the limit"
    finally:
        conn.close()


def test_run_physical_refuses_without_the_model(conn):
    inp = engine._make_input(conn, pd.Timestamp("2027-01-04", tz="UTC"), pd.Timestamp("2027-02-03", tz="UTC"),
                             pd.Timestamp("2027-01-04", tz="UTC"), engine._settings(conn))
    r = coldlimit.run_physical(inp)
    assert not r.ok and "thermal model" in r.refusal


def test_fit_from_result_round_trip():
    fit = canned_fit()
    rebuilt = rc_model.fit_from_result(canned_result(fit), "heat")
    assert rebuilt.structure == "2R2C" and rebuilt.mode == "heat" and rebuilt.params["q0"] == pytest.approx(fit.params["q0"])
    assert rebuilt.sd("k_ua") == pytest.approx(fit.sd("k_ua"), rel=1e-6) and rebuilt.params["log_qproc"] == fit.params["log_qproc"]
    assert rc_model.fit_from_result(None) is None
    assert rc_model.fit_from_result(AnalysisResult.refuse("rc_heat", "no")) is None
    assert rc_model.fit_from_result(AnalysisResult(kind="rc_heat", ok=True, values={"k_ua": 0.1}, details={"structure": "1R1C"})) is None


# ---- the alert ---------------------------------------------------------------------------------------------
NOW = datetime(2027, 2, 3, 12, 0, tzinfo=timezone.utc)


def ctx_at(conn, now, silent_s=30):
    settings = {k: config.get_setting(conn, k) for k in config.DEFAULTS}
    settings["alerts_muted"] = "wont_keep_up"  # recorded as announced (muted) without needing a phone topic; cooldowns count it
    status = {"connected": True, "last_event_ts": int(now.timestamp()) - silent_s, "auth_failed": False, "parse_error_ts": []}
    return alerts.RuleContext(conn=conn, now=now, samples_24h=samples_frame([], []), collector_status=status, settings=settings)


def deficit(x):
    return {"max_deficit_f": x, "when": "2027-02-03T22:00:00+00:00", "to_f": 2.0, "indoor_f": 64.2, "setpoint_f": 68.0}


async def test_wont_keep_up_alert_once_per_event(conn, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up": alerts.RULES["wont_keep_up"]})
    answers = []
    monkeypatch.setattr(coldlimit, "outlook_cached", lambda c, now, tz: answers.pop(0))

    async def step(minutes, answer, silent_s=30):
        answers.append(answer)
        return await alerts.evaluate(conn, ctx_at(conn, NOW + timedelta(minutes=minutes), silent_s), http=None)

    first = await step(0, deficit(3.8))
    assert [a.kind for a in first] == ["wont_keep_up"] and first[0].click_path == "/cold" and first[0].priority == 4
    assert "3.8 degrees below the 68 F setting" in first[0].message and "Wed 17:00" in first[0].message
    assert await step(60, deficit(5.0)) == [], "same event: nothing more"
    assert await step(120, None) == [], "data missing: the event stays open, nothing sent"
    assert await step(180, deficit(4.0)) == [], "...so coming back with the shortfall is still the same event"
    assert await step(240, deficit(1.0)) == [], "a forecast without a shortfall ends it"
    assert await step(250, deficit(4.5)) == [], "a new shortfall inside the cooldown is not announced"
    again = await step(60 * 7, deficit(4.5))
    assert [a.kind for a in again] == ["wont_keep_up"], "a later, separate event is"
    assert conn.execute("SELECT COUNT(*) FROM alert WHERE kind = 'wont_keep_up'").fetchone()[0] == 2
    assert not answers


async def test_wont_keep_up_stays_quiet_when_data_is_incomplete(conn, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up": alerts.RULES["wont_keep_up"]})
    seen = []
    monkeypatch.setattr(coldlimit, "outlook_cached", lambda c, now, tz: seen.append(now) or deficit(6.0))
    stale = await alerts.evaluate(conn, ctx_at(conn, NOW, silent_s=3600), http=None)
    assert stale == [] and not seen, "the thermostat has been silent: not even looked at"
    monkeypatch.setattr(coldlimit, "outlook_cached", lambda c, now, tz: None)
    assert await alerts.evaluate(conn, ctx_at(conn, NOW), http=None) == []
    assert conn.execute("SELECT COUNT(*) FROM alert").fetchone()[0] == 0


async def test_wont_keep_up_threshold_is_two_degrees(conn, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up": alerts.RULES["wont_keep_up"]})
    monkeypatch.setattr(coldlimit, "outlook_cached", lambda c, now, tz: deficit(2.0))
    assert await alerts.evaluate(conn, ctx_at(conn, NOW), http=None) == []
    monkeypatch.setattr(coldlimit, "outlook_cached", lambda c, now, tz: deficit(2.1))
    assert len(await alerts.evaluate(conn, ctx_at(conn, NOW), http=None)) == 1


# ---- final review C, I3: setback and recovery hours do not count ------------------------------------------
@pytest.fixture(scope="module")
def setback_hours():
    """The crossing house (true limit 5 F at 68 F) with a 62 F night setback 23:00-06:00 local."""
    wx = synth.make_weather(60, START, seed=3, mean_f=24, swing_f=16, noise_f=8.0, wind_mph=0.0)
    t0 = wx.index[0] - pd.Timedelta(hours=1)
    times, vals = [t0], [68.0]
    for d in range(62):
        b = pd.Timestamp(START, tz="UTC") + pd.Timedelta(days=d)
        times += [b + pd.Timedelta(hours=4), b + pd.Timedelta(hours=11)]
        vals += [62.0, 68.0]
    sim = synth.simulate(crossing_house(), wx, pd.Series(vals, index=pd.DatetimeIndex(times)))
    return hourly_frame(sim.samples, wx, t0, wx.index[-1], known_until=wx.index[-1])


def test_empirical_limit_with_a_night_setback(setback_hours):
    """Recovery hours run flat out at mild temperatures and setback hours need less heat; counted, they put the
    limit at 12 F with an interval that excluded the true 5 F."""
    r = coldlimit.empirical(setback_hours, balance_point=60.0)
    assert r.ok and r.details["comfort_setpoint_f"] == 68.0
    assert r.values["limit_f"] == pytest.approx(5.0, abs=3.0)
    lo, hi = r.intervals["limit_f"]
    assert lo <= 5.0 <= hi


def test_held_at_comfort_drops_setback_and_recovery_hours():
    idx = pd.date_range("2027-01-04", periods=12, freq="1h", tz="UTC")
    sp = [68, 68, 62, 62, 62, 68, 68, 68, 68, 68, 68, 68]
    frame = pd.DataFrame({"heat_sp": np.array(sp, dtype=float), "mode_name": "heat"}, index=idx)
    held = coldlimit._held_at_comfort(frame).to_numpy()
    # hour 1 ends in the setback; 2-4 are the setback; the rise shows at 5 (it happened in hour 4): 4..7 recover
    assert held.tolist() == [True, False, False, False, False, False, False, False, True, True, True, True]
    assert coldlimit._held_at_comfort(frame.drop(columns="heat_sp")).all()


def test_physical_refusal_names_the_real_condition():
    fit = canned_fit()
    fit.params["q1"] = -fit.params["k_ua"] - 0.01
    assert "rises with the cold" in coldlimit.physical(fit, 68.0).refusal


# ---- early change-point estimates --------------------------------------------------------------------------
def _cp_heat(bp: float, early: bool) -> AnalysisResult:
    details = {"terms": [], "early": True, "days_have": 9, "days_needed": 21} if early else {"terms": []}
    return AnalysisResult(kind="cp_heat", ok=True, n=9 if early else 40, grade="C" if early else "B",
                          values={"b0": 0.0, "heat_loss_index": 10.0, "balance_point": bp}, details=details)


def test_an_early_heating_baseline_does_not_set_the_cold_limit_balance_point(conn, cold_hours):
    from types import SimpleNamespace
    t = int(pd.Timestamp("2027-03-01", tz="UTC").timestamp())
    inp = SimpleNamespace(conn=conn, hours=cold_hours, settings={"tz": "America/New_York"})
    assert coldlimit.stored_balance_point(conn) is None
    engine._save(conn, "cp_heat", _cp_heat(48.0, early=False), t - 86400 * 60, t - 86400, t)
    assert coldlimit.stored_balance_point(conn) == 48.0
    assert coldlimit.run_empirical(inp).details["balance_point_f"] == 48.0
    engine._save(conn, "cp_heat", _cp_heat(52.0, early=True), t - 86400 * 9, t, t)   # newer, but only an early estimate
    assert engine.latest(conn, "cp_heat").details["early"] is True
    assert coldlimit.stored_balance_point(conn) is None
    r = coldlimit.run_empirical(inp)
    assert r.details["balance_point_f"] == coldlimit.DEFAULT_BALANCE_F and "early estimate" in r.details["balance_point_note"]


# ---- peer-review fixes P-2 & N-8 ---------------------------------------------------------------------------
def test_p2_cannot_hold_flags_nan_safety_resolution_and_aux():
    idx = pd.date_range("2027-01-10", periods=11, freq="1h", tz="UTC")
    # First 3 hours establish CANNOT_HOLD_STABLE_H = 3 steady setpoint history.
    # 0.1 F resolution thermostat: >= 1.0 F deficit with non-rising Ti flags 1.0; rising Ti or NaN indoor/sp stays NaN/0.0
    fine = pd.DataFrame({
        "run_frac": [0.4, 0.4, 0.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 1.0],
        "indoor_temp": [68.0, 68.0, 68.0, 66.8, 66.5, 66.2, np.nan, 67.6, 67.6, 68.0, 68.0],
        "heat_sp": [68.0, 68.0, 68.0, 68.0, 68.0, 68.0, 68.0, 68.0, np.nan, 68.0, 68.0],
        "aux_frac": [0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.0, 0.35, 0.0, 0.0, 0.0],
        "mode_name": "heat",
    }, index=idx)
    flags = coldlimit._cannot_hold_flags(fine, "heat")
    assert flags.iloc[3] == 1.0                       # 1.2 F deficit and falling (66.8 -> 66.5) on 0.1 F sensor
    assert flags.iloc[4] == 1.0                       # 1.5 F deficit and falling (66.5 -> 66.2)
    assert np.isnan(flags.iloc[6])                    # NaN indoor_temp -> NaN (never False!)
    assert flags.iloc[7] == 1.0                       # aux_frac >= 0.25 at run_frac >= 0.98 with non-rising Ti -> exhaustion
    assert np.isnan(flags.iloc[8])                    # NaN setpoint -> NaN

    # Strip-assisted rising recovery hour (aux_frac >= 0.25, Ti rising 66.0 -> 68.0) must be NaN, not 0.0 holding
    rec = pd.DataFrame({
        "run_frac": [0.4, 0.4, 0.4, 1.0, 0.5],
        "indoor_temp": [68.0, 68.0, 68.0, 66.0, 68.0],
        "heat_sp": [68.0, 68.0, 68.0, 68.0, 68.0],
        "aux_frac": [0.0, 0.0, 0.0, 0.50, 0.0],
        "mode_name": "heat",
    }, index=idx[:5])
    assert np.isnan(coldlimit._cannot_hold_flags(rec, "heat").iloc[3])

    # 1.0 F integer thermostat requires >= 2.0 F deficit (66.0 vs 68.0), while steady 67.0 at 100% run is ambiguous (NaN)
    coarse = pd.DataFrame({
        "run_frac": [0.4, 0.4, 0.4, 1.0, 0.5, 1.0, 0.5],
        "indoor_temp": [68.0, 68.0, 68.0, 67.0, 67.0, 66.0, 66.0],
        "heat_sp": [68.0, 68.0, 68.0, 68.0, 68.0, 68.0, 68.0],
        "mode_name": "heat",
    }, index=idx[:7])
    cflags = coldlimit._cannot_hold_flags(coarse, "heat")
    assert np.isnan(cflags.iloc[3]) and cflags.iloc[4] == 0.0 and cflags.iloc[5] == 1.0 and cflags.iloc[6] == 0.0


def test_p2_empirical_has_no_nan_to_false_selection_bias(cold_hours):
    base = coldlimit.empirical(cold_hours, balance_point=60.0)
    assert base.ok
    # Append 250 qualifying dark cold hours with missing indoor_temp (NaN): cannot_hold fit must ignore them, not coerce to False
    extra_idx = pd.date_range(cold_hours.index[-1] + pd.Timedelta(hours=1), periods=250, freq="1h", tz="UTC")
    extra = pd.DataFrame({
        "run_frac": 1.0,
        "temp": -5.0,
        "sun_elevation": -15.0,
        "mode_name": "heat",
        "indoor_temp": np.nan,
        "heat_sp": 68.0,
    }, index=extra_idx)
    combined = pd.concat([cold_hours, extra])
    r = coldlimit.empirical(combined, balance_point=60.0)
    assert r.ok
    assert r.values["cannot_hold_f"] == pytest.approx(base.values["cannot_hold_f"], abs=0.5)


def test_n8_initial_rc_state_uses_kalman_last_state(db_mild):
    conn = db.connect(db_mild)
    try:
        fit = canned_fit()
        x0 = coldlimit._initial_rc_state(conn, fit, NOW_DB, "America/New_York", "heat", 68.0)
        assert len(x0) == 2 and all(np.isfinite(x0))
        # Deep thermal mass state differs from instantaneous rounded air reading after diurnal weather swings
        assert x0[0] != x0[1]
    finally:
        conn.close()
