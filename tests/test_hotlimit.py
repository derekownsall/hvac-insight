"""The cooling mirror of the cold limit: hot limit (measured and from the thermal model), hold time, the 7-day
forecast, the weather page, the Now card, the rail and the two cooling alerts. Synthetic data; canned thermal fit."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import synth
from hvac import alerts, config, db, runner
from hvac.analysis import engine, hotlimit, rc_model
from hvac.analysis.frames import hourly_frame, samples_frame
from hvac.analysis.stats import AnalysisResult
from hvac.web import app as webapp
from hvac.weather.store import upsert_weather

START = "2027-06-07"
CA, UA, GAINS, SP = 3000.0, 250.0, 1500.0, 74.0
NO_SUN = np.zeros(5)


def removal(to):
    """BTU/h the cooling removes: with 74 F inside and no sun it meets the heat getting in at 100 F."""
    return 8000.0 - 100.0 * (np.asarray(to) - 100.0)


def canned_fit(cov_scale: float = 0.03) -> rc_model.RCFit:
    th = rc_model.default_params("cool")
    p = {n: float(th[i]) for i, n in enumerate(rc_model.PARAM_NAMES)}
    p.update(
        k_ua=UA / CA, k_inf=0.0, r_m=30000.0 / CA, k_m=1 / (0.004 * CA), c_off=0.0,
        q0=-float(removal(32.0)) / CA, q1=100.0 / CA,
        g_night=GAINS / CA, g_morning=GAINS / CA, g_day=GAINS / CA, g_evening=GAINS / CA,
        a_n=0.0, a_e=0.0, a_s=0.0, a_w=0.0, a_roof=10 * synth.BTUH_PER_FT2_PER_WM2 / CA,
    )
    cov = np.zeros((len(rc_model.PARAM_NAMES),) * 2)
    for name in ("k_ua", "q0", "q1"):
        cov[rc_model.P[name], rc_model.P[name]] = (cov_scale * abs(p[name])) ** 2
    nan = float("nan")
    return rc_model.RCFit(structure="2R2C", params=p, cov=cov, loglik=nan, bic=nan, n_obs=1000, holdout_rmse_1step=nan,
                          holdout_rmse_24h=nan, tau_h=12.0, converged=True, mode="cool")


def canned_result() -> AnalysisResult:
    fit = canned_fit()
    values = {n: v for n, v in fit.params.items() if n != "log_qproc"}
    values["tau_h"] = fit.tau_h
    intervals = {n: (fit.params[n] - rc_model.CI_LEVEL * fit.sd(n), fit.params[n] + rc_model.CI_LEVEL * fit.sd(n))
                 for n in ("k_ua", "q0", "q1")}
    return AnalysisResult(kind="rc_cool", ok=True, n=30, grade="B", values=values, intervals=intervals,
                          details={"structure": fit.structure, "log_qproc": fit.params["log_qproc"]})


# ---- measured hours ----------------------------------------------------------------------------------------
def hour_frame(n=600, limit=100.0, seed=1):
    """Daytime cooling hours whose run fraction reaches 1.0 at ``limit`` (the upper quantile of the noise)."""
    idx = pd.date_range("2027-06-07", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    temp = rng.uniform(70.0, 93.0, n)
    run = np.clip((temp - (limit - 40.0)) / 40.0 + rng.normal(0, 0.02, n), 0, 1)
    return pd.DataFrame({"run_frac": run, "temp": temp, "sun_elevation": 40.0, "mode_name": "cool", "cool_sp": 74.0}, index=idx)


def test_empirical_hot_limit():
    r = hotlimit.empirical(hour_frame(), balance_point=65.0)
    assert r.ok and r.kind == "hot_limit_emp"
    assert r.values["limit_f"] == pytest.approx(99.0, abs=2.0) and r.values["slope_per_f"] > 0
    lo, hi = r.intervals["limit_f"]
    assert lo <= r.values["limit_f"] <= hi
    assert r.details["extrapolated"] and r.values["hottest_f"] < r.values["limit_f"]
    assert r.details["comfort_setpoint_f"] == 74.0


def test_empirical_refusals():
    frame = hour_frame(150)
    frame["temp"] = np.where(np.arange(150) < 5, 90.0, 80.0)
    r = hotlimit.empirical(frame, 65.0)
    assert not r.ok and "need 7 more hours above 85 °F" in r.refusal and r.n == 150
    assert "need 40 more daytime cooling hours and 7 more hours above 85 °F" in hotlimit.empirical(frame.iloc[:60], 65.0).refusal
    spoiled = frame.copy()
    spoiled.loc[spoiled.index[:50], "sun_elevation"] = -5.0
    spoiled.loc[spoiled.index[50:70], "mode_name"] = "heat"
    spoiled.loc[spoiled.index[70:80], "run_frac"] = np.nan
    assert hotlimit.empirical(spoiled, 65.0).n == 70
    assert not hotlimit.empirical(pd.DataFrame()).ok
    flat = hour_frame(300)
    flat["run_frac"] = 0.3
    got = hotlimit.empirical(flat, 65.0)
    assert not got.ok and "does not run more as it gets hotter" in got.refusal


def test_raised_and_catching_up_hours_do_not_count():
    idx = pd.date_range("2027-06-07", periods=12, freq="1h", tz="UTC")
    sp = [74, 74, 82, 82, 82, 74, 74, 74, 74, 74, 74, 74]
    frame = pd.DataFrame({"cool_sp": np.array(sp, dtype=float), "mode_name": "cool"}, index=idx)
    assert hotlimit.comfort_setpoint(frame) == 74.0, "raising it while away does not raise the usual setting"
    held = hotlimit._held_at_comfort(frame).to_numpy()
    assert held.tolist() == [True, False, False, False, False, False, False, False, True, True, True, True]


# ---- thermal model -----------------------------------------------------------------------------------------
def test_physical_hot_limit():
    fit = canned_fit()
    dull = hotlimit.physical(fit, SP, NO_SUN)
    assert dull.ok and dull.kind == "hot_limit_phys"
    assert dull.values["limit_f"] == pytest.approx(100.0, abs=0.01)
    lo, hi = dull.intervals["limit_f"]
    assert lo < 100.0 < hi
    sunny = hotlimit.physical(fit, SP, np.array([0, 0, 0, 0, 800.0]))
    assert sunny.values["limit_f"] < 95 and sunny.values["limit_nosun_f"] == pytest.approx(100.0, abs=0.01)
    assert hotlimit.physical(fit, 78.0, NO_SUN).values["limit_f"] > 100, "a higher setting is held to a hotter day"
    bad = canned_fit()
    bad.params["q1"] = -bad.params["k_ua"] - 0.01
    assert not hotlimit.physical(bad, SP, NO_SUN).ok


def test_hold_time_warming():
    fit = canned_fit()
    holds = [hotlimit.hold_time(fit, SP, to, NO_SUN) for to in (90.0, 100.0, 115.0)]
    assert all(v is not None for v in holds) and holds == sorted(holds, reverse=True)
    assert hotlimit.hold_time(fit, SP, 100.0, np.array([0, 0, 0, 0, 800.0])) < holds[1], "sun warms it sooner"
    assert hotlimit.hold_time(fit, SP, 72.0, NO_SUN) is None, "it never gets 10 degrees warmer"


def test_muggy_air_lowers_the_hot_limit():
    fit = canned_fit()
    fit.params["q_w"], fit.w_ref = 0.05, 10.0
    typical = hotlimit.physical(fit, SP, NO_SUN, out_w=10.0).values["limit_f"]
    assert typical == pytest.approx(100.0, abs=0.01)
    assert hotlimit.physical(fit, SP, NO_SUN, out_w=16.0).values["limit_f"] < typical - 1
    fh = weather_hours(100.0, n=72).assign(rh=70.0, pressure=1013.0)
    muggy = hotlimit.forecast(fit, None, fh, (SP, SP), pd.Series(SP, index=fh.index))
    dry = hotlimit.forecast(fit, None, fh.assign(rh=10.0), (SP, SP), pd.Series(SP, index=fh.index))
    assert muggy["over_f"].iloc[-1] > dry["over_f"].iloc[-1]


def weather_hours(temp, n=168, start="2027-07-10T00:00"):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq="1h", name="ts")
    return pd.DataFrame({"temp": temp, "wind": 0.0, "ghi": 0.0, "wall_n": 0.0, "wall_e": 0.0, "wall_s": 0.0, "wall_w": 0.0}, index=idx)


def test_forecast_hot_spell_and_recovery():
    fh = weather_hours(np.where(np.arange(168) >= 48, 115.0, 88.0))
    out = hotlimit.forecast(canned_fit(), None, fh, (SP, SP), pd.Series(SP, index=fh.index))
    assert out["over_f"].iloc[:48].max() < 1.0 and out["over_f"].iloc[72:].max() > 5.0
    assert out["sim_min"].iloc[-24:].min() > 55
    sp = pd.Series(np.where(np.arange(72) % 24 < 8, 82.0, SP), index=fh.index[:72])
    back = hotlimit.forecast(canned_fit(), None, fh.iloc[:72].assign(temp=90.0), (82.0, 82.0), sp)
    falls = np.nonzero(np.diff(sp.to_numpy(), prepend=82.0) <= -1.0)[0]
    assert list(falls) == [8, 32, 56] and all(back["recovering"].iloc[i:i + 3].all() for i in falls)
    assert back["over_f"].iloc[8] > 2.0


def test_setpoint_from_history_uses_cooling_hours_only():
    idx = pd.date_range("2027-07-01", periods=48, freq="1h", tz="UTC")
    hours = pd.DataFrame({"cool_sp": 90.0, "mode_name": "heat"}, index=idx)
    future = idx + pd.Timedelta(days=7)
    assert hotlimit.setpoint_from_history(hours, future, current=74.0).eq(74.0).all()


# ---- a synthetic summer in a database ----------------------------------------------------------------------
NOW_DB = datetime(2027, 7, 8, 14, 0, tzinfo=timezone.utc)   # 10:00 local
T0 = pd.Timestamp("2027-06-07T00:00", tz="UTC")


def cooled_house(wx: pd.DataFrame) -> synth.SynthResult:
    """A minute-by-minute cooled house (independent of rc_model), sampled like the thermostat reports."""
    minutes = pd.date_range(wx.index[0] - pd.Timedelta(hours=1), wx.index[-1], freq="1min")
    to = wx["temp"].reindex(wx.index.union(minutes)).interpolate(method="time").bfill().reindex(minutes).to_numpy()
    ti = tm = SP
    on, last, stamps, rows, changed = False, None, [], [], None
    for i, t in enumerate(minutes):
        if on and ti <= SP - 0.5:
            on = False
        elif not on and ti >= SP + 0.5:
            on = True
        secs = int(t.timestamp())
        key = (float(np.floor(ti + 0.5)), on)
        if last is None or key[1] != last[1]:
            changed = secs
        if key != last or i == len(minutes) - 1:
            stamps.append(secs)
            rows.append((key[0], 50.0, 2, 66.0, SP, int(on), int(on), on, False, 1, False, "synth", changed))
            last = key
        q = -max(float(removal(to[i])), 8000.0) if on else 0.0
        d_ti = (UA * (to[i] - ti) + (tm - ti) / 0.004 + GAINS + q) / CA
        tm += (ti - tm) / 0.004 / 30000.0 / 60
        ti += d_ti / 60
    return synth.SynthResult(samples=samples_frame(stamps, rows), truth=pd.DataFrame(), cycles_truth=pd.DataFrame())


@pytest.fixture(scope="module")
def summer():
    wx = synth.make_weather(32, "2027-06-07", seed=2, mean_f=84, swing_f=18, noise_f=4.0, wind_mph=0.0)
    wx = wx[wx.index <= pd.Timestamp(NOW_DB)]
    return wx, cooled_house(wx)


def make_db(path, summer, future_temp):
    wx, sim = summer
    conn = db.connect(path)
    try:
        synth.write_to_db(conn, sim, wx)
        if future_temp is not None:
            fut = synth.make_weather(9, "2027-07-08", seed=5, mean_f=future_temp, swing_f=0.0, noise_f=0.0, wind_mph=0.0, sun=False)
            upsert_weather(conn, fut[fut.index > pd.Timestamp(NOW_DB)], "1h", "forecast")
        t = int(NOW_DB.timestamp())
        engine._save(conn, "rc_cool", canned_result(), t - 30 * 86400, t, t)
        engine._save(conn, "hot_limit_phys", hotlimit.physical(canned_fit(), SP, NO_SUN), t - 30 * 86400, t, t)
    finally:
        conn.close()
    return path


@pytest.fixture(scope="module")
def db_hot(tmp_path_factory, summer):
    return make_db(tmp_path_factory.mktemp("hot") / "hvac.sqlite3", summer, 115.0)


@pytest.fixture(scope="module")
def db_mild(tmp_path_factory, summer):
    return make_db(tmp_path_factory.mktemp("mild") / "hvac.sqlite3", summer, 82.0)


def get_client(path, now=NOW_DB):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx, now=lambda: now), raise_server_exceptions=False)


def test_outlook_from_the_database(db_hot, db_mild):
    for path, hot in ((db_hot, True), (db_mild, False)):
        conn = db.connect(path)
        try:
            frame, why = hotlimit.build_forecast(conn, NOW_DB)
            assert why is None and len(frame) >= 160
            out = hotlimit.keep_up_outlook(conn, NOW_DB)
            assert (out["max_over_f"] > hotlimit.DEFICIT_ALERT_F) is hot
            assert hotlimit.cooling_weather(conn, NOW_DB)
        finally:
            conn.close()


def test_weather_page_now_card_and_rail_in_summer(db_hot):
    c = get_client(db_hot)
    j = c.get("/api/cold").json()
    hot = j["hot"]
    assert j["season"] == "cooling" and hot["physical"]["values"]["limit_f"] == pytest.approx(100.0, abs=0.01)
    assert hot["day"]["day"] == "today" and hot["day"]["high_f"] == pytest.approx(115.0, abs=1.0) and hot["day"]["hold_h"] > 0
    assert hot["forecast"]["ok"] and max(d["max_over_f"] for d in hot["forecast"]["days"]) > 2
    assert not j["forecast"]["ok"], "the heating side says it cannot forecast"
    assert "NaN" not in c.get("/api/cold").text
    page = c.get("/cold").text
    assert "hot-forecast" in page and "cold-forecast" in page
    now = c.get("/api/now").json()
    assert now["hot"]["day"]["ok"] and now["hot"]["limit"]["kind"] == "hot_limit_phys"
    marks = {m["kind"]: m for m in c.get("/api/rail").json()["markers"]}
    assert marks["hotlimit"]["temp"] == 100.0 and marks["high"]["label"] == "today's high"


def test_evening_asks_about_tomorrow(db_hot):
    now = get_client(db_hot, datetime(2027, 7, 8, 23, 0, tzinfo=timezone.utc)).get("/api/now").json()
    assert now["hot"]["day"]["day"] == "tomorrow" and now["hot"]["day"]["ok"]


def test_pages_with_no_data(tmp_path):
    path = tmp_path / "empty.sqlite3"
    db.connect(path).close()
    c = get_client(path)
    j = c.get("/api/cold").json()
    assert j["season"] == "heating" and not j["hot"]["physical"]["ok"] and not j["hot"]["day"]["ok"]
    assert not j["hot"]["forecast"]["ok"] and "cooling thermal model" in j["hot"]["forecast"]["message"]
    assert c.get("/api/now").json()["hot"] is None
    assert not {"hotlimit", "high"} & {m["kind"] for m in c.get("/api/rail").json()["markers"]}


def test_engine_hooks(db_mild, conn):
    assert engine._SPECS["hot_limit_emp"].window_days == 365 and "hot_limit_phys" in engine.ANALYSES
    t = pd.Timestamp(NOW_DB)
    c = db.connect(db_mild)
    try:
        inp = engine._make_input(c, t - pd.Timedelta(days=30), t, t - pd.Timedelta(days=30), engine._settings(c))
        r = hotlimit.run_physical(inp)
        assert r.ok and r.values["setpoint_f"] == SP and r.values["limit_f"] < r.values["limit_nosun_f"]
        emp = hotlimit.run_empirical(inp)
        assert emp.ok and emp.values["limit_f"] > 90
    finally:
        c.close()
    empty = engine._make_input(conn, T0, t, T0, engine._settings(conn))
    assert "cooling thermal model" in hotlimit.run_physical(empty).refusal


# ---- alerts ------------------------------------------------------------------------------------------------
NOW = datetime(2027, 7, 8, 18, 0, tzinfo=timezone.utc)


def ctx_at(conn, now, samples=None, muted="wont_keep_up_cool,falling_behind_cool"):
    settings = {k: config.get_setting(conn, k) for k in config.DEFAULTS}
    settings["alerts_muted"] = muted
    status = {"connected": True, "last_event_ts": int(now.timestamp()) - 30, "auth_failed": False, "parse_error_ts": []}
    return alerts.RuleContext(conn=conn, now=now, samples_24h=samples_frame([], []) if samples is None else samples,
                              collector_status=status, settings=settings)


def window_samples(temps, mode=2, running=1, sp=74.0):
    end = int(NOW.timestamp())
    stamps = [end - 3600, end - 1800, end - 600]
    rows = [(t, 50.0, mode, 68.0, sp, running, running, bool(running), False, 1, False, "x", end - 3600) for t in temps]
    return samples_frame(stamps, rows)


def test_falling_behind_cool(conn):
    got = alerts.falling_behind_cool(ctx_at(conn, NOW, window_samples([77.0, 77.0, 77.0])))
    assert len(got) == 1 and "3.0 degrees above its 74 F setting" in got[0].message
    ok = [([79.0, 78.0, 76.5], 2, 1),   # cooling down
          ([75.0, 75.0, 75.0], 2, 1),   # within 2 degrees
          ([77.0, 77.0, 77.0], 2, 0),   # not running
          ([77.0, 77.0, 77.0], 1, 1)]   # heating
    for temps, mode, running in ok:
        assert alerts.falling_behind_cool(ctx_at(conn, NOW, window_samples(temps, mode, running))) == []
    assert alerts.falling_behind(ctx_at(conn, NOW, window_samples([77.0, 77.0, 77.0]))) == []


async def test_wont_keep_up_cool_alert(conn, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up_cool": alerts.RULES["wont_keep_up_cool"]})
    answers = []
    monkeypatch.setattr(hotlimit, "outlook_cached", lambda c, now, tz: answers[-1])

    def outlook(over):
        return {"max_over_f": over, "when": "2027-07-08T22:00:00+00:00", "to_f": 104.0, "indoor_f": 78.0, "setpoint_f": 74.0}

    async def step(minutes, answer):
        answers.append(answer)
        return await alerts.evaluate(conn, ctx_at(conn, NOW + timedelta(minutes=minutes)), http=None)

    assert await step(0, outlook(2.0)) == []
    first = await step(5, outlook(4.0))
    assert first[0].click_path == "/cold" and "4.0 degrees above the 74 F setting" in first[0].message
    assert await step(60, outlook(5.0)) == []
    assert await step(120, None) == [], "cannot be judged: the episode stays open"
    assert await step(180, outlook(1.0)) == []
    assert [a.kind for a in await step(7 * 60, outlook(4.0))] == ["wont_keep_up_cool"]


async def test_wont_keep_up_cool_ends_when_the_heat_is_on(conn, monkeypatch):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up_cool": alerts.RULES["wont_keep_up_cool"]})
    monkeypatch.setattr(hotlimit, "outlook_cached", lambda c, now, tz: pytest.fail("not looked at while heating"))
    alerts._set_active(conn, "wont_keep_up_cool", True)
    with conn:
        conn.execute("INSERT INTO sample(ts, mode) VALUES (?, 1)", (int(NOW.timestamp()) - 60,))
    assert await alerts.evaluate(conn, ctx_at(conn, NOW), http=None) == []
    assert not alerts._is_active(conn, "wont_keep_up_cool")


def test_design_high_in_normals():
    from hvac.weather.typical_year import design_temperature_1

    assert design_temperature_1(pd.DataFrame({"temp": np.arange(101.0)})) == pytest.approx(99.0)
