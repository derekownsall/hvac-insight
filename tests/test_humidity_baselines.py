"""Outdoor moisture in the cooling baseline, the month figures and the cooling thermal model; the night-time cooling baseline."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import db
from hvac.analysis import changepoint, cooling, engine, humidity, normal_year, rc_model as rc
from hvac.analysis.changepoint import fit_cooling, fit_cooling_night, fit_heating, predict
from hvac.analysis.frames import load_days, samples_frame
from hvac.analysis.stats import AnalysisResult
from hvac.weather.psychro import humidity_ratio


def cooling_days(n=90, seed=0, per_gkg=12.0, noise=5.0, start="2027-06-01") -> pd.DataFrame:
    """Daily rows made exactly from the model: 20 minutes per degree-day above 68 F, plus ``per_gkg`` minutes per g/kg."""
    rng = np.random.default_rng(seed)
    out = rng.uniform(62, 88, n)
    w = rng.uniform(7, 17, n)
    y = 15 + 20 * np.maximum(0, out - 68) + per_gkg * (w - np.median(w)) + rng.normal(0, noise, n)
    return pd.DataFrame(
        {"runtime_cool_min": y, "runtime_heat_min": 0.0, "out_mean": out, "out_w": w, "wind_mean": rng.uniform(2, 10, n),
         "sun_kwh": rng.uniform(2, 7, n), "setpoint_mean": 75.0, "season": "cooling",
         "excluded_reason": pd.Series([None] * n, dtype="object")},
        index=pd.date_range(start, periods=n, freq="D", name="date"),
    )


# ---- the baseline ------------------------------------------------------------------------------------
def test_cooling_baseline_finds_what_moisture_costs_and_predicts_with_it():
    days = cooling_days()
    r = fit_cooling(days)
    assert r.ok, r.refusal
    assert r.values["humidity_coef"] == pytest.approx(12.0, abs=1.0) and r.values["heat_gain_index"] == pytest.approx(20.0, abs=0.7)
    assert r.intervals["humidity_coef"][0] > 0 and "humidity" in r.details["terms"]
    muggy = predict(r, days.assign(out_w=days["out_w"] + 3))
    assert (muggy - predict(r, days)).to_numpy() == pytest.approx(3 * r.values["humidity_coef"])
    assert predict(r, days.drop(columns="out_w")).isna().all()      # never guessed


def test_the_moisture_term_is_dropped_when_the_data_cannot_carry_it():
    days = cooling_days(per_gkg=0.0)
    flat = fit_cooling(days.assign(out_w=11.0))
    assert flat.ok and flat.details["dropped_terms"]["humidity"] == "no variation" and flat.values["humidity_coef"] is None
    absent = fit_cooling(days.drop(columns="out_w"))
    assert absent.ok and absent.details["dropped_terms"]["humidity"] == "missing data"
    assert predict(absent, days.drop(columns="out_w")).notna().all()
    early = fit_cooling(days.iloc[:10])
    assert early.ok and early.details["early"] and "humidity" in early.details["dropped_terms"]


def test_heating_has_no_moisture_term():
    days = cooling_days().assign(season="heating", snow_depth_mean=0.0)
    days["runtime_heat_min"] = 10 * np.maximum(0, 80 - days["out_mean"])
    r = fit_heating(days)
    assert r.ok and "humidity_coef" not in r.values and "humidity" not in {*r.details["terms"], *r.details["dropped_terms"]}


# ---- the day rows ------------------------------------------------------------------------------------
def test_days_keep_the_outdoor_moisture_and_old_rows_are_rebuilt_once(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    wx = synth.make_weather(12, "2027-01-04", seed=2)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp("2027-01-04", tz="UTC")]))
    synth.write_to_db(conn, synth.simulate(synth.House(), wx, sp), wx)
    now = datetime(2027, 1, 16, tzinfo=timezone.utc)
    engine.run_nightly(conn, now)
    days = load_days(conn, datetime(2027, 1, 5, tzinfo=timezone.utc), now)
    full = days[days["out_mean"].notna()]
    expect = 1000 * humidity_ratio(full["out_mean"].to_numpy(), 60.0, 1013.0)   # the synthetic air is 60 % throughout
    assert full["out_w"].to_numpy() == pytest.approx(expect, rel=0.05)
    with conn:  # as stored by the version before
        for date, data in conn.execute("SELECT date, data_json FROM day").fetchall():
            old = {k: v for k, v in json.loads(data).items() if k != "out_w"}
            conn.execute("UPDATE day SET data_json = ? WHERE date = ?", (json.dumps(old), date))
    engine.run_nightly(conn, now)
    assert load_days(conn, datetime(2027, 1, 5, tzinfo=timezone.utc), now)["out_w"].notna().all()
    conn.close()


# ---- the typical year --------------------------------------------------------------------------------
def typical_year(rh=60.0) -> pd.DataFrame:
    idx = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    season = np.sin(2 * np.pi * (np.arange(8760) / 8760 - 0.3))
    return pd.DataFrame({"temp": 55 + 25 * season, "rh": rh, "pressure": 1013.0, "wind": 6.0, "ghi": 150.0, "snow_depth": 0.0}, index=idx)


def test_the_typical_year_counts_moisture_and_leaves_cooling_out_without_it():
    heat = AnalysisResult(kind="cp_heat", ok=True, n=60, grade="B", values={"b0": 0.0, "heat_loss_index": 20.0, "balance_point": 55.0},
                          details={"terms": []})
    cool = AnalysisResult(kind="cp_cool", ok=True, n=90, grade="B",
                          values={"b0": 0.0, "heat_gain_index": 20.0, "balance_point": 65.0, "humidity_coef": 10.0},
                          details={"terms": ["humidity"], "humidity_ref": 8.0})
    dry = normal_year.rate(heat, cool, typical_year(50.0), "America/New_York")
    damp = normal_year.rate(heat, cool, typical_year(80.0), "America/New_York")
    assert damp.values["cooling_hours"] > dry.values["cooling_hours"] + 10
    assert damp.values["heating_hours"] == pytest.approx(dry.values["heating_hours"])
    none = normal_year.rate(heat, cool, typical_year(np.nan), "America/New_York")
    assert none.ok and none.values["cooling_hours"] is None and "humidity" in none.details["cooling_note"]


# ---- month by month ----------------------------------------------------------------------------------
def test_months_are_compared_at_the_same_mugginess():
    def month(start, w):
        days = cooling_days(30, start=start, per_gkg=0.0)
        days["out_mean"], days["out_w"] = 75.0, w
        days["runtime_cool_min"] = 200.0 + 12.0 * (w - cooling.REFERENCE_GKG)
        return days.assign(out_max=85.0, indoor_mean=75.0, indoor_rh_mean=50.0)

    days = pd.concat([month("2027-07-01", 8.0), month("2028-07-01", 16.0)])
    dry, damp = cooling.monthly(days, 12.0)
    assert damp["min_per_degree_day"] > dry["min_per_degree_day"] + 5
    assert damp["adjusted_min_per_degree_day"] == dry["adjusted_min_per_degree_day"] == 20.0
    assert damp["muggy_dew_point_f"] > 65 > 55 > dry["muggy_dew_point_f"]
    assert cooling.monthly(days)[0]["adjusted_min_per_degree_day"] is None          # no baseline has shown the cost
    unknown = cooling.monthly(days.drop(columns="out_w"), 12.0)[0]
    assert unknown["adjusted_min_per_degree_day"] is None and unknown["muggy_dew_point_f"] is None


def test_the_moisture_cost_comes_only_from_a_baseline_that_shows_it():
    def fit(coef, lo, early=False):
        return AnalysisResult(kind="cp_cool", ok=True, values={"humidity_coef": coef}, intervals={"humidity_coef": (lo, coef + 2)},
                              details={"early": early})

    assert cooling.humidity_cost([fit(9.0, 7.0), fit(3.0, -1.0), AnalysisResult.refuse("cp_cool", "no")]) == 9.0
    assert cooling.humidity_cost([fit(3.0, -1.0), fit(8.0, 6.0, early=True)]) is None
    assert humidity.dew_point_of_moisture(float(humidity.moisture_gkg(62.0, 100.0))) == pytest.approx(62.0, abs=0.01)


# ---- night-time cooling ------------------------------------------------------------------------------
def summer_hours(nights, mode="cool", seed=0, mean_lo=66.0, mean_hi=88.0) -> pd.DataFrame:
    """Hourly rows: dark 20:00-06:00; runtime after dark is 30 min per degree-day above 68 F."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2027-06-01 12:00", periods=nights * 24, freq="1h", tz="UTC", name="ts")
    hod = idx.hour.to_numpy()
    means = rng.uniform(mean_lo, mean_hi, nights + 1)
    temp = means[((idx - idx[0]) // pd.Timedelta(days=1)).to_numpy()] + rng.normal(0, 0.5, len(idx))
    run = np.clip(30 * np.maximum(0, temp - 68) / 24 / 60 + rng.normal(0, 0.003, len(idx)), 0, 1)
    dark = (hod >= 20) | (hod < 6)
    return pd.DataFrame({"temp": temp, "run_frac": run, "sun_elevation": np.where(dark, -20.0, 30.0), "mode_name": mode}, index=idx)


def test_night_time_cooling_baseline():
    r = fit_cooling_night(summer_hours(40))
    assert r.ok and r.kind == "cp_cool_night", r.refusal
    assert r.values["heat_gain_index"] == pytest.approx(30.0, abs=2.0) and r.values["balance_point"] == pytest.approx(68.0, abs=1.5)
    assert r.intervals["heat_gain_index"][0] <= 30.5 and r.intervals["heat_gain_index"][1] >= 29.5 and r.details["season"] == "cooling"
    early = fit_cooling_night(summer_hours(10))
    assert early.ok and early.details["early"] and early.grade in ("C", "insufficient")
    few = fit_cooling_night(summer_hours(4))
    assert not few.ok and "night-time cooling model" in few.refusal
    assert not fit_cooling_night(summer_hours(40, mode="heat")).ok        # heating nights are not cooling nights
    assert not changepoint.fit_heating_night(summer_hours(40)).ok


# ---- thermal model -----------------------------------------------------------------------------------
LOAD_BTUH_PER_GKG = 900.0    # capacity lost to drying, of 30,000 BTU/h: 3 % per g/kg


def cooling_house(load: float, days: int = 21, seed: int = 1):
    """A two-node house with an air conditioner, stepped by minute (independent of rc_model); the day's outdoor
    moisture wanders independently of the temperature and takes ``load`` BTU/h per g/kg off the sensible output."""
    rng = np.random.default_rng(seed + 100)
    wx = synth.make_weather(days, "2027-06-28", seed=seed, mean_f=82, swing_f=18, noise_f=6.0)
    minutes = pd.date_range(wx.index[0] - pd.Timedelta(hours=1), wx.index[-1], freq="1min")
    n = len(minutes)

    def at(s, grid):
        return s.reindex(s.index.union(grid)).interpolate("time").bfill().reindex(grid)

    temp, wind = at(wx["temp"], minutes).to_numpy(), at(wx["wind"], minutes).to_numpy()
    held = wx.reindex(minutes, method="bfill")
    h = synth.House()
    solar = synth.BTUH_PER_FT2_PER_WM2 * (sum(h.aperture[k] * held[f"wall_{k}"].fillna(0) for k in "nesw")
                                          + h.aperture["roof"] * held["ghi"].fillna(0)).to_numpy()
    daily = np.empty(days + 2)
    daily[0] = 12.0
    for i in range(1, len(daily)):
        daily[i] = 12 + 0.5 * (daily[i - 1] - 12) + rng.normal(0, 3.0)
    daily = np.clip(daily, 6, 19)
    wet = lambda grid: np.interp((grid - minutes[0]) / pd.Timedelta(days=1), np.arange(len(daily)), daily)  # noqa: E731
    w = wet(minutes)
    ti, tm, sp, on = 75.0, 75.0, 75.0, False
    noise = rng.normal(0, 0.05, n)
    ti_arr, on_arr = np.empty(n), np.zeros(n, dtype=bool)
    for i in range(n):
        reading = ti + noise[i]
        if on and reading <= sp - 0.5:
            on = False
        elif not on and reading >= sp + 0.5:
            on = True
        q = -(30000 - 150 * (temp[i] - 82) - load * (w[i] - 10)) if on else 0.0
        ti_arr[i], on_arr[i] = ti, on
        ua = h.ua + h.ua_inf_per_mph * wind[i]
        d_ti = (ua * (temp[i] - ti) + (tm - ti) / h.rm + h.gains_btuh + solar[i] + q) / h.ca
        d_tm = (ti - tm) / h.rm / h.cm
        ti, tm = ti + d_ti / 60, tm + d_tm / 60
    reading_q = np.floor(ti_arr + noise + 0.5)
    secs = ((minutes - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    changed = np.ones(n, dtype=bool)
    changed[1:] = (reading_q[1:] != reading_q[:-1]) | (on_arr[1:] != on_arr[:-1])
    toggled = np.ones(n, dtype=bool)
    toggled[1:] = on_arr[1:] != on_arr[:-1]
    last = np.maximum.accumulate(np.where(toggled, secs, 0))
    rows_at = np.nonzero(changed)[0].tolist()
    if rows_at[-1] != n - 1:
        rows_at.append(n - 1)
    samples = samples_frame(
        [int(secs[i]) + 3 for i in rows_at],
        [(float(reading_q[i]), 45.0, 2, 68.0, sp, int(on_arr[i]), int(on_arr[i]), bool(on_arr[i]), False, 1, False, "synth", int(last[i]))
         for i in rows_at],
    )
    grid = pd.date_range(minutes[0], minutes[-1], freq="5min")
    wx5 = wx.reindex(grid, method="bfill")
    wx5["temp"], wx5["wind"] = at(wx["temp"], grid), at(wx["wind"], grid)
    # relative humidity that gives this moisture at this temperature
    wx5["rh"] = 100 * wet(grid) / humidity.moisture_gkg(wx5["temp"].to_numpy(), np.full(len(grid), 100.0), wx5["pressure"].to_numpy())
    return rc.build_inputs(samples, wx5, minutes[0], minutes[-1], synth.TZ, "cool")


def test_the_cooling_thermal_model_recovers_a_moisture_load():
    x = cooling_house(LOAD_BTUH_PER_GKG)
    split = int(len(x) * 0.8)
    f = rc.fit(rc.slice_inputs(x, 0, split), "2R2C", n_starts=1, compute_cov=False)
    assert f.converged and f.w_ref is not None
    share = f.params["q_w"] / -(f.params["q0"] + f.params["q1"] * (82 - 32))
    assert share == pytest.approx(LOAD_BTUH_PER_GKG / 30000, rel=0.15)
    plain_x = rc.slice_inputs(x, 0, len(x))
    plain_x.out_w = None
    plain = rc.fit(rc.slice_inputs(plain_x, 0, split), "2R2C", n_starts=1, compute_cov=False)
    assert rc.holdout_metrics(f, x, split)[1] < 0.8 * rc.holdout_metrics(plain, plain_x, split)[1]
    # and it reaches the simulation: a muggier spell means more running
    hours = lambda w: rc.simulate(f, x.to, x.wind, x.sun, x.period, x.setpoint, (75.0, 75.0), "cool",  # noqa: E731
                                  substeps=1, out_w=np.full(len(x), w)).run.sum()
    assert hours(16.0) > 1.05 * hours(8.0)


def test_the_moisture_term_does_no_harm_without_a_load():
    x = cooling_house(0.0)
    f = rc.fit(x, "2R2C", n_starts=1, compute_cov=False)
    plain_x = rc.slice_inputs(x, 0, len(x))
    plain_x.out_w = None
    plain = rc.fit(plain_x, "2R2C", n_starts=1, compute_cov=False)
    assert f.params["q_w"] / -f.params["q0"] < 0.004 and plain.params["q_w"] == 0.0 and plain.w_ref is None
    for name in ("k_ua", "q0", "q1"):
        assert f.params[name] == pytest.approx(plain.params[name], rel=0.03)


def test_fits_stored_before_the_moisture_term_still_load():
    n = len(rc.PARAM_NAMES) - 1
    stored = AnalysisResult(kind="rc_cool", ok=True, n=30, values={"k_ua": 0.08, "q0": -12.0},
                            details={"structure": "2R2C", "param_cov": (0.01 * np.eye(n)).tolist()})
    f = rc.fit_from_result(stored, "cool")
    assert f.cov.shape == (n + 1, n + 1) and f.cov[0, 0] == 0.01 and f.params["q_w"] == 0.0 and f.w_ref is None
