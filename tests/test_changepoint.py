import json
import math

import numpy as np
import pandas as pd
import pytest

import synth
from hvac.analysis import changepoint
from hvac.analysis.changepoint import fit_5p, fit_cooling, fit_heating, predict
from hvac.analysis.cycles import build_cycles
from hvac.analysis.daily import build_days
from hvac.analysis.stats import AnalysisResult

TZ = "America/New_York"
START = "2027-01-04"
_cache: dict = {}


# ---- synthetic data -------------------------------------------------------------------------
def synth_days(n: int, *, gains=5000.0, seed=0, cloudy=None, ramp=True, noise_f=2.0, wind=None) -> tuple[pd.DataFrame, synth.House]:
    """Daily rows from the synthetic house. With ``ramp`` the daily mean temperature sweeps ~15-50 F."""
    key = (n, gains, seed, tuple(sorted(cloudy or ())), ramp, noise_f, wind)
    if key not in _cache:
        house = synth.House(gains_btuh=gains)
        wx = synth.make_weather(n, START, seed=seed, mean_f=32.5, swing_f=10, cloudy_days=cloudy, noise_f=noise_f, wind_mph=wind)
        if ramp:
            wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        res = synth.simulate(house, wx, sp)
        gaps = pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True), "cause": pd.Series([], dtype=str)})
        tags = pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)})
        cfg = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")})
        days = build_days(res.samples, build_cycles(res.samples, gaps, wx), gaps, wx, tags, cfg, TZ)
        _cache[key] = (days, house, wx)
    days, house, wx = _cache[key]
    return days.copy(), house


def true_balance_point(house: synth.House, days: pd.DataFrame, setpoint=68.0) -> float:
    """Outdoor temperature at which the house's heat loss equals its mean internal + solar gains."""
    ok = days[days["excluded_reason"].isna()]
    solar_w = (
        house.aperture["n"] * ok["wall_n_kwh"] + house.aperture["e"] * ok["wall_e_kwh"] + house.aperture["s"] * ok["wall_s_kwh"]
        + house.aperture["w"] * ok["wall_w_kwh"] + house.aperture["roof"] * ok["sun_kwh"]
    ).mean() * 1000 / 24  # W/m2-ft2 mean over a day
    solar_btuh = synth.BTUH_PER_FT2_PER_WM2 * solar_w
    ua = house.ua + house.ua_inf_per_mph * ok["wind_mean"].mean()
    return setpoint - (house.gains_btuh + solar_btuh) / ua


def hand_days(n=120, seed=0, *, tb=55.0, b0=20.0, b1=15.0, wind=0.6, sun=-25.0, snow=40.0, sp=6.0, noise=4.0, lo=20.0, hi=62.0) -> pd.DataFrame:
    """Daily rows generated exactly from the model in the spec, plus noise."""
    rng = np.random.default_rng(seed)
    out = rng.uniform(lo, hi, n)
    w = rng.uniform(2, 14, n)
    s = rng.uniform(0.5, 5.0, n)
    snowy = rng.uniform(0, 1, n) < 0.25
    setp = rng.choice([66.0, 68.0, 70.0], n)
    hdd = np.maximum(0, tb - out)
    y = b0 + b1 * hdd + wind * w * hdd / 24 + sun * s + snow * snowy + sp * (setp - np.median(setp)) + rng.normal(0, noise, n)
    return pd.DataFrame(
        {
            "runtime_heat_min": y, "runtime_cool_min": 0.0, "out_mean": out, "wind_mean": w, "sun_kwh": s,
            "snow_depth_mean": np.where(snowy, 0.05, 0.0), "setpoint_mean": setp, "season": "heating",
            "excluded_reason": pd.Series([None] * n, dtype="object"), "coverage_pct": 100.0,
        },
        index=pd.date_range("2027-01-01", periods=n, freq="D", name="date"),
    )


# ---- heating: synthetic house -----------------------------------------------------------------
def test_fit_heating_recovers_synthetic():
    days, house = synth_days(45)
    r = fit_heating(days)
    assert r.ok and r.kind == "cp_heat", r.refusal
    truth = true_balance_point(house, days)
    assert 38 < truth < 55  # the scenario really exercises the hinge
    assert r.values["balance_point"] == pytest.approx(truth, abs=3.0)
    assert r.grade in ("A", "B")
    assert r.values["heat_loss_index"] > 0
    lo, hi = r.intervals["balance_point"]
    assert lo <= r.values["balance_point"] <= hi
    assert {"cv_rmse", "nmbe", "r2", "rho"} <= set(r.metrics)
    json.loads(r.to_json())


def test_fit_heating_refuses_short():
    days, _ = synth_days(45)
    r3 = fit_heating(days.iloc[:4])  # first day is excluded for coverage: 3 usable days
    assert not r3.ok and r3.grade == "insufficient" and r3.n == 3
    assert "only 3 usable heating days" in r3.refusal and "5 days" in r3.refusal and "21 days" in r3.refusal


def test_fit_heating_refuses_empty_and_columnless_frames():
    for frame in (pd.DataFrame(), pd.DataFrame(index=pd.DatetimeIndex([], name="date"))):
        r = fit_heating(frame)
        assert not r.ok and "21 days" in r.refusal
    r = fit_5p(pd.DataFrame())
    assert not r.ok and r.refusal
    assert not fit_cooling(pd.DataFrame()).ok


def test_sun_coef_negative_in_heating():
    cloudy = {d for d in range(0, 60) if d % 2 == 1}
    days, _ = synth_days(50, cloudy=cloudy, seed=3)
    r = fit_heating(days)
    assert r.ok, r.refusal
    assert r.values["sun_coef"] < 0
    lo, hi = r.intervals["sun_coef"]
    assert hi < 0, (lo, hi)


# ---- heating: exact-model frames ---------------------------------------------------------------
def test_fit_heating_hand_built_recovers_every_coefficient():
    days = hand_days()
    r = fit_heating(days)
    assert r.ok, r.refusal
    v = r.values
    assert v["balance_point"] == pytest.approx(55.0, abs=1.5)
    assert v["heat_loss_index"] == pytest.approx(15.0, rel=0.05)
    assert v["wind_coef"] == pytest.approx(0.6, abs=0.4)
    assert v["sun_coef"] == pytest.approx(-25.0, abs=2.0)
    assert v["snow_coef"] == pytest.approx(40.0, abs=8.0)
    assert v["setpoint_coef"] == pytest.approx(6.0, abs=1.5)
    for key in ("heat_loss_index", "sun_coef", "snow_coef", "setpoint_coef", "balance_point", "b0", "wind_coef"):
        assert key in r.intervals, key
    assert r.intervals["sun_coef"][0] <= -25.0 <= r.intervals["sun_coef"][1]
    assert r.intervals["heat_loss_index"][0] <= 15.0 <= r.intervals["heat_loss_index"][1]
    assert r.grade == "A" and r.metrics["r2"] > 0.98
    assert r.n == 120


def test_not_extended_drops_the_extra_terms():
    r = fit_heating(hand_days(), extended=False)
    assert r.ok
    assert r.values.get("sun_coef") is None and r.values.get("snow_coef") is None
    assert "sun_coef" not in r.intervals
    assert r.details["terms"] == []


def test_excluded_and_other_season_days_are_ignored():
    days = hand_days(100)
    bad = days.copy()
    bad.loc[bad.index[:30], "excluded_reason"] = "coverage"
    bad.loc[bad.index[30:50], "season"] = "cooling"
    bad.loc[bad.index[:50], "runtime_heat_min"] = 9999.0  # poison: must not be used
    r = fit_heating(bad)
    assert r.ok and r.n == 50
    assert r.values["heat_loss_index"] == pytest.approx(15.0, rel=0.1)


def test_missing_and_constant_columns_drop_terms_not_rows():
    days = hand_days()
    days["wind_mean"] = np.nan  # no wind data at all
    days["setpoint_mean"] = 68.0  # never changed
    days["snow_depth_mean"] = 0.0  # never snowed
    r = fit_heating(days)
    assert r.ok, r.refusal
    assert r.n == 120
    assert r.values.get("wind_coef") is None and r.values.get("snow_coef") is None and r.values.get("setpoint_coef") is None
    assert set(r.details["dropped_terms"]) == {"wind", "snow", "setpoint"}
    assert r.values["sun_coef"] < 0
    # a few scattered NaNs drop those rows only
    some = hand_days()
    some.loc[some.index[:5], "sun_kwh"] = np.nan
    r2 = fit_heating(some)
    assert r2.ok and r2.n == 115


def test_refuses_narrow_temperature_range():
    r = fit_heating(hand_days(60, lo=30, hi=40))
    assert not r.ok and "15" in r.refusal and "temperature" in r.refusal
    assert r.n == 60


def test_refuses_when_there_is_no_heating_runtime():
    days = hand_days()
    days["runtime_heat_min"] = 0.0
    r = fit_heating(days)
    assert not r.ok and "runtime" in r.refusal


def test_balance_point_at_grid_edge_is_flagged():
    days = hand_days(tb=75.0, lo=45, hi=80)  # true balance point above the 70 F grid end
    r = fit_heating(days)
    assert r.ok and r.values["balance_point"] == 70.0 and r.details["balance_point_at_grid_edge"] is True


def test_result_is_strict_json_and_roundtrips_for_predict():
    days = hand_days()
    r = fit_heating(days)
    text = r.to_json()
    assert "NaN" not in text
    back = AnalysisResult.from_json(text)
    assert predict(back, days).to_numpy() == pytest.approx(predict(r, days).to_numpy())


def test_predict_matches_the_fit_and_works_on_new_days():
    days = hand_days(seed=1)
    r = fit_heating(days)
    p = predict(r, days)
    assert p.index.equals(days.index)
    resid = days["runtime_heat_min"] - p
    assert math.sqrt((resid**2).mean()) == pytest.approx(r.metrics["cv_rmse"] / 100 * days["runtime_heat_min"].mean() * math.sqrt(1.0), rel=0.15)
    fresh = hand_days(30, seed=9)
    q = predict(r, fresh)
    assert len(q) == 30 and q.notna().all()
    assert np.corrcoef(q, fresh["runtime_heat_min"])[0, 1] > 0.97
    # a day with a missing input has no prediction instead of a made-up one
    fresh.loc[fresh.index[3], "sun_kwh"] = np.nan
    assert math.isnan(predict(r, fresh).iloc[3])


def test_predict_refuses_a_refused_result():
    with pytest.raises(ValueError, match="refused"):
        predict(AnalysisResult.refuse("cp_heat", "x"), hand_days())


# ---- cooling ---------------------------------------------------------------------------------
def cool_days(n=90, seed=0, tc=65.0, b0=10.0, b1=12.0, noise=3.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = rng.uniform(55, 95, n)
    cdd = np.maximum(0, out - tc)
    sun = rng.uniform(1, 8, n)
    y = b0 + b1 * cdd + 3.0 * sun + rng.normal(0, noise, n)
    return pd.DataFrame(
        {"runtime_heat_min": 0.0, "runtime_cool_min": y, "out_mean": out, "wind_mean": rng.uniform(2, 12, n), "sun_kwh": sun,
         "snow_depth_mean": 0.0, "setpoint_mean": 76.0, "season": "cooling",
         "excluded_reason": pd.Series([None] * n, dtype="object"), "coverage_pct": 100.0},
        index=pd.date_range("2027-06-01", periods=n, freq="D", name="date"),
    )


def test_fit_cooling_recovers_hand_built():
    r = fit_cooling(cool_days())
    assert r.ok and r.kind == "cp_cool", r.refusal
    assert r.values["balance_point"] == pytest.approx(65.0, abs=2.0)
    assert r.values["heat_gain_index"] == pytest.approx(12.0, rel=0.08)
    assert r.values["sun_coef"] > 0
    assert 55 <= r.values["balance_point"] <= 80
    assert r.grade in ("A", "B")
    assert predict(r, cool_days(seed=2)).notna().all()


def test_fit_cooling_refuses_without_cooling_season():
    r = fit_cooling(hand_days())  # all heating days
    assert not r.ok and "21 days" in r.refusal and "cooling" in r.refusal


# ---- 5P --------------------------------------------------------------------------------------
def both_seasons(nh=60, nc=50, seed=0, th=55.0, tc=68.0):
    rng = np.random.default_rng(seed)
    oh = rng.uniform(15, 62, nh)
    oc = rng.uniform(55, 95, nc)
    heat = np.maximum(0, th - oh) * 14 + rng.normal(0, 3, nh) + 15
    cool = np.maximum(0, oc - tc) * 11 + rng.normal(0, 3, nc) + 15
    h = pd.DataFrame({"runtime_heat_min": heat, "runtime_cool_min": 0.0, "out_mean": oh, "season": "heating"})
    c = pd.DataFrame({"runtime_heat_min": 0.0, "runtime_cool_min": cool, "out_mean": oc, "season": "cooling"})
    df = pd.concat([h, c], ignore_index=True)
    df["excluded_reason"] = pd.Series([None] * len(df), dtype="object")
    df["coverage_pct"] = 100.0
    df.index = pd.date_range("2027-01-01", periods=len(df), freq="D", name="date")
    return df


def test_fit_5p_recovers_two_change_points():
    r = fit_5p(both_seasons())
    assert r.ok and r.kind == "cp_5p", r.refusal
    assert r.values["heating_balance_point"] == pytest.approx(55.0, abs=2.5)
    assert r.values["cooling_balance_point"] == pytest.approx(68.0, abs=2.5)
    assert r.values["heat_slope"] == pytest.approx(14.0, rel=0.1)
    assert r.values["cool_slope"] == pytest.approx(11.0, rel=0.1)
    assert r.values["heating_balance_point"] <= r.values["cooling_balance_point"]
    assert r.grade in ("A", "B")
    assert predict(r, both_seasons(seed=4)).notna().all()


def test_fit_5p_needs_both_seasons():
    r = fit_5p(both_seasons(nh=60, nc=15))
    assert not r.ok and "21 days" in r.refusal and "cooling" in r.refusal
    r = fit_5p(both_seasons(nh=10, nc=60))
    assert not r.ok and "21 days" in r.refusal and "heating" in r.refusal


def test_module_has_no_night_only_variants():
    assert not hasattr(changepoint, "fit_night_only")


# ---- final review C, I2: intervals that carry the balance point's uncertainty ------------------------------
def ar_days(seed: int, n: int = 60, mean: float = 40.0, tb: float = 58.0, b1: float = 12.0) -> pd.DataFrame:
    """60 heating days with AR(0.7) weather and AR(0.5) daily residuals (sd ~46 min) around b0 + b1 HDD_tb."""
    r = np.random.default_rng(seed)
    t = np.arange(n)
    w, e = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        w[i] = 0.7 * w[i - 1] + r.normal(0, 6)
        e[i] = 0.5 * e[i - 1] + r.normal(0, 40)
    out = mean + 8 * np.sin(t / n * np.pi) + w
    y = np.maximum(0, 30 + b1 * np.maximum(0, tb - out) + e)
    idx = pd.date_range("2026-01-01", periods=n, freq="D")
    return pd.DataFrame({"out_mean": out, "runtime_heat_min": y, "season": "heating", "excluded_reason": None}, index=idx)


def test_heat_loss_interval_covers_the_truth():
    """The HAC interval at the fitted balance point ignored how the slope trades off against it and covered the
    true heat-loss index 62-66% of the time; the bootstrap interval is near the nominal 90%."""
    hits = 0
    for seed in range(20):
        r = fit_heating(ar_days(seed), extended=False)
        assert r.details["interval_method"] == "bootstrap"
        lo, hi = r.intervals["heat_loss_index"]
        hits += lo <= 12.0 <= hi
    assert hits >= 18


def test_coefficient_intervals_span_the_bootstrap_draws():
    r = fit_heating(ar_days(3), extended=False)
    draws = np.array(r.details["bootstrap_params"])
    names = r.details["bootstrap_param_names"]
    for name in ("b0", "heat_loss_index", "balance_point"):
        lo, hi = r.intervals[name]
        p5, p95 = np.quantile(draws[:, names.index(name)], [0.05, 0.95])
        assert lo <= p5 and hi >= p95, name
    assert r.details["bootstrap_draws"] == len(draws) and r.details["bootstrap_n"] == changepoint.BOOT_N
    assert r.details["out_min"] == pytest.approx(float(ar_days(3)["out_mean"].min()))


def test_three_weeks_fall_back_to_hac():
    """Fewer than 4 weekly blocks: no bootstrap interval (too few distinct resamples); HAC (Student t) instead."""
    r = fit_heating(ar_days(1, n=21), extended=False)
    assert r.ok and r.details["interval_method"] == "hac" and r.details["bootstrap_blocks"] < 4
    assert "heat_loss_index" in r.intervals and "balance_point" not in r.intervals
    assert "bootstrap_params" not in r.details


# ---- early estimates (5 to 20 usable days) -----------------------------------------------------------------
def test_early_heating_estimate_from_ten_days():
    days = hand_days(10, seed=4, lo=20.0, hi=62.0)
    r = fit_heating(days)
    assert r.ok, r.refusal
    d = r.details
    assert d["early"] is True and d["days_have"] == 10 and d["days_needed"] == 21 and r.n == 10
    assert r.grade in ("C", "insufficient")
    assert d["terms"] == [] and set(d["dropped_terms"]) == {"wind", "sun", "snow", "setpoint"}
    assert d["interval_method"] == "profile-t" and "early estimate" in d["note"]
    for key in ("b0", "heat_loss_index", "balance_point"):
        lo, hi = r.intervals[key]
        assert lo <= r.values[key] <= hi, key
    full = fit_heating(hand_days(60, seed=4), extended=False)
    assert "early" not in full.details
    width = lambda res: res.intervals["heat_loss_index"][1] - res.intervals["heat_loss_index"][0]  # noqa: E731
    assert width(r) > width(full)
    json.loads(r.to_json())
    assert predict(r, days).notna().all()


def test_twenty_one_days_is_a_full_result():
    r = fit_heating(hand_days(21, seed=4), extended=False)
    assert r.ok and "early" not in r.details and r.details["interval_method"] == "hac"
    e = fit_heating(hand_days(20, seed=4), extended=False)
    assert e.ok and e.details["early"] is True and e.details["days_have"] == 20


def test_early_refuses_below_five_days_and_says_when():
    r = fit_heating(hand_days(4, seed=4))
    assert not r.ok and r.n == 4
    assert "only 4 usable heating days" in r.refusal and "early estimate" in r.refusal and "5 days" in r.refusal and "21 days" in r.refusal
    assert fit_heating(hand_days(5, seed=4)).details.get("early") is True


def test_early_refuses_a_tiny_temperature_spread():
    days = hand_days(12, seed=1, lo=38.0, hi=38.0 + changepoint.EARLY_MIN_TEMP_RANGE_F * 0.6)
    r = fit_heating(days)
    assert not r.ok and r.n == 12
    assert f"{changepoint.EARLY_MIN_TEMP_RANGE_F:.0f} F" in r.refusal and "12" in r.refusal and "21 days" in r.refusal


def test_early_holds_the_balance_point_when_the_spread_cannot_locate_it():
    days = hand_days(12, seed=2, lo=30.0, hi=30.0 + changepoint.MIN_TEMP_RANGE_F - 4.0, tb=58.0)
    r = fit_heating(days)
    assert r.ok, r.refusal
    d = r.details
    assert d["early"] is True and d["balance_point_held"] is True
    assert r.values["balance_point"] == changepoint.EARLY_PRIOR_TB["cp_heat"]
    assert "held at 60 F" in d["note"]
    lo, hi = r.intervals["heat_loss_index"]
    assert lo <= 15.0 <= hi
    lo, hi = r.intervals["balance_point"]
    assert lo <= 58.0 <= hi and hi - lo >= 5.0      # the data cannot pin it down: a wide range, not a fake point


def test_early_cooling_estimate():
    r = fit_cooling(cool_days(12, seed=3))
    assert r.ok and r.details["early"] is True and r.details["days_have"] == 12 and r.grade in ("C", "insufficient")
    lo, hi = r.intervals["heat_gain_index"]
    assert lo <= 12.0 <= hi
    held = fit_cooling(cool_days(8, seed=3).assign(out_mean=lambda d: 80.0 + (d["out_mean"] - 55.0) / 4.0))
    assert held.ok and held.details["balance_point_held"] is True and held.values["balance_point"] == changepoint.EARLY_PRIOR_TB["cp_cool"]


def test_full_results_carry_no_early_keys():
    r = fit_heating(hand_days())
    assert not {"early", "days_have", "days_needed", "balance_point_held"} & set(r.details)


def _early_hits(seeds, n, *, tb=58.0, b1=12.0):
    """Share of seeds whose early 90% interval covers the true heat-loss index and Tb (AR weather and AR residuals)."""
    hits_s = hits_t = fits = 0
    widths = []
    for seed in seeds:
        r = fit_heating(ar_days(seed, n=n, tb=tb, b1=b1), extended=False)
        if not r.ok:
            continue
        fits += 1
        lo, hi = r.intervals["heat_loss_index"]
        hits_s += lo <= b1 <= hi
        widths.append(hi - lo)
        lo, hi = r.intervals["balance_point"]
        hits_t += lo <= tb <= hi
    return fits, hits_s, hits_t, float(np.median(widths))


def test_early_intervals_cover_the_truth_and_narrow():
    """Fast version of the coverage study in the report (there: 40 seeds of the synthetic house at n = 5, 10, 15, 20)."""
    seeds = range(12)
    prev = math.inf
    for n in (6, 12, 20):
        fits, hs, ht, width = _early_hits(seeds, n)
        assert fits >= 10, (n, fits)
        assert hs >= 0.8 * fits and ht >= 0.8 * fits, (n, fits, hs, ht)
        assert width < prev, (n, width, prev)
        prev = width
