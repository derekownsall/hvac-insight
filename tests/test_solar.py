import numpy as np
import pandas as pd
import pytest

import synth
from hvac.analysis import changepoint, engine, solar
from hvac.analysis.changepoint import fit_heating, fit_heating_night
from hvac.analysis.cycles import build_cycles
from hvac.analysis.daily import build_days
from hvac.analysis.frames import hourly_frame
from hvac.analysis.stats import AnalysisResult

TZ = "America/New_York"
START = "2027-01-04"
STRONG_SUN = {"n": 8, "e": 30, "s": 80, "w": 30, "roof": 20}  # twice the default windows: sun is a large part of the heat balance
_cache: dict = {}


def build(n: int, *, sun: bool, seed: int = 3, cloudy=None):
    """(days, hours, house) of the synthetic house; the same seed gives the same temperatures with and without sun."""
    key = (n, sun, seed, tuple(sorted(cloudy or ())))
    if key not in _cache:
        house = synth.House(aperture=dict(STRONG_SUN), gains_btuh=3000.0)
        wx = synth.make_weather(n, START, seed=seed, mean_f=32.5, swing_f=10, cloudy_days=cloudy, noise_f=2.0, wind_mph=6.0, sun=sun)
        wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        res = synth.simulate(house, wx, sp)
        gaps = pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True), "cause": pd.Series([], dtype=str)})
        tags = pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)})
        cfg = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")})
        days = build_days(res.samples, build_cycles(res.samples, gaps, wx), gaps, wx, tags, cfg, TZ)
        hours = hourly_frame(res.samples, wx, wx.index[0] - pd.Timedelta(hours=1), wx.index[-1])
        _cache[key] = (days, hours, house)
    days, hours, house = _cache[key]
    return days.copy(), hours.copy(), house


ALTERNATING = {d for d in range(0, 80) if d % 2 == 1}


# ---- night-only index ------------------------------------------------------------------------
def test_night_index_close_to_truth_with_sun():
    days, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    d0, h0, _ = build(60, sun=False, cloudy=ALTERNATING)
    truth = fit_heating(d0, extended=False)
    assert truth.ok, truth.refusal
    all_day = fit_heating(days, extended=False)
    with_sun_term = fit_heating(days)
    night = fit_heating_night(hours)
    assert all_day.ok and with_sun_term.ok and night.ok, (all_day.refusal, night.refusal)
    t = truth.values["heat_loss_index"]
    err_night = abs(night.values["heat_loss_index"] - t)
    for day_fit in (all_day, with_sun_term):
        assert err_night < abs(day_fit.values["heat_loss_index"] - t), (night.values["heat_loss_index"], day_fit.values["heat_loss_index"], t)
    assert err_night < 0.15 * t and abs(all_day.values["heat_loss_index"] - t) > 0.15 * t
    assert night.kind == "cp_heat_night" and night.values["heat_loss_index"] > 0 and night.grade in "ABC"
    lo, hi = night.intervals["heat_loss_index"]
    assert lo < night.values["heat_loss_index"] < hi
    assert night.details["settle_hours"] == 2 and night.details["nights"] >= 21


def test_night_fit_only_uses_hours_after_dark():
    _, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    # make every daylight hour absurd: a night-only fit must not notice
    wrecked = hours.copy()
    day = pd.to_numeric(wrecked["sun_elevation"]) >= 0
    wrecked.loc[day, "run_frac"] = 1.0
    a, b = fit_heating_night(hours), fit_heating_night(wrecked)
    assert a.ok and b.ok
    assert a.values["heat_loss_index"] == pytest.approx(b.values["heat_loss_index"])


def test_night_fit_refuses_short_and_empty():
    _, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    short = hours.iloc[: 24 * 4]
    r = fit_heating_night(short)
    assert not r.ok and r.n < 5 and "21" in r.refusal and "nights" in r.refusal and "early estimate" in r.refusal and "5 nights" in r.refusal
    r = fit_heating_night(pd.DataFrame())
    assert not r.ok and r.refusal
    r = fit_heating_night(hours.drop(columns=["sun_elevation"]))
    assert not r.ok and r.refusal


def test_night_fit_skips_nights_with_unknown_hours_and_cooling_mode():
    _, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    base = fit_heating_night(hours)
    holed = hours.copy()
    holed.iloc[::7, holed.columns.get_loc("run_frac")] = np.nan  # a hole every 7 hours: most nights lose a hour
    r = fit_heating_night(holed)
    assert not r.ok or r.n < base.n
    cooled = hours.copy()
    cooled["mode_name"] = "cool"
    r = fit_heating_night(cooled)
    assert not r.ok and r.n == 0


def test_night_fit_gives_an_early_estimate_from_five_nights():
    d0, h0, _ = build(60, sun=False, cloudy=ALTERNATING)
    _, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    full = fit_heating_night(hours)
    r = fit_heating_night(hours.iloc[: 24 * 13])
    assert r.ok, r.refusal
    assert r.details["early"] is True and 5 <= r.details["days_have"] < 21 and r.details["days_needed"] == 21
    assert r.n == r.details["days_have"] == r.details["nights"]
    assert r.grade in ("C", "insufficient") and r.details["interval_method"] == "profile-t" and "nights" in r.details["note"]
    lo, hi = r.intervals["heat_loss_index"]
    assert lo <= r.values["heat_loss_index"] <= hi and lo <= full.values["heat_loss_index"] <= hi
    assert hi - lo > full.intervals["heat_loss_index"][1] - full.intervals["heat_loss_index"][0]
    assert "early" not in full.details
    AnalysisResult.from_json(r.to_json())


def test_night_result_survives_json():
    _, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    r = fit_heating_night(hours)
    back = AnalysisResult.from_json(r.to_json())
    assert back.ok and back.values["heat_loss_index"] == pytest.approx(r.values["heat_loss_index"])


# ---- walls -------------------------------------------------------------------------------------
def test_wall_labels():
    assert solar.wall_labels(180) == {"s": "front", "n": "back", "e": "left", "w": "right"}
    assert solar.wall_labels(90) == {"e": "front", "w": "back", "n": "left", "s": "right"}
    assert solar.wall_labels(None) == {"n": "north", "e": "east", "s": "south", "w": "west"}


def test_wall_labels_off_axis_and_wraparound():
    assert solar.wall_labels(0) == {"n": "front", "s": "back", "w": "left", "e": "right"}
    assert solar.wall_labels(350) == solar.wall_labels(0)
    assert solar.wall_labels(200) == solar.wall_labels(180)
    assert solar.wall_labels(-90) == solar.wall_labels(270) == {"w": "front", "e": "back", "s": "left", "n": "right"}
    assert solar.wall_labels(float("nan")) == solar.wall_labels(None)
    for b in range(0, 360, 7):
        assert sorted(solar.wall_labels(b).values()) == ["back", "front", "left", "right"]


def rc_result(apertures: dict[str, tuple[float, float, float]], ok=True) -> AnalysisResult:
    """rc_heat-like result; apertures are (value, lo, hi) per wall."""
    if not ok:
        return AnalysisResult.refuse("rc_heat", "only 3 days")
    values, intervals = {}, {}
    for w, (a, lo, hi) in apertures.items():
        values[f"a_{w}"], intervals[f"a_{w}"] = a, (lo, hi)
        values[f"aperture_ft2_{w}"] = a * 1000
    return AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values=values, intervals=intervals)


def test_solar_summary_reports_only_well_determined_walls():
    days, _, _ = build(60, sun=True, cloudy=ALTERNATING)
    rc = rc_result({
        "s": (0.0100, 0.0070, 0.0130),    # SE 0.0018, relative 18%: kept
        "e": (0.0030, 0.0001, 0.0059),    # excludes zero but SE 59% of the value: dropped
        "w": (0.0020, -0.0010, 0.0050),   # interval contains zero: dropped
        "n": (0.0005, 0.0004, 0.0006),    # tight: kept
    })
    r = solar.solar_summary(days, rc, None, 180)
    assert r.ok, r.refusal
    assert set(r.details["walls"]) == {"s", "n"} and r.details["walls_reason"] is None
    assert r.values["aperture_s"] == pytest.approx(0.01) and r.values["aperture_ft2_s"] == pytest.approx(10.0)
    assert "aperture_e" not in r.values and "aperture_w" not in r.values
    assert r.details["labels"] == {"s": "front", "n": "back", "e": "left", "w": "right"}
    assert r.details["walls"]["s"]["rel_se"] < 0.5
    assert sorted(r.details["walls_omitted"]) == ["e", "w"]


def test_solar_summary_walls_reason_and_sun_coef():
    days, _, _ = build(60, sun=True, cloudy=ALTERNATING)
    heat = fit_heating(days)
    assert heat.ok and heat.values["sun_coef"] < 0
    for rc in (None, rc_result({}, ok=False), rc_result({"s": (0.001, -0.002, 0.004)})):
        r = solar.solar_summary(days, rc, heat, None)
        assert r.ok and r.details["walls"] == {} and r.details["walls_reason"]
        assert r.values["sun_coef"] == heat.values["sun_coef"] and r.intervals["sun_coef"] == heat.intervals["sun_coef"]
        assert not any(k.startswith("aperture_") for k in r.values)
        assert r.details["labels"]["s"] == "south"
    season = r.details["seasons"]["heating"]
    assert season["ok"] and season["effect_min_per_day"] < 0 and season["mean_sun_kwh"] > 0
    assert r.details["seasons"]["cooling"]["ok"] is False and "cooling" in r.details["seasons"]["cooling"]["refusal"]


def test_solar_summary_does_not_use_an_early_baseline():
    days, _, _ = build(60, sun=True, cloudy=ALTERNATING)
    early = fit_heating(days.iloc[:12])
    assert early.ok and early.details["early"] is True
    r = solar.solar_summary(days.iloc[:12], None, early, None, cp_cool=AnalysisResult.refuse("cp_cool", "no cooling"))
    assert not r.ok
    card = solar._season_card(early, days.iloc[:12], "heating")
    assert card["ok"] is False and "early estimate" in card["refusal"] and "21" in card["refusal"]
    assert solar.sun_saved_min(early, 3.0) is None


def test_solar_summary_refuses_without_any_sun_coefficient():
    r = solar.solar_summary(pd.DataFrame(), None, None, None)
    assert not r.ok and "heating" in r.refusal and "cooling" in r.refusal
    heat = fit_heating(build(60, sun=True, cloudy=ALTERNATING)[0], extended=False)  # no sun term at all
    r = solar.solar_summary(build(60, sun=True, cloudy=ALTERNATING)[0], None, heat, None, cp_cool=AnalysisResult.refuse("cp_cool", "no cooling"))
    assert not r.ok and "no sun term" in r.refusal


def test_sun_saved_min():
    ok = AnalysisResult(kind="cp_heat", ok=True, values={"sun_coef": -20.0})
    assert solar.sun_saved_min(ok, 2.5) == pytest.approx(50.0)
    assert solar.sun_saved_min(None, 2.5) is None
    assert solar.sun_saved_min(AnalysisResult.refuse("cp_heat", "x"), 2.5) is None
    assert solar.sun_saved_min(AnalysisResult(kind="cp_heat", ok=True, values={"sun_coef": 5.0}), 2.5) is None
    assert solar.sun_saved_min(AnalysisResult(kind="cp_heat", ok=True, values={}), 2.5) is None
    assert solar.sun_saved_min(ok, None) is None and solar.sun_saved_min(ok, float("nan")) is None


# ---- sunny / cloudy pairs --------------------------------------------------------------------------
def test_pairs_runtime_diff_positive():
    days, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    r = solar.sunny_cloudy_pairs(days, hours)
    assert r.ok, r.refusal
    assert r.n >= 5 and r.kind == "sun_pairs"
    assert r.values["runtime_diff_min"] > 0 and r.values["cloudy_runtime_min"] > r.values["clear_runtime_min"]
    lo, hi = r.intervals["runtime_diff_min"]
    assert lo < r.values["runtime_diff_min"] < hi and lo > 0
    for p in r.details["pairs"]:
        assert abs(p["clear_out_mean"] - p["cloudy_out_mean"]) <= 3.0
        assert p["clear_sun_kwh"] > p["cloudy_sun_kwh"]
    clear_days = [p["clear"] for p in r.details["pairs"]]
    cloudy_days = [p["cloudy"] for p in r.details["pairs"]]
    assert len(set(clear_days)) == len(clear_days) and len(set(cloudy_days)) == len(cloudy_days)  # no reuse
    assert not set(clear_days) & set(cloudy_days)
    assert r.values["runtime_per_kwh"] > 0


def test_pairs_profiles_and_overshoot():
    days, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    r = solar.sunny_cloudy_pairs(days, hours)
    clear, cloudy = r.details["hourly_profile_clear"], r.details["hourly_profile_cloudy"]
    assert len(clear) == len(cloudy) == 24
    known = [i for i in range(24) if clear[i] is not None and cloudy[i] is not None]
    assert len(known) == 24 and all(0 <= clear[i] <= 60 and 0 <= cloudy[i] <= 60 for i in known)
    # the day's total from the profile matches the day-level difference: cloudy days run more
    assert sum(cloudy) > sum(clear)
    over = r.details["overshoot_f"]
    assert set(over) >= {"clear", "cloudy"} and over["n_clear"] > 0 and over["n_cloudy"] > 0
    assert over["clear"] is not None and over["clear"] > over["cloudy"]  # the sun pushes the house past the setpoint
    json_ok = AnalysisResult.from_json(r.to_json())
    assert json_ok.details["hourly_profile_clear"][12] == pytest.approx(clear[12])


def test_pairs_work_without_hours():
    days, _, _ = build(60, sun=True, cloudy=ALTERNATING)
    r = solar.sunny_cloudy_pairs(days, None)
    assert r.ok and r.details["hourly_profile_clear"] is None and r.details["overshoot_f"]["clear"] is None
    r = solar.sunny_cloudy_pairs(days, pd.DataFrame())
    assert r.ok


def test_pairs_refuse_few():
    days, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    r = solar.sunny_cloudy_pairs(days.iloc[:8], hours)
    assert not r.ok and "5" in r.refusal and "pairs" in r.refusal
    r = solar.sunny_cloudy_pairs(days, hours, max_temp_diff=0.0)
    assert not r.ok  # no two days have exactly the same mean temperature
    assert not solar.sunny_cloudy_pairs(pd.DataFrame(), None).ok


def test_pairs_ignore_excluded_and_cooling_days():
    days, hours, _ = build(60, sun=True, cloudy=ALTERNATING)
    ruined = days.copy()
    ruined["excluded_reason"] = "coverage"
    assert not solar.sunny_cloudy_pairs(ruined, hours).ok
    cooling = days.copy()
    cooling["season"] = "cooling"
    assert not solar.sunny_cloudy_pairs(cooling, hours).ok


def test_pairs_hand_built_exact():
    # 20 days in one month, sun 1..20 kWh, runtime falls 10 min per kWh, the same temperature every day
    n = 20
    idx = pd.date_range("2027-01-01", periods=n, freq="D", name="date")
    sun = np.arange(1.0, n + 1)
    days = pd.DataFrame({"sun_kwh": sun, "runtime_heat_min": 500.0 - 10 * sun, "out_mean": 30.0, "season": "heating",
                         "excluded_reason": pd.Series([None] * n, dtype="object")}, index=idx)
    r = solar.sunny_cloudy_pairs(days, None)
    # 70th percentile 14.3 -> days 15..20 are clear; 30th percentile 6.7 -> days 1..6 are overcast
    assert r.ok and r.n == 6, r.refusal
    assert {p["clear"] for p in r.details["pairs"]} == {f"2027-01-{d:02d}" for d in range(15, 21)}
    assert {p["cloudy"] for p in r.details["pairs"]} == {f"2027-01-{d:02d}" for d in range(1, 7)}
    assert r.values["runtime_diff_min"] == pytest.approx(140.0)  # mean sun gap 14 kWh * 10 min
    assert r.values["runtime_per_kwh"] == pytest.approx(10.0)
    days.loc[days.index[:6], "out_mean"] = 40.0  # now every overcast day is 10 F colder than every clear one
    assert not solar.sunny_cloudy_pairs(days, None).ok


# ---- engine ------------------------------------------------------------------------------------------
def test_engine_registers_the_sun_analyses():
    assert engine._SPECS["cp_heat_night"].window_days == 60 and engine._SPECS["cp_heat_night"].rolling_step_days == 30
    for kind in ("solar", "sun_pairs"):
        assert engine._SPECS[kind].window_days == 90 and engine._SPECS[kind].rolling_step_days is None
    kinds = list(engine.ANALYSES)
    assert kinds.index("rc_heat") < kinds.index("solar")  # the walls come from today's thermal fit


def test_engine_run_stores_sun_results(conn):
    from datetime import datetime, timedelta, timezone

    house = synth.House(aperture=dict(STRONG_SUN), gains_btuh=3000.0)
    wx = synth.make_weather(40, START, seed=3, mean_f=32.5, swing_f=10, cloudy_days=ALTERNATING, wind_mph=6.0)
    wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
    synth.write_to_db(conn, synth.simulate(house, wx, sp), wx)
    out = engine.run_nightly(conn, datetime(2027, 1, 4, tzinfo=timezone.utc) + timedelta(days=40))
    for kind in ("cp_heat_night", "solar", "sun_pairs"):
        assert kind in out
        stored = engine.latest(conn, kind)
        assert stored is not None and (stored.ok or stored.refusal)
    assert out["sun_pairs"].ok, out["sun_pairs"].refusal
    assert out["solar"].ok, out["solar"].refusal
    assert out["solar"].details["walls_reason"]  # rc is stubbed to a refusal in this suite
    assert out["cp_heat_night"].ok, out["cp_heat_night"].refusal


def test_p6_n7_cooling_uses_sun_kwh_and_heating_wall_s_kwh_scaling(conn):
    import json
    from datetime import datetime, timezone
    from hvac.weather.store import upsert_weather

    # N-7: cooling prefers horizontal sun_kwh even when wall_s_kwh is present
    rng = np.random.default_rng(11)
    n = 40
    idx = pd.date_range("2027-07-01", periods=n, freq="D", name="date")
    out = rng.uniform(62.0, 92.0, n)
    sun_h = rng.uniform(2.0, 7.0, n)
    wall_s = rng.uniform(1.0, 3.0, n)
    cool_df = pd.DataFrame({
        "runtime_heat_min": 0.0,
        "runtime_cool_min": 10.0 + 14.0 * np.maximum(0.0, out - 68.0) + 12.0 * sun_h + rng.normal(0, 2.0, n),
        "out_mean": out,
        "sun_kwh": sun_h,
        "wall_s_kwh": wall_s,
        "season": "cooling",
        "excluded_reason": pd.Series([None] * n, dtype="object"),
        "coverage_pct": 100.0,
    }, index=idx)
    cp_cool = changepoint.fit_cooling(cool_df)
    assert cp_cool.ok and cp_cool.details["sun_col"] == "sun_kwh"

    # P-6: _season_card uses cp.details["sun_col"] (wall_s_kwh for heating), and sun_so_far_kwh + sun_saved_min scales accurately
    heat_days, _, _ = build(60, sun=True, cloudy=ALTERNATING)
    cp_heat = fit_heating(heat_days)
    assert cp_heat.ok and cp_heat.details["sun_col"] == "wall_s_kwh"
    card = solar._season_card(cp_heat, heat_days, "heating")
    used = heat_days[(heat_days["season"] == "heating") & heat_days["excluded_reason"].isna()]
    assert card["sun_col"] == "wall_s_kwh"
    assert card["mean_sun_kwh"] == pytest.approx(float(used["wall_s_kwh"].mean()))
    assert card["effect_min_per_day"] == pytest.approx(float(cp_heat.values["sun_coef"]) * card["mean_sun_kwh"])

    wx_idx = pd.date_range("2027-01-15 13:00", periods=4, freq="1h", tz="UTC", name="ts")
    wx = pd.DataFrame({"ghi": [200.0, 300.0, 400.0, 100.0], "wall_s": [500.0, 700.0, 900.0, 300.0], "temp": 30.0}, index=wx_idx)
    upsert_weather(conn, wx, "1h", "obs")
    now = datetime(2027, 1, 15, 18, 0, tzinfo=timezone.utc)
    kwh = solar.sun_so_far_kwh(conn, TZ, now)
    assert kwh == pytest.approx(1.0)  # horizontal GHI sum = 1000 Wh/m2 = 1.0 kWh/m2
    assert json.loads(json.dumps({"sun": kwh}))["sun"] == pytest.approx(1.0)
    saved = solar.sun_saved_min(cp_heat, kwh)
    # wall_s sum = 2.4 kWh/m2, not 1.0 kWh/m2
    assert saved == pytest.approx(-float(cp_heat.values["sun_coef"]) * 2.4)
