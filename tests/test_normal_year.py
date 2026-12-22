import json

import numpy as np
import pandas as pd
import pytest

from hvac import db
from hvac.analysis import engine, normal_year as ny
from hvac.analysis import rc_model as rc
from hvac.analysis.changepoint import fit_cooling, fit_heating
from hvac.analysis.engine import EngineInput
from hvac.analysis.stats import AnalysisResult
from hvac.db import WEATHER_COLUMNS
from hvac.weather.typical_year import store_typical_year
from test_changepoint import hand_days

TZ = "America/New_York"
NOW = pd.Timestamp("2027-03-01", tz="UTC")


# ---- helpers -----------------------------------------------------------------------------------
def typical_frame(temp=50.0, **cols) -> pd.DataFrame:
    """An 8760-row typical year stamped in 2001; ``temp`` may be a scalar or a function of the hour number."""
    idx = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    frame = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    frame["temp"] = temp(np.arange(8760)) if callable(temp) else temp
    for k, v in cols.items():
        frame[k] = v
    return frame


def hinge(kind, slope, tb, b0=0.0, n=60, **extra) -> AnalysisResult:
    key = "heat_loss_index" if kind == "cp_heat" else "heat_gain_index"
    return AnalysisResult(kind=kind, ok=True, n=n, grade="B", values={"b0": b0, key: slope, "balance_point": tb, **extra},
                          details={"terms": [], "setpoint_ref": 0.0})


def make_input(conn, days=None, hours=None, end=NOW) -> EngineInput:
    empty = pd.DataFrame()
    return EngineInput(
        conn=conn, start=(end - pd.Timedelta(days=60)).to_pydatetime(), end=end.to_pydatetime(),
        days=hand_days() if days is None else days, cycles=empty, samples=empty, weather_1h=empty,
        hours=empty if hours is None else hours, settings={"tz": TZ}, baseline_start=(end - pd.Timedelta(days=60)).to_pydatetime(),
    )


# ---- the rating --------------------------------------------------------------------------------
def test_normal_year_from_known_model():
    r = ny.rate(hinge("cp_heat", 10.0, 60.0), None, typical_frame(50.0), TZ)
    assert r.ok and r.kind == "normal_year"
    assert r.values["heating_hours"] == pytest.approx(10 * 10 * 365 / 60, abs=0.1)  # 608.3
    assert r.values["runtime_share"] == pytest.approx(r.values["heating_hours"] / 8760)
    assert r.values["full_capacity_share"] == pytest.approx(r.values["heating_hours"] / 8760)
    assert r.values["cooling_hours"] is None and r.values["heating_hours_rc"] is None
    assert r.details["typical_days"] == 365
    json.loads(r.to_json())


def test_unobserved_balance_point_downgrades_grade_to_c():
    heat = hinge("cp_heat", 10.0, None, b0=0.0)
    heat.details.update(model_form="2P", balance_point_observed=False, balance_point_held=True, balance_point_prior=60.0)
    r = ny.rate(heat, None, typical_frame(50.0), TZ)
    assert r.ok and r.grade == "C"
    assert "balance_point_note" in r.details


def test_covariates_capped_to_fitted_range_and_extrapolation_reported():
    heat = hinge("cp_heat", 10.0, 60.0, b0=0.0, sun_coef=-50.0)
    heat.details.update(terms=["sun"], sun_col="sun_kwh", sun_ref=2.0, cov_ranges={"sun_kwh": [1.0, 3.0]})
    year_hi = typical_frame(50.0, ghi=300.0)  # 7.2 kWh/m2/day >> fitted max 3.0
    year_cap = typical_frame(50.0, ghi=135.0)  # >= 3.0 kWh/m2/day even on the 23h DST day
    r_hi = ny.rate(heat, None, year_hi, TZ)
    r_cap = ny.rate(heat, None, year_cap, TZ)
    assert r_hi.ok and r_cap.ok
    assert r_hi.values["heating_hours"] == pytest.approx(r_cap.values["heating_hours"])
    assert r_hi.details["heating"]["covariate_extrapolation"]["sun_kwh"] == pytest.approx(1.0)


def test_normal_year_cooling_and_season_rule():
    # warm half of the year: 80 F, cold half: 50 F -> each model applies only on its own side of its balance point
    temp = lambda h: np.where(h < 4380, 50.0, 80.0)  # noqa: E731
    r = ny.rate(hinge("cp_heat", 10.0, 60.0, b0=5.0), hinge("cp_cool", 4.0, 70.0), typical_frame(temp), TZ)
    days_cold = r.details["heating"]["season_days"]
    assert 180 <= days_cold <= 186
    assert r.values["heating_hours"] == pytest.approx(days_cold * (5 + 100) / 60, abs=0.1)  # b0 only on heating days
    assert r.values["cooling_hours"] == pytest.approx(r.details["cooling"]["season_days"] * 40 / 60, abs=1.0)  # one mixed day at the switch


def test_negative_predictions_are_clipped_to_zero():
    r = ny.rate(hinge("cp_heat", 10.0, 60.0, b0=-50.0), None, typical_frame(59.0), TZ)  # -40 min/day
    assert r.values["heating_hours"] == 0.0


def test_typical_days_are_365_local_days_with_the_daily_columns():
    frame = typical_frame(40.0, ghi=100.0, wind=6.0, snow_depth=0.2)
    days = ny.typical_days(frame, TZ)
    assert len(days) == 365 and days.index[0] == pd.Timestamp("2001-01-01") and days.index[-1] == pd.Timestamp("2001-12-31")
    jan = days.loc["2001-01-15"]
    assert (jan["out_mean"], jan["wind_mean"]) == (40.0, 6.0) and jan["snow_depth_mean"] == pytest.approx(0.2)
    assert jan["sun_kwh"] == pytest.approx(2.4)  # 24 h x 100 W/m2
    assert days.loc["2001-04-01", "sun_kwh"] == pytest.approx(2.3)  # 23 h local day (spring forward)


def test_bootstrap_draws_give_intervals():
    heat = fit_heating(hand_days())
    assert heat.ok
    rows, names = heat.details["bootstrap_params"], heat.details["bootstrap_param_names"]
    assert len(rows) == 200 and names[-1] == "balance_point" and len(rows[0]) == len(names)
    assert names[:2] == ["b0", "heat_loss_index"] and all(np.isfinite(rows).all(axis=1))
    json.loads(heat.to_json())  # the draws survive storage
    temp = lambda h: 45 + 25 * np.sin(2 * np.pi * (h - 2000) / 8760)  # noqa: E731
    typ = typical_frame(temp, wind=7.0, ghi=150.0, snow_depth=0.0)
    r = ny.rate(heat, None, typ, TZ)
    assert r.ok, r.refusal
    lo, hi = r.intervals["heating_hours"]
    assert lo < r.values["heating_hours"] < hi
    assert r.intervals["full_capacity_share"] == pytest.approx((lo / 8760, hi / 8760))
    assert 0 < r.values["heating_hours"] < 8760


def test_cooling_fit_keeps_draws_too():
    days = hand_days().assign(season="cooling")  # the heating shape mirrored about 55 F is a cooling shape
    days["runtime_cool_min"], days["runtime_heat_min"] = days["runtime_heat_min"], 0.0
    r = fit_cooling(days.assign(out_mean=110.0 - days["out_mean"]))
    assert r.ok and len(r.details["bootstrap_params"]) == 200


# ---- refusals ----------------------------------------------------------------------------------
def test_normal_year_refuses_without_typical_year(conn):
    r = ny.normal_year(make_input(conn))
    assert not r.ok and r.kind == "normal_year"
    assert "python -m hvac weather normals" in r.refusal


def test_normal_year_refuses_when_heating_baseline_refused(conn):
    store_typical_year(conn, typical_frame(50.0), {m: 2000 for m in range(1, 13)})
    r = ny.normal_year(make_input(conn, days=hand_days(n=5)))
    assert not r.ok and "heating baseline" in r.refusal and "21 days" in r.refusal
    heat_refused = AnalysisResult.refuse("cp_heat", "only 3 usable heating days")
    r2 = ny.rate(heat_refused, None, typical_frame(), TZ)
    assert not r2.ok and "only 3 usable heating days" in r2.refusal


def test_rate_refuses_an_empty_typical_year():
    empty = typical_frame().iloc[0:0]
    r = ny.rate(hinge("cp_heat", 10.0, 60.0), None, empty, TZ)
    assert not r.ok and "python -m hvac weather normals" in r.refusal


def test_models_that_need_missing_weather_refuse():
    heat = hinge("cp_heat", 10.0, 60.0)
    heat.details["terms"] = ["wind"]
    heat.values["wind_coef"] = 0.5
    r = ny.rate(heat, None, typical_frame(40.0), TZ)  # no wind in the typical year at all
    assert not r.ok and "wind" in r.refusal


# ---- end to end through the engine input -------------------------------------------------------
def test_normal_year_end_to_end(conn):
    temp = lambda h: 45 + 25 * np.sin(2 * np.pi * (h - 2000) / 8760)  # noqa: E731
    store_typical_year(conn, typical_frame(temp, wind=7.0, ghi=150.0, snow_depth=0.0), {m: 2000 for m in range(1, 13)})
    r = ny.normal_year(make_input(conn))
    assert r.ok, r.refusal
    assert r.values["heating_hours"] > 0 and r.values["full_capacity_share"] == pytest.approx(r.values["heating_hours"] / 8760)
    assert r.values["heating_hours_rc"] is None and "rc_heat" in r.details["rc_note"]
    assert "heating_hours" in r.intervals
    assert r.n == 120


def test_registered_rolling_30_days():
    assert "normal_year" in engine.ANALYSES
    spec = engine._SPECS["normal_year"]
    assert spec.rolling_step_days == 30 and spec.window_days == 60


# ---- thermal-model simulation -------------------------------------------------------------------
def canned_rc_heat() -> AnalysisResult:
    theta = rc.default_params("heat")
    values = {name: float(theta[i]) for i, name in enumerate(rc.PARAM_NAMES)}
    values["tau_h"] = 1 / values["k_ua"]
    return AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values=values, details={"structure": "2R2C"})


def setpoint_hours(sp=70.0) -> pd.DataFrame:
    idx = pd.date_range(NOW - pd.Timedelta(days=10), NOW, freq="1h")
    return pd.DataFrame({"heat_sp": sp}, index=idx)


def test_rc_hours_follow_the_energy_balance(conn):
    store_typical_year(conn, typical_frame(30.0, wind=0.0, ghi=0.0, wall_n=0.0, wall_e=0.0, wall_s=0.0, wall_w=0.0, snow_depth=0.0),
                       {m: 2000 for m in range(1, 13)})
    t = int(NOW.timestamp())
    engine._save(conn, "rc_heat", canned_rc_heat(), t - 30 * 86400, t, t)
    r = ny.normal_year(make_input(conn, hours=setpoint_hours(70.0)))
    assert r.ok, r.refusal
    v = rc.default_params("heat")
    k_ua, g, q = v[rc.P["k_ua"]], v[rc.P["g_night"]], v[rc.P["q0"]] + v[rc.P["q1"]] * (30.0 - 32.0)
    expected = (k_ua * (70.0 - 30.0) - g) / q * 8760  # duty cycle x hours in the year
    assert r.values["heating_hours_rc"] == pytest.approx(expected, rel=0.08)
    assert "heating_hours_rc" not in r.intervals


def test_rc_not_used_without_setpoints_or_with_a_later_window(conn):
    store_typical_year(conn, typical_frame(30.0, wind=0.0, ghi=0.0, snow_depth=0.0), {m: 2000 for m in range(1, 13)})
    t = int(NOW.timestamp())
    engine._save(conn, "rc_heat", canned_rc_heat(), t - 30 * 86400, t, t)
    no_sp = ny.normal_year(make_input(conn))
    assert no_sp.ok and no_sp.values["heating_hours_rc"] is None and "setpoint" in no_sp.details["rc_note"]
    earlier = ny.normal_year(make_input(conn, hours=setpoint_hours(), end=NOW - pd.Timedelta(days=45)))
    assert earlier.ok and earlier.values["heating_hours_rc"] is None  # that thermal model was fitted after this window


# ---- final review C, I5 and M8: extrapolation, the 24-hour cap, surviving draws --------------------------------
def ranged(kind, slope, tb, **fitted) -> AnalysisResult:
    """``hinge`` with the fitted temperature range kept in details (``out_min`` / ``out_max``)."""
    r = hinge(kind, slope, tb)
    r.details.update(fitted)
    return r


def test_daily_minutes_are_capped_at_a_day():
    r = ny.rate(hinge("cp_heat", 100.0, 60.0), None, typical_frame(30.0), TZ)  # 3000 min/day predicted
    assert r.values["heating_hours"] == pytest.approx(365 * 24.0, abs=0.1)
    assert r.details["days_over_24h"] == 365


def test_extrapolation_grades_down_then_refuses():
    year = typical_frame(lambda h: np.where(h < 876, 10.0, 40.0))  # ~10% of the days at 10 F
    inside = ny.rate(ranged("cp_heat", 10.0, 60.0, out_min=5.0), None, year, TZ)
    assert inside.ok and inside.grade == "B" and inside.values["heating_extrapolated_share"] == 0.0
    near = ny.rate(ranged("cp_heat", 10.0, 60.0, out_min=30.0), None, year, TZ)  # 10 F days are 20 F colder than seen
    share = near.values["heating_extrapolated_share"]
    assert 0.10 < share < 0.30 and near.grade == "C" and "colder" in near.details["extrapolation_note"]
    far = ny.rate(ranged("cp_heat", 10.0, 60.0, out_min=50.0), None, typical_frame(30.0), TZ)
    assert not far.ok and "extrapolation" in far.refusal and "100%" in far.refusal
    legacy = ny.rate(hinge("cp_heat", 10.0, 60.0), None, year, TZ)  # stored before out_min was kept
    assert legacy.ok and legacy.values["heating_extrapolated_share"] is None and legacy.grade == "B"


def test_cooling_extrapolation_drops_the_cooling_hours():
    temp = lambda h: np.where(h < 4380, 40.0, 95.0)  # noqa: E731
    r = ny.rate(ranged("cp_heat", 10.0, 60.0, out_min=35.0), ranged("cp_cool", 4.0, 70.0, out_max=80.0), typical_frame(temp), TZ)
    assert r.ok and r.values["cooling_hours"] is None and "hotter" in r.details["cooling_note"]


def test_too_few_surviving_draws_give_no_interval():
    heat = hinge("cp_heat", 10.0, 60.0)
    heat.details.update(bootstrap_param_names=["b0", "heat_loss_index", "balance_point"],
                        bootstrap_params=[[0.0, 10.0 + i / 100, 60.0] for i in range(100)], bootstrap_n=200)
    r = ny.rate(heat, None, typical_frame(50.0), TZ)
    assert "heating_hours" not in r.intervals and "100 of 200" in r.details["heating"]["interval_note"]
    heat.details["bootstrap_n"] = 110
    assert "heating_hours" in ny.rate(heat, None, typical_frame(50.0), TZ).intervals


# ---- early change-point estimates are not rated ----------------------------------------------------------------
def early(result: AnalysisResult, n: int = 12) -> AnalysisResult:
    result.n = n
    result.details = {**result.details, "early": True, "days_have": n, "days_needed": 21}
    return result


def test_an_early_heating_baseline_is_not_rated():
    r = ny.rate(early(hinge("cp_heat", 10.0, 60.0)), None, typical_frame(50.0), TZ)
    assert not r.ok and r.n == 12
    assert "early estimate" in r.refusal and "12" in r.refusal and "21" in r.refusal


def test_an_early_cooling_baseline_is_left_out_with_a_note():
    temp = lambda h: 60.0 + 20.0 * np.sin(2 * np.pi * h / 8760)  # noqa: E731
    r = ny.rate(hinge("cp_heat", 10.0, 60.0), early(hinge("cp_cool", 4.0, 70.0), 9), typical_frame(temp), TZ)
    assert r.ok and r.values["cooling_hours"] is None and "cooling_hours" not in r.intervals
    assert "early estimate" in r.details["cooling_note"] and "9" in r.details["cooling_note"]


def test_engine_rating_refuses_on_an_early_window(conn):
    store_typical_year(conn, typical_frame(40.0), {})
    r = ny.normal_year(make_input(conn, days=hand_days(12, seed=4)))
    assert fit_heating(hand_days(12, seed=4)).details["early"] is True
    assert not r.ok and "early estimate" in r.refusal and "21" in r.refusal


def test_p7_diurnal_hourly_degree_hours_and_stored_cp_fallback(conn):
    # Diurnal swing around 55 F (43..67 F) with Tb = 60 F: hourly degree-hours > daily-mean (60 - 55) = 5 HDD/day
    flat_year = typical_frame(55.0)
    swing_year = typical_frame(lambda h: 55.0 + 12.0 * np.sin(2 * np.pi * (h % 24) / 24.0))
    model = hinge("cp_heat", 10.0, 60.0)
    r_flat = ny.rate(model, None, flat_year, TZ)
    r_swing = ny.rate(model, None, swing_year, TZ)
    assert r_flat.ok and r_swing.ok
    assert r_swing.values["heating_hours"] > r_flat.values["heating_hours"] + 50.0

    # Cross-season fallback: summer window has 0 heating days, so normal_year reuses stored full cp_heat after baseline_start
    store_typical_year(conn, typical_frame(45.0, wind=6.0, ghi=120.0, snow_depth=0.0), {m: 2000 for m in range(1, 13)})
    stored_heat = fit_heating(hand_days(60, seed=2))
    assert stored_heat.ok
    end_ts = int(NOW.timestamp())
    start_ts = int((NOW - pd.Timedelta(days=50)).timestamp())
    engine._save(conn, "cp_heat", stored_heat, start_ts, end_ts - 10 * 86400, end_ts - 10 * 86400)
    summer_only = pd.DataFrame({
        "runtime_heat_min": 0.0, "runtime_cool_min": 180.0, "out_mean": 82.0,
        "season": "cooling", "excluded_reason": None, "coverage_pct": 100.0,
    }, index=pd.date_range("2027-07-01", periods=10, freq="D", name="date"))
    res = ny.normal_year(make_input(conn, days=summer_only))
    assert res.ok and res.values["heating_hours"] is not None and res.values["heating_hours"] > 0
