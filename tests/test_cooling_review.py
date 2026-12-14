"""Gaps left after the cooling work: a typical year with only summer data, the plain names of the analyses, the
cooling side while a heat source is unseen, moisture that only repeats the temperature, and the cooling forecast
alert under an automatic thermostat."""
from datetime import date

import numpy as np
import pytest

from hvac import alerts, config, cost, systems
from hvac.analysis import engine, hotlimit, normal_year as ny
from hvac.analysis.changepoint import fit_cooling, predict
from hvac.analysis.stats import AnalysisResult
from hvac.web import api_core, api_performance
from hvac.weather.typical_year import store_typical_year
from test_hotlimit import NOW, ctx_at
from test_humidity_baselines import cooling_days
from test_normal_year import hinge, make_input, typical_frame
from test_systems import NOW as SYS_NOW, OUTS, add_days


def warm_year(h):
    return 60.0 + 25.0 * np.sin(2 * np.pi * (h - 2000) / 8760)


# ---- the typical year with only summer data ----------------------------------------------------------------------
def test_a_refused_heating_baseline_still_rates_the_cooling():
    no_heat = AnalysisResult.refuse("cp_heat", "only 0 usable heating days so far", n=0)
    r = ny.rate(no_heat, hinge("cp_cool", 4.0, 70.0, n=40), typical_frame(warm_year), "America/New_York")
    assert r.ok and r.n == 40 and r.grade == "B"
    assert r.values["cooling_hours"] > 0
    assert r.values["heating_hours"] is None and r.values["full_capacity_share"] is None
    assert "only 0 usable heating days" in r.details["heating_note"]


def test_nothing_to_rate_gives_the_heating_reason():
    no_heat = AnalysisResult.refuse("cp_heat", "only 0 usable heating days so far")
    for cool in (None, AnalysisResult.refuse("cp_cool", "no cooling")):
        r = ny.rate(no_heat, cool, typical_frame(warm_year), "America/New_York")
        assert not r.ok and "only 0 usable heating days" in r.refusal


def test_a_heating_extrapolation_no_longer_takes_the_cooling_with_it():
    heat = hinge("cp_heat", 10.0, 60.0)
    heat.details["out_min"] = 55.0
    r = ny.rate(heat, hinge("cp_cool", 4.0, 70.0), typical_frame(warm_year), "America/New_York")
    assert r.ok and r.values["cooling_hours"] > 0 and r.values["heating_hours"] is None
    assert "extrapolation" in r.details["heating_note"]


def test_a_summer_only_home_gets_cooling_hours_and_cost(conn):
    store_typical_year(conn, typical_frame(warm_year, wind=5.0, ghi=150.0, rh=60.0, pressure=1013.0),
                       {m: 2000 for m in range(1, 13)})
    result = ny.normal_year(make_input(conn, days=cooling_days()))
    assert result.ok, result.refusal
    engine._save(conn, "normal_year", result, 0, 1, 1)
    for key, value in (("electricity_price", "0.10"), ("rated_btuh_47", "36000"), ("hspf2", "9"),
                       ("rated_cooling_btuh", "24000"), ("seer2", "16")):
        config.set_setting(conn, key, value)
    cool = cost.cooling_year(conn, date(2027, 9, 1))
    assert cool["ok"] and cool["hours"] == pytest.approx(result.values["cooling_hours"])
    heat = cost.typical_year(conn, date(2027, 9, 1))
    assert not heat["ok"] and "heating baseline" in heat["reason"]
    assert "heating baseline" in api_core._normal_year(conn)["heating_note"]


# ---- plain names -------------------------------------------------------------------------------------------------
def test_every_analysis_has_a_plain_name():
    for kind in engine.ANALYSES:
        assert api_performance.title(kind) != kind.replace("_", " ") or kind == "normal year", kind
        assert api_performance.title(kind)[0].isupper(), kind


# ---- a heat source the app cannot see ----------------------------------------------------------------------------
def test_unseen_heat_leaves_the_home_cooling_fit(conn):
    add_days(conn, [max(0, (55 - o) * 8) for o in OUTS], OUTS)
    with conn:
        conn.execute("UPDATE day SET data_json = json_set(data_json, '$.runtime_cool_min', 120)")
    systems.set_unseen(conn, "wood stove")
    home = systems.home(conn, SYS_NOW)
    assert home["heat"] is None and "wood stove" in home["why"]
    assert home["cooled"] and home["cool"] is not None and home["cool_why"] is None


# ---- moisture that only repeats the temperature ------------------------------------------------------------------
def test_moisture_that_moves_with_the_temperature_is_left_out():
    days = cooling_days(per_gkg=0.0)
    days["out_w"] = 2.0 * np.exp(days["out_mean"] / 40.0)
    r = fit_cooling(days)
    assert r.ok, r.refusal
    assert "too closely" in r.details["dropped_terms"]["humidity"] and r.values["humidity_coef"] is None
    assert r.values["heat_gain_index"] == pytest.approx(20.0, abs=0.7)
    assert predict(r, days.drop(columns="out_w")).notna().all()


# ---- the cooling forecast alert ----------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", [0, 3])   # off, automatic: no cooling forecast is made, so the episode must not hang open
async def test_wont_keep_up_cool_ends_outside_cool_mode(conn, monkeypatch, mode):
    monkeypatch.setattr(alerts, "RULES", {"wont_keep_up_cool": alerts.RULES["wont_keep_up_cool"]})
    monkeypatch.setattr(hotlimit, "outlook_cached", lambda c, now, tz: None)
    alerts._set_active(conn, "wont_keep_up_cool", True)
    with conn:
        conn.execute("INSERT INTO sample(ts, mode) VALUES (?, ?)", (int(NOW.timestamp()) - 60, mode))
    assert await alerts.evaluate(conn, ctx_at(conn, NOW), http=None) == []
    assert not alerts._is_active(conn, "wont_keep_up_cool")
