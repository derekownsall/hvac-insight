"""Cooling parity: the energy baseline, expected-versus-actual in both modes, what-if dollars, and unseen heat."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hvac import config, cost
from hvac.analysis import engine, power, towt, whatif
from hvac.analysis.stats import AnalysisResult
from test_web_core import FakeCollector, make_client
from test_whatif import SP, cool_fit, typical_year


# ---- kWh per degree-day ------------------------------------------------------------------------------------
def cooling_days(n, slope=0.9, base=1.0, noise=0.3, seed=4):
    rng = np.random.default_rng(seed)
    out = rng.uniform(66, 92, n)
    kwh = base + slope * np.maximum(0, out - 70) + rng.normal(0, noise, n)
    return pd.DataFrame({"out_mean": out, "kwh": kwh, "season": "cooling", "excluded_reason": None,
                         "runtime_cool_min": 20 * np.maximum(0, out - 70)},
                        index=pd.date_range("2027-06-01", periods=n, name="date"))


def test_cooling_baseline_recovers_the_slope():
    out = power.cooling_baseline(cooling_days(45))
    assert out["ok"], out
    lo, hi = out["kwh_per_dd_interval"]
    assert lo < 0.9 < hi and out["kwh_per_dd"] == pytest.approx(0.9, rel=0.1)
    assert out["balance_point"] == pytest.approx(70, abs=2) and out["base_kwh"] == pytest.approx(1.0, abs=0.5)
    assert len(out["points"]) == out["n"] == 45


def test_cooling_baseline_refuses_without_days_or_cooling():
    out = power.cooling_baseline(cooling_days(13))
    assert not out["ok"] and "13 usable cooling days of the 14 needed" in out["message"]
    idle = cooling_days(30).assign(runtime_cool_min=0.0, kwh=0.3)   # mild days with only standby draw
    out = power.cooling_baseline(idle)
    assert not out["ok"] and out["ran"] == 0 and "had any cooling" in out["message"]
    assert power.heating_baseline(cooling_days(30))["n"] == 0        # cooling days never enter the heating one


# ---- expected versus actual, both modes --------------------------------------------------------------------
def hours_of(mode, start, n_days, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{start} 04:00", periods=n_days * 24, freq="1h", tz="UTC", name="ts")
    mid, sign = (30.0, 1.0) if mode == "heat" else (80.0, -1.0)
    wave = np.sin(2 * np.pi * np.arange(len(idx)) / 24 - 2)
    temp = mid + 8 * wave + 6 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 9))
    run = np.clip(6 + 0.9 * np.clip(sign * (55 + (mode == "cool") * 15 - temp), 0, None) + rng.normal(0, 1.0, len(idx)), 0, 60)
    return pd.DataFrame({"run_frac": run / 60, "coverage": 1.0, "mode_name": mode, "temp": temp, "ghi": 0.0,
                         "wind": rng.uniform(2, 10, len(idx))}, index=idx)


ODD_DAY = date(2027, 8, 20)


def two_seasons(heat_days=60, cool_days=45):
    heat, cool = hours_of("heat", "2027-03-01", heat_days), hours_of("cool", "2027-07-15", cool_days, seed=1)
    odd = cool.index.tz_convert("America/New_York").date == ODD_DAY
    cool.loc[odd, "run_frac"] = np.clip(cool.loc[odd, "run_frac"] + 0.3, 0, 1)
    return pd.concat([heat, cool])


def test_the_other_season_is_modelled_and_flagged():
    r = towt.evaluate(two_seasons(), pd.DataFrame())
    assert r.ok, r.refusal
    assert r.details["mode"] == "heat"                 # ran more, so the headline figures are heating's
    assert r.details["modes"]["heat"]["ok"] and r.details["modes"]["cool"]["ok"]
    assert r.values["train_days"] == r.details["modes"]["heat"]["train_days"]
    by = {e["date"]: e for e in r.details["days"]}
    assert len(by) == len(r.details["days"])           # no date twice
    odd = by[ODD_DAY.isoformat()]
    assert odd["mode"] == "cool" and odd["flag"] == "high"
    assert {e["mode"] for e in r.details["days"]} == {"heat", "cool"}
    assert r.values["flagged_days"] == sum(e["flag"] is not None for e in r.details["days"])


def test_the_heating_entries_do_not_change_when_summer_is_added():
    alone = towt.evaluate(hours_of("heat", "2027-03-01", 60), pd.DataFrame())
    both = towt.evaluate(two_seasons(), pd.DataFrame())
    assert [e for e in both.details["days"] if e["mode"] == "heat"] == alone.details["days"]


def test_a_short_season_is_left_out_with_its_reason():
    r = towt.evaluate(two_seasons(heat_days=60, cool_days=10), pd.DataFrame())
    assert r.ok and r.details["mode"] == "heat" and {e["mode"] for e in r.details["days"]} == {"heat"}
    cool = r.details["modes"]["cool"]
    assert not cool["ok"] and "28 usable cooling days" in cool["message"]
    r = towt.evaluate(two_seasons(heat_days=12), pd.DataFrame())   # only cooling can be judged
    assert r.ok and r.details["mode"] == "cool" and not r.details["modes"]["heat"]["ok"]


def test_the_alert_names_the_flagged_days_own_mode(conn):
    from hvac import alerts
    from datetime import datetime, timezone

    entry = {"date": "2027-08-20", "mode": "cool", "actual": 600.0, "expected": 300.0, "lo": 250.0, "hi": 350.0, "flag": "high"}
    engine._save(conn, "expected", AnalysisResult(kind="expected", ok=True, details={"mode": "heat", "days": [entry]}), 0, 1, 1)
    ctx = alerts.RuleContext(conn=conn, now=datetime(2027, 8, 21, 12, tzinfo=timezone.utc), samples_24h=pd.DataFrame(),
                             collector_status={}, settings={"tz": "America/New_York"})
    assert "the cooling ran" in alerts.unusual_day(ctx)[0].message


# ---- what-if and its dollars -------------------------------------------------------------------------------
def test_whatif_runs_cooling_without_a_heating_model():
    r = whatif.whatif(None, cool_fit(), typical_year(), {"k_ua": -0.15}, SP, n_draws=5)
    assert r.ok, r.refusal
    assert r.values["cooling_hours_base"] > 0 and r.values["cooling_change_pct"] < 0
    assert r.values["heating_hours_base"] is None and r.values["cold_limit_base"] is None and "rc_heat" in r.details["heating_reason"]


def test_the_rate_api_gives_cooling_dollars(tmp_path):
    from hvac import db

    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    config.set_setting(conn, "electricity_price", "0.10")
    client = make_client(path, FakeCollector())
    assert client.get("/api/bills/rate").json() == {"rate": None}
    config.set_setting(conn, "rated_cooling_btuh", "24000")
    config.set_setting(conn, "seer2", "16")
    j = client.get("/api/bills/rate").json()
    assert j["rate"] is None and j["cooling_rate"]["per_hour"] == pytest.approx(24000 / 16 / 1000 * 0.10) and j["cooling_rate"]["rough"]
    conn.close()


# ---- a heat source the app cannot see ----------------------------------------------------------------------
def test_unseen_heat_keeps_the_typical_year_cooling(conn):
    values = {"heating_hours": 900.0, "cooling_hours": 400.0, "heating_hours_rc": 950.0, "cooling_hours_rc": 420.0,
              "full_capacity_share": 0.1, "heating_extrapolated_share": 0.0}
    engine._save(conn, "normal_year", AnalysisResult(kind="normal_year", ok=True, values=values,
                                                     intervals={"heating_hours": (800, 1000), "cooling_hours": (350, 450)}), 0, 1, 1)
    config.set_setting(conn, "unseen_heat", "wood stove")
    r = engine.latest(conn, "normal_year")
    assert r.ok and r.values["cooling_hours"] == 400.0 and r.values["cooling_hours_rc"] == 420.0
    assert r.values["heating_hours"] is None and r.values["heating_hours_rc"] is None and list(r.intervals) == ["cooling_hours"]
    assert "wood stove" in r.details["heating_note"]
    config.set_setting(conn, "electricity_price", "0.10")
    config.set_setting(conn, "rated_btuh_47", "36000")
    config.set_setting(conn, "hspf2", "9")
    heat = cost.typical_year(conn, date(2027, 1, 1))
    assert not heat["ok"] and "wood stove" in heat["reason"]
    engine._save(conn, "normal_year", AnalysisResult(kind="normal_year", ok=True, values={"heating_hours": 900.0}), 0, 2, 2)
    assert not engine.latest(conn, "normal_year").ok   # nothing about cooling to keep
