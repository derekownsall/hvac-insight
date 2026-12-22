"""Measured electricity: integration, cost, and the power analyses, all on synthetic data."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
import synth_power as sp
from hvac import config, db
from hvac.analysis import engine, power

T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
S0 = int(T0.timestamp())
TZ = "America/New_York"


def flat(start, seconds, watts, step=60):
    return [(start + i, watts) for i in range(0, seconds + 1, step)]


# ---- integration -----------------------------------------------------------------------------------
def test_integrate_weights_irregular_samples_by_time():
    ts = np.array([0.0, 60, 600, 900])          # 1000 W for 60 s, 2000 W for 540 s, 500 W for 300 s
    w = np.array([1000.0, 2000, 500, 9999])     # the last reading holds for nothing: nothing is extrapolated
    kwh, covered = power.integrate(ts, w, np.array([0.0, 3600]))
    assert kwh[0] == pytest.approx((1000 * 60 + 2000 * 540 + 500 * 300) / 3.6e6)
    assert covered[0] == 900


def test_integrate_a_long_gap_is_missing_not_zero():
    ts = np.array([0.0, 600, 1201, 1261])       # exactly 10 minutes counts, 601 s does not
    w = np.array([1000.0, 1000, 1000, 1000])
    kwh, covered = power.integrate(ts, w, np.array([0.0, 3600]))
    assert covered[0] == 660 and kwh[0] == pytest.approx(1000 * 660 / 3.6e6)


def test_integrate_splits_at_bucket_edges_and_skips_unknown_readings():
    ts = np.array([3300.0, 3900, 4200, 4500])
    w = np.array([1200.0, np.nan, 600, 600])
    kwh, covered = power.integrate(ts, w, np.array([0.0, 3600, 7200]))
    assert covered.tolist() == [300, 600]
    assert kwh[0] == pytest.approx(1200 * 300 / 3.6e6) and kwh[1] == pytest.approx((1200 * 300 + 600 * 300) / 3.6e6)


def test_hourly_and_daily_from_the_table(conn):
    sp.insert(conn, "heat_pump", flat(S0 + 12 * 3600, 7200, 1500.0))
    sp.insert(conn, "heat_pump", [(S0 + 12 * 3600, 1500.0)])            # a duplicate timestamp counts once
    h = power.hourly(conn, "heat_pump", T0 + timedelta(hours=11), T0 + timedelta(hours=15))
    assert h["covered_s"].tolist() == [0, 3600, 3600, 0]
    assert np.isnan(h["kwh"].iloc[0]) and h["kwh"].iloc[1] == pytest.approx(1.5)
    d = power.daily(conn, "heat_pump", date(2027, 1, 3), date(2027, 1, 4), TZ)
    assert np.isnan(d["kwh"].iloc[0]) and d["kwh"].iloc[1] == pytest.approx(3.0)
    assert d["coverage"].iloc[1] == pytest.approx(2 / 24)


def test_negative_equipment_readings_are_missing_but_the_whole_home_may_export(conn):
    for circuit in ("heat_pump", "whole_home"):
        sp.insert(conn, circuit, flat(S0, 3600, -500.0))
    assert np.isnan(power.hourly(conn, "heat_pump", T0, T0 + timedelta(hours=1))["kwh"].iloc[0])
    assert power.hourly(conn, "whole_home", T0, T0 + timedelta(hours=1))["kwh"].iloc[0] == pytest.approx(-0.5)


def test_empty_table(conn):
    assert power.has_data(conn) is False
    assert power.now_summary(conn, pd.Timestamp(T0), TZ) is None
    out = engine.run_nightly(conn, T0)[power.KIND]
    assert out.ok is False and out.refusal == "no power monitor yet"


# ---- cost and summaries -----------------------------------------------------------------------------
def test_cost_is_none_without_a_price_and_follows_the_bills(conn):
    noon = S0 + 17 * 3600
    sp.insert(conn, "heat_pump", flat(noon, 3600, 2000.0))
    now = pd.Timestamp(T0 + timedelta(days=1))
    r = power.recent_summary(conn, now, TZ)
    assert r["headline"]["kwh"] == pytest.approx(2.0) and r["headline"]["cost"] is None
    config.set_setting(conn, "electricity_price", "0.20")
    assert power.recent_summary(conn, now, TZ)["headline"]["cost"] == pytest.approx(0.40)
    with conn:
        conn.execute("INSERT INTO bill(start_date, end_date, price_per_kwh, confirmed, added_at) VALUES "
                     "('2027-01-01', '2027-01-31', 0.10, 1, 0)")
    assert power.recent_summary(conn, now, TZ)["headline"]["cost"] == pytest.approx(0.20)


def test_recent_summary_adds_the_air_handler_but_never_the_whole_home(conn):
    noon = S0 + 17 * 3600
    for circuit, watts in (("heat_pump", 2000.0), ("air_handler", 500.0), ("whole_home", 5000.0)):
        sp.insert(conn, circuit, flat(noon, 3600, watts))
    r = power.recent_summary(conn, pd.Timestamp(noon + 3600, unit="s", tz="UTC"), TZ)
    assert r["headline"]["label"] == "Heat pump and air handler" and r["headline"]["kwh"] == pytest.approx(2.5)
    assert r["circuits"]["whole_home"]["kwh"] == pytest.approx(5.0)
    assert r["headline"]["coverage"] == pytest.approx(1.0)     # of the time since the monitor's first reading
    assert len(r["days"]) == 30 and r["days"][-1]["date"] == "2027-01-04"
    m = power.months(conn, pd.Timestamp(noon + 3600, unit="s", tz="UTC"), TZ)
    assert [x["month"] for x in m] == ["2027-01"] and m[0]["kwh"]["heat_pump"] == pytest.approx(2.0)


def test_now_summary(conn):
    noon = S0 + 17 * 3600
    sp.insert(conn, "heat_pump", flat(noon, 3600, 2000.0))
    s = power.now_summary(conn, pd.Timestamp(noon + 3660, unit="s", tz="UTC"), TZ)
    assert s["watts"] == 2000.0 and s["today_kwh"] == pytest.approx(2.0) and s["today_cost"] is None
    late = power.now_summary(conn, pd.Timestamp(noon + 7200, unit="s", tz="UTC"), TZ)
    assert late["watts"] is None and late["today_kwh"] == pytest.approx(2.0)   # a stale reading is not "now"


# ---- running power, load, standby --------------------------------------------------------------------
def test_observed_max_ignores_a_single_spike():
    ts = np.arange(0.0, 60 * 1000, 60)
    w = np.full(len(ts), 1800.0)
    w[500] = 9000.0
    assert power.observed_max(ts, w) == pytest.approx(1800.0)


def test_load_distribution_and_standby(conn):
    # 12 h at 2000 W (the maximum), 24 h at 800 W (40% of it), 12 h idle at 15 W
    sp.insert(conn, "heat_pump", flat(S0, 12 * 3600, 2000.0))
    sp.insert(conn, "heat_pump", flat(S0 + 12 * 3600 + 60, 24 * 3600, 800.0))
    sp.insert(conn, "heat_pump", flat(S0 + 36 * 3600 + 120, 12 * 3600, 15.0))
    ts, w = power.load_power(conn, "heat_pump", T0, T0 + timedelta(days=3))
    max_w = power.observed_max(ts, w)
    load = power.load_distribution(ts, w, max_w)
    assert load["ok"] and load["max_w"] == 2000.0 and load["running_h"] == pytest.approx(36, abs=0.1)
    share = {b["from_pct"]: b["share"] for b in load["bands"]}
    assert share[40] == pytest.approx(2 / 3, abs=0.01) and share[90] == pytest.approx(1 / 3, abs=0.01)
    idle = power.standby(ts, w, power.running_threshold(max_w), T0, T0 + timedelta(days=3))
    assert idle["watts"] == 15.0 and idle["hours"] == pytest.approx(12, abs=0.1)


def test_load_distribution_needs_running_time():
    ts = np.arange(0.0, 3600, 60)
    w = np.full(len(ts), 1500.0)
    out = power.load_distribution(ts, w, 1500.0)
    assert out["ok"] is False and "1.0 h of the 10 h" in out["message"]


def test_temperature_bins_split_heating_and_cooling():
    index = pd.date_range("2027-01-04", periods=12, freq="1h", tz="UTC")
    hours = pd.DataFrame({"temp": [31.0] * 4 + [33.0] * 4 + [81.0] * 4, "run_w": [1000.0] * 4 + [1200.0] * 4 + [700.0] * 4,
                          "run_s": [3600.0] * 12, "mode": ["heat"] * 8 + ["cool"] * 4}, index=index)
    bins = power.temperature_bins(hours)
    assert bins == [{"mode": "cool", "from_f": 80, "watts": 700.0, "hours": 4},
                    {"mode": "heat", "from_f": 30, "watts": 1100.0, "hours": 8}]


# ---- heating baseline -----------------------------------------------------------------------------
def heating_days(n, slope=1.2, base=1.0, noise=0.4, seed=3):
    rng = np.random.default_rng(seed)
    out = rng.uniform(15, 50, n)
    kwh = base + slope * np.maximum(0, 58 - out) + rng.normal(0, noise, n)
    return pd.DataFrame({"out_mean": out, "kwh": kwh, "season": "heating", "excluded_reason": None},
                        index=pd.date_range("2027-01-01", periods=n, name="date"))


def test_baseline_refuses_under_14_usable_days_and_says_how_many():
    out = power.heating_baseline(heating_days(13))
    assert out["ok"] is False and out["n"] == 13 and "13 usable heating days of the 14 needed" in out["message"]
    days = heating_days(20)
    days.iloc[:8, days.columns.get_loc("kwh")] = np.nan     # unmeasured days are not usable
    assert power.heating_baseline(days)["n"] == 12


@pytest.mark.parametrize("n", [16, 40])
def test_baseline_recovers_the_slope_with_an_interval(n):
    out = power.heating_baseline(heating_days(n))
    assert out["ok"], out
    assert out["n"] == n and out["early"] is (n < 21)
    lo, hi = out["kwh_per_dd_interval"]
    assert lo < 1.2 < hi and out["kwh_per_dd"] == pytest.approx(1.2, rel=0.15)


# ---- rising draw -----------------------------------------------------------------------------------
def test_rising_draw_false_alarms_are_rare_on_unchanged_data():
    results = [power.rising_draw(sp.hourly_draw(seed), TZ) for seed in range(100)]
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]][:1]
    assert sum(r["rising"] for r in results) <= 2
    assert abs(np.mean([r["change_pct"] for r in results])) < 2.0    # matching at the same temperature is unbiased


def test_rising_draw_finds_a_20_percent_rise():
    results = [power.rising_draw(sp.hourly_draw(seed, rise=0.20, rise_days=14), TZ) for seed in range(30)]
    assert sum(r["rising"] for r in results) >= 27
    assert np.mean([r["change_pct"] for r in results]) == pytest.approx(20, abs=3)
    assert results[0]["interval"][0] < results[0]["change_pct"] < results[0]["interval"][1]


def test_rising_draw_refuses_without_enough_history_or_overlap():
    out = power.rising_draw(sp.hourly_draw(0, days=35), TZ)
    assert out["ok"] is False and "35 days" in out["message"] and "44" in out["message"]
    h = sp.hourly_draw(0, days=80)
    h.iloc[-14 * 24:, h.columns.get_loc("temp")] -= 60      # colder than anything the baseline saw
    out = power.rising_draw(h, TZ)
    assert out["ok"] is False and "temperatures" in out["message"]
    assert power.rising_draw(h.iloc[:0], TZ)["ok"] is False


# ---- the registered analysis --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def powered(tmp_path_factory):
    path = tmp_path_factory.mktemp("power") / "hvac.sqlite3"
    conn = db.connect(path)
    wx = synth.make_weather(60, "2027-01-04", seed=1, mean_f=30, swing_f=12, noise_f=8.0)
    res = synth.simulate(synth.House(), wx, pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp("2027-01-04", tz="UTC")])))
    synth.write_to_db(conn, res, wx)
    for circuit, rows in sp.house_rows(res.truth).items():
        sp.insert(conn, circuit, rows)
    config.set_setting(conn, "electricity_price", "0.15")
    engine.run_nightly(conn, T0 + timedelta(days=60))
    conn.close()
    return path


def test_registered_analysis_gives_every_part(powered):
    conn = db.connect(powered)
    try:
        r = engine.latest(conn, power.KIND)
    finally:
        conn.close()
    assert r.ok, r.refusal
    assert r.values["kwh_30d"] > 0 and r.values["cost_30d"] == pytest.approx(r.values["kwh_30d"] * 0.15, rel=0.01)
    assert r.values["standby_w"] == pytest.approx(sp.IDLE_W, abs=1)
    d = r.details
    assert d["bins"] and all(b["mode"] == "heat" for b in d["bins"])
    assert d["load"]["ok"] and d["baseline"]["ok"] and d["baseline"]["kwh_per_dd"] > 0
    assert d["rising"]["ok"] and d["rising"]["rising"] is False
    assert [m["month"] for m in d["months"]][:2] == ["2027-01", "2027-02"]
    assert "cop" not in r.to_json().lower()


def test_whole_home_only_says_the_heat_pump_is_not_measured(conn):
    sp.insert(conn, "whole_home", flat(S0, 7200, 900.0))
    r = engine.run_nightly(conn, T0 + timedelta(days=1))[power.KIND]
    assert r.ok and r.values["kwh_30d"] == pytest.approx(1.8)
    for part in ("load", "baseline", "rising"):
        assert r.details[part]["ok"] is False and "heat pump's own circuit" in r.details[part]["message"]
    assert r.details["standby"] == {} and r.details["bins"] == []


def test_n6_baseline_excludes_aux_dominated_days(conn):
    days = heating_days(24)
    days["runtime_aux_min"] = 0.0
    days.iloc[:6, days.columns.get_loc("runtime_aux_min")] = 45.0  # >= 15 min aux strip heat
    # Seed 24 days of 24h heat_pump power readings in America/New_York
    start_utc = int(pd.Timestamp("2027-01-01", tz=TZ).tz_convert("UTC").timestamp())
    end_ts = pd.Timestamp("2027-01-26", tz=TZ).tz_convert("UTC")
    sp.insert(conn, "heat_pump", flat(start_utc, 25 * 86400, 1000.0, step=300))

    config.set_setting(conn, "backup_heat", "none")
    kept_none = power._baseline_days(conn, days, TZ, end_ts)
    assert kept_none["excluded_reason"].isna().sum() == 24

    config.set_setting(conn, "backup_heat", "electric_strips")
    kept_aux = power._baseline_days(conn, days, TZ, end_ts)
    assert (kept_aux["excluded_reason"] == "backup_heat").sum() == 6
    assert kept_aux["excluded_reason"].isna().sum() == 18
