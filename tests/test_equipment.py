"""Task 23: equipment health (capacity index, recovery index, trend alarms, defrost flags, cycle health, alert)."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from hvac import alerts, config, db
from hvac.analysis import engine, equipment
from hvac.analysis.cycles import build_cycles, rebuild_cycles
from hvac.analysis.frames import load_cycles, samples_frame
from hvac.analysis.stats import AnalysisResult
from hvac.db import WEATHER_COLUMNS
from hvac.weather.store import upsert_weather
from test_web_core import FakeCollector, make_client

TZ = "America/New_York"
UTC = "UTC"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def save_window(conn, kind, result, ws: int, we: int, created: int = 0, rolling: bool = True):
    """``engine._save`` marking the row as a rolling (or trailing) window when the engine knows the mark (final review B
    I2): trend readers only take rolling windows."""
    import inspect
    if "rolling" in inspect.signature(engine._save).parameters:
        engine._save(conn, kind, result, ws, we, created, rolling=rolling)
    else:
        engine._save(conn, kind, result, ws, we, created)


# ---- capacity index and trend alarms ----------------------------------------------------------------------------
def make_history(n_weeks=40, drop_week=None, drop=0.15, noise=0.01, seed=1):
    """Weekly rc_heat windows (30 days long) whose heat-pump rate q0 + q1 (To - 32) falls by ``drop`` from ``drop_week``."""
    rng = np.random.default_rng(seed)
    t0 = ts("2027-02-01")
    out = []
    for w in range(n_weeks):
        end = t0 + pd.Timedelta(weeks=w)
        scale = 1.0 - (drop if drop_week is not None and w >= drop_week else 0.0)
        q0 = 8.0 * scale * (1 + rng.normal(0, noise))
        q1 = 0.08 * scale
        res = AnalysisResult(kind="rc_heat", ok=True, n=30, values={"q0": q0, "q1": q1},
                             intervals={"q0": (q0 - 0.3, q0 + 0.3), "q1": (q1 - 0.01, q1 + 0.01)})
        out.append((end - pd.Timedelta(days=30), end, res))
    return out


def test_capacity_index_columns_and_values():
    hist = make_history(6)
    hist.append((ts("2027-06-01"), ts("2027-07-01"), AnalysisResult.refuse("rc_heat", "not enough idle stretches")))
    cap = equipment.capacity_index(hist)
    assert len(cap) == 6  # the refusal is skipped
    q0, q1 = hist[0][2].values["q0"], hist[0][2].values["q1"]
    assert cap["q_at_17"].iloc[0] == pytest.approx(q0 + q1 * (17 - 32))
    assert cap["q_at_47"].iloc[0] == pytest.approx(q0 + q1 * (47 - 32))
    assert (cap["q_at_17_lo"] < cap["q_at_17"]).all() and (cap["q_at_17"] < cap["q_at_17_hi"]).all()
    assert (cap["q_at_47_lo"] < cap["q_at_47"]).all()
    assert not cap["anchored"].any() and cap["btuh_at_17"].isna().all()
    assert cap.index.is_monotonic_increasing and cap.index.tz is not None


def test_capacity_index_absolute_when_anchored():
    res = AnalysisResult(kind="rc_heat", ok=True, n=30, values={"q0": 8.0, "q1": 0.08, "q_hp_btuh_17": 18000.0, "q_hp_btuh_47": 26000.0},
                         intervals={"q0": (7.8, 8.2), "q1": (0.07, 0.09)})
    cap = equipment.capacity_index([(ts("2027-01-01"), ts("2027-01-31"), res)])
    assert bool(cap["anchored"].iloc[0])
    assert cap["btuh_at_17"].iloc[0] == 18000.0 and cap["btuh_at_47"].iloc[0] == 26000.0
    assert cap["btuh_at_17_lo"].iloc[0] < 18000.0 < cap["btuh_at_17_hi"].iloc[0]


def test_capacity_index_empty():
    cap = equipment.capacity_index([])
    assert len(cap) == 0 and "q_at_17" in cap.columns


def test_capacity_drop_detected():
    cap = equipment.capacity_index(make_history(40, drop_week=20))
    alarms = equipment.trend_alarms(cap["q_at_17"])
    weeks = [int((d - cap.index[0]) / pd.Timedelta(weeks=1)) for d in alarms["bocpd"]]
    assert any(abs(w - 20) <= 3 for w in weeks), weeks
    assert alarms["cusum"], "the CUSUM sees the sustained shift too"
    first = alarms["cusum"][0]
    assert 20 <= int((first - cap.index[0]) / pd.Timedelta(weeks=1)) <= 24
    # nothing before the drop and no repeated alarms for the same shift
    assert all(w >= 17 for w in weeks)
    assert len(alarms["cusum"]) == 1
    # the change point is only reported once it had evidence (lag weeks after it)
    det = alarms["bocpd_detected"]
    assert len(det) == len(alarms["bocpd"]) and all(d > c for c, d in zip(alarms["bocpd"], det))


def test_flat_series_raises_no_alarm():
    for seed in range(5):
        cap = equipment.capacity_index(make_history(52, seed=seed))
        alarms = equipment.trend_alarms(cap["q_at_17"])
        assert alarms["bocpd"] == [] and alarms["cusum"] == [], seed


def test_trend_alarms_short_or_bad_series():
    s = pd.Series(np.ones(6), index=pd.date_range("2027-01-04", periods=6, freq="7D"))
    out = equipment.trend_alarms(s)
    assert out["bocpd"] == [] and out["cusum"] == [] and "at least" in out["refusal"]
    s = pd.Series([np.nan] * 30, index=pd.date_range("2027-01-04", periods=30, freq="7D"))
    assert equipment.trend_alarms(s)["bocpd"] == []


def test_a_change_in_the_last_weeks_is_not_acted_on_early():
    """A shift that began less than ``lag`` weeks before the end has too little evidence for a BOCPD alarm."""
    cap = equipment.capacity_index(make_history(30, drop_week=29))
    assert equipment.trend_alarms(cap["q_at_17"])["bocpd"] == []


def ar1_series(n, phi, rel, rng, level=2.0):
    e = np.zeros(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = phi * e[i - 1] + rng.normal(0, np.sqrt(1 - phi**2))
    return pd.Series(level * (1 + rel * e), index=pd.date_range("2027-01-05", periods=n, freq="7D"))


@pytest.mark.parametrize("rel", [0.05, 0.10])
def test_autocorrelated_noise_rarely_alarms(rel):
    """Weekly values are not independent: a flat AR(1) 0.5 series must alarm on fewer than 5 in 100 series
    (the spread is widened for autocorrelation; the recovery series also needs a 10% change and 4 weeks of it)."""
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(120):
        a = equipment.trend_alarms(ar1_series(40, 0.5, rel, rng), min_rel_change=equipment.RECOVERY_MIN_REL_CHANGE)
        hits += bool(a["bocpd"] or a["cusum"])
    assert hits / 120 < 0.05, hits


def test_autocorrelation_estimate_ignores_a_real_step():
    rng = np.random.default_rng(3)
    x = 2.0 * (1 + 0.01 * rng.standard_normal(40))
    x[20:] *= 0.85
    assert equipment.lag1_ar(x) < 0.3
    assert equipment.lag1_ar(ar1_series(400, 0.5, 0.05, rng).to_numpy()) == pytest.approx(0.5, abs=0.15)


def test_a_short_blip_is_not_a_lasting_change():
    """Three low weeks that then recover are not reported by CUSUM: the shift has to hold for four weeks."""
    rng = np.random.default_rng(4)
    x = 2.0 * (1 + 0.01 * rng.standard_normal(30))
    x[20:23] *= 0.7
    a = equipment.trend_alarms(pd.Series(x, index=pd.date_range("2027-01-05", periods=30, freq="7D")))
    assert a["cusum"] == []
    x[20:] = 2.0 * 0.7
    held = equipment.trend_alarms(pd.Series(x, index=pd.date_range("2027-01-05", periods=30, freq="7D")))
    assert held["cusum"] and held["cusum_detected"][0] == held["cusum"][0] + pd.Timedelta(weeks=equipment.PERSIST_WEEKS - 1)


def test_capacity_trend_uses_rolling_windows_only(conn):
    """The nightly trailing windows overlap the rolling ones by all but a day; only the rolling ones form the trend."""
    from hvac.analysis.frames import local_day_bounds
    first = pd.Timestamp("2027-01-04 15:00", tz="UTC")
    conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68)", (int(first.timestamp()),))
    anchor = local_day_bounds(first.tz_convert(TZ).date(), TZ)[0]
    spec = engine._SPECS["rc_heat"]
    res = AnalysisResult(kind="rc_heat", ok=True, n=30, values={"q0": 8.0, "q1": 0.08}, intervals={"q0": (7.7, 8.3), "q1": (0.07, 0.09)})
    rolling = [anchor + pd.Timedelta(days=spec.window_days + k * spec.rolling_step_days) for k in range(4)]
    trailing = [anchor + pd.Timedelta(days=spec.window_days + 3, hours=7 + k * 24) for k in range(10)]   # 02:00 local nights
    for we in rolling + trailing:
        save_window(conn, "rc_heat", res, int((we - pd.Timedelta(days=spec.window_days)).timestamp()), int(we.timestamp()), 1,
                    rolling=we in rolling)
    got = [pd.Timestamp(we) for _ws, we, _r in equipment.rolling_history(conn, "rc_heat")]
    assert got == rolling


# ---- recovery index ---------------------------------------------------------------------------------------------
def weather_frame(days=240, start="2027-01-04"):
    idx = pd.date_range(ts(start), periods=days * 24, freq="1h", name="ts")
    hour = np.asarray(idx.hour)
    day = np.arange(len(idx)) // 24
    df = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    df["temp"] = 30 + 10 * np.sin(day / 6.0) + 4 * np.sin((hour - 9) / 24 * 2 * np.pi)
    df["rh"] = 60.0
    df["ghi"] = np.clip(500 * np.sin((hour - 6) / 12 * np.pi), 0, None) * (0.4 + 0.6 * (day % 3 == 0))
    return df


def make_events(weather, n_days=200, drop_day=None, drop=0.15):
    """One setback event per local day ending 06:00 local; recovery rate follows the exact linear law of the test."""
    rows = []
    for d in range(n_days):
        end = ts("2027-01-04T11:00") + pd.Timedelta(days=d)  # 06:00 EST
        rec_end = end + pd.Timedelta(hours=2)
        to = equipment._window_mean(weather, "temp", np.array([end.timestamp()]), np.array([rec_end.timestamp()]))[0]
        sun = equipment._window_mean(weather, "ghi", np.array([end.timestamp()]), np.array([rec_end.timestamp()]))[0] * 2 / 1000
        rate = 2.0 + 0.03 * (to - 30) + 0.8 * sun
        if drop_day is not None and d >= drop_day:
            rate -= drop * 2.0 + drop * 0.03 * (to - 30)  # a proportional loss at To = 30 plus its slope
        rows.append((end - pd.Timedelta(hours=8), end, 68.0, 63.0, 68.0, 1, rec_end, rate))
    df = pd.DataFrame(rows, columns=["start", "end", "from_sp", "to_sp", "restored_sp", "preset_id", "recovery_end", "recovery_rate_f_per_h"])
    df["preset_id"] = pd.array(df["preset_id"], dtype="Int64")
    return df


def test_recovery_index_is_normalised_for_weather():
    wx = weather_frame()
    ev = make_events(wx)
    rec = equipment.recovery_index(ev, wx, tz=TZ)
    assert len(rec) >= 25
    assert rec["index"].to_numpy() == pytest.approx(2.0, abs=1e-6)  # rate at To = 30 F without sun, whatever the weather was
    assert rec["raw"].std() > 0.05  # the raw weekly rates do move with the weather
    fit = rec.attrs["fit"]
    assert fit["b_to"] == pytest.approx(0.03, abs=1e-6) and fit["b_sun"] == pytest.approx(0.8, abs=0.02)
    assert (rec.index.day_of_week == 0).all()  # weeks start on Monday


def test_recovery_index_sees_a_loss_and_alarms():
    wx = weather_frame()
    ev = make_events(wx, drop_day=120)
    rec = equipment.recovery_index(ev, wx, tz=TZ)
    assert rec["index"].iloc[-1] < 0.9 * rec["index"].iloc[0]
    alarms = equipment.trend_alarms(rec["index"])
    assert alarms["bocpd"] or alarms["cusum"]
    changed = (rec.index[0] + pd.Timedelta(days=120))
    assert any(abs((d - changed) / pd.Timedelta(weeks=1)) <= 3 for d in alarms["bocpd"] + alarms["cusum"])


def test_recovery_index_refuses_with_a_reason():
    wx = weather_frame()
    ev = make_events(wx, n_days=5)
    rec = equipment.recovery_index(ev, wx, tz=TZ)
    assert len(rec) == 0 and "setback" in rec.attrs["refusal"]
    rec = equipment.recovery_index(make_events(wx).iloc[0:0], wx, tz=TZ)
    assert len(rec) == 0 and rec.attrs["refusal"]
    rec = equipment.recovery_index(make_events(wx), wx.iloc[0:0], tz=TZ)
    assert len(rec) == 0 and "weather" in rec.attrs["refusal"]


# ---- defrost flags ----------------------------------------------------------------------------------------------
def indoor_samples(points):
    """points: (time, indoor)."""
    stamps = [int(ts(t).timestamp()) for t, _ in points]
    rows = [(v, 35.0, 1, 68.0, 78.0, 0, 0, False, False, 1, False, "test", None) for _, v in points]
    return samples_frame(stamps, rows)


def cycle_rows(rows):
    """rows: (start, end, mode, out_temp)."""
    df = pd.DataFrame(rows, columns=["start", "end", "mode", "out_temp"])
    df["start"], df["end"] = pd.to_datetime(df["start"], utc=True), pd.to_datetime(df["end"], utc=True)
    df["complete"] = True
    return df


def test_defrost_flag():
    day = "2027-01-10"
    wx = weather_frame(days=2, start=day)
    wx["temp"], wx["rh"] = 35.0, 85.0
    wx.loc[ts(f"{day}T03:00"):ts(f"{day}T04:00"), "rh"] = 50.0   # B: dry air
    wx.loc[ts(f"{day}T05:00"):ts(f"{day}T06:00"), "temp"] = 50.0  # C: too mild
    cycles = cycle_rows([
        (f"{day}T01:00", f"{day}T01:40", "heat", np.nan),  # A: cold, humid, long, house cooling: defrost
        (f"{day}T03:00", f"{day}T03:40", "heat", np.nan),  # B
        (f"{day}T05:00", f"{day}T05:40", "heat", np.nan),  # C
        (f"{day}T07:00", f"{day}T07:15", "heat", np.nan),  # D: too short
        (f"{day}T09:00", f"{day}T09:40", "heat", np.nan),  # E: house warming up
        (f"{day}T11:00", f"{day}T11:40", "cool", np.nan),  # F: not heating
        (f"{day}T13:00", f"{day}T13:40", "heat", np.nan),  # G: same as A but incomplete
    ])
    cycles.loc[6, "complete"] = False
    # Mid-run dip and recovery (68 -> 66.5 -> 68) for cycles that test the weather/duration/mode gates.
    # Cycle E warms monotonically (66 -> 68) with no dip.
    dip = [
        ("01:00", 68.0), ("01:20", 66.5), ("01:40", 68.0),  # A: frost-prone, long, mid-run dip & recovery
        ("03:00", 68.0), ("03:20", 66.5), ("03:40", 68.0),  # B: dry air (Td below coil temp)
        ("05:00", 68.0), ("05:20", 66.5), ("05:40", 68.0),  # C: too mild (50 F)
        ("07:00", 68.0), ("07:08", 66.5), ("07:15", 68.0),  # D: too short (15 min)
        ("09:00", 66.0), ("09:20", 67.0), ("09:40", 68.0),  # E: warming monotonically
        ("11:00", 68.0), ("11:20", 66.5), ("11:40", 68.0),  # F: not heating
        ("13:00", 68.0), ("13:20", 66.5), ("13:40", 68.0),  # G: incomplete
    ]
    samples = indoor_samples([(f"{day}T{t}", v) for t, v in dip])
    flags = equipment.defrost_flags(cycles, samples, wx)
    assert list(flags.index) == list(cycles.index) and flags.dtype == bool
    assert flags.tolist() == [True, False, False, False, False, False, False]
    # a drop of less than 1 F is not a defrost
    mild = indoor_samples([(f"{day}T01:00", 68.0), (f"{day}T01:20", 67.5), (f"{day}T01:40", 68.0)])
    assert not equipment.defrost_flags(cycles.iloc[:1], mild, wx).iloc[0]


def test_defrost_flags_empty_and_no_weather():
    wx = weather_frame(days=1)
    empty = cycle_rows([]).astype({"complete": bool})
    assert len(equipment.defrost_flags(empty, indoor_samples([("2027-01-10T01:00", 68.0)]), wx)) == 0
    cycles = cycle_rows([("2027-01-10T01:00", "2027-01-10T01:40", "heat", 35.0)])
    flags = equipment.defrost_flags(cycles, indoor_samples([("2027-01-10T01:00", 68.0), ("2027-01-10T01:40", 66.0)]), wx.iloc[0:0])
    assert flags.tolist() == [False]  # no outdoor humidity known: not flagged


def test_rebuild_cycles_persists_defrost(conn):
    start = ts("2027-01-10T00:00")
    wx = weather_frame(days=1, start="2027-01-10")
    wx["temp"], wx["rh"] = 35.0, 85.0
    upsert_weather(conn, wx, "1h", "archive")
    t = int(ts("2027-01-10T01:00").timestamp())
    m = 60
    # one humid cold 40-minute run with a mid-run dip and recovery, then a second one that warms monotonically
    #        ts          indoor  status  status changed
    seq = [(-60 * m, 68.0, 0, None), (0, 68.0, 1, 0), (20 * m, 66.5, 1, 0), (40 * m, 68.0, 0, 40 * m),
           (120 * m, 66.5, 1, 120 * m), (150 * m, 67.5, 1, 120 * m), (160 * m, 68.0, 0, 160 * m)]
    rows = [(t + o, indoor, 35.0, 1, 68.0, 78.0, st, st, 0, 0, 1, 0, "x", None if ch is None else t + ch) for o, indoor, st, ch in seq]
    with conn:
        conn.executemany(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, stage, fan_running,"
            " aux_power, preset_id, hold_active, action_source, status_changed_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    built = rebuild_cycles(conn, start, start + pd.Timedelta(days=1))
    stored = load_cycles(conn, start, start + pd.Timedelta(days=1))
    assert len(built) == 2 and len(stored) == 2
    assert stored["complete"].all()
    assert stored["defrost_suspected"].tolist() == [True, False]
    # the same rebuild again changes nothing (idempotent), also over an overlapping window
    rebuild_cycles(conn, start + pd.Timedelta(hours=2), start + pd.Timedelta(days=1))
    again = load_cycles(conn, start, start + pd.Timedelta(days=1))
    assert len(again) == 2 and again["defrost_suspected"].tolist() == [True, False]


# ---- cycle health -----------------------------------------------------------------------------------------------
def test_short_cycles_counted():
    d1, d2 = "2027-01-10", "2027-01-11"
    rows = [
        (f"{d1}T15:00", f"{d1}T15:03", "heat", 30.0),   # 3 min
        (f"{d1}T16:00", f"{d1}T16:04", "heat", 30.0),   # 4 min
        (f"{d1}T17:00", f"{d1}T17:30", "heat", 30.0),
        (f"{d1}T18:00", f"{d1}T18:06", "heat", 30.0),   # 6 min: short only when the compressor minimum is 6+ min
        (f"{d2}T15:00", f"{d2}T15:10", "heat", 20.0),
        (f"{d2}T16:00", f"{d2}T16:02", "heat", 20.0),   # 2 min
        (f"{d2}T17:00", f"{d2}T17:02", "heat", 20.0),   # incomplete: ignored
        (f"{d2}T18:00", f"{d2}T18:02", "cool", 20.0),   # not heating: ignored
    ]
    cyc = cycle_rows(rows)
    cyc.loc[6, "complete"] = False
    plain = equipment.cycle_health(cyc, weather_frame(days=1), {"tz": UTC})
    assert plain["short_threshold_min"] == 10.0
    assert plain["short_cycles"] == 4 and plain["days"] == 2  # < 10 min: 3, 4, 6, 2
    assert plain["short_by_day"] == {d1: 3, d2: 1}
    assert plain["short_per_day"] == pytest.approx(2.0)
    assert plain["cycles_per_hour"] is not None and plain["cycles_per_hour"] > 0
    assert plain["long_mild_severity"] == "info"
    assert plain["share_under_10min"] == pytest.approx(4 / 6)
    with_min = equipment.cycle_health(cyc, weather_frame(days=1), {"tz": UTC, "compressor_min_on_min": 5.0})
    assert with_min["short_threshold_min"] == 6.0 and with_min["short_cycles"] == 3  # < 6 min: 3, 4, 2
    with_min = equipment.cycle_health(cyc, weather_frame(days=1), {"tz": UTC, "compressor_min_on_min": 6.0})
    assert with_min["short_threshold_min"] == 7.0 and with_min["short_cycles"] == 4  # the 6-minute run now counts
    assert with_min["short_by_day"][d1] == 3


def test_long_mild_runs_and_length_by_band():
    d = "2027-01-10"
    rows = [
        (f"{d}T00:00", f"{d}T02:30", "heat", 50.0),   # 150 min, mild: long mild run
        (f"{d}T04:00", f"{d}T06:30", "heat", 30.0),   # 150 min but cold: normal
        (f"{d}T08:00", f"{d}T09:00", "heat", 50.0),   # mild but not long
        (f"{d}T10:00", f"{d}T10:20", "heat", 10.0),
        (f"{d}T12:00", f"{d}T12:40", "heat", 10.0),
    ]
    out = equipment.cycle_health(cycle_rows(rows), weather_frame(days=1), {"tz": UTC})
    assert out["long_mild_runs"] == 1 and out["long_mild"][0]["minutes"] == pytest.approx(150)
    bands = {b["band"]: b for b in out["length_by_band"]}
    assert bands["<15"]["n"] == 2 and bands["<15"]["median_min"] == pytest.approx(30)
    assert bands["30–45"]["n"] == 1 and bands["≥45"]["n"] == 2 and bands["15–30"]["n"] == 0


def test_cycle_health_empty():
    out = equipment.cycle_health(cycle_rows([]).astype({"complete": bool}), weather_frame(days=1), {"tz": UTC})
    assert out["cycles"] == 0 and out["short_cycles"] == 0 and out["short_per_day"] is None and out["long_mild_runs"] == 0


def test_compressor_minimum_from_the_stored_configuration(conn):
    assert equipment.compressor_min_on_minutes(conn) is None
    config.set_setting(conn, "last_config_json", json.dumps({"equipmentSettings": json.dumps({"compressorMinimumOnTime": 3, "x": 1})}))
    assert equipment.compressor_min_on_minutes(conn) == 3.0
    config.set_setting(conn, "last_config_json", json.dumps({"equipmentSettings": json.dumps({"compressorMinimumOnTime": 300})}))
    assert equipment.compressor_min_on_minutes(conn) is None  # not plausible as minutes: ignored


# ---- the engine analysis ----------------------------------------------------------------------------------------
def test_equipment_refuses_on_an_empty_database(conn):
    start = ts("2027-01-01")
    inp = engine._make_input(conn, start, start + pd.Timedelta(days=30), start, engine._settings(conn))
    res = equipment.equipment(inp)
    assert res.kind == "equipment" and not res.ok
    assert res.refusal and "NaN" not in res.refusal


def test_equipment_bundles_the_pieces_and_markers(conn):
    t0 = ts("2027-01-04")
    # a stored thermal-model history with a capacity drop, and log entries
    for start, end, res in make_history(40, drop_week=20):
        save_window(conn, "rc_heat", res, int(start.timestamp()), int(end.timestamp()), 0)
    with conn:
        conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-03-01', 'filter_change', 'New filter', '', 0)")
        conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-03-05', 'maintenance', 'Coil cleaned', '', 0)")
        conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-03-06', 'note', 'Unrelated', '', 0)")
    end = ts("2027-11-01")
    inp = engine._make_input(conn, t0, end, t0, engine._settings(conn))
    res = equipment.equipment(inp)
    assert res.ok and res.kind == "equipment"
    assert {m["title"] for m in res.details["markers"]} == {"New filter", "Coil cleaned"}
    assert {m["category"] for m in res.details["markers"]} == {"filter_change", "maintenance"}
    assert any(a["series"] == "capacity" and a["method"] == "bocpd" for a in res.details["alarms"])
    assert res.values["q17_latest"] == pytest.approx(0.85 * (8.0 - 15 * 0.08), rel=0.05)
    assert "q17_latest" in res.intervals
    assert len(res.details["capacity"]) == 40
    assert "recovery" in res.details["refusals"] and "cycle_health" in res.details
    json.loads(res.to_json())  # strict JSON


# ---- the alert --------------------------------------------------------------------------------------------------
MONDAY = datetime(2027, 3, 15, 13, 0, tzinfo=timezone.utc)  # 09:00 EDT


def store_equipment(conn, alarms, now=MONDAY):
    res = AnalysisResult(kind="equipment", ok=True, n=10, grade="B", details={"alarms": alarms})
    engine._save(conn, "equipment", res, int((now - timedelta(days=365)).timestamp()), int(now.timestamp()), 1)


def alarm(series, method, date, detected, direction="down"):
    return {"series": series, "method": method, "date": date, "detected": detected, "direction": direction}


@pytest.fixture
def sent(monkeypatch, conn):
    """Only the equipment rule, ntfy replaced by a recorder."""
    monkeypatch.setattr(alerts, "RULES", {"equipment_trend": alerts.RULES["equipment_trend"]})
    out = []

    async def fake(http, server, topic, alert, url):
        out.append(alert)
        return True

    monkeypatch.setattr(alerts, "send_ntfy", fake)
    config.set_setting(conn, "ntfy_topic", "t")
    config.set_setting(conn, "ntfy_server", "http://ntfy.invalid")
    return out


async def run_at(conn, when):
    return await alerts.evaluate(conn, alerts.build_context(conn, when, {}), None)


def test_equipment_rule_registered():
    rule = alerts.RULES["equipment_trend"]
    assert rule.cooldown_s == 7 * 24 * 3600


async def test_equipment_alert_once(conn, sent):
    store_equipment(conn, [alarm("recovery", "bocpd", "2027-02-22", "2027-03-08"), alarm("recovery", "cusum", "2027-03-01", "2027-03-01")])
    # not on a Tuesday, and not before 08:00 on a Monday
    assert await run_at(conn, MONDAY + timedelta(days=1)) == []
    assert await run_at(conn, MONDAY.replace(hour=11)) == []  # 07:00 EDT
    assert sent == []
    # Monday 09:00: one alert, however many alarm dates the episode has
    first = await run_at(conn, MONDAY)
    assert len(first) == 1 and first[0].kind == "equipment_trend" and first[0].click_path == "/equipment"
    assert len(sent) == 1 and "recovery" in sent[0].message.lower()
    # later the same day, the next days and the next Monday: nothing more for the same alarm
    assert await run_at(conn, MONDAY + timedelta(hours=3)) == []
    assert await run_at(conn, MONDAY + timedelta(days=1)) == []
    assert await run_at(conn, MONDAY + timedelta(days=7, minutes=7)) == []
    assert await run_at(conn, MONDAY + timedelta(days=7, hours=2)) == []
    assert len(sent) == 1
    # a new alarm date in another series is announced the next Monday
    store_equipment(conn, [alarm("recovery", "bocpd", "2027-02-22", "2027-03-08"), alarm("capacity", "cusum", "2027-03-22", "2027-03-22")],
                    now=MONDAY + timedelta(days=9))
    assert await run_at(conn, MONDAY + timedelta(days=8)) == []  # Tuesday
    again = await run_at(conn, MONDAY + timedelta(days=14))
    assert len(again) == 1 and "capacity" in again[0].message.lower() and len(sent) == 2


async def test_equipment_alert_ignores_old_alarms_and_refusals(conn, sent):
    store_equipment(conn, [alarm("recovery", "bocpd", "2027-01-10", "2027-01-25")])
    assert await run_at(conn, MONDAY) == []  # older than 14 days
    engine._save(conn, "equipment", AnalysisResult.refuse("equipment", "x"), 0, int(MONDAY.timestamp()) + 5, 1)
    assert await run_at(conn, MONDAY) == []
    assert sent == []


async def test_a_rise_is_not_announced(conn, sent):
    """A recovery index that got faster (spring warming it up) is no reason to service the unit: no alert, page only."""
    store_equipment(conn, [alarm("recovery", "cusum", "2027-03-01", "2027-03-08", direction="up")])
    assert await run_at(conn, MONDAY) == [] and sent == []
    store_equipment(conn, [alarm("recovery", "cusum", "2027-03-01", "2027-03-08", direction="up"),
                           alarm("capacity", "bocpd", "2027-02-22", "2027-03-08", direction="down")])
    got = await run_at(conn, MONDAY)
    assert len(got) == 1 and "capacity" in got[0].message.lower() and "looks lower" in got[0].message


async def test_equipment_alert_quiet_without_a_result(conn, sent):
    assert await run_at(conn, MONDAY) == [] and sent == []


async def test_equipment_alert_is_muted_cleanly(conn, sent):
    config.set_setting(conn, "alerts_muted", "equipment_trend")
    store_equipment(conn, [alarm("recovery", "cusum", "2027-03-08", "2027-03-08")])
    assert len(await run_at(conn, MONDAY)) == 1
    assert sent == []
    assert await run_at(conn, MONDAY + timedelta(days=7, minutes=9)) == []  # the muted row counts as announced


# ---- web ---------------------------------------------------------------------------------------------------------
def test_page_and_api_with_empty_db(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    db.connect(path).close()
    c = make_client(path, FakeCollector())
    assert "/equipment" in [p for p, _ in __import__("hvac.web.app", fromlist=["x"]).registered_pages()]
    r = c.get("/equipment")
    assert r.status_code == 200 and "NaN" not in r.text and "/static/equipment.js" in r.text
    j = c.get("/api/equipment").json()
    assert j["result"]["ok"] is False and j["result"]["message"].startswith("not enough data yet")
    assert j["capacity"] == [] and j["recovery"] == [] and j["alarms"] == [] and j["markers"] == []


def test_api_shapes_a_stored_result(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    for start, end, res in make_history(40, drop_week=20):
        save_window(conn, "rc_heat", res, int(start.timestamp()), int(end.timestamp()), 0)
    t0 = ts("2027-01-04")
    inp = engine._make_input(conn, t0, ts("2027-11-01"), t0, engine._settings(conn))
    res = equipment.equipment(inp)
    engine._save(conn, "equipment", res, int(t0.timestamp()), int(ts("2027-11-01").timestamp()), 1)
    conn.close()
    c = make_client(path, FakeCollector(), now=datetime(2027, 11, 1, tzinfo=timezone.utc))
    j = c.get("/api/equipment").json()
    assert j["result"]["ok"] and len(j["capacity"]) == 40
    assert j["capacity"][0]["q_at_17"] is not None and isinstance(j["capacity"][0]["t"], int)
    assert any(a["series"] == "capacity" for a in j["alarms"])
    assert "NaN" not in c.get("/api/equipment").text


def test_engine_registers_equipment():
    assert engine.ANALYSES["equipment"] is equipment.run_equipment
    assert engine._SPECS["equipment"].window_days == equipment.WINDOW_DAYS


def test_trend_history_leaves_out_early_change_point_windows(conn):
    """A rolling window cut short (a configuration change) or the first weeks give an early change-point estimate: it is
    not a point of a trend, which compares windows of the full model."""
    conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68)", (int(pd.Timestamp("2027-01-04 15:00", tz="UTC").timestamp()),))
    full = AnalysisResult(kind="cp_heat", ok=True, n=40, grade="B", values={"heat_loss_index": 20.0, "balance_point": 55.0},
                          details={"terms": []})
    early = AnalysisResult(kind="cp_heat", ok=True, n=12, grade="C", values={"heat_loss_index": 26.0, "balance_point": 60.0},
                           details={"terms": [], "early": True, "days_have": 12, "days_needed": 21})
    t = int(pd.Timestamp("2027-03-05", tz="UTC").timestamp())
    day = 86400
    save_window(conn, "cp_heat", early, t - 70 * day, t - 60 * day, 1, rolling=True)
    save_window(conn, "cp_heat", full, t - 90 * day, t - 30 * day, 1, rolling=True)
    save_window(conn, "cp_heat", early, t - 12 * day, t, 1, rolling=False)
    assert [r.n for _ws, _we, r in equipment.rolling_history(conn, "cp_heat")] == [40]
    assert [r.n for _ws, _we, r in equipment.trend_history(conn, "cp_heat")] == [40]
    assert engine.latest(conn, "cp_heat").details["early"] is True      # still stored and served for display


def test_defrost_ignores_stale_idle_reading_and_short_off_count():
    day = "2027-01-10"
    wx = weather_frame(days=1, start=day)
    wx["temp"], wx["rh"] = 30.0, 85.0
    cycles = cycle_rows([(f"{day}T01:00", f"{day}T01:30", "heat", 30.0)])
    cycles["indoor_start"] = 67.0
    cycles["indoor_end"] = 68.0
    # Stale idle reading 68 F sits 5 s before cycle start; inside the call it warms 67 -> 68 monotonically
    samples = indoor_samples([
        (f"{day}T00:59:55", 68.0),
        (f"{day}T01:00:01", 67.0),
        (f"{day}T01:15:00", 67.0),
        (f"{day}T01:30:01", 68.0),
    ])
    flags = equipment.defrost_flags(cycles, samples, wx)
    assert not bool(flags.iloc[0])

    # short_off_count and run-length percentiles
    cyc2 = cycle_rows([
        (f"{day}T02:00", f"{day}T02:08", "heat", 30.0),
        (f"{day}T02:11", f"{day}T02:21", "heat", 30.0),  # 3 min off < 5 min
        (f"{day}T02:40", f"{day}T03:00", "heat", 30.0),  # 19 min off >= 5 min
    ])
    h = equipment.cycle_health(cyc2, wx, {"tz": UTC})
    assert h["short_off_count"] == 1
    assert h["run_length_p50_min"] == pytest.approx(10.0)
    assert h["run_length_p10_min"] < h["run_length_p50_min"] < h["run_length_p90_min"]


def test_p9_p10_cycles_per_active_hour_and_bocpd_no_restandardise():
    # Part-load duty band (20-80%): 2 cycles of 15 min each in one hour (50% duty) -> 2.0 starts/active_hr vs 4.0 starts/run_hr
    d = "2027-01-10"
    cyc = cycle_rows([
        (f"{d}T01:00", f"{d}T01:15", "heat", 35.0),
        (f"{d}T01:30", f"{d}T01:45", "heat", 35.0),
    ])
    out = equipment.cycle_health(cyc, weather_frame(days=1, start=d), {"tz": UTC})
    assert out["cycles_per_active_hour"] == pytest.approx(2.0)
    assert out["cycles_per_run_hour"] == pytest.approx(4.0)

    # P-10: tiny sub-floor drift (< 1% SD_FLOOR_REL) does not trigger a BOCPD alarm because trend_alarms passes standardise_input=False
    s_tiny = pd.Series(
        np.concatenate([np.full(20, 10.0), np.full(20, 10.004)]) + np.random.default_rng(5).normal(0, 0.0005, 40),
        index=pd.date_range("2027-01-04", periods=40, freq="7D", tz="UTC"),
    )
    alarms = equipment.trend_alarms(s_tiny)
    assert alarms["bocpd"] == [] and alarms["cusum"] == []
