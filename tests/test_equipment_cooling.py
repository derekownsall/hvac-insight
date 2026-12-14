"""Equipment health in cooling: capacity removed, pull-down speed after a raised setpoint, trends, cycling, the alert."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from hvac import alerts, db
from hvac.analysis import engine, equipment, rc_model, setbacks
from hvac.analysis.stats import AnalysisResult
from hvac.db import WEATHER_COLUMNS
from hvac.weather.store import upsert_weather
from test_equipment import MONDAY, alarm, run_at, save_window, sent, store_equipment  # noqa: F401  (sent is a fixture)
from test_web_core import FakeCollector, make_client


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def cool_fit(q0, q1, cov=True):
    """A stored rc_cool result: q0 is negative (the unit removes heat); q0 and q1 errors nearly cancel near 90 F."""
    details = {}
    if cov:
        n = len(rc_model.PARAM_NAMES)
        c = np.zeros((n, n))
        i, j = rc_model.PARAM_NAMES.index("q0"), rc_model.PARAM_NAMES.index("q1")
        sd0, sd1 = 0.6, 0.01
        c[i, i], c[j, j] = sd0**2, sd1**2
        c[i, j] = c[j, i] = -0.95 * sd0 * sd1
        details = {"param_names": list(rc_model.PARAM_NAMES), "param_cov": c.tolist()}
    return AnalysisResult(kind="rc_cool", ok=True, n=30, values={"q0": q0, "q1": q1},
                          intervals={"q0": (q0 - 1.0, q0 + 1.0), "q1": (q1 - 0.0165, q1 + 0.0165)}, details=details)


def history(n=30, drop_at=None, drop=0.15, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for w in range(n):
        end = ts("2027-06-01") + pd.Timedelta(weeks=w)
        scale = 1.0 - (drop if drop_at is not None and w >= drop_at else 0.0)
        out.append((end - pd.Timedelta(days=30), end, cool_fit(-9.0 * scale * (1 + rng.normal(0, 0.01)), 0.05 * scale)))
    return out


# ---- capacity -------------------------------------------------------------------------------------------------------
def test_cooling_capacity_is_the_heat_removed():
    hist = history(3)
    hist.append((ts("2027-09-01"), ts("2027-10-01"), AnalysisResult.refuse("rc_cool", "no")))
    hist.append((ts("2027-09-02"), ts("2027-10-02"), cool_fit(-0.5, 1.0)))  # "removes" nothing: not a measurement
    cap = equipment.capacity_index(hist, mode="cool")
    assert len(cap) == 3 and list(cap.columns) == equipment.capacity_columns("cool")
    q0, q1 = hist[0][2].values["q0"], hist[0][2].values["q1"]
    assert cap["q_at_82"].iloc[0] == pytest.approx(-(q0 + q1 * 50))
    assert cap["q_at_95"].iloc[0] == pytest.approx(-(q0 + q1 * 63))
    assert cap["q_at_95"].iloc[0] > 0 and not cap["anchored"].any() and cap["btuh_at_95"].isna().all()
    # the interval uses the covariance of q0 and q1
    half = equipment.CI_Z * np.sqrt(0.6**2 + (63 * 0.01) ** 2 - 2 * 0.95 * 0.6 * 0.01 * 63)
    assert cap["q_at_95_hi"].iloc[0] - cap["q_at_95"].iloc[0] == pytest.approx(half)
    plain = equipment.capacity_index([(ts("2027-06-01"), ts("2027-07-01"), cool_fit(-9.0, 0.05, cov=False))], mode="cool")
    assert plain["q_at_95_lo"].iloc[0] < plain["q_at_95"].iloc[0] < plain["q_at_95_hi"].iloc[0]
    empty = equipment.capacity_index([], mode="cool")
    assert len(empty) == 0 and "q_at_95" in empty.columns


def test_cooling_capacity_drop_alarms_and_flat_does_not():
    cap = equipment.capacity_index(history(30, drop_at=18), mode="cool")
    got = equipment.trend_alarms(cap["q_at_95"])
    assert got["bocpd_direction"] == ["down"]
    assert abs((got["bocpd"][0] - cap.index[18]).days) <= 21
    flat = equipment.trend_alarms(equipment.capacity_index(history(30), mode="cool")["q_at_95"])
    assert flat["bocpd"] == [] and flat["cusum"] == []


# ---- recovery -------------------------------------------------------------------------------------------------------
def summer_weather(start="2027-06-01", days=150):
    idx = pd.date_range(ts(start), periods=days * 24, freq="1h", name="ts")
    hour = np.asarray(idx.hour)
    day = np.arange(len(idx)) // 24
    df = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    df["temp"] = 85 + 6 * np.sin(day / 6.0) + 4 * np.sin((hour - 9) / 24 * 2 * np.pi)
    df["rh"] = 55.0
    df["ghi"] = np.clip(700 * np.sin((hour - 11) / 12 * np.pi), 0, None) * (0.4 + 0.6 * (day % 3 == 0))
    return df


def cool_events(weather, n_days=120, drop_day=None):
    rows = []
    for d in range(n_days):
        end = ts("2027-06-01T21:00") + pd.Timedelta(days=d)  # 17:00 EDT, the setting comes back down
        back = end + pd.Timedelta(hours=2)
        to = equipment._window_mean(weather, "temp", np.array([end.timestamp()]), np.array([back.timestamp()]))[0]
        sun = equipment._window_mean(weather, "ghi", np.array([end.timestamp()]), np.array([back.timestamp()]))[0] * 2 / 1000
        rate = 2.0 - 0.03 * (to - 85) - 0.5 * sun
        if drop_day is not None and d >= drop_day:
            rate -= 0.4
        rows.append((end - pd.Timedelta(hours=8), end, 76.0, 80.0, 76.0, 1, back, rate))
    df = pd.DataFrame(rows, columns=setbacks.EVENT_COLUMNS)
    df["preset_id"] = pd.array(df["preset_id"], dtype="Int64")
    return df


def test_cooling_recovery_is_adjusted_to_85_and_a_loss_alarms():
    wx = summer_weather()
    rec = equipment.recovery_index(cool_events(wx), wx, mode="cool")
    assert rec["index"].to_numpy() == pytest.approx(2.0, abs=1e-6)
    assert rec.attrs["fit"]["b_to"] == pytest.approx(-0.03, abs=1e-6)
    lost = equipment.recovery_index(cool_events(wx, drop_day=80), wx, mode="cool")
    got = equipment.trend_alarms(lost["index"], min_rel_change=equipment.RECOVERY_MIN_REL_CHANGE)
    assert "down" in got["cusum_direction"] + got["bocpd_direction"]


def test_cooling_recovery_fit_starts_at_the_first_event_not_the_first_weather():
    winter_on = summer_weather("2027-01-01", days=300)
    ev = cool_events(winter_on)
    assert len(equipment.recovery_index(ev, winter_on, mode="cool")) > 10


def test_cooling_recovery_refuses_with_a_reason():
    wx = summer_weather()
    few = equipment.recovery_index(cool_events(wx, n_days=5), wx, mode="cool")
    assert len(few) == 0 and "cooling" in few.attrs["refusal"] and "at least 15" in few.attrs["refusal"]
    none = equipment.recovery_index(cool_events(wx).iloc[0:0], wx, mode="cool")
    assert "cooling setpoint rise" in none.attrs["refusal"]


# ---- cycling --------------------------------------------------------------------------------------------------------
def cycle_frame(rows):
    df = pd.DataFrame(rows, columns=["start", "end", "mode", "out_temp"])
    df["start"], df["end"] = pd.to_datetime(df["start"], utc=True), pd.to_datetime(df["end"], utc=True)
    df["complete"] = True
    return df


def test_cooling_cycle_health():
    d = "2027-07-10"
    cyc = cycle_frame([
        (f"{d}T00:00", f"{d}T02:30", "cool", 76.0),   # long on a mild day
        (f"{d}T04:00", f"{d}T06:30", "cool", 92.0),   # long but hot: normal
        (f"{d}T08:00", f"{d}T08:03", "cool", 88.0),   # short
        (f"{d}T09:00", f"{d}T09:03", "heat", 40.0),   # not cooling
    ])
    got = equipment.cycle_health(cyc, summer_weather(days=1), {"tz": "UTC"}, mode="cool")
    assert got["cycles"] == 3 and got["short_cycles"] == 1 and got["long_mild_runs"] == 1
    assert got["long_mild"][0]["out_temp"] == 76.0
    assert {b["band"]: b["n"] for b in got["length_by_band"]} == {"<75": 0, "75–85": 1, "85–95": 2, "≥95": 0}
    assert equipment.cycle_health(cyc, summer_weather(days=1), {"tz": "UTC"})["cycles"] == 1  # heating is unchanged


# ---- the whole analysis, the page and the alert ---------------------------------------------------------------------
def fill_summer(conn, days=100):
    """Every day the cool setting is raised 76 -> 80 at 12:00 UTC and brought back at 21:00; the house then falls from
    79 to 76 in two hours (1.5 F/h). Each day has one 3-minute and one 150-minute cooling run."""
    upsert_weather(conn, summer_weather(days=days), "1h", "archive")
    samples, cycles = [], []
    for d in range(days):
        day = int((ts("2027-06-01") + pd.Timedelta(days=d)).timestamp())
        for hour, indoor, sp in ((0, 76, 76), (12, 76, 80), (20, 79, 80), (21, 79, 76), (23, 76, 76)):
            samples.append((day + hour * 3600, indoor, sp))
        cycles.append((day + 3600, day + 3600 + 180, 82.0))
        cycles.append((day + 3 * 3600, day + 3 * 3600 + 150 * 60, 76.0))
    with conn:
        conn.executemany("INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status)"
                         " VALUES (?, ?, 45, 2, 60, ?, 0)", samples)
        conn.executemany("INSERT INTO cycle(start_ts, end_ts, mode, aux, out_temp, complete, defrost_suspected)"
                         " VALUES (?, ?, 'cool', 0, ?, 1, 0)", cycles)


def analyse(conn, end="2027-09-10"):
    start = ts("2027-06-01")
    return equipment.equipment(engine._make_input(conn, start, ts(end), start, engine._settings(conn)))


def test_equipment_with_only_cooling_data(conn):
    fill_summer(conn)
    for start, end, res in history(14):
        save_window(conn, "rc_cool", res, int(start.timestamp()), int(end.timestamp()), 0)
    res = analyse(conn)
    assert res.ok
    assert res.values["cool_recovery_latest"] == pytest.approx(1.5)
    assert res.values["cool_recovery_change_pct"] == pytest.approx(0.0, abs=1e-6)
    assert res.values["cool_short_cycles_per_day"] == pytest.approx(1.0)
    assert res.values["cool_long_mild_runs"] >= 90
    assert res.values["cool_q95_latest"] > 0 and "cool_q95_latest" in res.intervals
    cooling = res.details["cooling"]
    assert len(cooling["capacity"]) == 14 and len(cooling["recovery"]) >= 12
    assert res.n == cooling["n"] and res.grade == cooling["grade"] == "B"
    assert res.details["recovery"] == [] and res.details["capacity"] == []
    assert "recovery" in res.details["refusals"] and "cool_recovery" not in res.details["refusals"]
    json.loads(res.to_json())


def test_equipment_says_why_cooling_cannot_be_judged_yet(conn):
    fill_summer(conn, days=4)
    res = analyse(conn, "2027-06-05")
    assert not res.ok and res.values == {}
    assert "cooling cycles: only 4 day(s)" in res.refusal and "at least 14" in res.refusal
    assert "cooling capacity: the cooling thermal model has no fitted window yet" in res.refusal
    assert "heating" not in res.refusal


def test_page_and_api_carry_the_cooling_figures(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    fill_summer(conn)
    for start, end, res in history(14):
        save_window(conn, "rc_cool", res, int(start.timestamp()), int(end.timestamp()), 0)
    end = ts("2027-09-10")
    engine._save(conn, "equipment", analyse(conn), int(ts("2027-06-01").timestamp()), int(end.timestamp()), 1)
    conn.close()
    c = make_client(path, FakeCollector(), now=datetime(2027, 9, 10, tzinfo=timezone.utc))
    j = c.get("/api/equipment").json()
    assert isinstance(j["cooling"]["capacity"][0]["t"], int) and j["cooling"]["recovery"] and j["cooling"]["cycle_health"]["cycles"]
    assert j["capacity"] == [] and j["recovery"] == []
    page = c.get("/equipment").text
    assert 'id="eq-cooling"' in page and 'id="eq-cool-recovery"' in page


def test_api_without_a_result_has_empty_cooling(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    db.connect(path).close()
    j = make_client(path, FakeCollector()).get("/api/equipment").json()
    assert j["cooling"] == {"capacity": [], "recovery": [], "cycle_health": None}


async def test_cooling_drop_is_announced(conn, sent):  # noqa: F811
    store_equipment(conn, [alarm("cool_recovery", "cusum", "2027-03-01", "2027-03-08"),
                           alarm("cool_capacity", "cusum", "2027-03-01", "2027-03-08", direction="up")])
    got = await run_at(conn, MONDAY)
    assert len(got) == 1 and "Cooling recovery speed" in got[0].message and "both coils" in got[0].message
    assert "equipment_trend" in alerts.RULES
