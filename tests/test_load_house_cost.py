"""Load-test fixes: the Bills, Power and daily-figure pages do less work and say the same."""
import json
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from hvac import cost, db
from hvac.analysis import engine, house_temp, power
from hvac.analysis.stats import AnalysisResult
from hvac.web import api_power

TZ = "America/St_Johns"   # a half-hour zone: hourly buckets straddle its midnight
T0 = int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp())


# ---- cost: the measured power draw ------------------------------------------------------------------------------------
def draw_reading_by_reading(conn, mode):
    """The straightforward way, as a reference: (kW, minutes) or None."""
    rows = conn.execute("SELECT ts, circuit, watts FROM power WHERE circuit IN ('heat_pump','air_handler') AND watts IS "
                        "NOT NULL AND ts >= (SELECT MAX(ts) FROM power) - ? ORDER BY ts", (cost.LOOK_BACK_S,)).fetchall()
    cycles = conn.execute("SELECT start_ts, end_ts FROM cycle WHERE mode = ? AND COALESCE(aux,0) = 0 AND end_ts IS NOT "
                          "NULL", (mode,)).fetchall()
    per = {"heat_pump": {}, "air_handler": {}}
    for ts, circuit, watts in rows:
        if any(a <= ts < b for a, b in cycles):
            per[circuit].setdefault(int(ts) // 60, []).append(watts)
    out = {m: sum(v) / len(v) for m, v in per["heat_pump"].items()}
    if len(out) < cost.MIN_RUNNING_MINUTES:
        return None
    ind = [sum(v) / len(v) for m, v in per["air_handler"].items() if m in out]
    return (sum(out.values()) / len(out) + (sum(ind) / len(ind) if ind else 0.0)) / 1000, len(out)


def fill_power(conn, seed, air=True):
    rng = random.Random(seed)
    rows, cycles = [], []
    for day in (0, 1, 200, 401, 402):   # the first two are older than the look-back
        for k in range(6):
            start = T0 + day * 86400 + k * 3600 + rng.randrange(600)
            cycles.append((start, start + rng.randrange(600, 2400), rng.choice(["heat", "cool"]), rng.choice([0, 0, None, 1])))
            cycles.append((start + 120, start + 300, cycles[-1][2], 0))   # one inside another
            for ts in range(start - 300, start + 2700, rng.choice([20, 30, 90])):
                rows.append((ts, "heat_pump", rng.choice([None, rng.uniform(500, 3000)]) if rng.random() < 0.1 else rng.uniform(500, 3000)))
                if air and rng.random() < 0.7:
                    rows.append((ts + rng.randrange(20), "air_handler", rng.uniform(50, 400)))
                rows.append((ts, "whole_home", 5000.0))
    with conn:
        conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?,?,?)", rows)
        conn.executemany("INSERT INTO cycle(start_ts, end_ts, mode, aux, complete) VALUES (?,?,?,?,1)", cycles)


@pytest.mark.parametrize("seed,air", [(1, True), (2, True), (3, False)])
def test_the_measured_draw_is_what_reading_by_reading_gives(conn, seed, air):
    fill_power(conn, seed, air)
    for mode in ("heat", "cool"):
        want, got = draw_reading_by_reading(conn, mode), cost._measured(conn, mode)
        assert want is not None
        assert got["kw"] == pytest.approx(want[0], rel=1e-12) and f"over {want[1] / 60:.0f} hours" in got["source"]
        assert ("air handler" in got["source"]) is air


def test_no_draw_without_enough_readings_or_cycles(conn):
    assert cost._measured(conn) is None
    with conn:
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?, 'heat_pump', 100)", (T0,))
    assert cost._measured(conn) is None
    with conn:
        conn.execute("INSERT INTO cycle(start_ts, end_ts, mode) VALUES (?,?,'heat')", (T0 - 60, T0 + 60))
    assert cost._measured(conn) is None


# ---- house_temp: the thermometers -------------------------------------------------------------------------------------
def fill_rooms(conn, days=30):
    rng = random.Random(7)
    with conn:
        conn.execute("INSERT INTO room_sensor(id, name, place, source) VALUES ('bed','Bed','inside','push')")
        conn.execute("INSERT INTO room_sensor(id, name, place, source) VALUES ('yard','Yard','outside','push')")
        for d in range(days):
            date = (datetime(2027, 1, 1) + timedelta(days=d)).date().isoformat()
            data = {"indoor_mean": 68 + rng.random(), "out_mean": 30 + rng.random() * 10, "other": 1}
            conn.execute("INSERT INTO day(date, data_json) VALUES (?,?)",
                         (date, None if d == 3 else "not json" if d == 4 else json.dumps(data)))
    add_readings(conn, T0 + 3 * 3600, days * 24 * 4, rng)
    return rng


def add_readings(conn, start, n, rng, step=900):
    with conn:
        for i in range(n):
            for sensor, base in (("bed", 65.0), ("yard", 33.0)):
                conn.execute("INSERT INTO room_sample(ts, sensor_id, temp) VALUES (?,?,?)",
                             (start + i * step, sensor, base + rng.random() * 3))


def fresh(conn):
    """The result with nothing remembered, computed from every day's whole record."""
    house_temp._CACHE.clear()
    rows = conn.execute("SELECT date, data_json FROM day").fetchall()
    data = []
    for r in rows:
        try:
            data.append(json.loads(r[1] or "{}"))
        except ValueError:
            data.append({})
    base = pd.DataFrame(data, index=pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows])))
    out = house_temp.apply(conn, base.iloc[10:20], TZ, base=base)
    house_temp._CACHE.clear()
    return out[["out_eff", "house_mean"]]


def cached(conn):
    base = house_temp._all_days(conn)
    return house_temp.apply(conn, base.iloc[10:20], TZ)[["out_eff", "house_mean"]]


def test_a_window_gets_the_same_figures_and_later_readings_are_taken_up(conn, monkeypatch):
    rng = fill_rooms(conn)
    want = fresh(conn)
    pd.testing.assert_frame_equal(cached(conn), want, check_freq=False)

    read = []
    real = house_temp.hourly
    monkeypatch.setattr(house_temp, "hourly", lambda c, s, start=0, end=None: (read.append(start), real(c, s, start, end))[1])
    pd.testing.assert_frame_equal(cached(conn), want, check_freq=False)
    assert read == []                                   # nothing new: nothing read again

    add_readings(conn, T0 + 30 * 86400 + 3 * 3600, 200, rng)
    got = cached(conn)
    assert len(read) == 2 and min(read) > T0 + 28 * 86400   # only the days that gained readings
    pd.testing.assert_frame_equal(got, fresh(conn), check_freq=False)

    cached(conn)
    add_readings(conn, T0 + 12 * 86400 + 450, 40, rng)  # late readings for a day already worked out
    pd.testing.assert_frame_equal(cached(conn), fresh(conn), check_freq=False)

    cached(conn)
    with conn:
        conn.execute("DELETE FROM room_sample WHERE ts < ?", (T0 + 15 * 86400,))
    pd.testing.assert_frame_equal(cached(conn), fresh(conn), check_freq=False)


# ---- power page: a stored refusal is shown, not worked out again ------------------------------------------------------
def store(conn, result, end):
    with conn:
        conn.execute("DELETE FROM model_fit")
    engine._save(conn, power.KIND, result, end - 86400, end, end)


def test_a_stored_refusal_is_shown_without_running_the_analysis(conn, monkeypatch):
    T0 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp())   # stored windows in the future are ignored
    with conn:
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?, 'heat_pump', 100)", (T0,))
    ran = []
    monkeypatch.setattr(power, "run_power", lambda inp: ran.append(1) or AnalysisResult.refuse(power.KIND, "computed now"))
    now = pd.Timestamp(T0 + 3600, unit="s", tz="UTC")
    assert api_power._result(conn, now).refusal == "computed now" and ran == [1]        # nothing stored yet
    store(conn, AnalysisResult.refuse(power.KIND, "stored reason"), T0 + 60)
    assert api_power._result(conn, now).refusal == "stored reason" and ran == [1]
    store(conn, AnalysisResult.refuse(power.KIND, "no readings"), T0 - 60)               # before the monitor's first
    assert api_power._result(conn, now).refusal == "computed now" and ran == [1, 1]
