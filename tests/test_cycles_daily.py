from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac.analysis import frames
from hvac.analysis.cycles import build_cycles, rebuild_cycles, save_cycles
from hvac.analysis.daily import build_days, save_days
from hvac.db import WEATHER_COLUMNS

TZ = "America/New_York"
SECOND = pd.Timedelta(seconds=1)


def T(*args) -> pd.Timestamp:
    return pd.Timestamp(datetime(*args, tzinfo=timezone.utc))


def sec(t: pd.Timestamp) -> int:
    return int(t.timestamp())


def samples_from(rows, known_until=None, **defaults) -> pd.DataFrame:
    """rows: (ts, status, changed_ts_or_None, extra-dict)."""
    stamps, vals = [], []
    for r in rows:
        t, status, changed = r[0], r[1], r[2]
        extra = r[3] if len(r) > 3 else {}
        d = dict(indoor_temp=68.0, indoor_rh=35.0, mode=1, heat_sp=68.0, cool_sp=78.0, stage=status, fan=bool(status),
                 aux=False, preset=1, hold=False)
        d.update(defaults)
        d.update(extra)
        stamps.append(sec(t))
        vals.append((d["indoor_temp"], d["indoor_rh"], d["mode"], d["heat_sp"], d["cool_sp"], status, d["stage"], d["fan"],
                     d["aux"], d["preset"], d["hold"], "test", None if changed is None else sec(changed)))
    df = frames.samples_frame(stamps, vals)
    df.attrs["known_until"] = known_until
    return df


def gaps_df(*spans) -> pd.DataFrame:
    return pd.DataFrame({
        "start": pd.to_datetime([sec(a) for a, _ in spans], unit="s", utc=True),
        "end": pd.to_datetime([None if b is None else sec(b) for _, b in spans], unit="s", utc=True),
        "cause": pd.Series(["outage"] * len(spans), dtype="str"),
    })


NO_GAPS = gaps_df()


def empty_weather() -> pd.DataFrame:
    return pd.DataFrame(columns=WEATHER_COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")


def constant_weather(start: pd.Timestamp, hours: int, **cols) -> pd.DataFrame:
    """Store-format hourly rows (labelled at the end of their hour)."""
    idx = pd.date_range(start + pd.Timedelta(hours=1), periods=hours, freq="1h", tz="UTC", name="ts")
    df = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    for k, v in cols.items():
        df[k] = v
    return df


# ---- cycles ---------------------------------------------------------------------------------
def test_cycles_from_synth():
    start = "2027-01-04"
    wx = synth.make_weather(3, start, seed=2)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(start, tz="UTC")]))
    res = synth.simulate(synth.House(), wx, sp)
    cyc = build_cycles(res.samples, NO_GAPS, wx)
    truth = res.cycles_truth
    assert abs(len(cyc) - len(truth)) <= 1 and len(cyc) > 10
    runtime = ((cyc["end"].fillna(res.samples.index[-1]) - cyc["start"]) / pd.Timedelta(minutes=1)).sum()
    assert runtime == pytest.approx(truth["duration_min"].sum(), abs=1.0)
    done = cyc[cyc["complete"]]
    assert len(done) >= len(cyc) - 2 and (done["mode"] == "heat").all()
    # cycles that start before the first weather row (the simulator warms up an hour earlier) have no outdoor temperature
    assert done["out_temp"].isna().sum() <= 2 and done["out_temp"].dropna().between(10, 50).all()
    assert done["setpoint"].eq(68.0).all()
    assert done["off_before_s"].iloc[1:].gt(0).all() and np.isnan(done["off_before_s"].iloc[0])
    # the closing sample leaves the final state current, so any open cycle is incomplete, not dropped
    assert list(cyc.columns) == ["start", "end", "mode", "stage", "aux", "indoor_start", "indoor_end", "setpoint",
                                 "off_before_s", "out_temp", "complete", "defrost_suspected"]


def test_cycle_across_gap_incomplete():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from(
        [
            (t(0), 0, None),
            (t(8), 1, t(8)),             # cycle A: 08:00 -> 08:20, clean
            (t(8, 20), 0, t(8, 20)),
            (t(9), 1, t(9)),             # cycle B starts 09:00, outage 09:20-09:40, ends 10:00
            (t(10, 1), 0, t(10)),
            (t(11), 1, t(11)),           # cycle C: 11:00 -> 11:30, clean
            (t(11, 30), 0, t(11, 30)),
        ],
        known_until=t(12),
    )
    c = build_cycles(s, gaps_df((t(9, 20), t(9, 40))), constant_weather(t(0), 13, temp=30.0))
    assert c["complete"].tolist() == [True, False, True]
    assert c["start"].tolist() == [t(8), t(9), t(11)]
    assert c["end"].iloc[1] == t(10)
    assert c["off_before_s"].iloc[0] != c["off_before_s"].iloc[0]  # NaN: no cycle before
    assert c["off_before_s"].iloc[1] == 2400  # A ended 08:20; the outage is inside B, not between
    assert np.isnan(c["off_before_s"].iloc[2])  # B is incomplete, so the off time before C is not trustworthy


def test_off_before_uses_previous_complete_cycle_only():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from(
        [(t(0), 0, None), (t(8), 1, t(8)), (t(8, 20), 0, t(8, 20)), (t(9), 1, t(9)), (t(9, 10), 0, t(9, 10))],
        known_until=t(10),
    )
    c = build_cycles(s, NO_GAPS, empty_weather())
    assert c["off_before_s"].tolist()[1] == 2400 and np.isnan(c["off_before_s"].iloc[0])
    assert np.isnan(c["out_temp"]).all()  # no weather: NaN, not an exception


def test_open_cycle_and_unknown_time_are_incomplete():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from([(t(0), 0, None), (t(8), 1, t(7, 58))], known_until=t(8, 30))
    c = build_cycles(s, NO_GAPS, empty_weather())
    assert len(c) == 1 and not c["complete"].iloc[0] and pd.isna(c["end"].iloc[0])
    assert c["start"].iloc[0] == t(7, 58)  # status_changed_ts, not the (later) sample time


def test_first_sample_running_with_unknown_start_is_incomplete():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from([(t(8), 1, None), (t(8, 20), 0, t(8, 20))], known_until=t(9))
    c = build_cycles(s, NO_GAPS, empty_weather())
    assert len(c) == 1 and not c["complete"].iloc[0] and c["end"].iloc[0] == t(8, 20)


def test_auto_mode_assignment():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from(
        [
            (t(0), 0, None, dict(mode=3)),
            (t(1), 1, t(1), dict(mode=3, indoor_temp=66.0, heat_sp=68.0, cool_sp=76.0)),   # 66 < 69 -> heat
            (t(1, 20), 0, t(1, 20), dict(mode=3)),
            (t(2), 1, t(2), dict(mode=3, indoor_temp=69.0, heat_sp=68.0, cool_sp=76.0)),   # 69 == heat_sp+1 -> cool
            (t(2, 20), 0, t(2, 20), dict(mode=3)),
            (t(3), 1, t(3), dict(mode=2, indoor_temp=70.0, heat_sp=68.0, cool_sp=74.0)),   # explicit cool
            (t(3, 20), 0, t(3, 20), dict(mode=2)),
            (t(4), 1, t(4), dict(mode=1, indoor_temp=75.0, heat_sp=68.0)),                 # explicit heat is not reinterpreted
            (t(4, 20), 0, t(4, 20), dict(mode=1)),
        ],
        known_until=t(5),
    )
    c = build_cycles(s, NO_GAPS, empty_weather())
    assert c["mode"].tolist() == ["heat", "cool", "cool", "heat"]
    assert c["setpoint"].tolist() == [68.0, 76.0, 74.0, 68.0]
    assert c["indoor_start"].iloc[0] == 66.0 and c["indoor_end"].iloc[0] == 68.0


def test_out_temp_is_the_mean_over_the_cycle():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    wx = constant_weather(t(0), 12)
    wx["temp"] = np.arange(30.0, 42.0)  # rows at 01:00.. -> 30 at 01:00, +1 degF per hour
    s = samples_from([(t(0), 0, None), (t(4), 1, t(4)), (t(6), 0, t(6))], known_until=t(7))
    c = build_cycles(s, NO_GAPS, wx)
    assert c["out_temp"].iloc[0] == pytest.approx(34.0, abs=0.01)  # 33 degF at 04:00 rising to 35 at 06:00


# ---- save_cycles idempotence ----------------------------------------------------------------
def test_save_cycles_replaces_the_window(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    rows = [(t(0), 0, None), (t(8), 1, t(8)), (t(8, 20), 0, t(8, 20)), (t(11), 1, t(11))]
    s = samples_from(rows, known_until=t(11, 10))
    c = build_cycles(s, NO_GAPS, empty_weather())
    save_cycles(conn, c, t(0), t(23))
    save_cycles(conn, c, t(0), t(23))
    n = conn.execute("SELECT COUNT(*) FROM cycle").fetchone()[0]
    assert n == 2
    # the open cycle is later finished: re-running over the same window must not duplicate it
    s2 = samples_from(rows + [(t(11, 30), 0, t(11, 30))], known_until=t(12))
    save_cycles(conn, build_cycles(s2, NO_GAPS, empty_weather()), t(0), t(23))
    got = conn.execute("SELECT start_ts, end_ts, complete FROM cycle ORDER BY start_ts").fetchall()
    assert [tuple(r) for r in got] == [(sec(t(8)), sec(t(8, 20)), 1), (sec(t(11)), sec(t(11, 30)), 1)]
    # a cycle that began before a later window is replaced, not duplicated, when that window sees it
    s3 = samples_from([(t(11), 1, t(11)), (t(11, 30), 0, t(11, 30))], known_until=t(12))
    save_cycles(conn, build_cycles(s3, NO_GAPS, empty_weather()), t(11, 15), t(23))
    assert conn.execute("SELECT COUNT(*) FROM cycle").fetchone()[0] == 2
    loaded = frames.load_cycles(conn, t(0), t(23))
    assert loaded["complete"].tolist() == [True, True] and loaded["mode"].tolist() == ["heat", "heat"]


# ---- daily summaries ------------------------------------------------------------------------
def half_hour_heat_rows(day_start: pd.Timestamp, day_end: pd.Timestamp):
    rows = [(day_start - pd.Timedelta(hours=6), 0, None)]
    t = day_start
    while t < day_end:
        rows += [(t, 1, t), (t + pd.Timedelta(minutes=30), 0, t + pd.Timedelta(minutes=30))]
        t += pd.Timedelta(hours=1)
    return rows


@pytest.mark.parametrize("day, hours", [("2027-03-14", 23), ("2027-11-07", 25), ("2027-03-15", 24)])
def test_dst_day_coverage(day, hours):
    d0 = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    d1 = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    assert (d1 - d0) / pd.Timedelta(hours=1) == hours
    s = samples_from(half_hour_heat_rows(d0, d1), known_until=d1 + pd.Timedelta(hours=6))
    cyc = build_cycles(s, NO_GAPS, empty_weather())
    days = build(s, cyc=cyc, tz=TZ)
    row = days.loc[pd.Timestamp(day)]
    assert row["coverage_pct"] == 100.0
    assert row["runtime_heat_min"] == pytest.approx(30 * hours)  # only this day's hours
    assert row["cycles"] == hours and row["cycles_short"] == 0 and row["mean_cycle_min"] == pytest.approx(30)
    assert row["duty_heat"] == pytest.approx(0.5)
    assert row["runtime_cool_min"] == 0 and row["season"] == "heating" and row["excluded_reason"] is None


def build(s, cyc=None, gaps=NO_GAPS, wx=None, tags=None, cfg=None, tz="UTC"):
    wx = empty_weather() if wx is None else wx
    cyc = build_cycles(s, gaps, wx) if cyc is None else cyc
    tags = pd.DataFrame({"date": pd.to_datetime([]), "tag": pd.Series([], dtype="str"), "accepted": pd.Series([], dtype=bool)}) if tags is None else tags
    cfg = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "field": pd.Series([], dtype="str")}) if cfg is None else cfg
    return build_days(s, cyc, gaps, wx, tags, cfg, tz)


def test_runtime_excludes_time_in_gaps_and_counts_known_part():
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from(
        [(t(4, 0), 0, None), (t(4, 9), 1, t(4, 9)), (t(4, 11, 1), 0, t(4, 11))],  # runs 09:00-11:00 across an outage 10:00-10:30
        known_until=t(5, 0),
    )
    days = build(s, gaps=gaps_df((t(4, 10), t(4, 10, 30))))
    row = days.loc[pd.Timestamp("2027-01-04")]
    assert row["runtime_heat_min"] == pytest.approx(90)  # 120 min minus the 30 min we cannot see
    assert row["cycles"] == 0  # the only cycle spans the gap, so it is not an analysable cycle
    assert row["coverage_pct"] == pytest.approx((24 - 0.5) / 24 * 100)
    assert row["duty_heat"] == pytest.approx(90 / (23.5 * 60))


def test_unknown_time_after_known_until_and_before_first_sample_is_not_covered():
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from([(t(4, 6), 0, None)], known_until=t(5, 6))
    days = build(s)
    assert days["coverage_pct"].tolist() == [pytest.approx(75.0), pytest.approx(25.0)]
    assert days["excluded_reason"].tolist() == ["coverage", "coverage"]
    assert days["runtime_heat_min"].tolist() == [0, 0]  # known idle, not NaN


def test_day_excluded_by_tag_and_coverage():
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from([(t(4, 0), 0, None), (t(4, 8), 1, t(4, 8)), (t(4, 9), 0, t(4, 9))], known_until=t(8, 0))
    gaps = gaps_df((t(5, 0), t(5, 2)), (t(7, 0), t(7, 1)))   # day 5: 2 h gap -> 91.7%; day 7: 1 h -> 95.8%
    tags = pd.DataFrame({
        "date": pd.to_datetime(["2027-01-06", "2027-01-06", "2027-01-07", "2027-01-04"]),
        "tag": ["windy", "guests", "party", "vacation"],
        "accepted": [True, True, True, False],   # a suggestion that was not accepted must not exclude
    })
    cfg = pd.DataFrame({"ts": [pd.Timestamp(t(7, 12))], "field": ["sensor_offset"]})
    days = build(s, gaps=gaps, tags=tags, cfg=cfg)
    reason = days["excluded_reason"].to_dict()
    assert reason[pd.Timestamp("2027-01-04")] is None
    assert reason[pd.Timestamp("2027-01-05")] == "coverage"
    assert reason[pd.Timestamp("2027-01-06")] == "tag:guests"
    assert reason[pd.Timestamp("2027-01-07")] == "tag:party"  # a tag outranks a config change on the same day
    cfg2 = pd.DataFrame({"ts": [pd.Timestamp(t(6, 12))], "field": ["sensor_offset"]})
    assert build(s, gaps=gaps, cfg=cfg2).loc[pd.Timestamp("2027-01-06"), "excluded_reason"] == "config"
    assert days.loc[pd.Timestamp("2027-01-05"), "coverage_pct"] == pytest.approx((24 - 2) / 24 * 100)


def test_config_change_uses_the_local_date():
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from([(t(4, 5), 0, None)], known_until=t(7, 5))
    cfg = pd.DataFrame({"ts": [pd.Timestamp(t(5, 3))], "field": ["x"]})  # 22:00 on 01-04 in New York
    days = build(s, cfg=cfg, tz=TZ)
    assert days.loc[pd.Timestamp("2027-01-04"), "excluded_reason"] == "config"
    assert days.loc[pd.Timestamp("2027-01-05"), "excluded_reason"] is None


def test_sun_kwh():
    day = T(2027, 1, 4)
    s = samples_from([(day, 0, None)], known_until=day + pd.Timedelta(days=1))
    wx = constant_weather(day, 24, ghi=100.0, wall_s=50.0, sunshine_s=1800.0, temp=20.0, wind=5.0, snow_depth=0.1)
    row = build(s, wx=wx).loc[pd.Timestamp("2027-01-04")]
    assert row["sun_kwh"] == pytest.approx(2.4)
    assert row["wall_s_kwh"] == pytest.approx(1.2) and np.isnan(row["wall_n_kwh"])
    assert row["sunshine_h"] == pytest.approx(12.0) and row["wind_mean"] == pytest.approx(5.0)
    assert row["out_mean"] == pytest.approx(20.0) and row["out_min"] == 20.0 and row["out_max"] == 20.0
    assert row["snow_depth_mean"] == pytest.approx(0.1)


def test_daily_values_and_season():
    day = T(2027, 7, 1)
    rows = [(day, 0, None, dict(mode=2, indoor_temp=74.0, cool_sp=75.0, heat_sp=65.0, indoor_rh=50.0)),
            (day + pd.Timedelta(hours=10), 1, day + pd.Timedelta(hours=10), dict(mode=2, indoor_temp=76.0, cool_sp=75.0, heat_sp=65.0, indoor_rh=50.0)),
            (day + pd.Timedelta(hours=10, minutes=3), 0, day + pd.Timedelta(hours=10, minutes=3), dict(mode=2, indoor_temp=74.0, cool_sp=75.0, heat_sp=65.0, indoor_rh=50.0)),
            (day + pd.Timedelta(hours=12), 1, day + pd.Timedelta(hours=12), dict(mode=2, indoor_temp=76.0, cool_sp=75.0, heat_sp=65.0, indoor_rh=50.0)),
            (day + pd.Timedelta(hours=12, minutes=20), 0, day + pd.Timedelta(hours=12, minutes=20), dict(mode=2, indoor_temp=74.0, cool_sp=75.0, heat_sp=65.0, indoor_rh=50.0))]
    s = samples_from(rows, known_until=day + pd.Timedelta(days=1))
    wx = constant_weather(day, 24, temp=85.0)
    row = build(s, wx=wx).loc[pd.Timestamp("2027-07-01")]
    assert row["season"] == "cooling" and row["runtime_cool_min"] == pytest.approx(23) and row["runtime_heat_min"] == 0
    assert row["cycles"] == 2 and row["cycles_short"] == 1 and row["mean_cycle_min"] == pytest.approx(11.5)
    assert row["setpoint_mean"] == 75.0 and row["indoor_rh_mean"] == 50.0
    assert row["dT"] == pytest.approx(85 - row["indoor_mean"]) and row["dT"] > 0   # cooling sign: outdoors minus indoors


def test_season_when_idle_depends_on_outdoor_temperature():
    day = T(2027, 1, 4)
    # Under H5, explicit heat mode stays heating; auto mode falls back to outdoor temperature when idle
    s = samples_from([(day, 0, None)], known_until=day + pd.Timedelta(days=1), mode=3)
    assert build(s, wx=constant_weather(day, 24, temp=40.0)).iloc[0]["season"] == "heating"
    assert build(s, wx=constant_weather(day, 24, temp=75.0)).iloc[0]["season"] == "cooling"


def test_mode_off_day_excluded_and_min_weather_hours():
    day = T(2027, 1, 4)
    s_off = samples_from([(day, 0, None)], known_until=day + pd.Timedelta(days=1), mode=0)
    wx_short = constant_weather(day, 10, temp=55.0)
    row = build(s_off, wx=wx_short).iloc[0]
    assert row["season"] == "off"
    assert row["excluded_reason"] == "mode_off"
    assert np.isnan(row["out_mean"])
    assert row["out_weather_hours"] == 9.0


def test_no_samples_gives_an_empty_frame():
    s = frames.samples_frame([], [])
    days = build_days(s, build_cycles(s, NO_GAPS, empty_weather()), NO_GAPS, empty_weather(),
                      pd.DataFrame(columns=["date", "tag"]), pd.DataFrame(columns=["ts"]), TZ)
    assert len(days) == 0 and "runtime_heat_min" in days.columns and days.index.name == "date"


def test_save_days_is_idempotent_and_round_trips(conn):
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from([(t(4, 0), 0, None), (t(4, 8), 1, t(4, 8)), (t(4, 9), 0, t(4, 9))], known_until=t(6, 0))
    days = build(s, wx=constant_weather(t(4, 0), 48, temp=30.0, ghi=10.0))
    save_days(conn, days)
    save_days(conn, days)
    assert conn.execute("SELECT COUNT(*) FROM day").fetchone()[0] == 2
    loaded = frames.load_days(conn, t(4, 0), t(5, 12))
    assert loaded.index.tolist() == [pd.Timestamp("2027-01-04"), pd.Timestamp("2027-01-05")]
    assert loaded["runtime_heat_min"].iloc[0] == 60 and loaded["season"].iloc[0] == "heating"
    assert loaded["coverage_pct"].iloc[0] == 100.0 and loaded["excluded_reason"].iloc[0] is None
    assert pd.isna(loaded["wall_n_kwh"].iloc[0])  # NaN is stored as null, never as the text "NaN"
    assert "NaN" not in conn.execute("SELECT data_json FROM day").fetchone()[0]


def test_off_before_is_nan_when_a_gap_lies_between_cycles():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from(
        [(t(0), 0, None), (t(8), 1, t(8)), (t(8, 20), 0, t(8, 20)), (t(9), 1, t(9)), (t(9, 10), 0, t(9, 10))],
        known_until=t(10),
    )
    c = build_cycles(s, gaps_df((t(8, 30), t(8, 40))), empty_weather())
    assert c["complete"].tolist() == [True, True] and np.isnan(c["off_before_s"].iloc[1])


def test_days_from_synth_match_truth():
    start = "2027-01-04"
    wx = synth.make_weather(4, start, seed=4)
    sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(start, tz="UTC")]))
    res = synth.simulate(synth.House(), wx, sp)
    days = build(res.samples, wx=wx, tz=TZ)
    truth = res.truth
    local = truth.index.tz_convert(TZ).tz_localize(None).normalize()
    expected = truth["on"].groupby(local).sum()  # minutes on per local day
    for d in days.index[1:-1]:  # the first and last local days are partial
        assert days.loc[d, "runtime_heat_min"] == pytest.approx(expected[d], abs=1.5)
        assert days.loc[d, "coverage_pct"] == 100.0 and days.loc[d, "excluded_reason"] is None
        assert days.loc[d, "season"] == "heating" and days.loc[d, "sun_kwh"] > 0
    assert days["excluded_reason"].iloc[0] == "coverage"


# ---- fix round 1 ------------------------------------------------------------------------------
def _put(conn, rows):
    from hvac.cloud.parse import Sample
    from hvac.collector import _insert_sample
    for r in rows:
        ts_, status, changed = r[0], r[1], r[2]
        _insert_sample(conn, Sample(
            ts=sec(ts_), indoor_temp=68.0, indoor_rh=35.0, mode=1, heat_sp=68.0, cool_sp=78.0, equipment_status=status,
            stage=status, fan_running=bool(status), aux_power=False, preset_id=1, hold_active=False, action_source="t",
            status_changed_ts=None if changed is None else sec(changed)), 0)
    conn.commit()


def _stored(conn):
    return [tuple(r) for r in conn.execute("SELECT start_ts, end_ts, complete FROM cycle ORDER BY start_ts")]


def _two_windows(conn, changed):
    """Window 1 sees the cycle start and run on; window 2 (from 11:15) sees it end at 11:30."""
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    _put(conn, [(t(9), 0, None), (t(10), 0, None), (t(11), 1, changed)])
    rebuild_cycles(conn, t(9), t(23))
    first = _stored(conn)
    _put(conn, [(t(11, 30), 0, t(11, 30))])
    rebuild_cycles(conn, t(11, 15), t(23))
    return first, _stored(conn)


def test_rebuild_missing_status_time_keeps_the_known_start(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    first, got = _two_windows(conn, None)
    assert first == [(sec(t(11)), None, 0)]
    assert got == [(sec(t(11)), sec(t(11, 30)), 1)]  # 30 min, not 15


def test_rebuild_status_time_before_previous_sample_is_clipped_not_trusted(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    first, got = _two_windows(conn, t(9, 50))  # before the 10:00 sample: window 1 clips to 10:00
    assert first == [(sec(t(10)), None, 0)]
    assert got == [(sec(t(10)), sec(t(11, 30)), 1)]  # never 09:50


def test_rebuild_status_time_after_the_sample_is_clipped(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    first, got = _two_windows(conn, t(11, 12))  # device clock ahead of the sample
    assert first == [(sec(t(11)), None, 0)]
    assert got == [(sec(t(11)), sec(t(11, 30)), 1)]


def test_rebuild_fills_in_the_end_of_an_open_cycle_stored_earlier(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    _put(conn, [(t(10), 0, None), (t(11), 1, t(11))])
    rebuild_cycles(conn, t(10), t(23))
    assert _stored(conn) == [(sec(t(11)), None, 0)]
    _put(conn, [(t(11, 10), 0, t(11, 10))])
    rebuild_cycles(conn, t(11, 30), t(23))  # the window opens after the cycle already ended
    assert _stored(conn) == [(sec(t(11)), sec(t(11, 10)), 1)]


def test_rebuild_is_idempotent(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    _put(conn, [(t(10), 0, None), (t(11), 1, t(11)), (t(11, 30), 0, t(11, 30)), (t(13), 1, t(13)), (t(13, 20), 0, t(13, 20))])
    for _ in range(3):
        rebuild_cycles(conn, t(10), t(23))
        rebuild_cycles(conn, t(11, 15), t(23))
    assert _stored(conn) == [(sec(t(11)), sec(t(11, 30)), 1), (sec(t(13)), sec(t(13, 20)), 1)]


def test_cycle_starting_at_a_gap_end_without_status_time_is_incomplete():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from([(t(8), 0, None), (t(9, 40), 1, None), (t(10), 0, t(10))], known_until=t(11))
    c = build_cycles(s, gaps_df((t(9), t(9, 40))), empty_weather())  # the collector's gap ends at the reconnect
    assert len(c) == 1 and not c["complete"].iloc[0]
    # with a status time the start is known
    s2 = samples_from([(t(8), 0, None), (t(9, 40), 1, t(9, 41)), (t(10), 0, t(10))], known_until=t(11))
    assert build_cycles(s2, gaps_df((t(9), t(9, 40))), empty_weather())["complete"].iloc[0]


def test_unaccepted_and_undecided_tags_do_not_exclude():
    t = lambda d, h, m=0: T(2027, 1, d, h, m)  # noqa: E731
    s = samples_from([(t(4, 0), 0, None)], known_until=t(5, 0))
    tags = pd.DataFrame({"date": pd.to_datetime(["2027-01-04"]), "tag": ["sunny"], "accepted": pd.array([pd.NA], dtype="boolean")})
    assert build(s, tags=tags).iloc[0]["excluded_reason"] is None


def test_duty_never_exceeds_one_on_the_first_day():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    # first sample says heat has been running since 08:00, but we only know from 10:00
    s = samples_from([(t(10), 1, t(8)), (t(11), 0, t(11))], known_until=t(12))
    row = build(s).iloc[0]
    assert row["runtime_heat_min"] == pytest.approx(60) and row["duty_heat"] <= 1.0


# ---- fix round 3: build context vs save range ---------------------------------------------------
def _all_cycles(conn):
    return [tuple(r) for r in conn.execute(
        "SELECT start_ts, end_ts, mode, stage, aux, indoor_start, indoor_end, setpoint, off_before_s, out_temp, complete,"
        " defrost_suspected FROM cycle ORDER BY start_ts")]


def test_rebuild_does_not_downgrade_the_preceding_cycle(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    _put(conn, [(t(8), 0, None), (t(9), 1, None), (t(10), 0, None), (t(11), 1, t(9, 50))])
    rebuild_cycles(conn, t(8), t(23))
    before = _all_cycles(conn)
    assert before[0][:2] == (sec(t(9)), sec(t(10))) and before[0][10] == 1
    _put(conn, [(t(11, 30), 0, t(11, 30))])
    rebuild_cycles(conn, t(11, 15), t(23))
    got = _all_cycles(conn)
    assert got[0] == before[0]  # 09:00-10:00 untouched, still complete
    assert (got[1][0], got[1][1], got[1][8], got[1][10]) == (sec(t(10)), sec(t(11, 30)), 0, 1)


def test_rebuild_keeps_off_before_of_the_straddling_cycle(conn):
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    _put(conn, [(t(8), 0, None), (t(9), 1, t(9)), (t(9, 30), 0, t(9, 30)), (t(10), 0, None), (t(11), 1, None)])
    rebuild_cycles(conn, t(8), t(23))
    assert _all_cycles(conn)[1][8] == 5400
    _put(conn, [(t(11, 30), 0, t(11, 30))])
    rebuild_cycles(conn, t(11, 15), t(23))
    got = _all_cycles(conn)
    assert len(got) == 2 and got[1][8] == 5400 and got[1][10] == 1


def test_two_overlapping_rebuilds_equal_one_over_the_union(conn, tmp_path):
    from hvac import db
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    rows = [(t(8), 0, None), (t(9), 1, None), (t(10), 0, None), (t(11), 1, t(9, 50)), (t(11, 30), 0, t(11, 30)),
            (t(13), 1, t(13)), (t(13, 20), 0, t(13, 20)), (t(15), 1, None), (t(15, 40), 0, t(15, 40))]
    other = db.connect(tmp_path / "union.sqlite3")
    _put(other, rows)
    rebuild_cycles(other, t(8), t(23))
    _put(conn, rows[:4])
    rebuild_cycles(conn, t(8), t(23))
    _put(conn, rows[4:7])
    rebuild_cycles(conn, t(11, 15), t(23))
    _put(conn, rows[7:8])
    rebuild_cycles(conn, t(14), t(23))
    _put(conn, rows[8:])
    rebuild_cycles(conn, t(15, 10), t(23))
    assert _all_cycles(conn) == _all_cycles(other) and len(_all_cycles(conn)) == 4


def test_p3_build_days_integrates_runtime_aux_min():
    t = lambda h, m=0: T(2027, 1, 4, h, m)  # noqa: E731
    s = samples_from([
        (t(0), 0, None, {"aux": False}),
        (t(8), 1, t(8), {"aux": False}),
        (t(8, 20), 1, t(8), {"aux": True}),
        (t(8, 50), 0, t(8, 50), {"aux": False}),
    ], known_until=T(2027, 1, 5, 0))
    row = build(s).loc[pd.Timestamp("2027-01-04")]
    assert row["runtime_heat_min"] == pytest.approx(50.0)
    assert row["runtime_aux_min"] == pytest.approx(30.0)
