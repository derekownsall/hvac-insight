import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac.analysis import frames
from hvac.cloud.parse import Sample
from hvac.collector import _insert_sample
from hvac.weather.store import upsert_weather

D = datetime  # shorthand


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def ts(*args) -> int:
    return int(utc(*args).timestamp())


def sample(t, status=0, temp=68.0, heat_sp=68.0, changed=None, **kw):
    base = dict(
        ts=t, indoor_temp=temp, indoor_rh=35.0, mode=1, heat_sp=heat_sp, cool_sp=78.0, equipment_status=status,
        stage=status, fan_running=bool(status), aux_power=False, preset_id=1, hold_active=False,
        action_source="schedule", status_changed_ts=changed,
    )
    base.update(kw)
    return Sample(**base)


def put(conn, *samples):
    for s in samples:
        _insert_sample(conn, s, 0)
    conn.commit()


def grid_for(conn, rows, start, end, freq="1h", **kw):
    put(conn, *rows)
    s = frames.load_samples(conn, start, end)
    return frames.state_on_grid(s, freq, start, end, **kw)


# ---- run_frac --------------------------------------------------------------------------
def test_state_on_grid_run_frac(conn):
    rows = [sample(ts(2027, 1, 4, 10, 50)), sample(ts(2027, 1, 4, 12, 10), 1), sample(ts(2027, 1, 4, 12, 40), 0)]
    g = grid_for(conn, rows, utc(2027, 1, 4, 11), utc(2027, 1, 4, 14), known_until=utc(2027, 1, 4, 14))
    assert list(g.index.hour) == [11, 12, 13]
    assert g["run_frac"].tolist() == pytest.approx([0.0, 0.5, 0.0])
    assert g["coverage"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert g.index.tz is not None and str(g.index.tz) == "UTC"


def test_run_frac_uses_exact_status_change_times(conn):
    # the device says the compressor started at 12:10:00 and stopped at 12:40:00,
    # but our samples arrived 20 s and 45 s later
    rows = [
        sample(ts(2027, 1, 4, 11, 50)),
        sample(ts(2027, 1, 4, 12, 10, 20), 1, changed=ts(2027, 1, 4, 12, 10)),
        sample(ts(2027, 1, 4, 12, 40, 45), 0, changed=ts(2027, 1, 4, 12, 40)),
    ]
    g = grid_for(conn, rows, utc(2027, 1, 4, 12), utc(2027, 1, 4, 13), known_until=utc(2027, 1, 4, 13))
    assert g["run_frac"].iloc[0] == pytest.approx(0.5)
    # a change time that contradicts the sample order is clamped between the neighbours
    rows2 = [sample(ts(2027, 1, 5, 11, 50)), sample(ts(2027, 1, 5, 12, 10), 1, changed=ts(2027, 1, 5, 9))]
    conn.rollback()
    g2 = grid_for(conn, rows2, utc(2027, 1, 5, 12), utc(2027, 1, 5, 13), known_until=utc(2027, 1, 5, 13))
    assert g2["run_frac"].iloc[0] == 1.0  # on since the previous sample at the earliest


def test_load_samples_includes_prior_state(conn):
    put(conn, sample(ts(2027, 1, 4, 8), 1, temp=66.0, changed=ts(2027, 1, 4, 7, 55)), sample(ts(2027, 1, 4, 12), 0, temp=69.0))
    s = frames.load_samples(conn, utc(2027, 1, 4, 10), utc(2027, 1, 4, 13))
    assert [t.hour for t in s.index] == [10, 12]
    assert s["indoor_temp"].tolist() == [66.0, 69.0]
    assert s["equipment_status"].tolist() == [1, 0]
    assert s["status_changed_ts"].iloc[0] == ts(2027, 1, 4, 7, 55)
    assert s["mode_name"].tolist() == ["heat", "heat"]
    assert s["fan_running"].dtype == "boolean" and s["fan_running"].tolist() == [True, False]
    # nothing before the window: no invented row
    s2 = frames.load_samples(conn, utc(2027, 1, 1), utc(2027, 1, 4, 9))
    assert len(s2) == 1 and s2.index[0] == pd.Timestamp(ts(2027, 1, 4, 8), unit="s", tz="UTC")
    assert len(frames.load_samples(conn, utc(2026, 1, 1), utc(2026, 1, 2))) == 0


def test_load_samples_nulls_and_unknown_mode(conn):
    put(conn, sample(ts(2027, 1, 4, 8), mode=9, indoor_temp=None, preset_id=None, fan_running=None))
    s = frames.load_samples(conn, utc(2027, 1, 4, 7), utc(2027, 1, 4, 9))
    assert s["mode_name"].tolist() == ["unknown"]
    assert np.isnan(s["indoor_temp"].iloc[0]) and s["preset_id"].isna().iloc[0] and s["fan_running"].isna().iloc[0]


# ---- gaps ------------------------------------------------------------------------------
def add_gap(conn, start, end, cause="network"):
    conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (start, end, cause))
    conn.commit()


def test_gap_mask(conn):
    add_gap(conn, ts(2027, 1, 4, 12), ts(2027, 1, 4, 13))
    add_gap(conn, ts(2027, 1, 4, 20), None)  # outage still going
    add_gap(conn, ts(2027, 1, 1), ts(2027, 1, 2))  # long before the window
    gaps = frames.load_gaps(conn, utc(2027, 1, 4), utc(2027, 1, 5))
    assert len(gaps) == 2 and gaps["cause"].tolist() == ["network", "network"]
    assert gaps["end"].isna().tolist() == [False, True]
    idx = pd.DatetimeIndex(
        [utc(2027, 1, 4, 11, 59), utc(2027, 1, 4, 12), utc(2027, 1, 4, 12, 30), utc(2027, 1, 4, 13), utc(2027, 1, 4, 19),
         utc(2027, 1, 4, 21)]
    )
    assert frames.gap_mask(idx, gaps).tolist() == [False, False, True, False, False, True]
    assert frames.gap_mask(idx, gaps.iloc[:0]).tolist() == [False] * 6


def test_run_frac_is_nan_where_a_gap_or_unknown_time_touches(conn):
    rows = [sample(ts(2027, 1, 4, 10), 0), sample(ts(2027, 1, 4, 11, 50), 1, changed=ts(2027, 1, 4, 11, 50)),
            sample(ts(2027, 1, 4, 14, 30), 0)]
    add_gap(conn, ts(2027, 1, 4, 12, 20), ts(2027, 1, 4, 12, 40))  # the unit was on when we lost it
    start, end = utc(2027, 1, 4, 9), utc(2027, 1, 4, 18)
    put(conn, *rows)
    s = frames.load_samples(conn, start, end)
    g = frames.state_on_grid(s, "1h", start, end, gaps=frames.load_gaps(conn, start, end), known_until=utc(2027, 1, 4, 16, 30))
    by_hour = {t.hour: r for t, r in g.iterrows()}
    assert np.isnan(by_hour[9]["run_frac"])  # before the first sample: unknown, not idle
    assert by_hour[10]["run_frac"] == 0
    assert by_hour[11]["run_frac"] == pytest.approx(10 / 60)
    assert np.isnan(by_hour[12]["run_frac"]) and by_hour[12]["coverage"] == pytest.approx(40 / 60)
    assert by_hour[13]["run_frac"] == 1.0
    assert by_hour[14]["run_frac"] == pytest.approx(30 / 60)
    assert by_hour[15]["run_frac"] == 0 and by_hour[16]["coverage"] == pytest.approx(0.5)
    assert np.isnan(by_hour[16]["run_frac"]) and np.isnan(by_hour[17]["run_frac"])  # after the last time we heard
    assert by_hour[17]["coverage"] == 0
    # state columns are unknown inside the gap and after the last contact
    assert np.isnan(by_hour[17]["indoor_temp"]) and by_hour[17]["mode_name"] == "unknown"
    assert by_hour[13]["mode_name"] == "heat" and by_hour[13]["heat_sp"] == 68.0


def test_ongoing_outage_gap_makes_everything_after_unknown(conn):
    rows = [sample(ts(2027, 1, 4, 10), 1, changed=ts(2027, 1, 4, 10))]
    add_gap(conn, ts(2027, 1, 4, 10, 30), None)
    start, end = utc(2027, 1, 4, 10), utc(2027, 1, 4, 13)
    put(conn, *rows)
    g = frames.state_on_grid(
        frames.load_samples(conn, start, end), "1h", start, end, gaps=frames.load_gaps(conn, start, end),
        known_until=utc(2027, 1, 4, 13),
    )
    assert g["run_frac"].isna().all()
    assert g["coverage"].tolist() == pytest.approx([0.5, 0.0, 0.0])


def heard(conn, *when):
    for w in when:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?, 'live', '{}')", (w,))
    conn.commit()


def test_known_until_comes_from_last_heard_not_from_the_window(conn, monkeypatch):
    monkeypatch.setattr(frames, "_now", lambda: utc(2027, 1, 5, 0))  # the data below is "today", not a wrong clock
    assert frames.last_heard(conn) is None
    put(conn, sample(ts(2027, 1, 4, 10), 0), sample(ts(2027, 1, 4, 16), 1, changed=ts(2027, 1, 4, 16)))
    heard(conn, ts(2027, 1, 4, 10), ts(2027, 1, 4, 16))
    assert frames.last_heard(conn) == pd.Timestamp(ts(2027, 1, 4, 16), unit="s", tz="UTC")
    short = frames.state_on_grid(frames.load_samples(conn, utc(2027, 1, 4, 10), utc(2027, 1, 4, 14)), "1h",
                                 utc(2027, 1, 4, 10), utc(2027, 1, 4, 14))
    long = frames.state_on_grid(frames.load_samples(conn, utc(2027, 1, 4, 10), utc(2027, 1, 4, 17)), "1h",
                                utc(2027, 1, 4, 10), utc(2027, 1, 4, 17))
    assert short["run_frac"].tolist() == [0, 0, 0, 0]  # idle is known, whatever the window
    assert long["run_frac"].tolist()[:4] == [0, 0, 0, 0]
    assert long["run_frac"].iloc[5] == 0 and np.isnan(long["run_frac"].iloc[6])  # 16:00 on, but nothing heard after it
    assert frames.load_samples(conn, utc(2027, 1, 4, 10), utc(2027, 1, 4, 14)).attrs["known_until"] == frames.last_heard(conn)


def test_nothing_heard_after_the_last_sample_means_unknown(conn):
    put(conn, sample(ts(2027, 1, 4, 10), 0))
    heard(conn, ts(2027, 1, 4, 10))
    start, end = utc(2027, 1, 4, 10), utc(2027, 1, 4, 14)
    g = frames.state_on_grid(frames.load_samples(conn, start, end), "1h", start, end)
    assert g["run_frac"].isna().all()  # no guess that the state held after 10:00
    # an explicit known_until overrides what the frame carries
    g2 = frames.state_on_grid(frames.load_samples(conn, start, end), "1h", start, end, known_until=utc(2027, 1, 4, 12))
    assert g2["run_frac"].tolist()[:2] == [0, 0] and g2["run_frac"].iloc[2:].isna().all()


def test_empty_inputs(conn):
    s = frames.load_samples(conn, utc(2027, 1, 4), utc(2027, 1, 5))
    g = frames.state_on_grid(s, "1h", utc(2027, 1, 4), utc(2027, 1, 4, 3))
    assert len(g) == 3 and g["run_frac"].isna().all() and (g["coverage"] == 0).all()
    assert (g["mode_name"] == "unknown").all()
    assert frames.state_on_grid(s, "1h", utc(2027, 1, 4), utc(2027, 1, 4)).empty
    for loader in (frames.load_cycles, frames.load_days, frames.load_tags, frames.load_config_changes):
        assert len(loader(conn, utc(2027, 1, 4), utc(2027, 1, 5))) == 0
    assert len(frames.load_log(conn)) == 0


# ---- temp steps ------------------------------------------------------------------------
def test_temp_steps_and_none_across_a_gap(conn):
    rows = [
        sample(ts(2027, 1, 4, 10, 5), temp=68.0), sample(ts(2027, 1, 4, 10, 25), temp=67.0),
        sample(ts(2027, 1, 4, 10, 45), temp=68.0),
        sample(ts(2027, 1, 4, 11, 30), temp=65.0),  # after a gap: a jump, not a step
    ]
    add_gap(conn, ts(2027, 1, 4, 10, 50), ts(2027, 1, 4, 11, 20))
    start, end = utc(2027, 1, 4, 10), utc(2027, 1, 4, 12)
    put(conn, *rows)
    g = frames.state_on_grid(frames.load_samples(conn, start, end), "1h", start, end,
                             gaps=frames.load_gaps(conn, start, end), known_until=end)
    first = g["temp_steps"].iloc[0]
    assert [(a.minute, b, c) for a, b, c in first] == [(25, 68.0, 67.0), (45, 67.0, 68.0)]
    assert g["temp_steps"].iloc[1] == []


# ---- hourly frame ----------------------------------------------------------------------
def test_hourly_frame_joins_weather(conn):
    wx = synth.make_weather(1, "2027-01-04", seed=4)
    put(conn, sample(ts(2027, 1, 3, 23)), sample(ts(2027, 1, 4, 5, 10), 1, changed=ts(2027, 1, 4, 5, 10)),
        sample(ts(2027, 1, 4, 5, 40), 0, changed=ts(2027, 1, 4, 5, 40)))
    start, end = utc(2027, 1, 4), utc(2027, 1, 4, 12)
    s = frames.load_samples(conn, start, end)
    h = frames.hourly_frame(s, wx, start, end, known_until=end)
    assert len(h) == 12 and h.index[0] == pd.Timestamp(start)
    assert h.loc["2027-01-04 05:00", "run_frac"] == pytest.approx(0.5)
    assert list(h.columns[:8]) == ["run_frac", "coverage", "indoor_temp", "indoor_rh", "heat_sp", "cool_sp", "mode_name", "preset_id"]
    assert {"temp", "ghi", "wall_s", "sun_elevation"} <= set(h.columns)
    H = pd.Timestamp("2027-01-04 06:00", tz="UTC")
    one = pd.Timedelta(hours=1)
    # preceding-interval columns come from the row stored at H+1h; instantaneous ones average H and H+1h
    for col in ("ghi", "dni", "diffuse", "wall_s", "precip", "sunshine_s", "sun_elevation"):
        assert h.loc[H, col] == wx.loc[H + one, col]
    for col in ("temp", "wind", "rh", "pressure", "cloud"):
        assert h.loc[H, col] == pytest.approx((wx.loc[H, col] + wx.loc[H + one, col]) / 2)
    a, b = np.deg2rad(wx.loc[[H, H + one], "wind_dir"])
    assert h.loc[H, "wind_dir"] == pytest.approx(np.rad2deg(np.arctan2(np.sin(a) + np.sin(b), np.cos(a) + np.cos(b))) % 360)
    assert np.isnan(h["temp"].iloc[0]) and h["ghi"].notna().all()  # no stored row at 00:00 to average
    # hours with no weather row are NaN weather but still have thermostat state
    h2 = frames.hourly_frame(s, wx.iloc[:6], start, end, known_until=end)
    assert h2["temp"].iloc[6:].isna().all() and h2["ghi"].iloc[6:].isna().all() and h2["run_frac"].notna().all()


def test_hourly_frame_with_real_store_weather(conn):
    wx = synth.make_weather(1, "2027-01-04", seed=5)
    upsert_weather(conn, wx, "1h", "archive")
    from hvac.weather.store import load_weather
    start, end = utc(2027, 1, 4), utc(2027, 1, 4, 6)
    put(conn, sample(ts(2027, 1, 4)))
    h = frames.hourly_frame(frames.load_samples(conn, start, end), load_weather(conn, start, end, "1h"), start, end, known_until=end)
    assert h["temp"].iloc[1:].notna().all() and h["wall_s"].iloc[1:].notna().all()


# ---- cycles ------------------------------------------------------------------------------
def test_load_cycles_flags_cycles_across_a_gap(conn):
    def cyc(start, end, complete=1):
        conn.execute(
            "INSERT INTO cycle(start_ts, end_ts, mode, stage, aux, indoor_start, indoor_end, setpoint, off_before_s, out_temp,"
            " complete) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (start, end, "heat", 1, 0, 67.0, 68.0, 68.0, 600, 30.0, complete),
        )

    cyc(ts(2027, 1, 4, 8), ts(2027, 1, 4, 8, 20))
    cyc(ts(2027, 1, 4, 9), ts(2027, 1, 4, 10))  # a gap sits in the middle of it, yet the table says complete
    cyc(ts(2027, 1, 4, 11), None, complete=0)  # still open
    cyc(ts(2027, 1, 4, 13), ts(2027, 1, 4, 13, 30))
    cyc(ts(2027, 1, 6), ts(2027, 1, 6, 1))  # outside the window
    add_gap(conn, ts(2027, 1, 4, 9, 20), ts(2027, 1, 4, 9, 40))
    conn.commit()
    c = frames.load_cycles(conn, utc(2027, 1, 4), utc(2027, 1, 5))
    assert len(c) == 4
    assert c["complete"].tolist() == [True, False, False, True]
    assert c["spans_gap"].tolist() == [False, True, False, False]
    assert c["end"].isna().tolist() == [False, False, True, False]
    assert c["start"].iloc[0] == pd.Timestamp(ts(2027, 1, 4, 8), unit="s", tz="UTC")
    assert c["aux"].dtype == bool and c["setpoint"].iloc[0] == 68.0


# ---- days, tags, log, config changes ------------------------------------------------------
def test_load_days_tags_log_config(conn):
    conn.executemany(
        "INSERT INTO day(date, data_json, coverage_pct, excluded_reason) VALUES (?,?,?,?)",
        [("2027-01-04", json.dumps({"hdd": 30.5, "runtime_min": 410}), 100.0, None),
         ("2027-01-05", "not json", 40.0, "low coverage"), ("2027-02-01", "{}", 100.0, None)],
    )
    conn.executemany(
        "INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,?,?)",
        [("2027-01-04", "windy", None, 1, 1), ("2027-01-04", "guests", "n", 0, 1), ("2027-01-05", "sunny", None, 1, None),
         ("2027-01-05", "snow", None, 1, 0)],
    )
    conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-01-04','house','Door','x',0)")
    conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (ts(2027, 1, 4, 12), "sensor_offset", "0", "1"))
    conn.commit()
    start, end = utc(2027, 1, 4, 12), utc(2027, 1, 6, 12)  # local dates 01-04 .. 01-06 (UTC-5)
    d = frames.load_days(conn, start, end)
    assert d.index.tolist() == [pd.Timestamp("2027-01-04"), pd.Timestamp("2027-01-05")]
    assert d["hdd"].iloc[0] == 30.5 and d["coverage_pct"].tolist() == [100.0, 40.0]
    assert d["excluded_reason"].iloc[1] == "low coverage"
    assert sorted(frames.load_tags(conn, start, end)["tag"]) == ["guests", "windy"]
    assert sorted(frames.load_tags(conn, start, end, include_suggested=True)["tag"]) == ["guests", "sunny", "windy"]
    log = frames.load_log(conn)
    assert log["title"].tolist() == ["Door"] and log["auto"].tolist() == [False]
    cc = frames.load_config_changes(conn, start, end)
    assert cc[["field", "old", "new"]].values.tolist() == [["sensor_offset", "0", "1"]]
    assert cc["ts"].iloc[0] == pd.Timestamp(ts(2027, 1, 4, 12), unit="s", tz="UTC")


# ---- DST: local days are 23 h / 25 h ---------------------------------------------------------
@pytest.mark.parametrize(
    "day, hours, tz_hours",
    [("2027-03-14", 23, 23), ("2027-11-07", 25, 25), ("2027-03-15", 24, 24)],
)
def test_dst_day_coverage(conn, day, hours, tz_hours):
    """A fully recorded local day has 100% coverage whatever its length; the day is 23/25 h long."""
    tz = "America/New_York"
    assert frames.local_day_hours(day, tz) == tz_hours
    d0 = pd.Timestamp(day).tz_localize(tz)
    day_start = d0.tz_convert("UTC")
    day_end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    assert (day_end - day_start) / pd.Timedelta(hours=1) == hours
    # heat runs every hour for 30 minutes
    rows = []
    t = day_start
    while t < day_end:
        rows += [sample(int(t.timestamp()), 1, changed=int(t.timestamp())),
                 sample(int((t + pd.Timedelta(minutes=30)).timestamp()), 0, changed=int((t + pd.Timedelta(minutes=30)).timestamp()))]
        t += pd.Timedelta(hours=1)
    start = day_start - pd.Timedelta(hours=6)
    end = day_end + pd.Timedelta(hours=6)
    put(conn, sample(int(start.timestamp()), 0), *rows)
    s = frames.load_samples(conn, start, end)
    g = frames.state_on_grid(s, "1h", start, end, known_until=end)
    summary = frames.daily_summary(g, tz)
    row = summary.loc[pd.Timestamp(day)]
    assert row["day_h"] == hours
    assert row["known_h"] == hours and row["coverage_pct"] == pytest.approx(100.0)
    assert row["run_min"] == pytest.approx(30 * hours)
    assert len(summary) >= 1 and (summary["day_h"].isin([23, 24, 25])).all()


@pytest.mark.parametrize("day, hours", [("2027-03-14", 23), ("2027-11-07", 25)])
def test_dst_day_with_a_gap_is_measured_against_real_day_length(conn, day, hours):
    tz = "America/New_York"
    day_start = pd.Timestamp(day).tz_localize(tz).tz_convert("UTC")
    day_end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    put(conn, sample(int(day_start.timestamp()), 0))
    # a 2-hour outage inside the day (on the DST-change hour for both dates: 02:00-04:00 local-ish)
    gap_start = day_start + pd.Timedelta(hours=1)
    add_gap(conn, int(gap_start.timestamp()), int((gap_start + pd.Timedelta(hours=2)).timestamp()))
    g = frames.state_on_grid(
        frames.load_samples(conn, day_start, day_end), "1h", day_start, day_end,
        gaps=frames.load_gaps(conn, day_start, day_end), known_until=day_end,
    )
    row = frames.daily_summary(g, tz).loc[pd.Timestamp(day)]
    assert row["day_h"] == hours and row["known_h"] == hours - 2
    assert row["coverage_pct"] == pytest.approx((hours - 2) / hours * 100)
    assert row["run_min"] == 0  # idle where known; the outage is not counted as idle or runtime


def test_daily_summary_buckets_by_local_midnight_not_utc():
    # 2027-01-05 02:00 UTC is still the evening of 01-04 in New York (UTC-5)
    idx = pd.date_range("2027-01-05 02:00", periods=2, freq="1h", tz="UTC")
    frame = pd.DataFrame({"run_frac": [1.0, 1.0]}, index=idx)
    out = frames.daily_summary(frame, "America/New_York")
    assert out.index.tolist() == [pd.Timestamp("2027-01-04")]
    assert out.loc[pd.Timestamp("2027-01-04"), "run_min"] == 120


def test_p3_state_on_grid_integrates_aux_frac(conn):
    rows = [
        sample(ts(2027, 1, 4, 11, 50), status=0, aux_power=False),
        sample(ts(2027, 1, 4, 12, 0), status=1, aux_power=False, changed=ts(2027, 1, 4, 12, 0)),
        sample(ts(2027, 1, 4, 12, 15), status=1, aux_power=True, changed=ts(2027, 1, 4, 12, 0)),
        sample(ts(2027, 1, 4, 12, 45), status=1, aux_power=False, changed=ts(2027, 1, 4, 12, 0)),
        sample(ts(2027, 1, 4, 13, 0), status=0, aux_power=False, changed=ts(2027, 1, 4, 13, 0)),
    ]
    g = grid_for(conn, rows, utc(2027, 1, 4, 12), utc(2027, 1, 4, 13), known_until=utc(2027, 1, 4, 13))
    assert "aux_frac" in g.columns
    assert g["run_frac"].iloc[0] == pytest.approx(1.0)
    assert g["aux_frac"].iloc[0] == pytest.approx(0.5)  # 30 min of aux inside the 60-min hour
