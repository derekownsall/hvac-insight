"""Task 19: tag suggestions on hand-built thermostat histories (no model needed)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hvac.analysis import tags
from hvac.analysis.frames import load_gaps, samples_frame
from hvac.analysis.stats import AnalysisResult

TZ = "America/New_York"
DAY = pd.Timestamp("2027-01-20")
MIDNIGHT = int(pd.Timestamp("2027-01-20 00:00", tz=TZ).timestamp())


def at(h, m=0):
    return MIDNIGHT + h * 3600 + m * 60


def history(rows):
    """rows: (ts, indoor_temp, heat_sp, equipment_status); heat mode, stage 1, changed-ts = ts."""
    full = [(t, temp, 35.0, 1, sp, 78.0, eq, eq, bool(eq), False, 1, False, "x", t) for t, temp, sp, eq in rows]
    return samples_frame([r[0] for r in full], [r[1:] for r in full])


def cycles(*spans, mode="heat", spans_gap=False):
    return pd.DataFrame({
        "start": pd.to_datetime([a for a, _ in spans], unit="s", utc=True),
        "end": pd.to_datetime([None if b is None else b for _, b in spans], unit="s", utc=True),
        "mode": mode, "spans_gap": spans_gap,
    })


def day_rows(season="heating", reason=None, d=DAY):
    return pd.DataFrame({"season": [season], "excluded_reason": [reason], "sun_kwh": [0.5]}, index=pd.DatetimeIndex([d], name="date"))


NO_GAPS = pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True), "cause": pd.Series([], dtype="object")})


def gap_frame(*gaps):
    return pd.DataFrame({
        "start": pd.to_datetime([g[0] for g in gaps], unit="s", utc=True),
        "end": pd.to_datetime([g[1] for g in gaps], unit="s", utc=True),
        "cause": [g[2] for g in gaps],
    })


def expected_flag(flag, day="2027-01-20"):
    return AnalysisResult(kind="expected", ok=True, details={"days": [{"date": day, "flag": flag}]})


# ---- the brief's tests ---------------------------------------------------------------------------------
def test_suggest_window_open():
    s = history([(at(8), 70, 70, 0), (at(9), 69, 70, 1), (at(9, 10), 68, 70, 1), (at(9, 20), 66, 70, 1), (at(9, 40), 68, 70, 1), (at(10), 70, 70, 0)])
    found = tags.suggest(day_rows(), s, cycles((at(9), at(9, 50))), NO_GAPS, None)
    assert [(d, t) for d, t, _ in found] == [(date(2027, 1, 20), "windows_open")]
    assert "fell 3 F" in found[0][2] and "09:20" in found[0][2]


def test_window_open_needs_a_fast_drop_inside_a_heating_cycle():
    slow = history([(at(8), 70, 70, 0), (at(9), 70, 70, 1), (at(9, 40), 69, 70, 1), (at(10, 20), 68, 70, 1), (at(11), 66, 70, 1), (at(11, 5), 70, 70, 0)])
    assert tags.suggest(day_rows(), slow, cycles((at(9), at(11, 5))), NO_GAPS, None) == []
    idle = history([(at(8), 70, 70, 0), (at(9), 68, 70, 0), (at(9, 10), 65, 70, 0)])
    assert tags.suggest(day_rows(), idle, cycles(), NO_GAPS, None) == []
    fast = history([(at(9), 70, 70, 1), (at(9, 10), 67, 70, 1)])
    assert tags.suggest(day_rows(), fast, cycles((at(9), None), spans_gap=True), NO_GAPS, None) == []
    assert tags.suggest(day_rows("cooling"), fast, cycles((at(9), None)), NO_GAPS, None) == []
    assert [t for _, t, _ in tags.suggest(day_rows(), fast, cycles((at(9), None)), NO_GAPS, None)] == ["windows_open"]


def test_suggest_fireplace_or_heater():
    s = history([(at(18), 72, 69, 0), (at(19), 73, 69, 0), (at(20), 73, 69, 0), (at(21), 73, 69, 0), (at(21, 30), 70, 69, 0)])
    dark = pd.DataFrame({"ghi": 0.0}, index=pd.date_range(pd.Timestamp(at(17), unit="s", tz="UTC"), periods=8, freq="1h"))
    found = tags.suggest(day_rows(), s, cycles(), NO_GAPS, None, weather_1h=dark)
    assert [(t) for _, t, _ in found] == ["fireplace_or_heater"] and "3.5 h" in found[0][2]
    sunny = dark.assign(ghi=400.0)
    assert tags.suggest(day_rows(), s, cycles(), NO_GAPS, None, weather_1h=sunny) == []
    short = history([(at(18), 72, 69, 0), (at(19, 30), 70, 69, 0)])
    assert tags.suggest(day_rows(), short, cycles(), NO_GAPS, None, weather_1h=dark) == []
    running = history([(at(18), 72, 69, 1), (at(21), 70, 69, 0)])
    assert tags.suggest(day_rows(), running, cycles(), NO_GAPS, None, weather_1h=dark) == []


def test_fireplace_run_is_cut_at_a_data_gap():
    s = history([(at(18), 72, 69, 0), (at(20, 30), 72, 69, 0), (at(21), 70, 69, 0)])
    dark = pd.DataFrame({"ghi": 0.0}, index=pd.date_range(pd.Timestamp(at(17), unit="s", tz="UTC"), periods=8, freq="1h"))
    gaps = gap_frame((at(19), at(20, 30), "network"))
    assert [t for _, t, _ in tags.suggest(day_rows(), s, cycles(), gaps, None, weather_1h=dark)] == ["power_outage"]


def test_suggest_power_outage_ignores_sign_in_and_short_gaps():
    s = history([(at(8), 70, 70, 0)])
    gaps = gap_frame((at(10), at(10, 50), "cloud"), (at(12), at(12, 20), "network"), (at(14), at(16), "sign-in"), (at(18), at(18, 40), "unknown"))
    found = tags.suggest(day_rows(), s, cycles(), gaps, None)
    assert [(t) for _, t, _ in found] == ["power_outage"]
    assert "50 min" in found[0][2] and "10:00" in found[0][2]


def test_other_only_for_flagged_days_without_another_explanation():
    s = history([(at(8), 70, 70, 0)])
    found = tags.suggest(day_rows(), s, cycles(), NO_GAPS, expected_flag("high"))
    assert found == [(date(2027, 1, 20), "other", "unusual runtime")]
    assert tags.suggest(day_rows(), s, cycles(), NO_GAPS, expected_flag(None)) == []
    assert tags.suggest(day_rows(), s, cycles(), NO_GAPS, AnalysisResult.refuse("expected", "not enough data")) == []
    assert tags.suggest(day_rows(reason="tag:guests"), s, cycles(), NO_GAPS, expected_flag("low")) == []
    gaps = gap_frame((at(10), at(11), "cloud"))
    assert [t for _, t, _ in tags.suggest(day_rows(), s, cycles(), gaps, expected_flag("high"))] == ["power_outage"]
    elsewhere = expected_flag("high", day="2027-03-01")
    assert tags.suggest(day_rows(), s, cycles(), NO_GAPS, elsewhere) == []


def test_suggest_not_repeated_after_dismiss(conn):
    found = [(date(2027, 1, 20), "windows_open", "indoor fell 3 F")]
    assert tags.store_suggestions(conn, found) == 1
    row = conn.execute("SELECT note, suggested, accepted FROM day_tag").fetchone()
    assert tuple(row) == ("indoor fell 3 F", 1, None)
    assert tags.store_suggestions(conn, found) == 0   # already waiting: nothing new
    conn.execute("UPDATE day_tag SET accepted = 0 WHERE date = '2027-01-20' AND tag = 'windows_open'")   # dismissed
    assert tags.store_suggestions(conn, found + [(date(2027, 1, 20), "power_outage", "x")]) == 1
    assert conn.execute("SELECT accepted FROM day_tag WHERE tag = 'windows_open'").fetchone()[0] == 0
    conn.execute("UPDATE day_tag SET accepted = 1, note = 'mine' WHERE tag = 'power_outage'")
    assert tags.store_suggestions(conn, [(date(2027, 1, 20), "power_outage", "new note")]) == 0
    assert tuple(conn.execute("SELECT note, accepted FROM day_tag WHERE tag = 'power_outage'").fetchone()) == ("mine", 1)


def test_run_expected_stores_suggestions_for_recent_days_only(conn):
    """The engine wrapper feeds the rules the loaded window and writes only the last two weeks."""
    from datetime import datetime, timezone

    from hvac.analysis import towt
    from hvac.analysis.engine import EngineInput

    s = history([(at(8), 70, 70, 0)])
    old = MIDNIGHT - 30 * 86400
    gaps = [(at(10), at(11), "cloud"), (old + 36000, old + 39600, "cloud")]
    for start, end, cause in gaps:
        conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (start, end, cause))
    days = pd.DataFrame(
        {"season": "heating", "excluded_reason": None, "sun_kwh": 0.0},
        index=pd.DatetimeIndex([pd.Timestamp("2026-12-21"), DAY], name="date"),
    )
    end = datetime.fromtimestamp(at(25), timezone.utc)
    start = datetime.fromtimestamp(old, timezone.utc)
    inp = EngineInput(
        conn=conn, start=start, end=end, days=days, cycles=cycles(), samples=s, weather_1h=pd.DataFrame(),
        hours=pd.DataFrame(), settings={"tz": TZ}, baseline_start=start,
    )
    result = towt.run_expected(inp)
    assert not result.ok
    assert [tuple(r) for r in conn.execute("SELECT date, tag, suggested, accepted FROM day_tag")] == [("2027-01-20", "power_outage", 1, None)]
    assert len(load_gaps(conn, start, end)) == 2
