"""What the optional thermometers add to the daily figures the heat-loss fits use.

A house loses heat by the difference between its average temperature and outdoors, so with indoor thermometers each day
gets ``out_eff``: the outdoor temperature shifted by how much warmer or colder the whole house was than usual. An
outdoor thermometer adds how its difference from the weather service changed from day to day. ``out_mean`` is left as
the weather service gave it. A day without a thermometer's reading uses that thermometer's usual difference, so adding
one does not put a step in the history.
"""
from __future__ import annotations

import sqlite3

import pandas as pd

MIN_HOURS = 12     # a day counts for a thermometer with readings in this many hours


def hourly(conn: sqlite3.Connection, sensor_id: str, start: int = 0, end: int | None = None) -> pd.DataFrame:
    """Hourly means ``temp`` and ``rh`` of one thermometer, indexed by the start of the hour (UTC)."""
    rows = conn.execute(
        "SELECT ts / 3600 * 3600, AVG(temp), AVG(rh) FROM room_sample WHERE sensor_id = ? AND ts >= ? AND ts <= ? "
        "GROUP BY 1 ORDER BY 1", (sensor_id, start, 2**62 if end is None else end)).fetchall()
    index = pd.to_datetime([r[0] for r in rows], unit="s", utc=True)
    return pd.DataFrame({"temp": [r[1] for r in rows], "rh": [r[2] for r in rows]}, index=index, dtype="float64")


# Each thermometer's daily means, kept between calls: the adjustment compares a day with the thermometer's whole history,
# so every page would otherwise read every reading again. Only the days that gained readings are worked out again.
_CACHE: dict[tuple[str, str, str], tuple[int, int, float, pd.Series]] = {}   # -> count, last rowid, total, daily means


def _days_of(temp: pd.Series, tz: str) -> pd.Series:
    if temp.empty:
        return temp
    by_day = temp.groupby(temp.index.tz_convert(tz).tz_localize(None).normalize())
    return by_day.mean()[by_day.count() >= MIN_HOURS]


def _daily(conn: sqlite3.Connection, sensor_id: str, tz: str) -> pd.Series:
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    count, last, total = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(rowid), 0), TOTAL(temp) FROM room_sample WHERE sensor_id = ?", (sensor_id,)).fetchone()
    key = (path, sensor_id, tz)
    held = _CACHE.get(key) if path else None
    if held is not None and held[:3] == (count, last, total):
        return held[3]
    daily = None
    if held is not None and not held[3].empty:
        new, added, first = conn.execute(
            "SELECT COUNT(*), TOTAL(temp), MIN(ts) FROM room_sample WHERE sensor_id = ? AND rowid > ?",
            (sensor_id, held[1])).fetchone()
        if new and held[0] + new == count and abs(held[2] + added - total) < 1e-6:   # readings were only added
            hour = pd.Timestamp(first // 3600 * 3600, unit="s", tz="UTC")
            day = hour.tz_convert(tz).tz_localize(None).normalize()
            since = int(day.tz_localize(tz, ambiguous=True, nonexistent="shift_forward").timestamp()) // 3600 * 3600
            fresh = _days_of(hourly(conn, sensor_id, since)["temp"], tz)
            daily = pd.concat([held[3][held[3].index < day], fresh[fresh.index >= day]]) if not fresh.empty \
                else held[3][held[3].index < day]
    if daily is None:
        daily = _days_of(hourly(conn, sensor_id)["temp"], tz)
    if path:
        _CACHE[key] = (count, last, total, daily)
    return daily


def _all_days(conn: sqlite3.Connection) -> pd.DataFrame:
    """The two figures of every stored day that the adjustment needs, taken out by the database."""
    rows = conn.execute(
        "SELECT date, CASE WHEN json_valid(data_json) THEN json_extract(data_json, '$.indoor_mean') END,"
        " CASE WHEN json_valid(data_json) THEN json_extract(data_json, '$.out_mean') END FROM day").fetchall()
    return pd.DataFrame({"indoor_mean": [r[1] for r in rows], "out_mean": [r[2] for r in rows]},
                        index=pd.DatetimeIndex(pd.to_datetime([r[0] for r in rows])))


def apply(conn: sqlite3.Connection, days: pd.DataFrame, tz: str, base: pd.DataFrame | None = None,
          system: int | None = 1) -> pd.DataFrame:
    """``days`` with ``out_eff`` (and ``house_mean``) added when thermometers have readings; unchanged otherwise."""
    sensors = conn.execute("SELECT id, place FROM room_sensor WHERE ? IS NULL OR system = ?", (system, system)).fetchall()
    if not sensors or days.empty:
        return days
    if base is None:
        base = _all_days(conn)
    index = pd.DatetimeIndex(base.index)
    indoor, out = (pd.to_numeric(base[k], errors="coerce") if k in base else pd.Series(float("nan"), index=index)
                   for k in ("indoor_mean", "out_mean"))
    inside, outside = [], []
    for sensor_id, place in sensors:
        own = _daily(conn, sensor_id, tz)
        gap = (own - (indoor if place == "inside" else out).reindex(own.index)).dropna()
        if not gap.empty:
            (inside if place == "inside" else outside).append(gap)
    if not inside and not outside:
        return days
    adjust = pd.Series(0.0, index=index)
    house = None
    if inside:
        filled = [g.reindex(index).fillna(g.median()) for g in inside]
        house = indoor + sum(filled) / (len(filled) + 1)          # the thermostat counts as one room
        measured = index[index.isin(pd.concat(inside).index)]
        adjust -= (house - house.reindex(measured).mean()).fillna(0.0)
    if outside:
        gap = pd.concat(outside, axis=1).mean(axis=1)
        adjust += (gap.reindex(index) - gap.median()).fillna(0.0)
    days = days.copy()
    days["out_eff"] = pd.to_numeric(days["out_mean"], errors="coerce") + adjust.reindex(days.index).fillna(0.0)
    if house is not None:
        days["house_mean"] = house.reindex(days.index)
    return days
