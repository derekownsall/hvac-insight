"""Weather table: upsert that never loses data, and precedence-aware loading."""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import numpy as np
import pandas as pd

from hvac.db import WEATHER_COLUMNS
from hvac.weather import psychro

SOURCE_RANK = {"station": -1, "archive": 0, "obs": 1, "forecast": 2}  # lower wins
_PSYCHRO_COLS = ("temp", "dew_point", "rh")

# Interpolated linearly between hourly rows; every other column repeats the value of
# the hour ending at the next hourly row (radiation, wall and sun columns describe the
# preceding hour, precipitation is an hourly total).
LINEAR_COLUMNS = ["temp", "rh", "dew_point", "pressure", "wind", "gust", "cloud", "snow_depth"]
REPEAT_COLUMNS = [c for c in WEATHER_COLUMNS if c not in LINEAR_COLUMNS]
_SUM_COLUMNS = ("precip", "snowfall", "sunshine_s")  # summed (not averaged) when 15m -> 1h


def upsert_weather(conn: sqlite3.Connection, df: pd.DataFrame, resolution: str, source: str) -> int:
    """Insert or update rows keyed by (ts, resolution, source). Returns rows written.

    NaN/None never overwrites a stored non-null value (COALESCE), so a null from the API
    cannot erase data. Columns absent from `df` are left untouched.
    """
    if resolution not in ("15m", "1h") or source not in SOURCE_RANK:
        raise ValueError(f"bad resolution/source: {resolution!r}/{source!r}")
    if len(df) == 0:
        return 0
    columns = [c for c in WEATHER_COLUMNS if c in df.columns]
    if not columns:
        return 0
    fetched_at = int(time.time())
    if df.index.tz is None:
        raise ValueError("weather frame needs a tz-aware UTC index")
    # pandas 3 indexes may be in s/ms/us/ns units: never rely on the int64 value of the index.
    seconds = (df.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)
    rows = []
    values = df[columns].astype("float64").to_numpy()
    for ts, vals in zip(seconds, values):
        rows.append((int(ts), resolution, source, *[None if np.isnan(v) else float(v) for v in vals], fetched_at))
    names = ", ".join(columns)
    marks = ", ".join("?" * (len(columns) + 4))
    updates = ", ".join(f"{c} = COALESCE(excluded.{c}, weather.{c})" for c in columns)
    changed = " OR ".join(f"COALESCE(excluded.{c}, weather.{c}) IS NOT weather.{c}" for c in columns)
    sql = (
        f"INSERT INTO weather (ts, resolution, source, {names}, fetched_at) VALUES ({marks}) "
        f"ON CONFLICT(ts, resolution, source) DO UPDATE SET {updates}, fetched_at = excluded.fetched_at "
        f"WHERE {changed}"
    )
    with conn:
        conn.executemany(sql, rows)
    return len(rows)


def _read(conn: sqlite3.Connection, resolution: str, start_s: int, end_s: int) -> pd.DataFrame:
    """Rows of one resolution merged across sources by precedence, filling NaNs from lower sources.

    ``(temp, dew_point, rh)`` are merged as one psychrometric group per row: the winning source
    with ``temp`` supplies the group; if it lacks ``dew_point`` (and/or ``rh``), the highest-ranked
    lower source's ``dew_point`` is borrowed, clipped to ``<= temp``, and ``rh`` is recomputed from
    ``(temp, dew_point)``. After merging, ``dew_point <= temp`` is enforced everywhere.
    """
    cols = ", ".join(WEATHER_COLUMNS)
    frames: list[pd.DataFrame] = []
    for source in sorted(SOURCE_RANK, key=SOURCE_RANK.get):
        rows = conn.execute(
            f"SELECT ts, {cols} FROM weather WHERE resolution = ? AND source = ? AND ts BETWEEN ? AND ? ORDER BY ts",
            (resolution, source, start_s, end_s),
        ).fetchall()
        if not rows:
            continue
        frame = pd.DataFrame([tuple(r) for r in rows], columns=["ts", *WEATHER_COLUMNS]).astype("float64")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("ts").astype("int64"), unit="s", utc=True), name="ts")
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.combine_first(frame)

    # Atomic psychrometric merge for (temp, dew_point, rh) per timestamp.
    union_idx = merged.index
    temp = pd.Series(np.nan, index=union_idx, dtype="float64")
    dew = pd.Series(np.nan, index=union_idx, dtype="float64")
    rh = pd.Series(np.nan, index=union_idx, dtype="float64")
    has_owner = pd.Series(False, index=union_idx)
    borrowed_dew = pd.Series(False, index=union_idx)
    for frame in frames:
        f = frame.reindex(union_idx)
        take_owner = ~has_owner & f["temp"].notna()
        if take_owner.any():
            t_own = f.loc[take_owner, "temp"]
            d_own = f.loc[take_owner, "dew_point"]
            r_own = f.loc[take_owner, "rh"]
            # If the winning source has temp and rh but NULL dew_point, derive its own dew_point
            # before borrowing dew_point from a lower-precedence source.
            derive_dp = d_own.isna() & r_own.notna() & (r_own > 0)
            if derive_dp.any():
                d_own = d_own.copy()
                d_own.loc[derive_dp] = np.asarray(
                    psychro.dew_point_f(t_own.loc[derive_dp].to_numpy(), r_own.loc[derive_dp].to_numpy()),
                    dtype="float64",
                )
            temp.loc[take_owner] = t_own
            dew.loc[take_owner] = d_own
            rh.loc[take_owner] = r_own
            has_owner.loc[take_owner] = True
        # If an owner row has temp but lacked dew_point (and rh), borrow lower source's dew_point
        # (absolute humidity is spatially smoother than RH) and mark RH for recomputation.
        fill_dew = has_owner & dew.isna() & f["dew_point"].notna()
        if fill_dew.any():
            dew.loc[fill_dew] = f.loc[fill_dew, "dew_point"]
            borrowed_dew.loc[fill_dew] = True

    if has_owner.any():
        # For owned rows where dew_point is known: clip Td <= T; recompute RH when borrowed or missing.
        has_td = has_owner & dew.notna()
        if has_td.any():
            dew.loc[has_td] = np.minimum(dew.loc[has_td], temp.loc[has_td])
            recompute_rh = has_td & (borrowed_dew | rh.isna())
            if recompute_rh.any():
                rh.loc[recompute_rh] = np.asarray(
                    psychro.rh_from_dew_point(temp.loc[recompute_rh].to_numpy(), dew.loc[recompute_rh].to_numpy()),
                    dtype="float64",
                )
        merged.loc[has_owner, "temp"] = temp.loc[has_owner]
        merged.loc[has_owner, "dew_point"] = dew.loc[has_owner]
        merged.loc[has_owner, "rh"] = rh.loc[has_owner]

    # Enforce physical invariant Td <= T on all rows.
    both = merged["temp"].notna() & merged["dew_point"].notna()
    if both.any():
        merged.loc[both, "dew_point"] = np.minimum(merged.loc[both, "dew_point"], merged.loc[both, "temp"])
    return merged.reindex(columns=WEATHER_COLUMNS)


def _fifteen_to_hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15m rows (labelled at interval end) into hourly rows labelled at the hour end."""
    if frame.empty:
        return frame
    grouped = frame.resample("1h", closed="right", label="right")
    full = grouped.count() >= 4  # an hour with fewer than four quarters would be a partial-hour mean or total
    out = grouped.mean().where(full)
    for col in _SUM_COLUMNS:
        out[col] = grouped[col].sum(min_count=4)
    wdir = frame["wind_dir"].where(~(frame["wind"].eq(0.0) & frame["wind_dir"].eq(0.0)))
    rad = np.deg2rad(wdir)
    sin = np.sin(rad).resample("1h", closed="right", label="right").mean()
    cos = np.cos(rad).resample("1h", closed="right", label="right").mean()
    wd_full = wdir.resample("1h", closed="right", label="right").count() >= 4
    out["wind_dir"] = (np.rad2deg(np.arctan2(sin, cos)) % 360).where(wd_full)
    return out.dropna(how="all")


def _to_grid(
    frame: pd.DataFrame, grid: pd.DatetimeIndex, step: pd.Timedelta, span: pd.Timedelta, max_gap: pd.Timedelta
) -> pd.DataFrame:
    """Place a coarser series (rows every `span`) on `grid`; see LINEAR/REPEAT_COLUMNS.

    Linear interpolation bridges at most `max_gap` of missing rows."""
    if frame.empty:
        return pd.DataFrame(np.nan, index=grid, columns=WEATHER_COLUMNS)
    union = frame.index.union(grid)
    wide = frame.reindex(union)
    out = pd.DataFrame(index=union, columns=WEATHER_COLUMNS, dtype="float64")
    out[LINEAR_COLUMNS] = wide[LINEAR_COLUMNS].interpolate(method="time", limit_area="inside")
    # A gap between real rows longer than max_gap is NaN throughout (never part-filled).
    times = pd.Series(union, index=union)
    for col in LINEAR_COLUMNS:
        real = wide[col].notna()
        before = times.where(real).ffill()
        after = times.where(real).bfill()
        out.loc[~real & ((after - before) > max_gap), col] = np.nan
    repeat_limit = max(int(span / step) - 1, 0)
    out[REPEAT_COLUMNS] = wide[REPEAT_COLUMNS].bfill(limit=repeat_limit) if repeat_limit else wide[REPEAT_COLUMNS]
    return out.reindex(grid)


def load_weather(conn: sqlite3.Connection, start: datetime, end: datetime, freq: str = "1h") -> pd.DataFrame:
    """Weather between start and end (inclusive) on a UTC index, all `weather` columns.

    Precedence per timestamp is station > archive > obs > forecast (station supplies
    temp/dew_point/rh only; wind, pressure, radiation, and other columns come from Open-Meteo).
    ``(temp, dew_point, rh)`` are merged as one group per row so dew point never exceeds temp.
    freq "1h": hourly rows (15m rows averaged for hours without one). Finer freq:
    15m obs where present, else hourly rows interpolated onto the grid. Note precip,
    snowfall and sunshine_s are hourly totals repeated on sub-hour rows: do not sum them.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    margin = 2 * 3600
    lo, hi = int(start_ts.timestamp()) - margin, int(end_ts.timestamp()) + margin
    hourly = _read(conn, "1h", lo, hi)
    quarter = _read(conn, "15m", lo, hi)

    step = pd.Timedelta(freq)
    if step >= pd.Timedelta(hours=1):
        result = hourly.combine_first(_fifteen_to_hourly(quarter)).reindex(columns=WEATHER_COLUMNS)
    else:
        first = min((f.index.min() for f in (hourly, quarter) if not f.empty), default=None)
        last = max((f.index.max() for f in (hourly, quarter) if not f.empty), default=None)
        if first is None:
            return hourly.loc[start_ts:end_ts]
        grid = pd.date_range(first.ceil(step), last.floor(step), freq=step)
        from_hourly = _to_grid(hourly, grid, step, pd.Timedelta(hours=1), pd.Timedelta(hours=3))
        from_quarter = _to_grid(quarter, grid, step, pd.Timedelta(minutes=15), pd.Timedelta(minutes=30))
        # 15m values win where they exist; the hourly series fills the rest.
        result = from_quarter.combine_first(from_hourly)
    result = result.reindex(columns=WEATHER_COLUMNS)
    # Re-enforce physical invariant dew_point <= temp after merging 15m and 1h series.
    both = result["temp"].notna() & result["dew_point"].notna()
    if both.any():
        exceeds = both & (result["dew_point"] > result["temp"])
        if exceeds.any():
            result.loc[exceeds, "dew_point"] = result.loc[exceeds, "temp"]
            result.loc[exceeds, "rh"] = np.asarray(
                psychro.rh_from_dew_point(result.loc[exceeds, "temp"].to_numpy(), result.loc[exceeds, "dew_point"].to_numpy()),
                dtype="float64",
            )
    result.index.name = "ts"
    return result.loc[start_ts:end_ts].dropna(how="all")
