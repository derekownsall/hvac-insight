"""Rewrite the stored sun and wall columns after the house location, walls or horizon changed.

The ``weather`` and ``typical_year`` tables store ``sun_elevation``, ``sun_azimuth`` and ``wall_n/e/s/w``, computed
when each row was fetched (``sun.add_sun_columns``). They depend on the ``lat``/``lon``, ``house_wall_azimuths`` and
``house_horizon`` settings, so after any of those change every stored row is recomputed from its own radiation
columns (``dni``, ``ghi``, ``diffuse``; ``snow_depth`` for the ground albedo). Nothing is fetched.

A newer sun model (``sun.SUN_MODEL_VERSION``) makes them out of date too: ``house.upgrade_sun_figures`` rewrites
them once at the next start and notes the version in the ``sun_model_version`` setting.

15-minute rows carry no snow depth of their own: as when they were fetched, they borrow the latest hourly value.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from hvac import config
from hvac.weather import sun

SUN_COLUMNS = ("sun_elevation", "sun_azimuth", *sun.WALL_COLUMNS)
_INPUTS = ("dni", "ghi", "diffuse", "snow_depth")
_INTERVAL = {"1h": 60, "15m": 15}
VERSION_KEY = "sun_model_version"   # setting: the sun model the stored columns were last brought up to


def _frame(rows) -> pd.DataFrame:
    frame = pd.DataFrame([tuple(r) for r in rows], columns=["ts", *_INPUTS]).astype("float64")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("ts").astype("int64"), unit="s", utc=True), name="ts")
    return frame


def _values(out: pd.DataFrame) -> list[tuple]:
    seconds = (out.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)
    values = out[list(SUN_COLUMNS)].astype("float64").to_numpy()
    return [(*[None if np.isnan(v) else float(v) for v in vals], int(ts)) for ts, vals in zip(seconds, values)]


def _hourly_snow(conn: sqlite3.Connection) -> pd.Series:
    rows = conn.execute(
        "SELECT ts, MAX(snow_depth) FROM weather WHERE resolution = '1h' AND snow_depth IS NOT NULL GROUP BY ts ORDER BY ts"
    ).fetchall()
    if not rows:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    ts = pd.to_datetime(pd.Series([r[0] for r in rows], dtype="int64"), unit="s", utc=True)
    return pd.Series([float(r[1]) for r in rows], index=pd.DatetimeIndex(ts))


def has_stored_rows(conn: sqlite3.Connection) -> bool:
    return bool(
        conn.execute("SELECT 1 FROM weather WHERE source <> 'station' LIMIT 1").fetchone()
        or conn.execute("SELECT 1 FROM typical_year LIMIT 1").fetchone()
    )


def recompute_sun(conn: sqlite3.Connection) -> dict[str, int]:
    """Recompute the sun and wall columns of every stored weather and typical-year row from the current settings.

    Leaves ``source = 'station'`` rows untouched so their NULL ``sun_elevation``/``sun_azimuth`` match live ingestion.
    Returns the number of rows rewritten per table/resolution. Raises LookupError when no location is set."""
    lat, lon = config.get_float(conn, "lat"), config.get_float(conn, "lon")
    if lat is None or lon is None:
        raise LookupError("no location is set yet (lat/lon); nothing to recompute")
    walls, horizon = sun.house_geometry(conn)
    sets = ", ".join(f"{c} = ?" for c in SUN_COLUMNS)
    counts: dict[str, int] = {}
    snow = _hourly_snow(conn)
    for resolution, minutes in _INTERVAL.items():
        sources = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT source FROM weather WHERE resolution = ? AND source <> 'station'",
                (resolution,),
            )
        ]
        total = 0
        for source in sources:
            rows = conn.execute(
                f"SELECT ts, {', '.join(_INPUTS)} FROM weather WHERE resolution = ? AND source = ? ORDER BY ts",
                (resolution, source),
            ).fetchall()
            if not rows:
                continue
            frame = _frame(rows)
            if resolution == "15m" and len(snow):
                borrowed = snow.reindex(snow.index.union(frame.index)).ffill().reindex(frame.index)
                frame["snow_depth"] = frame["snow_depth"].fillna(borrowed)
            out = sun.add_sun_columns(frame, lat, lon, minutes, walls=walls, horizon=horizon)
            with conn:
                conn.executemany(
                    f"UPDATE weather SET {sets} WHERE ts = ? AND resolution = '{resolution}' AND source = ?",
                    [(*v, source) for v in _values(out)],
                )
            total += len(out)
        counts[f"weather_{resolution}"] = total
    rows = conn.execute(f"SELECT ts, {', '.join(_INPUTS)} FROM typical_year ORDER BY ts").fetchall()
    if rows:
        out = sun.add_sun_columns(_frame(rows), lat, lon, 60, walls=walls, horizon=horizon)
        with conn:
            conn.executemany(f"UPDATE typical_year SET {sets} WHERE ts = ?", _values(out))
    counts["typical_year"] = len(rows)
    return counts
