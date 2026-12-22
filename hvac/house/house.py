"""What the Your house page stores, and what a change sets off.

Settings (in the ``setting`` table; not on the Settings page, which keeps ``house_front_bearing`` editable by hand):

* ``lat`` / ``lon``: the house itself (the centre of the chosen building, or the point the owner gave). The typed
  address is never stored. The weather service only ever gets these rounded to about 1 km
  (``fetcher.weather_point``).
* ``house_wall_azimuths``: JSON list of the four outward wall normals (compass degrees).
* ``house_front_bearing``: the normal of the front wall (one of the four).
* ``house_footprint_area_ft2``: the outline's area, for display.
* ``house_horizon``: JSON ``[[compass azimuth, height], ...]`` from PVGIS.

A change of the location, the walls or the horizon (``after_geometry_change``) rewrites the stored sun and wall
columns (``hvac.weather.recompute``), rebuilds the daily rows (their per-wall sun totals come from those columns)
and deletes the stored *rolling* windows of the analyses that read the walls, so the next nightly run refits them
(it computes every missing rolling window; the trailing windows are refitted every night anyway). Changing only
which wall is the front changes names, not numbers, so nothing is recomputed.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from datetime import date, datetime, timezone

import pandas as pd

from hvac import config
from hvac.house import geo
from hvac.weather import sun
from hvac.weather.recompute import VERSION_KEY, has_stored_rows, recompute_sun

log = logging.getLogger(__name__)

FRONT_KEY = "house_front_bearing"
WALLS_KEY = sun.WALLS_KEY
HORIZON_KEY = sun.HORIZON_KEY
AREA_KEY = "house_footprint_area_ft2"
WALL_KINDS = ("rc_heat", "rc_cool", "normal_year")   # analyses whose fits use the wall columns and keep rolling windows
WALL_TOLERANCE_DEG = 1.0
FRONT_SNAP_DEG = 5.0
STATION_RESET_DEG = 0.02
_COLUMN_LETTER = {"wall_n": "n", "wall_e": "e", "wall_s": "s", "wall_w": "w"}


class HouseError(ValueError):
    """Values the house settings cannot take; the message says why."""


def _float(text: str) -> float | None:
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------------- validation
def check_location(lat, lon) -> tuple[float, float]:
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        raise HouseError("the location must be two numbers (latitude, longitude)") from None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise HouseError("the latitude must be between -90 and 90 and the longitude between -180 and 180")
    return round(lat, 7), round(lon, 7)


def check_walls(walls) -> list[float]:
    """Four outward normals 90 degrees apart (within a degree), as sorted compass degrees."""
    if not isinstance(walls, (list, tuple)) or len(walls) != 4:
        raise HouseError("the walls must be four compass bearings")
    try:
        values = sorted(round(float(w) % 360.0, 1) for w in walls)
    except (TypeError, ValueError):
        raise HouseError("the walls must be four compass bearings") from None
    if not all(math.isfinite(v) for v in values):
        raise HouseError("the walls must be four compass bearings")
    gaps = [(values[(i + 1) % 4] - values[i]) % 360.0 for i in range(4)]
    if any(abs(g - 90.0) > WALL_TOLERANCE_DEG for g in gaps):
        raise HouseError("the four walls must be 90 degrees apart")
    return values


def check_front(front, walls: list[float]) -> float:
    """The wall normal ``front`` names (within a few degrees)."""
    value = _float(front) if front is not None else None
    if value is None or not 0 <= value <= 360:
        raise HouseError("the front must be a compass bearing from 0 to 360 degrees")
    best = geo.front_toward(walls, value)
    if geo.angle_between(best, value) > FRONT_SNAP_DEG:
        raise HouseError("the front must be one of the four walls")
    return best


# ---------------------------------------------------------------------------------- reading
def stored_location(conn: sqlite3.Connection) -> tuple[float, float] | None:
    lat, lon = config.get_float(conn, "lat"), config.get_float(conn, "lon")
    return None if lat is None or lon is None else (lat, lon)


def current(conn: sqlite3.Connection, today: date, tz: str) -> dict:
    """Everything the page shows about the house, computed locally (nothing is fetched)."""
    where = stored_location(conn)
    walls, profile = sun.house_geometry(conn)
    front = _float(config.get_setting(conn, FRONT_KEY))
    area = _float(config.get_setting(conn, AREA_KEY))
    wall_rows = []
    from hvac.analysis.solar import wall_labels  # names as the Sun page shows them

    labels = wall_labels(front)
    for column, az in sun.wall_azimuths(walls).items():
        letter = _COLUMN_LETTER[column]
        wall_rows.append({"column": column, "azimuth": az, "faces": geo.compass_name(az), "name": labels[letter],
                          "front": front is not None and labels[letter] == "front"})
    out = {
        "located": where is not None,
        "lat": where[0] if where else None, "lon": where[1] if where else None,
        "location_name": config.get_setting(conn, "location_name") or None,
        "walls_from_house": walls is not None,
        "walls": wall_rows,
        "front": front,
        "front_faces": geo.compass_name(front) if front is not None else None,
        "area_ft2": area,
        "horizon": None,
        "sun": None,
    }
    if where is None:
        return out
    if profile is not None:
        out["horizon"] = [[float(a), float(h)] for a, h in profile]
    days = geo.key_days(today.year)
    out["sun"] = {
        "paths": {name: geo.sun_path(*where, day, tz) for name, day in days.items()},
        "dates": {name: day.isoformat() for name, day in days.items()},
        "winter": geo.blocked_sun(*where, profile, days["winter"], tz),
        "summer": geo.blocked_sun(*where, profile, days["summer"], tz),
    }
    return out


# ---------------------------------------------------------------------------------- writing
def _set(conn: sqlite3.Connection, key: str, value: str) -> bool:
    before = config.get_setting(conn, key)
    config.set_setting(conn, key, value)
    return before != value


def _clear_auto_station_if_moved(
    conn: sqlite3.Connection, old_loc: tuple[float, float] | None, new_loc: tuple[float, float]
) -> bool:
    """When lat/lon moves by > 0.02 deg, clear an auto-discovered NWS station so WeatherJobs re-discovers it."""
    if old_loc is None:
        return False
    if abs(new_loc[0] - old_loc[0]) <= STATION_RESET_DEG and abs(new_loc[1] - old_loc[1]) <= STATION_RESET_DEG:
        return False
    cur_station = (config.get_setting(conn, "nws_station") or "").strip()
    cur_name = (config.get_setting(conn, "nws_station_name") or "").strip()
    if cur_name or cur_station.lower() == "off":
        config.set_setting(conn, "nws_station", "")
        config.set_setting(conn, "nws_station_name", "")
        return True
    return False


def save_house(conn: sqlite3.Connection, *, front, walls=None, lat=None, lon=None, area_ft2=None,
               now: datetime | None = None) -> dict:
    """Store the house: its front bearing, its walls (``None``: a rectangle squared to the front, which is what a
    bearing typed by hand means), and optionally its location and footprint area. Recomputes when the location or
    walls changed. Returns ``{"recomputed": bool, ...}``."""
    if walls is None:
        f = _float(front) if front is not None else None
        if f is None or not 0 <= f <= 360:
            raise HouseError("the front must be a compass bearing from 0 to 360 degrees")
        walls = check_walls(geo.wall_normals(f % 90.0))
        front_value = geo.front_toward(walls, f % 360.0)
    else:
        walls = check_walls(walls)
        front_value = check_front(front, walls)
    where = check_location(lat, lon) if lat is not None or lon is not None else None
    if area_ft2 is not None:
        a = _float(area_ft2)
        if a is None or not 0 < a < 1e6:
            raise HouseError("the footprint area must be a positive number of square feet")
    changed = False
    if where is not None:
        old_loc = stored_location(conn)
        changed |= _set(conn, "lat", repr(where[0]))
        changed |= _set(conn, "lon", repr(where[1]))
        _clear_auto_station_if_moved(conn, old_loc, where)
    changed |= _set(conn, WALLS_KEY, json.dumps(walls))
    _set(conn, FRONT_KEY, f"{front_value:g}")
    _set(conn, AREA_KEY, "" if area_ft2 is None else f"{round(float(area_ft2))}")
    result = {"recomputed": False, "front": front_value, "walls": walls}
    if changed:
        result.update(after_geometry_change(conn, now), recomputed=True)
    return result


def set_front(conn: sqlite3.Connection, front) -> float:
    """Make another of the stored walls the front (names only; nothing is recomputed)."""
    walls = sun.parse_walls(config.get_setting(conn, WALLS_KEY))
    if walls is None:
        raise HouseError("pick the building first (or enter the front bearing), then choose the front")
    value = check_front(front, walls)
    config.set_setting(conn, FRONT_KEY, f"{value:g}")
    return value


def save_location(conn: sqlite3.Connection, lat, lon, now: datetime | None = None) -> dict:
    where = check_location(lat, lon)
    old_loc = stored_location(conn)
    changed = _set(conn, "lat", repr(where[0])) | _set(conn, "lon", repr(where[1]))
    _clear_auto_station_if_moved(conn, old_loc, where)
    return {"recomputed": True, **after_geometry_change(conn, now)} if changed else {"recomputed": False}


def save_horizon(conn: sqlite3.Connection, profile: list[list[float]], now: datetime | None = None) -> dict:
    if sun.parse_horizon(json.dumps(profile)) is None:
        raise HouseError("the horizon must be a list of [azimuth, height] pairs")
    changed = _set(conn, HORIZON_KEY, json.dumps(profile))
    return {"recomputed": True, **after_geometry_change(conn, now)} if changed else {"recomputed": False}


def clear(conn: sqlite3.Connection, what: str, now: datetime | None = None) -> dict:
    """``what`` = "horizon" (flat horizon) or "walls" (back to compass walls; the front bearing stays)."""
    keys = {"horizon": (HORIZON_KEY,), "walls": (WALLS_KEY, AREA_KEY)}.get(what)
    if keys is None:
        raise HouseError("only the horizon or the walls can be cleared")
    changed = False
    for key in keys:
        changed |= _set(conn, key, "")
    return {"recomputed": True, **after_geometry_change(conn, now)} if changed else {"recomputed": False}


# ---------------------------------------------------------------------------------- after a change
def rebuild_days(conn: sqlite3.Connection, now: datetime | None = None) -> int:
    """Rebuild every daily row (their per-wall sun totals come from the weather table). Cycles are not touched."""
    from hvac.analysis.daily import build_days, save_days
    from hvac.analysis.frames import load_config_changes, load_cycles, load_gaps, load_samples, load_tags, local_day_bounds

    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    if first is None:
        return 0
    tzname = config.get_setting(conn, "tz") or "America/New_York"
    end = pd.Timestamp(now or datetime.now(timezone.utc))
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = local_day_bounds(pd.Timestamp(first, unit="s", tz="UTC").tz_convert(tzname).date(), tzname)[0]
    from hvac.weather.store import load_weather

    days = build_days(
        load_samples(conn, start, end), load_cycles(conn, start, end), load_gaps(conn, start, end),
        load_weather(conn, start, end, "1h"), load_tags(conn, start, end),
        load_config_changes(conn, start, end, baseline_only=True), tzname,
    )
    save_days(conn, days)
    return len(days)


def mark_analyses_for_refit(conn: sqlite3.Connection) -> list[str]:
    """Delete the stored rolling windows of the analyses that read the walls; the next nightly run refits them."""
    marks = ",".join("?" * len(WALL_KINDS))
    with conn:
        conn.execute(
            f"DELETE FROM model_fit WHERE kind IN ({marks}) AND json_extract(metrics_json, '$.rolling') = 1", WALL_KINDS
        )
    return list(WALL_KINDS)


def after_geometry_change(conn: sqlite3.Connection, now: datetime | None = None) -> dict:
    """Recompute the stored sun columns and the days, and mark the wall analyses for a refit."""
    try:
        counts = recompute_sun(conn)
    except LookupError:
        counts = {}
    days = rebuild_days(conn, now)
    kinds = mark_analyses_for_refit(conn)
    log.info("house geometry changed: recomputed %s sun rows, %d days; %s refit at the next run",
             sum(counts.values()), days, ", ".join(kinds))
    return {"sun_rows": int(sum(counts.values())), "days": days, "refit": kinds}


def upgrade_sun_figures(conn: sqlite3.Connection, now: datetime | None = None) -> dict | None:
    """Once after an upgrade that changed the sun model: recompute the stored sun figures as after a house change,
    in every heat pump's database. One setting is read when there is nothing to do. Returns what was redone, else None.
    The version is noted only when everything succeeded, so a failure is tried again at the next start; with no
    location yet, stored rows cannot be recomputed and are left for a later start."""
    from hvac import systems

    if config.get_setting(conn, VERSION_KEY) == sun.SUN_MODEL_VERSION:
        return None
    result = None
    if has_stored_rows(conn):
        if config.get_float(conn, "lat") is None or config.get_float(conn, "lon") is None:
            return None
        log.info("the sun model changed: recomputing the stored sun figures once")
        result = after_geometry_change(conn, now)
        for other_system in systems.all_systems(conn)[1:]:   # their days hold wall totals too
            other = systems.open_system(conn, other_system["id"])   # copies the new weather across
            try:
                rebuild_days(other, now)
                mark_analyses_for_refit(other)
            finally:
                other.close()
    config.set_setting(conn, VERSION_KEY, sun.SUN_MODEL_VERSION)
    return result
