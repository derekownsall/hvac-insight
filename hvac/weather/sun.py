"""Sun position and vertical-wall irradiance for weather rows.

Wall columns. ``wall_n``, ``wall_e``, ``wall_s`` and ``wall_w`` always mean "the wall nearest north / east / south /
west", so every analysis keeps using the same four names. Without house geometry the walls face exactly 0, 90, 180
and 270 degrees. When the ``house_wall_azimuths`` setting holds the house's four outward wall normals (found from its
map footprint on the Your house page), each column is the irradiance on the real wall whose normal is nearest that
compass point: a house turned 30 degrees has ``wall_n`` facing 30, ``wall_e`` 120, ``wall_s`` 210 and ``wall_w``
300. A normal exactly between two compass points goes clockwise, the same rule ``solar.wall_labels`` uses to name the
front wall, so the front/back/left/right labels stay consistent with the columns.

Horizon. When the ``house_horizon`` setting holds the terrain horizon (degrees above flat, per compass azimuth), the
direct beam on every wall is zero whenever the sun is below the hills at its azimuth; sky diffuse and ground
reflection stay. ``ghi`` (the roof) is the weather service's own value and is not changed.

Changing either setting makes the stored wall and sun columns out of date: ``hvac.weather.recompute`` rewrites them.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pvlib

WALL_AZIMUTHS = {"wall_n": 0, "wall_e": 90, "wall_s": 180, "wall_w": 270}
WALL_COLUMNS = tuple(WALL_AZIMUTHS)
SNOW_ALBEDO, GROUND_ALBEDO = 0.6, 0.2
SNOW_DEPTH_THRESHOLD_M = 0.01
WALLS_KEY = "house_wall_azimuths"   # setting: JSON list of the four outward wall normals (compass degrees)
HORIZON_KEY = "house_horizon"       # setting: JSON list of [compass azimuth, horizon height] pairs (degrees)


def compass_slot(azimuth: float) -> int:
    """0..3 for the compass point (N, E, S, W) nearest ``azimuth``; exactly 45 degrees off goes clockwise."""
    return int(((float(azimuth) % 360.0) + 45.0) // 90.0) % 4


def wall_azimuths(walls: list[float] | None) -> dict[str, float]:
    """Column -> outward normal (degrees) for the house's four walls; None: the compass walls."""
    if walls is None:
        return {k: float(v) for k, v in WALL_AZIMUTHS.items()}
    out: dict[str, float] = {}
    for az in walls:
        out[WALL_COLUMNS[compass_slot(az)]] = float(az) % 360.0
    if len(out) != 4 or len(walls) != 4:
        raise ValueError("the four walls must face four different compass quarters")
    return {k: out[k] for k in WALL_COLUMNS}


def parse_walls(text: str | None) -> list[float] | None:
    """The ``house_wall_azimuths`` setting as four normals, or None when unset or unusable."""
    try:
        values = json.loads(text) if text else None
    except ValueError:
        return None
    if not isinstance(values, list) or len(values) != 4:
        return None
    try:
        walls = [float(v) % 360.0 for v in values]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(walls)):
        return None
    try:
        wall_azimuths(walls)
    except ValueError:
        return None
    return walls


def parse_horizon(text: str | None) -> np.ndarray | None:
    """The ``house_horizon`` setting as an (n, 2) array of [azimuth, height] sorted by azimuth, or None."""
    try:
        values = json.loads(text) if text else None
    except ValueError:
        return None
    if not isinstance(values, list) or len(values) < 4:
        return None
    try:
        arr = np.asarray(values, dtype="float64")
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        return None
    arr[:, 0] %= 360.0
    return arr[np.argsort(arr[:, 0], kind="stable")]


def horizon_height(profile: np.ndarray, azimuth) -> np.ndarray:
    """Horizon height (degrees) at each compass ``azimuth``, linear between the profile's points, wrapping at 360."""
    return np.interp(np.asarray(azimuth, dtype="float64") % 360.0, profile[:, 0], profile[:, 1], period=360.0)


def house_geometry(conn: sqlite3.Connection) -> tuple[list[float] | None, np.ndarray | None]:
    """(wall normals, horizon profile) from the settings; either is None when not set."""
    def get(key: str) -> str:
        row = conn.execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
        return row[0] if row is not None else ""

    return parse_walls(get(WALLS_KEY)), parse_horizon(get(HORIZON_KEY))


def add_sun_columns(
    df: pd.DataFrame,
    lat: float,
    lon: float,
    interval_minutes: int,
    walls: list[float] | None = None,
    horizon: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a copy of `df` with sun_elevation, sun_azimuth and wall_n/e/s/w (W/m2).

    Open-Meteo radiation is the mean over the interval ENDING at the row timestamp,
    so sun geometry is evaluated at the interval midpoint, ts - interval/2.
    Walls are vertical, facing N/E/S/W (azimuth 0/90/180/270) or, with ``walls``, the house's own four normals
    (each column is then the wall nearest its compass point; see the module note). Isotropic sky model, albedo 0.6
    with snow on the ground else 0.2. With ``horizon`` the direct beam is zero while the sun is behind the hills.
    Rows with NaN inputs give NaN walls.
    """
    out = df.copy()
    n = len(out)
    midpoints = out.index - pd.Timedelta(minutes=interval_minutes / 2)
    if n == 0:
        for col in ("sun_elevation", "sun_azimuth", *WALL_AZIMUTHS):
            out[col] = pd.Series(dtype="float64")
        return out
    solpos = pvlib.solarposition.get_solarposition(midpoints, lat, lon)
    out["sun_elevation"] = solpos["elevation"].to_numpy()
    out["sun_azimuth"] = solpos["azimuth"].to_numpy()

    def column(name: str) -> pd.Series:
        values = out[name].to_numpy(dtype="float64") if name in out else np.full(n, np.nan)
        return pd.Series(values, index=out.index)

    snow = column("snow_depth")
    albedo = pd.Series(np.where(snow > SNOW_DEPTH_THRESHOLD_M, SNOW_ALBEDO, GROUND_ALBEDO), index=out.index)
    zenith = pd.Series(solpos["zenith"].to_numpy(), index=out.index)
    azimuth = pd.Series(solpos["azimuth"].to_numpy(), index=out.index)
    # pvlib only clips the beam by the angle of incidence, so a sliver of direct beam survives when the sun is below
    # the horizon; with the sun down (or behind the hills) only the diffuse and ground-reflected parts reach a wall.
    sun_up = zenith < 90.0
    if horizon is not None:
        hills = horizon_height(horizon, azimuth.to_numpy())
        sun_up &= pd.Series(solpos["elevation"].to_numpy() > hills, index=out.index)
    dni, ghi, dhi = column("dni"), column("ghi"), column("diffuse")
    for wall, surface_azimuth in wall_azimuths(walls).items():
        poa = pvlib.irradiance.get_total_irradiance(
            surface_tilt=90,
            surface_azimuth=surface_azimuth,
            solar_zenith=zenith,
            solar_azimuth=azimuth,
            dni=dni,
            ghi=ghi,
            dhi=dhi,
            albedo=albedo,
            model="isotropic",
        )
        beam = poa["poa_direct"].where(sun_up, 0.0).fillna(0.0)
        total = beam + poa["poa_diffuse"].clip(lower=0)
        out[wall] = total.where(poa["poa_global"].notna()).clip(lower=0).to_numpy()
    return out
