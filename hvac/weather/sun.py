"""Sun position and vertical-wall irradiance for weather rows.

Wall columns. ``wall_n``, ``wall_e``, ``wall_s`` and ``wall_w`` always mean "the wall nearest north / east / south /
west", so every analysis keeps using the same four names. Without house geometry the walls face exactly 0, 90, 180
and 270 degrees. When the ``house_wall_azimuths`` setting holds the house's four outward wall normals (found from its
map footprint on the Your house page), each column is the irradiance on the real wall whose normal is nearest that
compass point: a house turned 30 degrees has ``wall_n`` facing 30, ``wall_e`` 120, ``wall_s`` 210 and ``wall_w``
300. A normal exactly between two compass points goes clockwise, the same rule ``solar.wall_labels`` uses to name the
front wall, so the front/back/left/right labels stay consistent with the columns.

Sky light. pvlib's Perez model: the sky is brighter around the sun and near the horizon, not the same everywhere.

Horizon. When the ``house_horizon`` setting holds the terrain horizon (degrees above flat, per compass azimuth), the
direct beam and the bright ring round the sun are zero on every wall whenever the sun is below the hills at its
azimuth, and the rest of the sky light on a wall is scaled by the share of its sky the hills leave open
(``sky_view_factor``). Ground reflection stays. ``ghi`` (the roof) is the weather service's own value and is not
changed.

Changing either setting makes the stored wall and sun columns out of date: ``hvac.weather.recompute`` rewrites them.
So does a change of the model here: raise ``SUN_MODEL_VERSION`` and they are rewritten once at the next start.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pvlib

WALL_AZIMUTHS = {"wall_n": 0, "wall_e": 90, "wall_s": 180, "wall_w": 270}
WALL_COLUMNS = tuple(WALL_AZIMUTHS)
SUN_MODEL_VERSION = "3"   # 1: isotropic sky; 2: Perez sky; 3: hills also block Perez horizon band where h > 0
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


def sky_view_factor(profile: np.ndarray | None, surface_azimuth: float) -> float:
    """The share (0..1) of a vertical wall's sky that the horizon ``profile`` leaves open, for an evenly bright sky.

    A flat horizon gives 1. In the direction ``d`` away from the wall's normal, with hills ``h`` high, the sky above
    them weighs ``cos(d) * ((pi/2 - h)/2 - sin(2h)/4)``. Hills below flat hide no sky."""
    if profile is None:
        return 1.0
    step = np.radians(0.5)
    d = np.arange(-np.pi / 2 + step / 2, np.pi / 2, step)
    h = np.radians(np.clip(horizon_height(profile, surface_azimuth + np.degrees(d)), 0.0, 90.0))
    open_sky = 1.0 - (2.0 * h + np.sin(2.0 * h)) / np.pi
    return float(np.average(open_sky, weights=np.cos(d)))


def horizon_band_view_factor(profile: np.ndarray | None, surface_azimuth: float) -> float:
    """The cosine-weighted share (0..1) of a vertical wall's 0-degree horizon left unblocked by hills.

    The Perez horizon-brightening band sits along the mathematical horizon (elevation 0 deg), so terrain with
    elevation > 0 deg blocks that segment of the horizon band completely."""
    if profile is None:
        return 1.0
    step = np.radians(0.5)
    d = np.arange(-np.pi / 2 + step / 2, np.pi / 2, step)
    h = horizon_height(profile, surface_azimuth + np.degrees(d))
    unblocked = (h <= 0.0).astype("float64")
    return float(np.average(unblocked, weights=np.cos(d)))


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
    (each column is then the wall nearest its compass point; see the module note). Perez sky model, ground albedo 0.6
    with snow on the ground else 0.2. With ``horizon`` the hills block the beam and part of the sky.
    Rows without dni, ghi or diffuse give NaN walls; night rows with zeros give zero.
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
    # the horizon; with the sun down (or behind the hills) only the sky and ground-reflected parts reach a wall.
    sun_up = (zenith < 90.0).to_numpy()
    if horizon is not None:
        hills = horizon_height(horizon, azimuth.to_numpy())
        sun_up = sun_up & (solpos["elevation"].to_numpy() > hills)
    dni, ghi, dhi = (column(c).to_numpy() for c in ("dni", "ghi", "diffuse"))
    zen, sun_az = zenith.to_numpy(), azimuth.to_numpy()
    extra = np.asarray(pvlib.irradiance.get_extra_radiation(midpoints.day_of_year.to_numpy()), dtype="float64")
    airmass = np.asarray(pvlib.atmosphere.get_relative_airmass(zen), dtype="float64")
    known = np.isfinite(dni) & np.isfinite(ghi) & np.isfinite(dhi)
    # Perez needs some sky light and a sun above the horizon at the interval's midpoint. An hour around sunrise or
    # sunset can have sky light with the midpoint sun below it: that light is taken as even over the sky.
    modelled = known & (dhi > 0) & (zen < 90.0)
    twilight = known & (dhi > 0) & (zen >= 90.0)
    for wall, surface_azimuth in wall_azimuths(walls).items():
        view = sky_view_factor(horizon, surface_azimuth)
        hor_view = horizon_band_view_factor(horizon, surface_azimuth)
        sky = np.zeros(n)
        sky[twilight] = dhi[twilight] * 0.5 * view
        if modelled.any():
            m = modelled
            parts = pvlib.irradiance.perez(90, surface_azimuth, dhi[m], np.clip(dni[m], 0, None), extra[m], zen[m],
                                           sun_az[m], airmass[m], return_components=True)
            # the names changed between pvlib versions
            iso, circ, band = (np.asarray(parts.get(f"poa_{k}", parts.get(k)), dtype="float64")
                               for k in ("isotropic", "circumsolar", "horizon"))
            sky[m] = np.clip(view * iso + hor_view * band + np.where(sun_up[m], circ, 0.0), 0.0, None)
        facing = np.clip(pvlib.irradiance.aoi_projection(90, surface_azimuth, zen, sun_az), 0.0, None)
        beam = np.where(sun_up, dni * facing, 0.0)
        ground = ghi * albedo.to_numpy() * 0.5   # a vertical wall sees the ground with a view factor of one half
        out[wall] = np.where(known, np.clip(beam + sky + ground, 0.0, None), np.nan)
    return out
