"""House geometry from public map data: pure functions, no network.

Coordinates. ``read_location`` accepts plain coordinates ("38.4565, -84.9433" or "38.4565 N, 84.9433 W"), a map link
that carries them (Google Maps, OpenStreetMap, Apple Maps, Bing), or anything else as an address to geocode.

Footprints. A building outline is projected onto a local flat plane in metres (x east, y north) around a reference
point; at house scale the error is far below a centimetre. The *orientation* of the walls is the edge-length-weighted
circular mode of the edge bearings taken modulo 90 degrees (so both wall directions of a rectangle, and every edge of an
L-shaped house, vote for the same value), refined by the weighted mean of the edges within 10 degrees of that mode. The
four wall normals are that orientation plus 0, 90, 180 and 270 degrees. The *front* defaults to the wall normal closest
to the direction of the nearest named street.

Horizon. PVGIS gives the horizon height for azimuths measured from south (0 = south, -90 = east, 90 = west); here
everything is a compass bearing (0 = north, 90 = east). ``blocked_sun`` counts the minutes the sun is above the flat
horizon but behind the hills.
"""
from __future__ import annotations

import math
import re
from datetime import date
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pvlib

from hvac.weather.sun import horizon_height

EARTH_R_M = 6_371_008.8
M2_TO_FT2 = 10.763910416709722
ORIENTATION_KAPPA = 25.0        # sharpness of the edge-vote kernel on the 4x circle (about +-4 degrees wide)
REFINE_WITHIN_DEG = 10.0
MIN_EDGE_M = 0.05
MAX_CANDIDATES = 5
COMPASS_16 = (
    "north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast", "south-southeast",
    "south", "south-southwest", "southwest", "west-southwest", "west", "west-northwest", "northwest", "north-northwest",
)
# ways tagged highway=* that are not a street a house fronts onto (driveways are highway=service)
NOT_A_STREET = {
    "footway", "path", "cycleway", "steps", "pedestrian", "bridleway", "corridor", "service", "track", "proposed",
    "construction", "platform", "elevator", "via_ferrata", "raceway", "abandoned", "disused",
}


class LocationError(ValueError):
    """The text cannot be read as a location; the message says what to do instead."""


# ---------------------------------------------------------------------------------- reading what the owner typed
_NUM = r"[-+]?\d{1,3}(?:\.\d+)?"
_PLAIN = re.compile(rf"^\(?\s*({_NUM})\s*[,;\s]\s*({_NUM})\s*\)?$")
_HEMI = re.compile(r"^(\d{1,2}(?:\.\d+)?)\s*°?\s*([NS])\s*[,;\s]\s*(\d{1,3}(?:\.\d+)?)\s*°?\s*([EW])$", re.I)
_F = r"(-?\d{1,3}(?:\.\d+)?)"
_LINK_PATTERNS = (
    re.compile(rf"!3d{_F}!4d{_F}"),                                              # Google Maps: the dropped pin
    re.compile(rf"[?&#]mlat={_F}&mlon={_F}"),                                    # OpenStreetMap: the marker
    re.compile(rf"[?&](?:q|query|ll|sll|daddr|destination|cp|center)={_F}(?:,|~|\s)\s*\+?{_F}", re.I),
    re.compile(rf"@{_F},{_F}"),                                                  # Google Maps: the view
    re.compile(rf"#map=\d+(?:\.\d+)?/{_F}/{_F}"),                                # OpenStreetMap: the view
)
_LINKISH = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|www\.|maps\.|goo\.gl/)", re.I)


def _checked(lat: float, lon: float) -> tuple[float, float]:
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        raise LocationError(
            "Those numbers are not a place on Earth. Enter latitude first, then longitude, for example 38.4565, -84.9433."
        )
    return lat, lon


def read_location(text: str) -> dict:
    """``{"kind": "coordinates" | "link", "lat", "lon"}`` when the text holds a location, else
    ``{"kind": "address", "query"}``. Raises LocationError for empty text and for links without coordinates."""
    text = (text or "").strip()
    if not text:
        raise LocationError("Type a street address, paste a map link, or enter coordinates.")
    if len(text) > 300:
        raise LocationError("That is too long for an address. Type just the street address, town and state.")
    m = _PLAIN.match(text)
    if m:
        return {"kind": "coordinates", **dict(zip(("lat", "lon"), _checked(float(m[1]), float(m[2]))))}
    m = _HEMI.match(text)
    if m:
        lat = float(m[1]) * (-1 if m[2].upper() == "S" else 1)
        lon = float(m[3]) * (-1 if m[4].upper() == "W" else 1)
        return {"kind": "coordinates", **dict(zip(("lat", "lon"), _checked(lat, lon)))}
    if _LINKISH.match(text):
        url = unquote(unquote(text)).replace("+", " ")
        for pattern in _LINK_PATTERNS:
            m = pattern.search(url)
            if m:
                return {"kind": "link", **dict(zip(("lat", "lon"), _checked(float(m[1]), float(m[2]))))}
        raise LocationError(
            "That link has no coordinates in it (short links such as maps.app.goo.gl only work in a browser). "
            "Open it, then copy the full address from the browser bar, or the coordinates from the map."
        )
    return {"kind": "address", "query": text}


def compass_name(bearing: float) -> str:
    return COMPASS_16[int(((float(bearing) % 360.0) + 11.25) // 22.5) % 16]


def angle_between(a: float, b: float) -> float:
    """Smallest angle between two bearings, 0..180 degrees."""
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------------- footprints
def to_local(lat, lon, lat0: float, lon0: float) -> np.ndarray:
    """(n, 2) metres east and north of (lat0, lon0)."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    x = np.radians(lon - lon0) * math.cos(math.radians(lat0)) * EARTH_R_M
    y = np.radians(lat - lat0) * EARTH_R_M
    return np.column_stack([x, y])


def from_local(x: float, y: float, lat0: float, lon0: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(y / EARTH_R_M)
    lon = lon0 + math.degrees(x / (EARTH_R_M * math.cos(math.radians(lat0))))
    return lat, lon


def ring(xy: np.ndarray) -> np.ndarray:
    """The outline without the repeated closing point."""
    xy = np.asarray(xy, dtype="float64")
    if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    return xy


def polygon_area(xy: np.ndarray) -> float:
    """Area (square metres) of a simple polygon."""
    p = ring(xy)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_centroid(xy: np.ndarray) -> np.ndarray:
    p = ring(xy)
    x, y = p[:, 0], p[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-9:
        return p.mean(axis=0)
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * a)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * a)
    return np.array([cx, cy])


def contains(xy: np.ndarray, point) -> bool:
    """Is ``point`` inside the polygon (ray casting)?"""
    p = ring(xy)
    px, py = float(point[0]), float(point[1])
    inside = False
    for (x1, y1), (x2, y2) in zip(p, np.roll(p, -1, axis=0)):
        if (y1 > py) != (y2 > py) and px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def dominant_orientation(xy: np.ndarray) -> float:
    """The house's wall orientation, 0 <= value < 90 degrees (see the module note)."""
    p = ring(xy)
    closed = np.vstack([p, p[:1]])
    d = np.diff(closed, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    keep = length > MIN_EDGE_M
    if keep.sum() < 2:
        raise ValueError("the outline is too small to have walls")
    length, d = length[keep], d[keep]
    theta = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 90.0
    grid = np.arange(0.0, 90.0, 0.25)
    votes = (length * np.exp(ORIENTATION_KAPPA * (np.cos(np.radians(4.0 * (grid[:, None] - theta[None, :]))) - 1.0))).sum(axis=1)
    mode = float(grid[int(np.argmax(votes))])
    delta = (theta - mode + 45.0) % 90.0 - 45.0
    near = np.abs(delta) <= REFINE_WITHIN_DEG
    refined = (mode + float((length[near] * delta[near]).sum() / length[near].sum())) % 90.0
    return round(refined, 1) % 90.0


def wall_normals(orientation: float) -> list[float]:
    """The four outward wall normals (compass degrees, ascending) for a wall orientation."""
    return sorted(round((float(orientation) + 90.0 * k) % 360.0, 1) for k in range(4))


def _nearest_on_line(point: np.ndarray, line: np.ndarray) -> tuple[float, np.ndarray]:
    a, b = line[:-1], line[1:]
    ab = b - a
    denom = (ab ** 2).sum(axis=1)
    t = np.clip(np.where(denom > 0, ((point - a) * ab).sum(axis=1) / np.where(denom > 0, denom, 1.0), 0.0), 0.0, 1.0)
    proj = a + t[:, None] * ab
    dist = np.hypot(*(proj - point).T)
    i = int(np.argmin(dist))
    return float(dist[i]), proj[i]


def nearest_street(center, streets: list[dict]) -> dict | None:
    """The nearest street (named ones first; driveways and footpaths never) to ``center``:
    ``{"name", "highway", "distance_m", "bearing"}`` with the bearing from ``center`` to the street, or None."""
    usable = [s for s in streets if s.get("highway") not in NOT_A_STREET and len(s["xy"]) >= 2]
    pool = [s for s in usable if s.get("name")] or usable
    best = None
    center = np.asarray(center, dtype="float64")
    for s in pool:
        dist, point = _nearest_on_line(center, np.asarray(s["xy"], dtype="float64"))
        if best is None or dist < best[0]:
            best = (dist, point, s)
    if best is None:
        return None
    dist, point, s = best
    dx, dy = point - center
    bearing = math.degrees(math.atan2(dx, dy)) % 360.0 if dist > 0 else 0.0
    return {"name": s.get("name") or None, "highway": s.get("highway"), "distance_m": round(dist, 1), "bearing": round(bearing, 1)}


def front_toward(normals: list[float], bearing: float) -> float:
    """The wall normal closest to ``bearing`` (the direction of the street)."""
    return min(normals, key=lambda n: angle_between(n, bearing))


def _label(tags: dict) -> str:
    kind = tags.get("building", "yes")
    name = tags.get("name")
    number, street = tags.get("addr:housenumber"), tags.get("addr:street")
    what = "building" if kind in ("yes", "") else kind.replace("_", " ")
    parts = [what]
    if name:
        parts.append(name)
    elif number:
        parts.append(f"{number} {street}" if street else f"number {number}")
    return ", ".join(parts)


def describe_building(way_id: int, tags: dict, lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float,
                      streets: list[dict]) -> dict:
    """One building as the page and the settings need it: outline (local metres), area, wall normals, nearest street
    and the default front."""
    xy = ring(to_local(lat, lon, lat0, lon0))
    centre = polygon_centroid(xy)
    orientation = dominant_orientation(xy)
    normals = wall_normals(orientation)
    street = nearest_street(centre, streets)
    clat, clon = from_local(float(centre[0]), float(centre[1]), lat0, lon0)
    return {
        "id": int(way_id),
        "label": _label(tags),
        "area_ft2": round(polygon_area(xy) * M2_TO_FT2),
        "lat": round(clat, 7), "lon": round(clon, 7),
        "outline": [[round(float(x), 2), round(float(y), 2)] for x, y in xy],
        "orientation": orientation,
        "walls": normals,
        "street": street,
        "front": front_toward(normals, street["bearing"]) if street else None,
        "distance_m": round(float(np.hypot(*centre)), 1),
        "contains_point": contains(xy, (0.0, 0.0)),
    }


def _geometry(element: dict) -> tuple[np.ndarray, np.ndarray] | None:
    pts = [g for g in element.get("geometry") or [] if isinstance(g, dict) and "lat" in g and "lon" in g]
    if not pts:
        return None
    try:
        return np.array([float(g["lat"]) for g in pts]), np.array([float(g["lon"]) for g in pts])
    except (TypeError, ValueError):
        return None


def parse_overpass(payload, lat0: float, lon0: float) -> dict:
    """Buildings and streets around (lat0, lon0) from an Overpass ``out geom`` answer.

    ``{"buildings": [...nearest first], "streets": [{"name", "highway", "line"}], "suggested": id | None}``; the
    suggested building is the one containing the point, else the nearest."""
    elements = payload.get("elements") if isinstance(payload, dict) else None
    if not isinstance(elements, list):
        raise ValueError("the map service sent an answer this app cannot read")
    streets: list[dict] = []
    raw_buildings = []
    for el in elements:
        if not isinstance(el, dict) or el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        geom = _geometry(el)
        if geom is None:
            continue
        if tags.get("highway") and len(geom[0]) >= 2:
            streets.append({"name": tags.get("name") or None, "highway": tags["highway"], "xy": to_local(*geom, lat0, lon0)})
        elif tags.get("building") and tags.get("building") != "no" and len(ring(np.column_stack(geom))) >= 3:
            raw_buildings.append((el.get("id"), tags, geom))
    buildings = []
    for way_id, tags, (lat, lon) in raw_buildings:
        try:
            buildings.append(describe_building(int(way_id), tags, lat, lon, lat0, lon0, streets))
        except (TypeError, ValueError):
            continue  # a degenerate outline
    buildings.sort(key=lambda b: (not b["contains_point"], b["distance_m"]))
    return {
        "buildings": buildings,
        "streets": [
            {"name": s["name"], "highway": s["highway"], "line": [[round(float(x), 2), round(float(y), 2)] for x, y in s["xy"]]}
            for s in streets
        ],
        "suggested": buildings[0]["id"] if buildings else None,
    }


def way_centre(payload, way_id: int) -> tuple[float, float] | None:
    """Mean position of way ``way_id``'s outline in an Overpass answer (the reference point for ``parse_overpass``)."""
    for el in (payload.get("elements") or []) if isinstance(payload, dict) else []:
        if isinstance(el, dict) and el.get("type") == "way" and el.get("id") == way_id:
            geom = _geometry(el)
            if geom is not None:
                return float(geom[0].mean()), float(geom[1].mean())
    return None


# ---------------------------------------------------------------------------------- geocoding answers
def parse_nominatim(payload) -> list[dict]:
    """Up to five candidates ``{"lat", "lon", "label", "kind"}`` from a Nominatim ``jsonv2`` search answer."""
    if not isinstance(payload, list):
        raise ValueError("the address service sent an answer this app cannot read")
    out = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            lat, lon = float(item["lat"]), float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        out.append({
            "lat": round(lat, 7), "lon": round(lon, 7),
            "label": str(item.get("display_name") or f"{lat:.5f}, {lon:.5f}")[:200],
            "kind": str(item.get("addresstype") or item.get("type") or "")[:40],
        })
        if len(out) == MAX_CANDIDATES:
            break
    return out


# ---------------------------------------------------------------------------------- horizon
def parse_pvgis_horizon(payload) -> list[list[float]]:
    """``[[compass azimuth, height], ...]`` (degrees, ascending azimuth) from a PVGIS ``printhorizon`` JSON answer."""
    try:
        profile = payload["outputs"]["horizon_profile"]
    except (KeyError, TypeError):
        raise ValueError("the horizon service sent an answer this app cannot read") from None
    points: dict[float, float] = {}
    for p in profile if isinstance(profile, list) else []:
        try:
            a, h = float(p["A"]), float(p["H_hor"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(a) and math.isfinite(h)):
            continue
        az = round((a + 180.0) % 360.0, 2)
        points.setdefault(az, min(max(h, 0.0), 90.0))
    if len(points) < 8:
        raise ValueError("the horizon service sent too few points")
    return [[az, round(points[az], 2)] for az in sorted(points)]


def _day_times(day: date, tz: str, step_min: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(day).tz_localize(ZoneInfo(tz))
    return pd.date_range(start, start + pd.Timedelta(days=1), freq=f"{step_min}min", inclusive="left")


def sun_path(lat: float, lon: float, day: date, tz: str, step_min: int = 10) -> list[list[float]]:
    """The sun's track on ``day``: ``[[compass azimuth, elevation], ...]`` while it is above -2 degrees."""
    pos = pvlib.solarposition.get_solarposition(_day_times(day, tz, step_min), lat, lon)
    up = pos[pos["elevation"] > -2.0]
    return [[round(float(a), 1), round(float(e), 2)] for a, e in zip(up["azimuth"], up["elevation"])]


def blocked_sun(lat: float, lon: float, profile: np.ndarray | None, day: date, tz: str) -> dict:
    """Hours on ``day`` that the sun is up, that the hills hide it, and the first and last minute of direct sun
    (local "HH:MM", None if none)."""
    times = _day_times(day, tz, 1)
    pos = pvlib.solarposition.get_solarposition(times, lat, lon)
    el = pos["elevation"].to_numpy()
    up = el > 0.0
    hills = horizon_height(profile, pos["azimuth"].to_numpy()) if profile is not None else np.zeros(len(el))
    direct = up & (el > hills)
    hidden = up & ~direct
    stamps = times[direct]
    return {
        "daylight_h": round(up.sum() / 60.0, 2),
        "blocked_h": round(hidden.sum() / 60.0, 2),
        "direct_h": round(direct.sum() / 60.0, 2),
        "first_direct": stamps[0].strftime("%H:%M") if len(stamps) else None,
        "last_direct": stamps[-1].strftime("%H:%M") if len(stamps) else None,
    }


def key_days(year: int) -> dict[str, date]:
    """Winter solstice, March equinox and summer solstice of ``year`` (to the day)."""
    return {"winter": date(year, 12, 21), "equinox": date(year, 3, 20), "summer": date(year, 6, 21)}
