"""The three public services behind the Your house page. Called only when the owner asks (a button or a CLI
command), never on page load or on a schedule.

* OpenStreetMap Nominatim: address -> coordinates. Its usage policy: a User-Agent that names the application, at
  most one request a second, no heavy use. Only the typed text is sent.
* Overpass API (OpenStreetMap data): building outlines and streets within about 60-80 m of a point.
* EU PVGIS ``printhorizon``: the terrain horizon around a point.

Every request carries the same generic User-Agent and no e-mail, name or other personal data, and waits so that at
most one request a second goes to each service. Failures become ``LookupFailed`` with a sentence for the owner.
``TRANSPORT`` replaces the network in tests (an ``httpx.MockTransport``).
"""
from __future__ import annotations

import json
import math
import threading
import time
from urllib.parse import urlparse

import httpx

from hvac.house import geo

USER_AGENT = "HVAC-Insight/1.0 (personal home analytics)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# The main Overpass server is often overloaded (502/504); these public copies of the same service are tried next.
OVERPASS_URLS = (
    OVERPASS_URL,
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_2/printhorizon"
BUILDING_RADIUS_M = 60
STREET_RADIUS_M = 80
MIN_INTERVAL_S = 1.0
MAX_WAIT_S = 5.0
TIMEOUT_S = 30.0
MAX_RESPONSE_BYTES = 10 * 1024 * 1024
OSM_API_URL = "https://api.openstreetmap.org/api/0.6"   # last resort when every Overpass server is down
OVERPASS_TIMEOUT_S = 12.0   # per server, so a stuck one hands over to the next quickly
TRANSPORT: httpx.BaseTransport | None = None   # tests put a MockTransport here

_lock = threading.Lock()
_last: dict[str, float] = {}
_sleep = time.sleep
_clock = time.monotonic


class LookupFailed(Exception):
    """A lookup did not work; the message is a sentence for the owner."""


class LookupBusy(LookupFailed):
    """The service was busy, overloaded, slow or unreachable: another server may still answer."""


def _wait_turn(host: str) -> None:
    """At most one request a second per service (the Nominatim usage policy, applied to all three)."""
    with _lock:
        now = _clock()
        last = _last.get(host)
        target = now if last is None else max(now, last + MIN_INTERVAL_S)
        wait = target - now
        if wait > MAX_WAIT_S:
            raise LookupBusy("Lookup service is busy right now. Try again in a moment.")
        _last[host] = target
    if wait > 0:
        _sleep(wait)


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT_S, transport=TRANSPORT, follow_redirects=False,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )


def _request(service: str, method: str, url: str, **kwargs):
    """JSON from one request, or LookupFailed with a plain reason. ``service`` names it in messages."""
    _wait_turn(urlparse(url).netloc)
    try:
        with _client() as client:
            with client.stream(method, url, **kwargs) as response:
                status = response.status_code
                if status == 429 or status >= 500:
                    raise LookupBusy(f"{service} is busy right now. Try again in a minute.")
                if 300 <= status < 400:
                    raise LookupFailed(f"{service} answered with a redirect (HTTP {status}).")
                buf = bytearray()
                for chunk in response.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > MAX_RESPONSE_BYTES:
                        raise LookupFailed(f"{service} sent an unexpectedly large answer. Try again later.")
    except LookupFailed:
        raise
    except httpx.TimeoutException:
        raise LookupBusy(f"{service} did not answer in time. Try again in a minute.") from None
    except httpx.HTTPError:
        raise LookupBusy(f"Could not reach {service}. Check the internet connection and try again.") from None
    try:
        payload = json.loads(buf.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        payload = None
    if status >= 400:
        detail = payload.get("message") if isinstance(payload, dict) else None
        raise LookupFailed(f"{service} refused the request" + (f": {str(detail)[:160]}" if detail else f" (HTTP {status})."))
    if payload is None:
        # Overloaded Overpass servers answer 200 with an HTML error page: busy, so another server may answer.
        raise LookupBusy(f"{service} sent an answer this app cannot read. Try again later.")
    return payload


def geocode(query: str) -> list[dict]:
    """Candidates for an address (nearest match first); [] when nothing matches."""
    payload = _request(
        "OpenStreetMap", "GET", NOMINATIM_URL,
        params={"format": "jsonv2", "q": query, "limit": str(geo.MAX_CANDIDATES), "addressdetails": "0"},
    )
    try:
        return geo.parse_nominatim(payload)
    except ValueError as exc:
        raise LookupFailed(f"OpenStreetMap: {exc}.") from None


def _overpass(query: str):
    """The first answer from the Overpass servers in ``OVERPASS_URLS``, moving on when one is busy or down."""
    service = "The OpenStreetMap building service (Overpass)"
    last: LookupBusy | None = None
    for url in OVERPASS_URLS:
        try:
            return _request(service, "POST", url, data={"data": query}, timeout=OVERPASS_TIMEOUT_S)
        except LookupBusy as exc:
            last = exc
    raise last


def _osm_get(url: str, busy: LookupBusy, **kwargs):
    """A read from the main OpenStreetMap API; when that fails too, the Overpass reason stands."""
    try:
        return _request("OpenStreetMap", "GET", url, **kwargs)
    except LookupFailed:
        raise busy from None


def _with_geometry(payload) -> dict:
    """An OpenStreetMap API answer (nodes, and ways that list node ids) reshaped like an Overpass ``out geom``
    answer: building and highway ways only, each with its ``geometry`` of points."""
    elements = payload.get("elements") if isinstance(payload, dict) else None
    if not isinstance(elements, list):
        return {"elements": []}
    nodes = {e.get("id"): e for e in elements if isinstance(e, dict) and e.get("type") == "node"}
    ways = []
    for e in elements:
        if not isinstance(e, dict) or e.get("type") != "way":
            continue
        tags = e.get("tags") or {}
        if not (tags.get("building") or tags.get("highway")):
            continue
        points = [nodes.get(n) for n in e.get("nodes") or []]
        if any(p is None for p in points):
            continue
        ways.append({"type": "way", "id": e.get("id"), "tags": tags,
                     "geometry": [{"lat": p["lat"], "lon": p["lon"]} for p in points]})
    return {"elements": ways}


def _osm_map(lat: float, lon: float, radius_m: float, busy: LookupBusy) -> dict:
    """Buildings and streets in a small square around (lat, lon) from the main OpenStreetMap API."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 0.01))
    bbox = f"{lon - dlon:.7f},{lat - dlat:.7f},{lon + dlon:.7f},{lat + dlat:.7f}"
    return _with_geometry(_osm_get(f"{OSM_API_URL}/map.json", busy, params={"bbox": bbox}))


def buildings_near(lat: float, lon: float) -> dict:
    """Buildings within ``BUILDING_RADIUS_M`` and streets within ``STREET_RADIUS_M`` of (lat, lon); see
    ``geo.parse_overpass``."""
    query = (
        "[out:json][timeout:25];("
        f'way["building"](around:{BUILDING_RADIUS_M},{lat:.7f},{lon:.7f});'
        f'way["highway"](around:{STREET_RADIUS_M},{lat:.7f},{lon:.7f});'
        ");out geom;"
    )
    try:
        payload = _overpass(query)
    except LookupBusy as busy:
        payload = _osm_map(lat, lon, STREET_RADIUS_M, busy)
    try:
        return geo.parse_overpass(payload, lat, lon)
    except ValueError as exc:
        raise LookupFailed(f"Overpass: {exc}.") from None


def building_by_id(way_id: int) -> dict:
    """One building (OpenStreetMap way ``way_id``) and the streets around it, centred on the building."""
    query = (
        f"[out:json][timeout:25];way({int(way_id)})->.b;.b out geom;"
        f'way["highway"](around.b:{STREET_RADIUS_M});out geom;'
    )
    try:
        payload = _overpass(query)
        centre = geo.way_centre(payload, int(way_id))
    except LookupBusy as busy:
        outline = _osm_get(f"{OSM_API_URL}/way/{int(way_id)}/full.json", busy)
        centre = geo.way_centre(_with_geometry(outline), int(way_id))
        payload = _osm_map(*centre, STREET_RADIUS_M, busy) if centre is not None else None
    if centre is None:
        raise LookupFailed(f"OpenStreetMap has no building with the number {way_id}.")
    try:
        area = geo.parse_overpass(payload, *centre)
    except ValueError as exc:
        raise LookupFailed(f"Overpass: {exc}.") from None
    area["buildings"] = [b for b in area["buildings"] if b["id"] == int(way_id)]
    if not area["buildings"]:
        raise LookupFailed(f"OpenStreetMap way {way_id} is not a building outline.")
    area["suggested"] = int(way_id)
    area["origin"] = [centre[0], centre[1]]
    return area


def horizon(lat: float, lon: float) -> list[list[float]]:
    """The terrain horizon at (lat, lon): ``[[compass azimuth, height degrees], ...]``."""
    payload = _request(
        "The EU horizon service (PVGIS)", "GET", PVGIS_URL,
        params={"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "outputformat": "json"},
    )
    try:
        return geo.parse_pvgis_horizon(payload)
    except ValueError as exc:
        raise LookupFailed(f"PVGIS: {exc}.") from None
