"""The Your house page (/house): where the house is, which way its walls face, and the hills around it.

Nothing is fetched when the page or ``GET /api/house`` loads. The three lookups (address, buildings, horizon) run on
this server only when the owner presses a button (the POST endpoints below), so the browser itself never talks to
another site. The lookups live in ``hvac.house.lookup``; this module only routes. The typed address is used for the
one lookup and never stored or logged.
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Request
from fastapi.responses import HTMLResponse
from starlette.exceptions import HTTPException

from hvac.house import geo, house, lookup
from hvac.web.app import db_session, get_tz, now_utc, register_router, render_page

router = APIRouter()


@router.get("/house", response_class=HTMLResponse, include_in_schema=False)
def page(request: Request):
    return render_page(request, "house.html", "Your house")


def _state(request: Request, conn) -> dict:
    tz = get_tz(conn)
    return house.current(conn, now_utc(request).tz_convert(tz).date(), tz.key)


def _body(payload) -> dict:
    if not isinstance(payload, dict):
        raise HTTPException(422, "expected a JSON object")
    return payload


def _failed(exc: Exception):
    if isinstance(exc, lookup.LookupFailed):
        return HTTPException(502, str(exc))
    return HTTPException(422, str(exc))


@router.get("/api/house")
def get_house(request: Request):
    """The stored house and the sun's path against its horizon, all computed here; nothing is fetched."""
    with db_session(request) as conn:
        return _state(request, conn)


@router.post("/api/house/locate")
def post_locate(request: Request, payload: dict = Body(...)):
    """``{"query"}``: coordinates or a map link are read here; an address is looked up with OpenStreetMap. Stores
    nothing."""
    query = _body(payload).get("query")
    if not isinstance(query, str):
        raise HTTPException(422, "Type a street address, paste a map link, or enter coordinates.")
    try:
        found = geo.read_location(query)
    except geo.LocationError as exc:
        raise HTTPException(422, str(exc)) from None
    if found["kind"] != "address":
        source = "the coordinates" if found["kind"] == "coordinates" else "the map link"
        return {"fetched": False, "candidates": [
            {"lat": found["lat"], "lon": found["lon"], "label": f"{found['lat']:.6f}, {found['lon']:.6f} (from {source})", "kind": found["kind"]}
        ], "message": None}
    try:
        candidates = lookup.geocode(found["query"])
    except lookup.LookupFailed as exc:
        raise _failed(exc) from None
    message = None if candidates else (
        "OpenStreetMap found no match for that address. Check the spelling and add the town and state, or paste "
        "coordinates or a map link instead."
    )
    return {"fetched": True, "candidates": candidates, "message": message}


def _point(payload: dict) -> tuple[float, float]:
    try:
        return house.check_location(payload.get("lat"), payload.get("lon"))
    except house.HouseError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/api/house/buildings")
def post_buildings(request: Request, payload: dict = Body(...)):
    """``{"lat", "lon"}``: building outlines and streets around the point, from OpenStreetMap. Stores nothing."""
    lat, lon = _point(_body(payload))
    try:
        area = lookup.buildings_near(lat, lon)
    except lookup.LookupFailed as exc:
        raise _failed(exc) from None
    area["origin"] = [lat, lon]
    area["message"] = None if area["buildings"] else (
        "OpenStreetMap has no building outlines mapped here. Enter which way the front of the house faces instead, "
        "or save just the location."
    )
    return area


@router.post("/api/house/save")
def post_save(request: Request, payload: dict = Body(...)):
    """``{"front", "walls"?, "lat"?, "lon"?, "area_ft2"?}``: store the house (walls left out: squared to the front).
    Recomputes the sun data when the location or walls changed."""
    p = _body(payload)
    with db_session(request) as conn:
        try:
            result = house.save_house(
                conn, front=p.get("front"), walls=p.get("walls"), lat=p.get("lat"), lon=p.get("lon"),
                area_ft2=p.get("area_ft2"), now=now_utc(request).to_pydatetime(),
            )
        except house.HouseError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"result": result, "house": _state(request, conn)}


@router.post("/api/house/location")
def post_location(request: Request, payload: dict = Body(...)):
    """``{"lat", "lon"}``: store just the location (no building picked). Recomputes the sun data if it moved."""
    lat, lon = _point(_body(payload))
    with db_session(request) as conn:
        result = house.save_location(conn, lat, lon, now=now_utc(request).to_pydatetime())
        return {"result": result, "house": _state(request, conn)}


@router.post("/api/house/front")
def post_front(request: Request, payload: dict = Body(...)):
    """``{"front"}``: make another of the four walls the front. Names only; nothing is recomputed."""
    with db_session(request) as conn:
        try:
            house.set_front(conn, _body(payload).get("front"))
        except house.HouseError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"result": {"recomputed": False}, "house": _state(request, conn)}


@router.post("/api/house/horizon")
def post_horizon(request: Request):
    """Read the terrain horizon at the stored location from PVGIS, store it and recompute the sun data."""
    with db_session(request) as conn:
        where = house.stored_location(conn)
    if where is None:
        raise HTTPException(422, "Find the house first: the horizon is read at its location.")
    try:
        profile = lookup.horizon(*where)
    except lookup.LookupFailed as exc:
        raise _failed(exc) from None
    with db_session(request) as conn:
        result = house.save_horizon(conn, profile, now=now_utc(request).to_pydatetime())
        return {"result": result, "house": _state(request, conn)}


@router.post("/api/house/clear")
def post_clear(request: Request, payload: dict = Body(...)):
    """``{"what": "horizon" | "walls"}``: a flat horizon, or the plain compass walls again."""
    with db_session(request) as conn:
        try:
            result = house.clear(conn, str(_body(payload).get("what")), now=now_utc(request).to_pydatetime())
        except house.HouseError as exc:
            raise HTTPException(422, str(exc)) from None
        return {"result": result, "house": _state(request, conn)}


register_router(router, ("/house", "Your house"))
