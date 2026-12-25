"""The Rooms page: optional room and outdoor thermometers."""
from __future__ import annotations

import asyncio
import math
from datetime import datetime

from fastapi import APIRouter, Body, Form, HTTPException, Request, UploadFile

from hvac import config, systems
from hvac.analysis import engine
from hvac.analysis import rooms as room_report
from hvac.sources import csv_import, factory, rooms
from hvac.sources import home_assistant as ha
from hvac.web.app import get_tz, main_session, now_utc, register_router, render_page

router = APIRouter()

_FUTURE_S = 300


def _recalculate(conn) -> None:
    """The stored heat-loss windows are worked out again at the next nightly run."""
    engine.kinds_changed(conn, ("cp_heat", "cp_cool", "cp_5p"))


def _now_s(request: Request) -> int:
    return int(now_utc(request).timestamp())


@router.get("/api/sensors")
def list_sensors(request: Request):
    with main_session(request) as conn:
        url = config.get_setting(conn, "ha_url")
        return {"sensors": rooms.summary(conn, _now_s(request)),
                "systems": [{"id": s["id"], "name": s["name"]} for s in systems.all_systems(conn)],
                "home_assistant_ready": bool(url) and ha.load_token(url, saved_url=url) is not None}


@router.post("/api/sensors/add")
def add_sensor(request: Request, payload: dict = Body(...)):
    with main_session(request) as conn:
        try:
            added = rooms.add(conn, payload.get("name"), payload.get("place"), payload.get("source"),
                              entity=payload.get("entity") or "", humidity_entity=payload.get("humidity_entity") or "",
                              system=payload.get("system") or 1)
            _recalculate(conn)
            return added
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.post("/api/sensors/remove")
def remove_sensor(request: Request, payload: dict = Body(...)):
    with main_session(request) as conn:
        rooms.remove(conn, str(payload.get("id") or ""))
        _recalculate(conn)
    return {"ok": True}


@router.post("/api/sensors/update")
def update_sensor(request: Request, payload: dict = Body(...)):
    with main_session(request) as conn:
        try:
            rooms.update(conn, str(payload.get("id") or ""), payload.get("zone"), payload.get("target_heat"),
                         payload.get("target_cool"), payload.get("system"))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    return {"ok": True}


@router.get("/api/sensors/report")
def sensor_report(request: Request):
    with main_session(request) as conn:
        listed = systems.all_systems(conn)
        total = {"season": "heating", "rooms": [], "zones": [], "waiting": []}
        for s in listed:   # each heat pump's rooms are compared with its own thermostat
            readings = systems.open_system(conn, s["id"])
            try:
                got = room_report.report(conn, _now_s(request), readings=readings, system=s["id"])
            finally:
                readings.close()
            label = f"{s['name']}: " if len(listed) > 1 else ""
            total["rooms"] += [r | {"name": label + r["name"]} for r in got["rooms"]]
            total["zones"] += [z | {"zone": label + (z["zone"] or "thermostat's zone")} if label else z
                               for z in got["zones"]]
            total["waiting"] += got["waiting"]
            if got["rooms"]:
                total["season"] = got["season"]
        return total


def _number(payload: dict, key: str, required: bool) -> float | None:
    value = payload.get(key)
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise HTTPException(422, f"{key} must be a number")
    return float(value)


@router.post("/api/sensors/reading")
def add_reading(request: Request, payload: dict = Body(...)):
    """For a program that has a thermometer's reading: {"sensor", "temperature", "unit"?, "humidity"?, "time"?}."""
    temp = _number(payload, "temperature", True)
    humidity = _number(payload, "humidity", False)
    unit = payload.get("unit") or "F"
    if unit not in ("F", "C"):
        raise HTTPException(422, 'unit must be "F" or "C"')
    if unit == "C":
        temp = temp * 9 / 5 + 32
    now = _now_s(request)
    ts = now
    if payload.get("time"):
        try:
            when = datetime.fromisoformat(str(payload["time"]))
        except ValueError:
            raise HTTPException(422, "time must be written like 2027-01-04T12:00:00-05:00") from None
        if when.tzinfo is None:
            raise HTTPException(422, "time needs a zone, such as -05:00 or Z")
        if not (1970 <= when.year <= 2200):
            raise HTTPException(422, "time is out of the supported date range")
        try:
            ts = int(when.timestamp())
        except (ValueError, OSError, OverflowError):
            raise HTTPException(422, "time is out of the supported date range") from None
        if ts < 0:
            raise HTTPException(422, "time is out of the supported date range")
        if ts > now + _FUTURE_S:
            raise HTTPException(422, "time is in the future")
    with main_session(request) as conn:
        sensor = rooms.get(conn, str(payload.get("sensor") or ""))
        if sensor is None or sensor["source"] != "push":
            raise HTTPException(404, "no thermometer with this id is set up to receive readings")
        return {"stored": rooms.record(conn, sensor["id"], ts, temp, humidity)}


@router.post("/api/sensors/import")
def import_readings(request: Request, file: UploadFile, sensor: str = Form(...), celsius: bool = Form(False)):
    data = file.file.read(csv_import.MAX_BYTES + 1)
    if len(data) > csv_import.MAX_BYTES:
        raise HTTPException(413, f"the file is larger than {csv_import.MAX_BYTES // (1024 * 1024)} MB")
    with main_session(request) as conn:
        if rooms.get(conn, sensor) is None:
            raise HTTPException(404, "no such thermometer")
        try:
            result = rooms.import_csv(conn, sensor, csv_import.decode(data), celsius=celsius, now=_now_s(request))
            _recalculate(conn)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        tz = get_tz(conn)
    return result | {"message": f"{result['rows']} rows read: {result['added']} added, {result['already']} already "
                                f"there, {result['bad']} unusable or out of range. Times were read in {tz.key}."}


@router.post("/api/sensors/find")
async def find_sensors(request: Request):
    """Home Assistant's temperature and humidity sensors, using the address and token saved on the Setup page."""
    def _read_ha() -> tuple[str, str | None]:
        with main_session(request) as conn:
            ha_url = config.get_setting(conn, "ha_url")
        return ha_url, (ha.load_token(ha_url, saved_url=ha_url) if ha_url else None)

    url, token = await asyncio.to_thread(_read_ha)
    if not token:
        raise HTTPException(422, "connect Home Assistant on the Setup page first")
    ctx = request.app.state.ctx
    async with factory.http_session(None if ctx is None else ctx.http) as http:
        try:
            states = await ha.HomeAssistantClient(http, url, token).states()
        except ha.HomeAssistantError as exc:
            raise HTTPException(502, str(exc)) from None
    temperature, humidity = [], []
    for state in sorted(states, key=lambda s: s["entity_id"]):
        entity = state["entity_id"]
        attributes = state.get("attributes") if isinstance(state.get("attributes"), dict) else {}
        item = {"entity_id": entity, "name": str(attributes.get("friendly_name") or entity)}
        if not entity.startswith("sensor."):
            continue
        if attributes.get("unit_of_measurement") in ("°C", "°F"):
            temperature.append(item)
        elif attributes.get("device_class") == "humidity":
            humidity.append(item)
    return {"temperature": temperature, "humidity": humidity}


@router.get("/rooms", include_in_schema=False, name="page_rooms")
def page_rooms(request: Request):
    return render_page(request, "rooms.html", "Rooms")


register_router(router, ("/rooms", "Rooms"))
