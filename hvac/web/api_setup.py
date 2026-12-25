"""The Setup page: which thermostat connection and power monitor to use, and importing past readings.

``GET /api/setup`` shows the saved and the running choice (never the Home Assistant token). ``POST /api/setup/find`` lists
Home Assistant's thermostats and power sensors, ``/test`` reads once from the chosen connections without saving,
``/save`` stores the choice (the token goes to a file in the data folder) and ``/import-csv`` takes a file of past
readings. Changes to the connections apply after a restart. Only GET requests go to Home Assistant and Shelly, and
nothing here signs in to the thermostat cloud: that is ``python -m hvac login``.
"""
from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime

from fastapi import APIRouter, Body, Form, HTTPException, Request, UploadFile

from hvac import config
from hvac.sources import base, csv_import, factory, shelly
from hvac.sources import home_assistant as ha
from hvac.web.app import connection_factory, db_session, get_tz, now_utc, register_router, render_page
from hvac.web.api_core import validate_setting

router = APIRouter()

_THERMOSTAT_NAMES = {"smarthvac": "through the MRCOOL / SmartHVAC cloud", "home_assistant": "through Home Assistant",
                     "csv": "from imported files only"}
_POWER_NAMES = {"none": "has no power monitor", "home_assistant": "reads power from Home Assistant",
                "shelly": "reads power from a Shelly monitor"}
_LABELS = {"heat_pump": "Heat pump", "air_handler": "Air handler", "whole_home": "Whole home"}


def _http(request: Request):
    ctx = request.app.state.ctx
    return factory.http_session(None if ctx is None else ctx.http)


def _view(request: Request, conn: sqlite3.Connection) -> dict:
    saved = factory.snapshot(conn)
    ctx = request.app.state.ctx
    running = None if ctx is None else ctx.connections
    collector = None if ctx is None else ctx.collector
    status = None
    if collector is not None:
        status = {k: collector.status.get(k) for k in ("connected", "last_error", "auth_failed")}
    url = saved["ha_url"]
    token_saved = bool(url) and ha.load_token(url, saved_url=url) is not None
    signed_in = (config.data_dir() / "session.json").exists()
    has_samples = conn.execute("SELECT 1 FROM sample LIMIT 1").fetchone() is not None
    src = saved["thermostat_source"]
    if src == "smarthvac":
        thermostat_ok = has_samples or signed_in
    elif src == "home_assistant":
        thermostat_ok = bool(saved.get("ha_climate_entity")) and token_saved
    elif src == "csv":
        thermostat_ok = has_samples
    else:
        thermostat_ok = has_samples
    checklist = {
        "thermostat_ok": thermostat_ok,
        "ntfy_set": bool(config.get_setting(conn, "ntfy_topic")),
        "power_configured": (saved.get("power_source") or "none") != "none",
        "bills_count": int(conn.execute("SELECT COUNT(*) FROM bill").fetchone()[0]),
        "rooms_count": int(conn.execute("SELECT COUNT(*) FROM room_sensor").fetchone()[0]),
    }
    return {
        "saved": saved,
        "answer": f"HVAC Insight is set to read the thermostat {_THERMOSTAT_NAMES.get(saved['thermostat_source'], '')} "
                  f"and {_POWER_NAMES.get(saved['power_source'], '')}.",
        "restart_needed": running is not None and running != saved,
        "token_saved": token_saved,
        "smarthvac_signed_in": signed_in,
        "status": status,
        "power_status": base.power_status(conn, int(now_utc(request).timestamp())),
        "checklist": checklist,
    }


# ---- reading the form ---------------------------------------------------------------------------------------------------
def _choice(conn: sqlite3.Connection, payload: dict) -> tuple[dict[str, str], str]:
    """The checked connection settings (the payload over the saved ones) and the token typed in, if any."""
    unknown = sorted(k for k in payload if k not in (*factory.CONNECTION_KEYS, "ha_token"))
    if unknown:
        raise HTTPException(422, f"unknown field: {', '.join(map(str, unknown))}")
    chosen = factory.snapshot(conn)
    chosen.update({k: validate_setting(k, v) for k, v in payload.items() if k != "ha_token"})
    typed = payload.get("ha_token") or ""
    if not isinstance(typed, str):
        raise HTTPException(422, "the access token must be text")
    if typed.strip():
        try:
            typed = ha.check_token(typed)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    return chosen, typed.strip()


def _token(conn: sqlite3.Connection, url: str, typed: str) -> str:
    """The token to use with ``url``: the one typed, or the stored one if it was given for this address."""
    if not url:
        raise HTTPException(422, "enter the address of Home Assistant")
    token = typed or ha.load_token(url, saved_url=config.get_setting(conn, "ha_url"))
    if not token:
        raise HTTPException(422, "enter a long-lived access token for this address (create one in Home Assistant under "
                                 "your profile, Security)")
    return token


def _uses_ha(chosen: dict) -> bool:
    return "home_assistant" in (chosen["thermostat_source"], chosen["power_source"])


def _check_complete(chosen: dict) -> None:
    if chosen["thermostat_source"] == "home_assistant" and not chosen["ha_climate_entity"]:
        raise HTTPException(422, "choose the thermostat (press Find my devices)")
    if chosen["power_source"] == "home_assistant" and not any(chosen[k] for k in factory.HA_POWER_KEYS.values()):
        raise HTTPException(422, "choose at least one power sensor, or set the power monitor to none")
    if chosen["power_source"] == "shelly":
        if not chosen["shelly_host"]:
            raise HTTPException(422, "enter the Shelly's address")
        if not any(chosen[k] for k in factory.SHELLY_CHANNEL_KEYS.values()):
            raise HTTPException(422, "enter the channel that measures the heat pump or the air handler")


# ---- routes ---------------------------------------------------------------------------------------------------------------
@router.get("/api/setup")
def get_setup(request: Request):
    with db_session(request) as conn:
        return _view(request, conn)


@router.post("/api/setup/find")
async def find_devices(request: Request, payload: dict = Body(...)):
    conn_factory = connection_factory(request)

    def _prepare():
        conn = conn_factory()
        try:
            chosen, typed = _choice(conn, {k: v for k, v in payload.items() if k in ("ha_url", "ha_token")})
            return chosen, _token(conn, chosen["ha_url"], typed)
        finally:
            conn.close()

    chosen, token = await asyncio.to_thread(_prepare)
    async with _http(request) as http:
        try:
            states = await ha.HomeAssistantClient(http, chosen["ha_url"], token).states()
        except ha.HomeAssistantError as exc:
            raise HTTPException(502, str(exc)) from None
    climate, power = [], []
    for state in sorted(states, key=lambda s: s["entity_id"]):
        entity = state["entity_id"]
        attributes = state.get("attributes") if isinstance(state.get("attributes"), dict) else {}
        item = {"entity_id": entity, "name": str(attributes.get("friendly_name") or entity)}
        if entity.startswith("climate."):
            climate.append(item)
        elif entity.startswith("sensor.") and (attributes.get("unit_of_measurement") in ("W", "kW")
                                               or attributes.get("device_class") == "power"):
            watts = ha.parse_power(state)
            power.append(item | {"watts": watts})
    return {"climate": climate, "power": power}


async def _test_home_assistant(http, chosen: dict, token: str, say) -> None:
    client = ha.HomeAssistantClient(http, chosen["ha_url"], token)
    try:
        unit = await client.temperature_unit()
        if chosen["thermostat_source"] == "home_assistant":
            entity = chosen["ha_climate_entity"].replace(",", ", ")
            parsed = [ha.parse_climate(await client.state(e), unit, 0) for e in chosen["ha_climate_entity"].split(",")]
            s = None if any(p is None for p in parsed) else ha.merge_zones(parsed)
            if s is None:
                say(False, f"{entity} is unavailable in Home Assistant right now.")
            else:
                temp = "no temperature" if s.indoor_temp is None else f"{s.indoor_temp:g} °F"
                humidity = "" if s.indoor_rh is None else f", {s.indoor_rh:g}% humidity"
                running = {1: ", running now", 0: ", not running now", None: ""}[s.equipment_status]
                say(s.indoor_temp is not None, f"Thermostat {entity}: {temp}{humidity}{running}.")
                if s.equipment_status is None:
                    say(False, "This thermostat does not tell Home Assistant whether it is running (no hvac_action), so "
                               "runtime cannot be recorded and most analyses will have nothing to work with.")
        if chosen["power_source"] == "home_assistant":
            for circuit, key in factory.HA_POWER_KEYS.items():
                if chosen[key]:
                    watts, why = ha.read_power(await client.state(chosen[key]))
                    say(watts is not None, f"{_LABELS[circuit]} power ({chosen[key]}): "
                        + (f"no reading, {why}." if watts is None else f"{watts:.0f} W."))
    except ha.HomeAssistantError as exc:
        say(False, f"Home Assistant: {exc}.")


@router.post("/api/setup/test")
async def test_connection(request: Request, payload: dict = Body(...)):
    conn_factory = connection_factory(request)

    def _prepare():
        conn = conn_factory()
        try:
            chosen, typed = _choice(conn, payload)
            _check_complete(chosen)
            token = _token(conn, chosen["ha_url"], typed) if _uses_ha(chosen) else ""
            return chosen, token
        finally:
            conn.close()

    chosen, token = await asyncio.to_thread(_prepare)
    lines: list[dict] = []

    def say(ok: bool, text: str) -> None:
        lines.append({"ok": ok, "text": text})

    if chosen["thermostat_source"] == "smarthvac":
        if (config.data_dir() / "session.json").exists():
            say(True, "A SmartHVAC sign-in is saved on this computer. The Health page shows whether readings arrive.")
        else:
            say(False, "Not signed in to SmartHVAC yet: run python -m hvac login on this computer.")
    elif chosen["thermostat_source"] == "csv":
        say(True, "No live thermostat connection: import files below.")
    async with _http(request) as http:
        if _uses_ha(chosen):
            await _test_home_assistant(http, chosen, token, say)
        if chosen["power_source"] == "shelly":
            channels = {circuit: chosen[key] for circuit, key in factory.SHELLY_CHANNEL_KEYS.items()}
            try:
                watts = await shelly.ShellyClient(http, chosen["shelly_host"]).read(channels)
                for circuit, channel in channels.items():
                    if channel:
                        value = watts.get(circuit)
                        say(value is not None, f"{_LABELS[circuit]} power (Shelly channel {channel}): "
                            + ("the Shelly has no such channel." if value is None else f"{value:.0f} W."))
            except shelly.ShellyError as exc:
                say(False, f"Shelly: {exc}.")
    return {"ok": all(line["ok"] for line in lines), "lines": lines}


@router.post("/api/setup/save")
def save_setup(request: Request, payload: dict = Body(...)):
    with db_session(request) as conn:
        chosen, typed = _choice(conn, payload)
        _check_complete(chosen)
        if _uses_ha(chosen):
            _token(conn, chosen["ha_url"], typed)   # refuse before anything is stored
            if typed:
                ha.save_token(typed, chosen["ha_url"])
        for key, value in chosen.items():
            config.set_setting(conn, key, value)
        return _view(request, conn)


@router.post("/api/setup/import-csv")
def import_csv(request: Request, file: UploadFile, preset: str = Form("auto"), celsius: bool = Form(False),
               mapping: str = Form(""), date_order: str = Form("auto"), replace: bool = Form(False)):
    data = file.file.read(csv_import.MAX_BYTES + 1)
    if len(data) > csv_import.MAX_BYTES:
        raise HTTPException(413, f"the file is larger than {csv_import.MAX_BYTES // (1024 * 1024)} MB")
    with db_session(request) as conn:
        try:
            result = csv_import.import_text(conn, csv_import.decode(data), preset=preset, celsius=celsius,
                                            mapping=csv_import.parse_mapping(mapping), date_order=date_order,
                                            replace=replace)
        except csv_import.CsvError as exc:
            raise HTTPException(422, str(exc)) from None
        message = csv_import.describe(result)
        if result["changed_from"] is not None:
            csv_import.refresh_after_import(conn, result["changed_from"])
        if result["added"]:
            tz = get_tz(conn)
            first, last = (datetime.fromtimestamp(result[k], tz).date().isoformat() for k in ("first_ts", "last_ts"))
            message += (f" Days {first} to {last}. Analyses take them in at the next nightly run; outdoor weather for "
                        f"older days needs: python -m hvac weather backfill {first} {last}")
    return result | {"message": message}


@router.get("/setup", include_in_schema=False, name="page_setup")
def page_setup(request: Request):
    return render_page(request, "setup.html", "Setup")


register_router(router, ("/setup", "Setup"))
