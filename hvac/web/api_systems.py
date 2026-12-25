"""The Heat pumps page: the list of heat pumps, their thermostats, and the whole-home figures."""
from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd
from fastapi import APIRouter, Body, Form, HTTPException, Request, UploadFile

from hvac import config, systems
from hvac.analysis import changepoint
from hvac.analysis.frames import load_days
from hvac.sources import csv_import, factory
from hvac.web.app import get_tz, main_session, now_utc, register_router, render_page

router = APIRouter()

_FIELDS = ("name", "source", "entities", "device_mac", "power_entity", "units", "tons", "backup")


def _fit_view(fit, why: str | None = None, key: str = "heat_loss") -> dict:
    """A heating (``heat_loss``) or cooling (``heat_gain``) fit as the page wants it."""
    if fit is None or fit.refusal:
        return {key: None, "balance_point": None, "grade": None, "why": why or (fit.refusal if fit else None)}
    return {key: fit.values.get(key + "_index"), "balance_point": fit.values.get("balance_point"),
            "grade": fit.grade, "why": None}


@router.get("/api/systems")
def list_systems(request: Request):
    now = now_utc(request)
    with main_session(request) as main:
        home = systems.home(main, now)
        unseen = config.get_setting(main, "unseen_heat")
        tz = get_tz(main)
        week_start = pd.Timestamp((now - timedelta(days=7)).tz_convert(tz).date())
        now_limit = int(now.timestamp()) + 300
        out = []
        for s in systems.all_systems(main):
            own_conn = None if s["id"] == 1 else systems.open_system(main, s["id"])
            conn = main if own_conn is None else own_conn
            try:
                days = load_days(conn, now - timedelta(days=60), now)
                week = days[days.index >= week_start] if not days.empty else days
                run = week["runtime_heat_min"].sum() + week["runtime_cool_min"].sum() if "runtime_heat_min" in week else None
                heard = conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?",
                                     (now_limit,)).fetchone()[0]
            finally:
                if own_conn is not None:
                    own_conn.close()
            no_days = "No full day of readings yet." if days.empty else None
            waiting = no_days
            if unseen:
                waiting = f"Off while there is a heat source the app cannot see ({unseen})."
            cooled = "runtime_cool_min" in days and days["runtime_cool_min"].sum() > 0
            out.append(s | {
                "cool_fit": _fit_view(None if no_days else changepoint.fit_cooling(days), no_days, "heat_gain") if cooled else None,
                "run_hours_week": None if run is None or week.empty else round(float(run) / 60, 1),
                "last_heard": None if heard is None else heard * 1000,
                "share": home["shares"].get(s["id"]),
                "fit": _fit_view(None if waiting else changepoint.fit_heating(days), waiting),
            })
        try:   # written by the collector when it reads the account's device list
            thermostats = json.loads(config.get_setting(main, "mrcool_devices") or "[]")
        except ValueError:
            thermostats = []
        return {"systems": out, "unseen_heat": unseen, "thermostats": thermostats,
                "home": _fit_view(home["heat"], home["why"]) | {"basis": home["basis"],
                                                                  "equal_weights": home["equal_weights"]},
                "home_cooling": _fit_view(home["cool"], home["cool_why"], "heat_gain") | {"basis": home["basis"]}
                if home["cooled"] else None}


def _values(payload: dict) -> dict:
    return {k: payload[k] for k in _FIELDS if k in payload}


@router.post("/api/systems/add")
def add_system(request: Request, payload: dict = Body(...)):
    with main_session(request) as main:
        values = _values(payload)
        try:
            return systems.add(main, values.pop("name", ""), values.pop("source", ""), **values)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


def _id(payload: dict) -> int:
    value = payload.get("id")
    if not isinstance(value, int) or isinstance(value, bool):
        raise HTTPException(422, "id must be a number")
    return value


@router.post("/api/systems/update")
def update_system(request: Request, payload: dict = Body(...)):
    with main_session(request) as main:
        system_id = _id(payload)
        old = systems.get(main, system_id)
        if old is None:
            raise HTTPException(404, "no such heat pump")
        values = {"name": old["name"], "units": old["units"], "tons": old["tons"], "backup": old["backup"]} | _values(payload)
        try:
            return systems.update(main, system_id, **values)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.post("/api/systems/remove")
def remove_system(request: Request, payload: dict = Body(...)):
    with main_session(request) as main:
        try:
            systems.remove(main, _id(payload))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    return {"ok": True}


@router.post("/api/systems/unseen")
def set_unseen(request: Request, payload: dict = Body(...)):
    with main_session(request) as main:
        try:
            systems.set_unseen(main, payload.get("text"))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    return {"ok": True}


@router.post("/api/systems/{system_id}/import")
def import_readings(system_id: int, request: Request, file: UploadFile, preset: str = Form("auto"),
                    celsius: bool = Form(False), mapping: str = Form(""), date_order: str = Form("auto"),
                    replace: bool = Form(False)):
    data = file.file.read(csv_import.MAX_BYTES + 1)
    if len(data) > csv_import.MAX_BYTES:
        raise HTTPException(413, f"the file is larger than {csv_import.MAX_BYTES // (1024 * 1024)} MB")
    with main_session(request) as main:
        if systems.get(main, system_id) is None:
            raise HTTPException(404, "no such heat pump")
        conn = systems.open_system(main, system_id)
    try:
        try:
            result = csv_import.import_text(conn, csv_import.decode(data), preset=preset, celsius=celsius,
                                            mapping=csv_import.parse_mapping(mapping), date_order=date_order,
                                            replace=replace)
        except csv_import.CsvError as exc:
            raise HTTPException(422, str(exc)) from None
        if result["changed_from"] is not None:
            csv_import.refresh_after_import(conn, result["changed_from"])
    finally:
        conn.close()
    return result | {"message": csv_import.describe(result)}


@router.post("/api/systems/{system_id}/remove-imported")
def remove_imported(system_id: int, request: Request, payload: dict = Body(...)):
    """Take back everything imported from files into one heat pump (1: the home's). Live readings stay."""
    if payload.get("confirm") is not True:
        raise HTTPException(422, 'send {"confirm": true} to remove every imported reading')
    with main_session(request) as main:
        if systems.get(main, system_id) is None:
            raise HTTPException(404, "no such heat pump")
        conn = systems.open_system(main, system_id)
    try:
        return csv_import.remove_imported(conn)
    finally:
        conn.close()


@router.get("/systems", include_in_schema=False, name="page_systems")
def page_systems(request: Request):
    return render_page(request, "systems.html", "Heat pumps")


register_router(router, ("/systems", "Heat pumps"))
