"""Equipment page: is the heat pump delivering as much as it used to?

``GET /api/equipment`` shapes the latest stored ``equipment`` result (or the reason it has none) for the page: the
capacity index per thermal-model window, the weekly recovery index, trend alarms, cycle health, defrost clues and the
filter-change / maintenance markers, and under ``cooling`` the same capacity, recovery and cycle figures for the summer
(its alarms and refusals are in the shared lists, named ``cool_*``). Advice only: nothing here talks to the thermostat.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac.analysis import engine, equipment
from hvac.analysis.frames import as_utc_ts
from hvac.web.app import db_session, epoch_ms, get_tz, register_router, render_page, render_result

router = APIRouter()


def _capacity(rows: list[dict]) -> list[dict]:
    return [{**{k: v for k, v in row.items() if k not in ("t", "window_start")},
             "t": epoch_ms(as_utc_ts(row["t"])), "window_start": epoch_ms(as_utc_ts(row["window_start"]))}
            for row in rows]


def build_equipment(conn: sqlite3.Connection) -> dict:
    result = engine.latest(conn, equipment.KIND)
    d = result.details if result is not None and result.ok else {}
    cooling = d.get("cooling") or {}
    return {
        "tz": get_tz(conn).key,
        "result": render_result(result),
        "capacity": _capacity(d.get("capacity", [])),
        "recovery": d.get("recovery", []),
        "alarms": d.get("alarms", []),
        "markers": d.get("markers", []),
        "cycle_health": d.get("cycle_health"),
        "defrost": d.get("defrost"),
        "refusals": d.get("refusals", {}),
        "cooling": {
            "capacity": _capacity(cooling.get("capacity", [])),
            "recovery": cooling.get("recovery", []),
            "cycle_health": cooling.get("cycle_health"),
        },
        "series_labels": equipment.SERIES_LABEL,
        "note": d.get("note"),
    }


@router.get("/api/equipment")
def api_equipment(request: Request):
    with db_session(request) as conn:
        return build_equipment(conn)


@router.get("/equipment", include_in_schema=False, name="page_equipment")
def page_equipment(request: Request):
    return render_page(request, "equipment.html", "Equipment")


register_router(router, ("/equipment", "Equipment"))
