"""Equipment page: is the heat pump delivering as much as it used to?

``GET /api/equipment`` shapes the latest stored ``equipment`` result (or the reason it has none) for the page: the
capacity index per thermal-model window, the weekly recovery index, trend alarms, cycle health, defrost clues and the
filter-change / maintenance markers, and under ``cooling`` the same capacity, recovery and cycle figures for the summer
(its alarms and refusals are in the shared lists, named ``cool_*``). Advice only: nothing here talks to the thermostat.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Request

from hvac import alerts, config
from hvac.analysis import engine, equipment
from hvac.analysis.frames import as_utc_ts
from hvac.web.app import db_session, epoch_ms, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()


def _parse_nested_json(val):
    if isinstance(val, str):
        try:
            return json.loads(val)
        except ValueError:
            return val
    return val


def _thermostat_diagnostics(conn: sqlite3.Connection, cycle_health: dict | None) -> dict | None:
    """Parse ``setting.last_config_json`` (SmartHVAC/MRCOOL) into readable diagnostics + tuning tips.
    Returns None cleanly when absent (e.g. Home Assistant / CSV-only setups)."""
    raw = config.get_setting(conn, "last_config_json")
    if not raw:
        return None
    try:
        top = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(top, dict) or not top:
        return None
    thresh = _parse_nested_json(top.get("thresholdSettings"))
    adv = thresh.get("advancedThresholdSettings") if isinstance(thresh, dict) else None
    equip = _parse_nested_json(top.get("equipmentSettings"))
    presets_raw = _parse_nested_json(top.get("presets"))

    items: list[dict] = []
    tips: list[str] = []
    if isinstance(adv, dict):
        mapping = [
            ("heatTemperatureDifference", "Heat differential", "°F"),
            ("coolTemperatureDifference", "Cool differential", "°F"),
            ("compressorMinimumOnTime", "Min compressor on-time", "min"),
            ("compressorMinimumCycleOffTime", "Min compressor off-time", "min"),
            ("heatFanDissipationTime", "Heat fan coast", "min"),
            ("coolFanDissipationTime", "Cool fan coast", "min"),
            ("compressorMinimumOutdoorTemperature", "Compressor low-temp lockout", "°F"),
            ("auxMaximumOutdoorTemperature", "Aux heat high-temp lockout", "°F"),
        ]
        for k, label, unit in mapping:
            if k in adv and adv[k] is not None:
                items.append({"key": k, "label": label, "value": f"{adv[k]} {unit}"})
        try:
            hd = float(adv.get("heatTemperatureDifference"))
        except (TypeError, ValueError):
            hd = None
        try:
            moff = float(adv.get("compressorMinimumCycleOffTime"))
        except (TypeError, ValueError):
            moff = None
        share_short = (cycle_health or {}).get("share_under_10min")
        short_off = (cycle_health or {}).get("short_off_count")
        if hd is not None and hd <= 0 and share_short is not None and float(share_short) >= 0.25:
            tips.append(
                f"Heat temperature differential is set to 0 °F while {float(share_short)*100:.0f}% of heating cycles are under 10 min. "
                "Raising the heat differential to 1 °F typically cuts short cycling and reduces compressor wear."
            )
        if moff is not None and moff <= 2 and short_off is not None and int(short_off) >= 10:
            tips.append(
                f"Minimum compressor off-time is only {int(moff)} min ({int(short_off)} off-times under 5 min recorded). "
                "Raising compressor minimum off-time to 5 min protects the compressor against rapid restarts."
            )

    if isinstance(equip, dict):
        if "heatPumpStages" in equip:
            items.append({"key": "heatPumpStages", "label": "Heat pump stages", "value": str(equip["heatPumpStages"])})
        if "auxHeatStages" in equip:
            items.append({"key": "auxHeatStages", "label": "Aux heat stages", "value": str(equip["auxHeatStages"])})

    for k, label, unit in (("tempCalibrationOffset", "Temp calibration offset", "°F"),
                           ("humCalibrationOffset", "Humidity calibration offset", "%")):
        if k in top:
            v = _parse_nested_json(top[k])
            if v not in (None, ""):
                items.append({"key": k, "label": label, "value": f"{v} {unit}"})

    presets: list[dict] = []
    if isinstance(presets_raw, list):
        for p in presets_raw:
            if isinstance(p, dict) and p.get("title"):
                presets.append({
                    "name": str(p["title"]),
                    "heat_sp": p.get("heatSetPoint"),
                    "cool_sp": p.get("coolSetPoint"),
                })

    if not items and not presets:
        return None
    return {"items": items, "presets": presets, "tips": tips}


def _capacity(rows: list[dict]) -> list[dict]:
    return [{**{k: v for k, v in row.items() if k not in ("t", "window_start")},
             "t": epoch_ms(as_utc_ts(row["t"])), "window_start": epoch_ms(as_utc_ts(row["window_start"]))}
            for row in rows]


def build_equipment(conn: sqlite3.Connection, now: datetime | None = None) -> dict:
    result = engine.latest(conn, equipment.KIND)
    d = result.details if result is not None and result.ok else {}
    cooling = d.get("cooling") or {}
    now_dt = now or datetime.now(timezone.utc)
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
        "filter_status": alerts.filter_status(conn, now_dt),
        "thermostat_config": _thermostat_diagnostics(conn, d.get("cycle_health")),
        "series_labels": equipment.SERIES_LABEL,
        "note": d.get("note"),
    }


@router.get("/api/equipment")
def api_equipment(request: Request):
    with db_session(request) as conn:
        return build_equipment(conn, now_utc(request).to_pydatetime())


@router.get("/equipment", include_in_schema=False, name="page_equipment")
def page_equipment(request: Request):
    return render_page(request, "equipment.html", "Equipment")


register_router(router, ("/equipment", "Equipment"))
