"""Thermostat Manual Control & Physics-Driven Thermal Autopilot API.

Endpoints (all home-scoped, CSRF/Origin & auth middleware protected):
- ``GET /api/control``: live thermostat state, presets, autopilot config, current physics decision, and recent log.
- ``POST /api/control/set``: send a manual setpoint/mode/preset change (respects hard safety clamps & demo guard).
- ``POST /api/control/autopilot``: switch autopilot mode (``off`` | ``dry_run`` | ``live``) or update comfort targets / clear manual override.
- ``POST /api/control/apply``: immediately apply Autopilot's current recommended target (even while in ``dry_run``).
"""
from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request

from hvac import config
from hvac.analysis import autopilot
from hvac.cloud import control
from hvac.web.app import db_session, now_utc, register_router

router = APIRouter()


def _recent_log(conn: sqlite3.Connection, limit: int = 12) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, ts, source, mode, heat_sp, cool_sp, preset_id, reason, dry_run, status, error "
        "FROM control_log ORDER BY ts DESC, id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [
        {
            "id": r["id"],
            "ts": int(r["ts"]) * 1000,
            "source": r["source"],
            "mode": r["mode"],
            "heat_sp": r["heat_sp"],
            "cool_sp": r["cool_sp"],
            "preset_id": r["preset_id"],
            "reason": r["reason"] or "",
            "dry_run": bool(r["dry_run"]),
            "status": r["status"],
            "error": r["error"],
        }
        for r in rows
    ]


def _f_setting(conn: sqlite3.Connection, key: str, default: float) -> float:
    val = config.get_float(conn, key)
    return float(val) if val is not None else default


def build_control(conn: sqlite3.Connection, now_dt) -> dict[str, Any]:
    dev = control._latest_device_context(conn)
    decision = autopilot.decide(conn, now_dt, persist=False)
    return {
        "enabled": config.get_setting(conn, "control_enabled") == "1",
        "device_ready": bool(dev["mac_address"]),
        "device_type": dev["device_type"],
        "presets": dev["presets"],
        "limits": {
            "heat_min": control.HEAT_MIN_F,
            "heat_max": control.HEAT_MAX_F,
            "cool_min": control.COOL_MIN_F,
            "cool_max": control.COOL_MAX_F,
            "min_auto_delta": control.MIN_AUTO_DELTA_F,
        },
        "autopilot": {
            "mode": (config.get_setting(conn, "autopilot_mode") or "dry_run").strip().lower(),
            "home_heat": _f_setting(conn, "autopilot_home_heat", 68.0),
            "sleep_heat": _f_setting(conn, "autopilot_sleep_heat", 66.0),
            "home_cool": _f_setting(conn, "autopilot_home_cool", 73.0),
            "sleep_cool": _f_setting(conn, "autopilot_sleep_cool", 72.0),
            "sleep_start": int(_f_setting(conn, "autopilot_sleep_start", 22)),
            "sleep_end": int(_f_setting(conn, "autopilot_sleep_end", 6)),
            "override_hours": _f_setting(conn, "autopilot_override_hours", 3.0),
            "max_boost_f": _f_setting(conn, "autopilot_max_boost_f", 2.0),
        },
        "decision": decision.to_dict(),
        "log": _recent_log(conn),
    }


@router.get("/api/control")
def get_control(request: Request):
    with db_session(request) as conn:
        return build_control(conn, now_utc(request).to_pydatetime())


@router.post("/api/control/set")
async def post_control_set(request: Request, payload: dict = Body(...)):
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Thermostat control is disabled in demo mode."}
    ctx = request.app.state.ctx
    http = ctx.http if ctx is not None else None
    collector = ctx.collector if ctx is not None else None
    mode = payload.get("mode")
    heat_sp = payload.get("heat_sp")
    cool_sp = payload.get("cool_sp")
    preset_id = payload.get("preset_id")
    dry_run = bool(payload.get("dry_run", False))
    force_off = bool(payload.get("force_off", False))
    reason = str(payload.get("reason") or "Manual dashboard adjustment")[:200]
    with db_session(request) as conn:
        res = await control.send_thermostat_command(
            conn, http,
            mode=mode,
            heat_sp=float(heat_sp) if heat_sp is not None else None,
            cool_sp=float(cool_sp) if cool_sp is not None else None,
            preset_id=int(preset_id) if preset_id is not None else None,
            source="manual",
            reason=reason,
            dry_run=dry_run,
            force_off=force_off,
            collector=collector,
        )
        state = build_control(conn, now_utc(request).to_pydatetime())
    return {
        "ok": res.ok,
        "ack": res.ack,
        "dry_run": res.dry_run,
        "message": res.message,
        "state": state,
    }


@router.post("/api/control/autopilot")
def post_control_autopilot(request: Request, payload: dict = Body(...)):
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Autopilot settings are disabled in demo mode."}
    with db_session(request) as conn:
        if "mode" in payload:
            m = str(payload["mode"]).strip().lower()
            if m not in ("off", "dry_run", "live"):
                raise HTTPException(422, "mode must be off, dry_run, or live")
            config.set_setting(conn, "autopilot_mode", m)
        if payload.get("clear_override"):
            config.set_setting(conn, "autopilot_override_until", "")
            config.set_setting(conn, "autopilot_override_cleared_at", str(int(now_utc(request).timestamp())))
        ranges = {
            "home_heat": ("autopilot_home_heat", control.HEAT_MIN_F, control.HEAT_MAX_F),
            "sleep_heat": ("autopilot_sleep_heat", control.HEAT_MIN_F, control.HEAT_MAX_F),
            "home_cool": ("autopilot_home_cool", control.COOL_MIN_F, control.COOL_MAX_F),
            "sleep_cool": ("autopilot_sleep_cool", control.COOL_MIN_F, control.COOL_MAX_F),
            "sleep_start": ("autopilot_sleep_start", 0, 23),
            "sleep_end": ("autopilot_sleep_end", 0, 23),
            "override_hours": ("autopilot_override_hours", 0.5, 24.0),
            "max_boost_f": ("autopilot_max_boost_f", 0.0, 3.0),
        }
        for k, (sk, lo, hi) in ranges.items():
            if k in payload and payload[k] is not None:
                try:
                    val = float(payload[k])
                except (TypeError, ValueError):
                    raise HTTPException(422, f"{k} must be a number") from None
                if not (lo <= val <= hi):
                    raise HTTPException(422, f"{k} must be between {lo:g} and {hi:g}")
                config.set_setting(conn, sk, f"{val:g}")
        state = build_control(conn, now_utc(request).to_pydatetime())
    return {"ok": True, "state": state}


@router.post("/api/control/apply")
async def post_control_apply(request: Request):
    """Apply Autopilot's current physics recommendation immediately (live send)."""
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Thermostat control is disabled in demo mode."}
    ctx = request.app.state.ctx
    http = ctx.http if ctx is not None else None
    collector = ctx.collector if ctx is not None else None
    now_dt = now_utc(request).to_pydatetime()
    with db_session(request) as conn:
        d = autopilot.decide(conn, now_dt, persist=False)
        if d.action != "adjust":
            return {"ok": False, "message": d.headline or "Nothing to apply right now."}
        res = await control.send_thermostat_command(
            conn, http,
            mode=d.target_mode,
            heat_sp=d.target_heat_sp,
            cool_sp=d.target_cool_sp,
            source="autopilot_apply",
            reason=d.headline,
            dry_run=False,
            collector=collector,
        )
        state = build_control(conn, now_dt)
    return {"ok": res.ok, "ack": res.ack, "message": res.message, "state": state}


register_router(router)
