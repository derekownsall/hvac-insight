"""Thermostat Manual Control, Physics-Driven Thermal Autopilot API & SSE Live Event Stream.

Endpoints (all home-scoped, CSRF/Origin & auth middleware protected):
- ``GET /api/control``: live thermostat state, presets, autopilot config, current physics decision, and recent log.
- ``POST /api/control/set``: send a manual setpoint/mode/preset change (strict 422 validation, hard safety clamps & demo guard).
- ``POST /api/control/autopilot``: switch autopilot mode (``off`` | ``dry_run`` | ``live``) or update comfort targets / clear manual override.
- ``POST /api/control/apply``: immediately apply Autopilot's current recommended target (even while in ``dry_run``).
- ``GET /api/events``: Server-Sent Events (SSE) stream of lightweight thermostat & autopilot state updates.
"""
from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import time
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from hvac import config
from hvac.analysis import autopilot
from hvac.analysis.direction import AUTO, effective_mode_name
from hvac.analysis.stats import _clean
from hvac.cloud import control
from hvac.web.api_core import _ShortConn
from hvac.web.app import connection_factory, now_utc, register_router

router = APIRouter()

_SSE_POLL_S = 3.0
_SSE_KEEPALIVE_S = 25.0
_SSE_MAX_LIFETIME_S = 30 * 60.0
_SSE_MAX_CLIENTS = 16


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


def _parse_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise HTTPException(422, f"{name} must be a number between {lo:g} and {hi:g}")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise HTTPException(422, f"{name} must be a number between {lo:g} and {hi:g}") from None
    if not math.isfinite(num) or not (lo <= num <= hi):
        raise HTTPException(422, f"{name} must be a finite number between {lo:g} and {hi:g}")
    return num


def _parse_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        raise HTTPException(422, f"{name} must be a whole number between {lo} and {hi}")
    if isinstance(value, int):
        num = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise HTTPException(422, f"{name} must be a whole number between {lo} and {hi}")
        num = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or not (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            raise HTTPException(422, f"{name} must be a whole number between {lo} and {hi}")
        num = int(text)
    else:
        raise HTTPException(422, f"{name} must be a whole number between {lo} and {hi}")
    if not (lo <= num <= hi):
        raise HTTPException(422, f"{name} must be a whole number between {lo} and {hi}")
    return num


def _parse_bool(value: Any, name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise HTTPException(422, f"{name} must be true or false")
    return value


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


def _load_control(factory, now_dt) -> dict[str, Any]:
    conn = factory()
    try:
        return build_control(conn, now_dt)
    finally:
        conn.close()


@router.get("/api/control")
async def get_control(request: Request):
    now_dt = now_utc(request).to_pydatetime()
    factory = connection_factory(request)
    return await asyncio.to_thread(_load_control, factory, now_dt)


@router.post("/api/control/set")
async def post_control_set(request: Request, payload: dict = Body(...)):
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Thermostat control is disabled in demo mode."}
    if not isinstance(payload, dict):
        raise HTTPException(422, "expected a JSON object")

    raw_mode = payload.get("mode")
    mode: str | None = None
    if raw_mode is not None:
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in control.MODE_NAME_TO_CODE:
            raise HTTPException(422, "mode must be off, heat, cool, or auto")
        mode = raw_mode.strip().lower()

    raw_heat = payload.get("heat_sp")
    heat_sp = _parse_float(raw_heat, "heat_sp", control.HEAT_MIN_F, control.HEAT_MAX_F) if raw_heat is not None else None

    raw_cool = payload.get("cool_sp")
    cool_sp = _parse_float(raw_cool, "cool_sp", control.COOL_MIN_F, control.COOL_MAX_F) if raw_cool is not None else None

    if mode == "auto" and heat_sp is not None and cool_sp is not None and cool_sp < heat_sp + control.MIN_AUTO_DELTA_F:
        raise HTTPException(422, f"cool_sp must be at least {control.MIN_AUTO_DELTA_F:g} °F above heat_sp in auto mode")

    raw_preset = payload.get("preset_id")
    preset_id = _parse_int(raw_preset, "preset_id", 0, 999) if raw_preset is not None else None

    dry_run = _parse_bool(payload.get("dry_run"), "dry_run", default=False)
    force_off = _parse_bool(payload.get("force_off"), "force_off", default=False)

    raw_reason = payload.get("reason")
    if raw_reason is not None and not isinstance(raw_reason, str):
        raise HTTPException(422, "reason must be text")
    reason = (raw_reason or "Manual dashboard adjustment").strip()[:200]

    ctx = request.app.state.ctx
    http = ctx.http if ctx is not None else None
    collector = ctx.collector if ctx is not None else None
    factory = connection_factory(request)

    res = await control.send_thermostat_command(
        _ShortConn(factory), http,
        mode=mode,
        heat_sp=heat_sp,
        cool_sp=cool_sp,
        preset_id=preset_id,
        source="manual",
        reason=reason,
        dry_run=dry_run,
        force_off=force_off,
        collector=collector,
    )
    state = await asyncio.to_thread(_load_control, factory, now_utc(request).to_pydatetime())
    return {
        "ok": res.ok,
        "ack": res.ack,
        "dry_run": res.dry_run,
        "message": res.message,
        "state": state,
    }


@router.post("/api/control/autopilot")
async def post_control_autopilot(request: Request, payload: dict = Body(...)):
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Autopilot settings are disabled in demo mode."}
    if not isinstance(payload, dict):
        raise HTTPException(422, "expected a JSON object")

    updates: dict[str, str] = {}
    incoming_floats: dict[str, float] = {}

    if "mode" in payload:
        raw_m = payload["mode"]
        if not isinstance(raw_m, str):
            raise HTTPException(422, "mode must be off, dry_run, or live")
        m = raw_m.strip().lower()
        if m not in ("off", "dry_run", "live"):
            raise HTTPException(422, "mode must be off, dry_run, or live")
        updates["autopilot_mode"] = m

    clear_override = _parse_bool(payload.get("clear_override"), "clear_override", default=False)

    float_ranges = {
        "home_heat": ("autopilot_home_heat", control.HEAT_MIN_F, control.HEAT_MAX_F),
        "sleep_heat": ("autopilot_sleep_heat", control.HEAT_MIN_F, control.HEAT_MAX_F),
        "home_cool": ("autopilot_home_cool", control.COOL_MIN_F, control.COOL_MAX_F),
        "sleep_cool": ("autopilot_sleep_cool", control.COOL_MIN_F, control.COOL_MAX_F),
        "override_hours": ("autopilot_override_hours", 0.5, 24.0),
        "max_boost_f": ("autopilot_max_boost_f", 0.0, 3.0),
    }
    for k, (sk, lo, hi) in float_ranges.items():
        if k in payload and payload[k] is not None:
            val = _parse_float(payload[k], k, lo, hi)
            incoming_floats[k] = val
            updates[sk] = f"{val:g}"

    int_ranges = {
        "sleep_start": ("autopilot_sleep_start", 0, 23),
        "sleep_end": ("autopilot_sleep_end", 0, 23),
    }
    for k, (sk, lo, hi) in int_ranges.items():
        if k in payload and payload[k] is not None:
            val_i = _parse_int(payload[k], k, lo, hi)
            updates[sk] = str(val_i)

    now_ts = int(now_utc(request).timestamp())
    now_dt = now_utc(request).to_pydatetime()
    factory = connection_factory(request)

    def _apply_updates() -> dict[str, Any]:
        conn = factory()
        try:
            eff_home_heat = incoming_floats.get("home_heat", _f_setting(conn, "autopilot_home_heat", 68.0))
            eff_home_cool = incoming_floats.get("home_cool", _f_setting(conn, "autopilot_home_cool", 73.0))
            eff_sleep_heat = incoming_floats.get("sleep_heat", _f_setting(conn, "autopilot_sleep_heat", 66.0))
            eff_sleep_cool = incoming_floats.get("sleep_cool", _f_setting(conn, "autopilot_sleep_cool", 72.0))
            if eff_home_cool < eff_home_heat + control.MIN_AUTO_DELTA_F:
                raise HTTPException(
                    422, f"home_cool must be at least {control.MIN_AUTO_DELTA_F:g} °F above home_heat"
                )
            if eff_sleep_cool < eff_sleep_heat + control.MIN_AUTO_DELTA_F:
                raise HTTPException(
                    422, f"sleep_cool must be at least {control.MIN_AUTO_DELTA_F:g} °F above sleep_heat"
                )
            if clear_override:
                config.set_setting(conn, "autopilot_override_until", "")
                config.set_setting(conn, "autopilot_override_cleared_at", str(now_ts))
            for sk, sv in updates.items():
                config.set_setting(conn, sk, sv)
            return build_control(conn, now_dt)
        finally:
            conn.close()

    state = await asyncio.to_thread(_apply_updates)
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
    factory = connection_factory(request)

    def _decide():
        conn = factory()
        try:
            return autopilot.decide(conn, now_dt, persist=False)
        finally:
            conn.close()

    d = await asyncio.to_thread(_decide)
    if d.action != "adjust":
        return {"ok": False, "message": d.headline or "Nothing to apply right now."}
    res = await control.send_thermostat_command(
        _ShortConn(factory), http,
        mode=d.target_mode,
        heat_sp=d.target_heat_sp,
        cool_sp=d.target_cool_sp,
        source="autopilot_apply",
        reason=d.headline,
        dry_run=False,
        collector=collector,
    )
    state = await asyncio.to_thread(_load_control, factory, now_dt)
    return {"ok": res.ok, "ack": res.ack, "message": res.message, "state": state}


# ---- /api/events (Server-Sent Events live stream) -----------------------------------------------------
def _event_snapshot(factory, now_s: int) -> tuple[tuple, dict[str, Any]]:
    """Lightweight poll of latest thermostat sample, control log, and autopilot state."""
    conn = factory()
    try:
        row = conn.execute(
            "SELECT rowid, ts, indoor_temp, indoor_rh, mode, action_source, heat_sp, cool_sp, "
            "equipment_status, stage, fan_running, aux_power, preset_id, hold_active, status_changed_ts "
            "FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
            (now_s + 300,),
        ).fetchone()
        log_row = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(id), 0), COALESCE(MAX(ts), 0) FROM control_log"
        ).fetchone()
        ap_mode = (config.get_setting(conn, "autopilot_mode") or "dry_run").strip().lower()
        ctrl_en = config.get_setting(conn, "control_enabled") == "1"
        ovr_raw = (config.get_setting(conn, "autopilot_override_until") or "").strip()
        ovr_ts = int(ovr_raw) if ovr_raw.isdigit() else None
    finally:
        conn.close()

    sample_sig = None if row is None else tuple(row)
    log_sig = tuple(log_row) if log_row is not None else (0, 0, 0)
    ap_sig = (ap_mode, ctrl_en, ovr_ts)
    sig = (sample_sig, log_sig, ap_sig)

    sample_out = None
    if row is not None:
        eff_mode = effective_mode_name(row["mode"], row["action_source"])
        sample_out = {
            "ts": int(row["ts"]) * 1000,
            "indoor_temp": row["indoor_temp"],
            "indoor_rh": row["indoor_rh"],
            "mode_name": eff_mode,
            "auto": row["mode"] == AUTO,
            "heat_sp": row["heat_sp"],
            "cool_sp": row["cool_sp"],
            "running": None if row["equipment_status"] is None else bool(row["equipment_status"] >= 1),
            "stage": row["stage"],
            "fan_running": None if row["fan_running"] is None else bool(row["fan_running"]),
            "aux_power": None if row["aux_power"] is None else bool(row["aux_power"]),
            "preset_id": row["preset_id"],
            "hold_active": None if row["hold_active"] is None else bool(row["hold_active"]),
            "status_changed_ts": None if row["status_changed_ts"] is None else int(row["status_changed_ts"]) * 1000,
        }
    payload = _clean({
        "ts": now_s * 1000,
        "sample": sample_out,
        "autopilot_mode": ap_mode,
        "control_enabled": ctrl_en,
        "override_until": ovr_ts * 1000 if ovr_ts else None,
        "control_log_count": int(log_sig[0]),
        "control_log_id": int(log_sig[1]) or None,
        "control_log_ts": int(log_sig[2]) * 1000 if log_sig[2] else None,
    })
    return sig, payload


@router.get("/api/events")
async def api_events(request: Request, once: int = 0):
    """Server-Sent Events stream for live thermostat & autopilot updates (disabled cleanly in demo mode)."""
    if getattr(request.app.state, "demo", False):
        return Response(status_code=204)

    active = int(getattr(request.app.state, "sse_clients", 0))
    if active >= _SSE_MAX_CLIENTS:
        raise HTTPException(503, "too many live event streams open")

    factory = connection_factory(request)
    ctx = request.app.state.ctx
    stop_ev = getattr(ctx, "stop", None) if ctx is not None else None
    request.app.state.sse_clients = active + 1

    async def _stream():
        last_sig = None
        seq = 0
        started = time.monotonic()
        last_sent = started
        try:
            while True:
                if stop_ev is not None and stop_ev.is_set():
                    break
                if await request.is_disconnected():
                    break
                now_s = int(now_utc(request).timestamp())
                sig, payload = await asyncio.to_thread(_event_snapshot, factory, now_s)
                now_mono = time.monotonic()
                if sig != last_sig:
                    last_sig = sig
                    seq += 1
                    last_sent = now_mono
                    data = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
                    yield f"id: {seq}\ndata: {data}\n\n"
                elif now_mono - last_sent >= _SSE_KEEPALIVE_S:
                    last_sent = now_mono
                    yield ": keepalive\n\n"
                if once or (now_mono - started) >= _SSE_MAX_LIFETIME_S:
                    break
                if stop_ev is not None:
                    try:
                        await asyncio.wait_for(stop_ev.wait(), timeout=_SSE_POLL_S)
                        break
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(_SSE_POLL_S)
        except asyncio.CancelledError:
            return
        finally:
            request.app.state.sse_clients = max(0, int(getattr(request.app.state, "sse_clients", 1)) - 1)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


register_router(router)
