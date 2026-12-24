"""Thermostat write client for SmartHVAC / Cielo THERMOSTAT-ECO (MST04).

Builds the exact ``thermostatActions`` WebSocket JSON frame used by Cielo's web portal
(17-field ``action_string`` for THERMOSTAT-ECO / MST04, preserving all unchanged device
preferences from the latest ``StateUpdate`` + REST device record), enforces hard safety
clamps, sends over an authenticated ``CieloClient.ws_connect()`` session, and audits every
command (live or dry-run) into ``control_log``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import aiohttp

from hvac import config
from hvac.cloud.client import CieloClient, CloudError, redact

log = logging.getLogger(__name__)

# Hard physical safety bounds (never exceeded by Manual UI or Autopilot)
HEAT_MIN_F = 55.0
HEAT_MAX_F = 80.0
COOL_MIN_F = 62.0
COOL_MAX_F = 88.0
MIN_AUTO_DELTA_F = 2.0
FREEZE_OFF_GUARD_F = 40.0

MODE_NAME_TO_CODE = {"off": 0, "heat": 1, "cool": 2, "auto": 3}
MODE_CODE_TO_NAME = {v: k for k, v in MODE_NAME_TO_CODE.items()}
ACTION_TYPE_ID = {"preset": 1, "mode": 2, "temp": 3, "fanspeed": 4, "holdtype": 5}
APP_VERSION = "1.0.0"
ACK_TIMEOUT_S = 6.0


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    dry_run: bool
    mode: str
    heat_sp: float
    cool_sp: float
    preset_id: int
    message: str
    payload: dict[str, Any] | None = None
    ack: bool = False
    error: str | None = None


def _latest_device_context(conn: sqlite3.Connection) -> dict[str, Any]:
    """Read the latest full REST record + live StateUpdate so every unchanged field is preserved."""
    rec_row = conn.execute(
        "SELECT payload_json FROM raw_event WHERE source = 'record' "
        "AND payload_json NOT LIKE '%\"heartbeat\": true%' AND payload_json NOT LIKE '%\"heartbeat\":true%' "
        "ORDER BY id DESC LIMIT 1"
    ).fetchone()
    live_row = conn.execute(
        "SELECT payload_json FROM raw_event WHERE source = 'live' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    rec = json.loads(rec_row[0]) if rec_row else {}
    live = json.loads(live_row[0]) if live_row else {}
    act = live.get("action") if isinstance(live, dict) and isinstance(live.get("action"), dict) else {}
    ms = act.get("manual_settings") if isinstance(act.get("manual_settings"), dict) else {}

    def _f(val, default: float) -> float:
        try:
            x = float(val)
            return x if math.isfinite(x) else default
        except (TypeError, ValueError):
            return default

    def _i(val, default: int) -> int:
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return default

    mac = str(rec.get("macAddress") or live.get("mac_address") or config.get_setting(conn, "device_mac") or "").strip()
    user_id = str(rec.get("userId") or rec.get("ownerId") or "").strip()
    owner_id = str(rec.get("ownerId") or "").strip()
    fw_version = str(rec.get("fwVersion") or live.get("fw_version") or "1.0.1,1.0.1").strip()
    dtv = str(rec.get("deviceTypeVersion") or "MST04").strip()
    conn_src = _i(rec.get("connectionSource"), 1)
    device_type = str(rec.get("deviceType") or "THERMOSTAT-ECO").strip()

    # Presets from last_config_json or REST record
    presets: list[dict[str, Any]] = []
    raw_presets = rec.get("presets")
    if isinstance(raw_presets, str):
        try:
            raw_presets = json.loads(raw_presets)
        except ValueError:
            raw_presets = []
    if isinstance(raw_presets, list):
        for p in raw_presets:
            if isinstance(p, dict) and p.get("id") is not None:
                presets.append({
                    "id": _i(p.get("id"), 0),
                    "title": str(p.get("title") or f"Preset {p.get('id')}"),
                    "heat_sp": _f(p.get("heatSetPoint"), 68.0),
                    "cool_sp": _f(p.get("coolSetPoint"), 73.0),
                })

    return {
        "mac_address": mac,
        "user_id": user_id,
        "owner_id": owner_id,
        "fw_version": fw_version,
        "device_type_version": dtv,
        "device_type": device_type,
        "connection_source": conn_src,
        "mode_code": _i(act.get("mode"), 1),
        "preset_id": _i(act.get("active_preset_id"), 0),
        "heat_sp": _f(ms.get("heat_set_point"), 68.0),
        "cool_sp": _f(ms.get("cool_set_point"), 73.0),
        "auto_heat_sp": _f(ms.get("auto_heat_set_point"), 68.0),
        "auto_cool_sp": _f(ms.get("auto_cool_set_point"), 73.0),
        "fan": _i(act.get("fan"), 2),
        "custom_fan_duration": _i(act.get("custom_fan_duration"), 0),
        "fan_timer_duration": _i(act.get("fan_timer_duration"), 15),
        "hold_settings_active": _i(act.get("hold_settings_active"), 0),
        "hold_time_hours": _i(act.get("hold_time_hours"), 2),
        "equipment_status": _i(act.get("equipment_status"), 0),
        "presets": presets,
    }


def _latest_outdoor_f(conn: sqlite3.Connection) -> float | None:
    now_s = int(time.time())
    row = conn.execute(
        "SELECT temp FROM weather WHERE temp IS NOT NULL AND source <> 'forecast' AND ts <= ? ORDER BY ts DESC LIMIT 1",
        (now_s + 900,),
    ).fetchone()
    return float(row[0]) if row and row[0] is not None else None


def clamp_and_validate(
    mode: str,
    heat_sp: float,
    cool_sp: float,
    *,
    outdoor_f: float | None = None,
    force_off: bool = False,
) -> tuple[str, float, float]:
    """Enforce hard physical safety bounds on mode and setpoints."""
    m = str(mode).strip().lower()
    if m not in MODE_NAME_TO_CODE:
        raise ValueError(f"unsupported mode {mode!r}; choose off, heat, cool, or auto")
    if m == "off" and not force_off and outdoor_f is not None and outdoor_f < FREEZE_OFF_GUARD_F:
        raise ValueError(
            f"refusing to turn thermostat OFF while it is {outdoor_f:.0f} °F outside "
            f"(freeze guard < {FREEZE_OFF_GUARD_F:.0f} °F; pass force_off=true to override)"
        )
    h = round(min(HEAT_MAX_F, max(HEAT_MIN_F, float(heat_sp))), 0)
    c = round(min(COOL_MAX_F, max(COOL_MIN_F, float(cool_sp))), 0)
    if m == "auto" and c < h + MIN_AUTO_DELTA_F:
        c = min(COOL_MAX_F, h + MIN_AUTO_DELTA_F)
        if c < h + MIN_AUTO_DELTA_F:
            h = max(HEAT_MIN_F, c - MIN_AUTO_DELTA_F)
    return m, h, c


def build_thermostat_frame(
    dev: dict[str, Any],
    *,
    mode: str,
    heat_sp: float,
    cool_sp: float,
    preset_id: int = 0,
    action_type: str = "temp",
) -> dict[str, Any]:
    """Build the exact Cielo ``thermostatActions`` WebSocket JSON frame for THERMOSTAT-ECO (MST04)."""
    mode_code = MODE_NAME_TO_CODE[mode]
    at_id = ACTION_TYPE_ID.get(action_type, ACTION_TYPE_ID["temp"])
    # In Auto mode, autoHeatSetPoint/autoCoolSetPoint carry the active pair while manual heat/cool stay untouched;
    # in Heat/Cool/Off modes, manual heat/cool carry the pair while autoHeat/autoCool stay untouched.
    if mode == "auto":
        hs = f"{float(dev['heat_sp']):.1f}"
        cs = f"{float(dev['cool_sp']):.1f}"
        auto_hs = f"{float(heat_sp):.1f}"
        auto_cs = f"{float(cool_sp):.1f}"
    else:
        hs = f"{float(heat_sp):.1f}"
        cs = f"{float(cool_sp):.1f}"
        auto_hs = f"{float(dev['auto_heat_sp']):.1f}"
        auto_cs = f"{float(dev['auto_cool_sp']):.1f}"
    if float(auto_cs) < float(auto_hs) + MIN_AUTO_DELTA_F:
        auto_cs = f"{min(COOL_MAX_F, float(auto_hs) + MIN_AUTO_DELTA_F):.1f}"

    owner_id = str(dev.get("owner_id") or "").strip()
    mid = "WEB@C" if (owner_id and owner_id != "-1") else "WEB"

    action_string = ",".join([
        "S",
        str(int(preset_id)),
        str(mode_code),
        hs,
        cs,
        auto_hs,
        auto_cs,
        str(int(dev["fan"])),
        str(int(dev["custom_fan_duration"])),
        str(int(dev["fan_timer_duration"])),
        str(int(dev["hold_settings_active"])),
        str(int(dev["hold_time_hours"])),
        str(int(dev["equipment_status"])),
        "0",
        "0",
        "0",
        str(at_id),
    ]) + ","

    return {
        "action": "thermostatActions",
        "user_id": dev["user_id"],
        "mac_address": dev["mac_address"],
        "connection_source": int(dev["connection_source"]),
        "application_version": APP_VERSION,
        "action_string": action_string,
        "mid": mid,
        "fw_version": dev["fw_version"],
        "device_type_version": dev["device_type_version"],
        "ts": int(time.time()),
    }


def record_control_log(
    conn: sqlite3.Connection,
    *,
    ts: int,
    source: str,
    mode: str,
    heat_sp: float,
    cool_sp: float,
    preset_id: int,
    reason: str,
    dry_run: bool,
    status: str,
    error: str | None = None,
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO control_log(ts, source, mode, heat_sp, cool_sp, preset_id, reason, dry_run, status, error) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (int(ts), source, mode, float(heat_sp), float(cool_sp), int(preset_id), reason, int(dry_run), status, error),
        )


async def send_thermostat_command(
    conn: sqlite3.Connection,
    http: aiohttp.ClientSession | None,
    *,
    mode: str | None = None,
    heat_sp: float | None = None,
    cool_sp: float | None = None,
    preset_id: int | None = None,
    source: str = "manual",
    reason: str = "",
    dry_run: bool = False,
    force_off: bool = False,
    collector: Any = None,
) -> CommandResult:
    """Validate, clamp, build, and send a ``thermostatActions`` command over Cielo WebSocket."""
    now_s = int(time.time())
    if not dry_run and config.get_setting(conn, "control_enabled") != "1":
        return CommandResult(
            ok=False, dry_run=False, mode=mode or "heat", heat_sp=heat_sp or 68.0, cool_sp=cool_sp or 73.0,
            preset_id=preset_id or 0, message="Thermostat control is disabled in Settings (control_enabled != 1).",
            error="control_disabled",
        )

    dev = _latest_device_context(conn)
    if not dev["mac_address"] or not dev["user_id"]:
        return CommandResult(
            ok=False, dry_run=dry_run, mode=mode or "heat", heat_sp=heat_sp or 68.0, cool_sp=cool_sp or 73.0,
            preset_id=preset_id or 0, message="No SmartHVAC thermostat record found yet.", error="no_device",
        )

    # Resolve preset if requested
    eff_preset = int(preset_id) if preset_id is not None else 0
    raw_mode = (str(mode).strip().lower() if mode is not None else MODE_CODE_TO_NAME.get(dev["mode_code"], "heat"))
    eff_heat = dev["auto_heat_sp"] if raw_mode == "auto" else dev["heat_sp"]
    eff_cool = dev["auto_cool_sp"] if raw_mode == "auto" else dev["cool_sp"]
    if eff_preset > 0:
        match = next((p for p in dev["presets"] if p["id"] == eff_preset), None)
        if match:
            eff_heat = match["heat_sp"]
            eff_cool = match["cool_sp"]
    if heat_sp is not None:
        eff_heat = float(heat_sp)
    if cool_sp is not None:
        eff_cool = float(cool_sp)
    eff_mode = raw_mode

    action_type = "preset" if (preset_id is not None and preset_id > 0) else (
        "mode" if (mode is not None and heat_sp is None and cool_sp is None) else "temp"
    )

    try:
        eff_mode, eff_heat, eff_cool = clamp_and_validate(
            eff_mode, eff_heat, eff_cool, outdoor_f=_latest_outdoor_f(conn), force_off=force_off
        )
    except ValueError as exc:
        record_control_log(
            conn, ts=now_s, source=source, mode=str(eff_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
            preset_id=eff_preset, reason=reason, dry_run=dry_run, status="rejected", error=str(exc),
        )
        return CommandResult(
            ok=False, dry_run=dry_run, mode=str(eff_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
            preset_id=eff_preset, message=str(exc), error="safety_rejected",
        )

    frame = build_thermostat_frame(
        dev, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset, action_type=action_type
    )

    if dry_run:
        record_control_log(
            conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool,
            preset_id=eff_preset, reason=reason, dry_run=True, status="dry_run",
        )
        return CommandResult(
            ok=True, dry_run=True, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
            message=f"Dry-run: would set {eff_mode} ({eff_heat:.0f}° / {eff_cool:.0f}°).",
            payload=frame, ack=False,
        )

    ack = False
    sent_via_collector = False
    if collector is not None and hasattr(collector, "send_frame"):
        try:
            ack = await collector.send_frame(frame, ack_timeout=ACK_TIMEOUT_S)
            sent_via_collector = True
        except ConnectionError:
            log.info("collector websocket unavailable; falling back to direct websocket send")
        except (CloudError, aiohttp.ClientError, TimeoutError, OSError) as exc:
            err = redact(f"{type(exc).__name__}: {exc}")
            log.warning("thermostat command via collector failed: %s", err)
            record_control_log(
                conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool,
                preset_id=eff_preset, reason=reason, dry_run=False, status="error", error=err,
            )
            return CommandResult(
                ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
                message=f"Could not send command: {err}", payload=frame, ack=False, error=err,
            )

    if not sent_via_collector:
        shared_client = getattr(collector, "client", None) if collector is not None else None
        if shared_client is not None:
            client = shared_client
        else:
            if http is None:
                return CommandResult(
                    ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
                    message="Live HTTP session unavailable (is HVAC Insight service running?).", error="no_http",
                )
            session_path = config.data_dir() / "session.json"
            client = CieloClient(http, session_path)
        if not client.logged_in:
            return CommandResult(
                ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
                message="Not signed in to SmartHVAC (session.json missing).", error="not_logged_in",
            )

        try:
            async with await client.ws_connect() as ws:
                await ws.send_json(frame)
                deadline = time.monotonic() + ACK_TIMEOUT_S
                while time.monotonic() < deadline:
                    rem = max(0.2, deadline - time.monotonic())
                    try:
                        msg = await ws.receive(timeout=rem)
                    except asyncio.TimeoutError:
                        break
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except ValueError:
                            continue
                        if isinstance(data, dict) and data.get("message_type") in ("StateUpdate", "ActionAck", "Ack"):
                            ack = True
                            break
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
        except (CloudError, aiohttp.ClientError, TimeoutError, OSError) as exc:
            err = redact(f"{type(exc).__name__}: {exc}")
            log.warning("thermostat command failed: %s", err)
            record_control_log(
                conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool,
                preset_id=eff_preset, reason=reason, dry_run=False, status="error", error=err,
            )
            return CommandResult(
                ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
                message=f"Could not send command: {err}", payload=frame, ack=False, error=err,
            )

    # Record manual override window if command came from manual UI
    if source == "manual":
        ovr_h = config.get_float(conn, "autopilot_override_hours") or 3.0
        config.set_setting(conn, "autopilot_override_until", str(int(now_s + ovr_h * 3600)))

    status = "sent_ack" if ack else "sent"
    record_control_log(
        conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool,
        preset_id=eff_preset, reason=reason, dry_run=False, status=status,
    )
    return CommandResult(
        ok=True, dry_run=False, mode=eff_mode, heat_sp=eff_heat, cool_sp=eff_cool, preset_id=eff_preset,
        message=f"Sent {eff_mode} ({eff_heat:.0f}° / {eff_cool:.0f}°)" + (" — confirmed by thermostat." if ack else " — sent to cloud."),
        payload=frame, ack=ack,
    )
