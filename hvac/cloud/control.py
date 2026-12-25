"""Thermostat write client for SmartHVAC / Cielo THERMOSTAT-ECO (MST04).

Builds the exact ``thermostatActions`` WebSocket JSON frame used by Cielo's web portal
(17-field ``action_string`` for THERMOSTAT-ECO / MST04, preserving all unchanged device
preferences from the latest ``StateUpdate`` + REST device record), enforces hard safety
clamps, sends over an authenticated ``CieloClient.ws_connect()`` session, and audits every
command (live or dry-run) into ``control_log``.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import sqlite3
import time
import weakref
from dataclasses import dataclass
from typing import Any

import aiohttp

from hvac import config
from hvac.cloud.client import CieloClient, CloudError, redact
from hvac.cloud.parse import mac_matches

log = logging.getLogger(__name__)

# Hard physical safety bounds (never exceeded by Manual UI or Autopilot)
HEAT_MIN_F = 55.0
HEAT_MAX_F = 80.0
COOL_MIN_F = 62.0
COOL_MAX_F = 88.0
MIN_AUTO_DELTA_F = 2.0
FREEZE_OFF_GUARD_F = 40.0
OUTDOOR_MAX_AGE_S = 6 * 3600

MODE_NAME_TO_CODE = {"off": 0, "heat": 1, "cool": 2, "auto": 3}
MODE_CODE_TO_NAME = {v: k for k, v in MODE_NAME_TO_CODE.items()}
ACTION_TYPE_ID = {"preset": 1, "mode": 2, "temp": 3, "fanspeed": 4, "holdtype": 5}
APP_VERSION = "1.0.0"
ACK_TIMEOUT_S = 6.0

_CONTROL_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


def _control_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _CONTROL_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _CONTROL_LOCKS[loop] = lock
    return lock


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


def _f_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _i_opt(val: Any) -> int | None:
    x = _f_opt(val)
    return int(x) if x is not None else None


def _extract_live_state(live: dict[str, Any]) -> dict[str, Any]:
    act = live.get("action") if isinstance(live.get("action"), dict) else {}
    ms = act.get("manual_settings") if isinstance(act.get("manual_settings"), dict) else {}
    return {
        "mode_code": _i_opt(act.get("mode")),
        "preset_id": _i_opt(act.get("active_preset_id")),
        "heat_sp": _f_opt(ms.get("heat_set_point")),
        "cool_sp": _f_opt(ms.get("cool_set_point")),
        "auto_heat_sp": _f_opt(ms.get("auto_heat_set_point")),
        "auto_cool_sp": _f_opt(ms.get("auto_cool_set_point")),
        "fan": _i_opt(act.get("fan")),
        "custom_fan_duration": _i_opt(act.get("custom_fan_duration")),
        "fan_timer_duration": _i_opt(act.get("fan_timer_duration")),
        "hold_settings_active": _i_opt(act.get("hold_settings_active")),
        "hold_time_hours": _i_opt(act.get("hold_time_hours")),
        "equipment_status": _i_opt(act.get("equipment_status")),
    }


def _extract_record_state(rec: dict[str, Any]) -> dict[str, Any]:
    pref = rec.get("preferences") if isinstance(rec.get("preferences"), dict) else {}
    la = rec.get("latestAction") if isinstance(rec.get("latestAction"), dict) else {}
    p_ms = pref.get("manualSettings") if isinstance(pref.get("manualSettings"), dict) else {}
    la_ms_raw = la.get("manualSettings") if isinstance(la.get("manualSettings"), dict) else la.get("manual_settings")
    la_ms = la_ms_raw if isinstance(la_ms_raw, dict) else {}

    def _first(fn, *vals):
        for v in vals:
            out = fn(v)
            if out is not None:
                return out
        return None

    return {
        "mode_code": _first(_i_opt, pref.get("mode"), la.get("mode")),
        "preset_id": _first(_i_opt, pref.get("activePresetId"), la.get("activePresetId"), la.get("active_preset_id")),
        "heat_sp": _first(_f_opt, p_ms.get("heatSetPoint"), la_ms.get("heatSetPoint"), la_ms.get("heat_set_point")),
        "cool_sp": _first(_f_opt, p_ms.get("coolSetPoint"), la_ms.get("coolSetPoint"), la_ms.get("cool_set_point")),
        "auto_heat_sp": _first(
            _f_opt, p_ms.get("autoHeatSetPoint"), la_ms.get("autoHeatSetPoint"), la_ms.get("auto_heat_set_point")
        ),
        "auto_cool_sp": _first(
            _f_opt, p_ms.get("autoCoolSetPoint"), la_ms.get("autoCoolSetPoint"), la_ms.get("auto_cool_set_point")
        ),
        "fan": _first(_i_opt, pref.get("fan"), la.get("fan")),
        "custom_fan_duration": _first(
            _i_opt, pref.get("customFanDuration"), la.get("customFanDuration"), la.get("custom_fan_duration")
        ),
        "fan_timer_duration": _first(
            _i_opt, pref.get("fanTimerDuration"), la.get("fanTimerDuration"), la.get("fan_timer_duration")
        ),
        "hold_settings_active": _first(
            _i_opt, pref.get("holdSettingsActive"), la.get("holdSettingsActive"), la.get("hold_settings_active")
        ),
        "hold_time_hours": _first(
            _i_opt, pref.get("holdTimeHours"), la.get("holdTimeHours"), la.get("hold_time_hours")
        ),
        "equipment_status": _first(
            _i_opt, pref.get("equipmentStatus"), la.get("equipmentStatus"), la.get("equipment_status")
        ),
    }


def _latest_device_context(conn: sqlite3.Connection) -> dict[str, Any]:
    """Read the latest full REST record + live StateUpdate for the active thermostat, preserving unchanged fields."""
    active_mac = (config.get_setting(conn, "device_mac") or "").strip()

    rec: dict[str, Any] = {}
    rec_ts: int | None = None
    rec_rows = conn.execute(
        "SELECT received_at, payload_json FROM raw_event WHERE source = 'record' "
        "AND payload_json NOT LIKE '%\"heartbeat\": true%' AND payload_json NOT LIKE '%\"heartbeat\":true%' "
        "ORDER BY id DESC LIMIT 50"
    ).fetchall()
    for row in rec_rows:
        try:
            cand = json.loads(row[1])
        except ValueError:
            continue
        if not isinstance(cand, dict) or not cand:
            continue
        cand_mac = cand.get("macAddress")
        if active_mac and cand_mac is not None and not mac_matches(cand_mac, active_mac):
            continue
        rec = cand
        rec_ts = int(row[0])
        break

    target_mac = active_mac or str(rec.get("macAddress") or "").strip()

    live: dict[str, Any] = {}
    live_ts: int | None = None
    live_rows = conn.execute(
        "SELECT received_at, payload_json FROM raw_event WHERE source = 'live' ORDER BY id DESC LIMIT 50"
    ).fetchall()
    for row in live_rows:
        try:
            cand = json.loads(row[1])
        except ValueError:
            continue
        if not isinstance(cand, dict) or not isinstance(cand.get("action"), dict):
            continue
        cand_mac = cand.get("mac_address")
        if target_mac and cand_mac is not None and not mac_matches(cand_mac, target_mac):
            continue
        live = cand
        live_ts = int(row[0])
        break

    def _f(val, default: float) -> float:
        out = _f_opt(val)
        return out if out is not None else default

    def _i(val, default: int) -> int:
        out = _i_opt(val)
        return out if out is not None else default

    mac = str(rec.get("macAddress") or live.get("mac_address") or active_mac or "").strip()
    user_id = str(rec.get("userId") or rec.get("ownerId") or "").strip()
    owner_id = str(rec.get("ownerId") or "").strip()
    fw_version = str(rec.get("fwVersion") or live.get("fw_version") or "1.0.1,1.0.1").strip()
    dtv = str(rec.get("deviceTypeVersion") or "MST04").strip()
    conn_src = _i(rec.get("connectionSource"), 1)
    device_type = str(rec.get("deviceType") or "THERMOSTAT-ECO").strip()

    live_state = _extract_live_state(live) if live else {}
    rec_state = _extract_record_state(rec) if rec else {}
    if live_ts is not None and (rec_ts is None or live_ts >= rec_ts):
        primary, secondary = live_state, rec_state
    else:
        primary, secondary = rec_state, live_state

    def _pick(key: str, default):
        v = primary.get(key)
        if v is not None:
            return v
        v = secondary.get(key)
        if v is not None:
            return v
        return default

    # Presets from REST record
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
        "mode_code": _pick("mode_code", 1),
        "preset_id": _pick("preset_id", 0),
        "heat_sp": _pick("heat_sp", 68.0),
        "cool_sp": _pick("cool_sp", 73.0),
        "auto_heat_sp": _pick("auto_heat_sp", 68.0),
        "auto_cool_sp": _pick("auto_cool_sp", 73.0),
        "fan": _pick("fan", 2),
        "custom_fan_duration": _pick("custom_fan_duration", 0),
        "fan_timer_duration": _pick("fan_timer_duration", 15),
        "hold_settings_active": _pick("hold_settings_active", 0),
        "hold_time_hours": _pick("hold_time_hours", 2),
        "equipment_status": _pick("equipment_status", 0),
        "presets": presets,
    }


def _latest_outdoor_f(conn: sqlite3.Connection, now_ts: int | None = None) -> float | None:
    now_s = int(time.time()) if now_ts is None else int(now_ts)
    row = conn.execute(
        "SELECT temp FROM weather WHERE temp IS NOT NULL AND source <> 'forecast' "
        "AND ts >= ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
        (now_s - OUTDOOR_MAX_AGE_S, now_s + 900),
    ).fetchone()
    return float(row[0]) if row and row[0] is not None else None


def _require_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        x = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    return x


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
    h_raw = _require_finite_number(heat_sp, "heat_sp")
    c_raw = _require_finite_number(cool_sp, "cool_sp")
    if m == "off" and not force_off and outdoor_f is not None:
        out_val = _f_opt(outdoor_f)
        if out_val is not None and out_val < FREEZE_OFF_GUARD_F:
            raise ValueError(
                f"refusing to turn thermostat OFF while it is {out_val:.0f} °F outside "
                f"(freeze guard < {FREEZE_OFF_GUARD_F:.0f} °F; pass force_off=true to override)"
            )
    h = round(min(HEAT_MAX_F, max(HEAT_MIN_F, h_raw)), 0)
    c = round(min(COOL_MAX_F, max(COOL_MIN_F, c_raw)), 0)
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
    now_ts: int | None = None,
) -> dict[str, Any]:
    """Build the exact Cielo ``thermostatActions`` WebSocket JSON frame for THERMOSTAT-ECO (MST04)."""
    mode_code = MODE_NAME_TO_CODE[mode]
    at_id = ACTION_TYPE_ID.get(action_type, ACTION_TYPE_ID["temp"])
    # In Auto mode, autoHeatSetPoint/autoCoolSetPoint carry the active pair while manual heat/cool stay untouched;
    # in Heat/Cool/Off modes, manual heat/cool carry the pair while autoHeat/autoCool stay untouched.
    if mode == "auto":
        hs_val = float(dev["heat_sp"])
        cs_val = float(dev["cool_sp"])
        auto_hs_val = float(heat_sp)
        auto_cs_val = float(cool_sp)
    else:
        hs_val = float(heat_sp)
        cs_val = float(cool_sp)
        auto_hs_val = float(dev["auto_heat_sp"])
        auto_cs_val = float(dev["auto_cool_sp"])

    auto_hs_val = min(HEAT_MAX_F, max(HEAT_MIN_F, auto_hs_val))
    auto_cs_val = min(COOL_MAX_F, max(COOL_MIN_F, auto_cs_val))
    if auto_cs_val < auto_hs_val + MIN_AUTO_DELTA_F:
        auto_cs_val = min(COOL_MAX_F, auto_hs_val + MIN_AUTO_DELTA_F)
        if auto_cs_val < auto_hs_val + MIN_AUTO_DELTA_F:
            auto_hs_val = max(HEAT_MIN_F, auto_cs_val - MIN_AUTO_DELTA_F)

    hs = f"{hs_val:.1f}"
    cs = f"{cs_val:.1f}"
    auto_hs = f"{auto_hs_val:.1f}"
    auto_cs = f"{auto_cs_val:.1f}"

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
        "ts": int(time.time()) if now_ts is None else int(now_ts),
    }


def _ack_matches(data: Any, expected: dict[str, Any] | None, target_mac: str) -> bool:
    """True when an incoming WebSocket frame confirms a thermostat command for ``target_mac``."""
    if not isinstance(data, dict):
        return False
    mac = (expected.get("mac_address") if expected else None) or target_mac
    if mac and data.get("mac_address") is not None and not mac_matches(data.get("mac_address"), mac):
        return False
    status = data.get("status")
    if isinstance(status, str) and status.lower() in ("error", "fail", "failed"):
        return False
    msg_type = data.get("message_type")
    if status == "success" or msg_type in ("ActionAck", "Ack"):
        return True
    if msg_type == "StateUpdate":
        if not expected:
            return True
        act = data.get("action")
        if not isinstance(act, dict):
            return False
        exp_mode = expected.get("mode_code")
        if exp_mode is not None:
            got_mode = _i_opt(act.get("mode"))
            if got_mode is None or got_mode != int(exp_mode):
                return False
        ms = act.get("manual_settings") if isinstance(act.get("manual_settings"), dict) else {}
        if exp_mode == 3:
            got_h = _f_opt(ms.get("auto_heat_set_point"))
            got_c = _f_opt(ms.get("auto_cool_set_point"))
            if "heat_sp" in expected and got_h is not None and abs(got_h - float(expected["heat_sp"])) > 0.5:
                return False
            if "cool_sp" in expected and got_c is not None and abs(got_c - float(expected["cool_sp"])) > 0.5:
                return False
        elif exp_mode == 1:
            got_h = _f_opt(ms.get("heat_set_point"))
            if "heat_sp" in expected and got_h is not None and abs(got_h - float(expected["heat_sp"])) > 0.5:
                return False
        elif exp_mode == 2:
            got_c = _f_opt(ms.get("cool_set_point"))
            if "cool_sp" in expected and got_c is not None and abs(got_c - float(expected["cool_sp"])) > 0.5:
                return False
        return True
    return False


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
    now_ts: int | None = None,
) -> CommandResult:
    """Validate, clamp, build, and send a ``thermostatActions`` command over Cielo WebSocket."""
    async with _control_lock():
        now_s = int(time.time()) if now_ts is None else int(now_ts)
        safe_h = _f_opt(heat_sp) if heat_sp is not None else 68.0
        safe_c = _f_opt(cool_sp) if cool_sp is not None else 73.0
        safe_h = 68.0 if safe_h is None else safe_h
        safe_c = 73.0 if safe_c is None else safe_c
        safe_preset = preset_id if (isinstance(preset_id, int) and not isinstance(preset_id, bool) and preset_id >= 0) else 0

        if not dry_run and config.get_setting(conn, "control_enabled") != "1":
            return CommandResult(
                ok=False, dry_run=False, mode=mode or "heat", heat_sp=safe_h, cool_sp=safe_c,
                preset_id=safe_preset, message="Thermostat control is disabled in Settings (control_enabled != 1).",
                error="control_disabled",
            )

        dev = _latest_device_context(conn)
        if not dev["mac_address"] or not dev["user_id"]:
            return CommandResult(
                ok=False, dry_run=dry_run, mode=mode or "heat", heat_sp=safe_h, cool_sp=safe_c,
                preset_id=safe_preset, message="No SmartHVAC thermostat record found yet.", error="no_device",
            )

        # Validate preset_id (non-negative int; if > 0 and presets exist, must match a known preset ID)
        raw_mode = (str(mode).strip().lower() if mode is not None else MODE_CODE_TO_NAME.get(dev["mode_code"], "heat"))
        eff_heat: Any = dev["auto_heat_sp"] if raw_mode == "auto" else dev["heat_sp"]
        eff_cool: Any = dev["auto_cool_sp"] if raw_mode == "auto" else dev["cool_sp"]

        if preset_id is None:
            eff_preset = 0
        else:
            if isinstance(preset_id, bool) or not isinstance(preset_id, int) or preset_id < 0:
                msg = f"Invalid preset_id {preset_id!r}; expected a non-negative integer."
                record_control_log(
                    conn, ts=now_s, source=source, mode=str(raw_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
                    preset_id=0, reason=reason, dry_run=dry_run, status="rejected", error=msg,
                )
                return CommandResult(
                    ok=False, dry_run=dry_run, mode=str(raw_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
                    preset_id=0, message=msg, error="invalid_preset",
                )
            eff_preset = preset_id

        if eff_preset > 0:
            match = next((p for p in dev["presets"] if p["id"] == eff_preset), None)
            if dev["presets"] and match is None:
                msg = f"Unknown preset_id {eff_preset}; not found in device presets."
                record_control_log(
                    conn, ts=now_s, source=source, mode=str(raw_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
                    preset_id=eff_preset, reason=reason, dry_run=dry_run, status="rejected", error=msg,
                )
                return CommandResult(
                    ok=False, dry_run=dry_run, mode=str(raw_mode), heat_sp=float(eff_heat), cool_sp=float(eff_cool),
                    preset_id=eff_preset, message=msg, error="invalid_preset",
                )
            if match:
                eff_heat = match["heat_sp"]
                eff_cool = match["cool_sp"]

        if heat_sp is not None:
            eff_heat = heat_sp
        if cool_sp is not None:
            eff_cool = cool_sp
        eff_mode = raw_mode

        try:
            eff_mode, eff_heat_f, eff_cool_f = clamp_and_validate(
                eff_mode, eff_heat, eff_cool, outdoor_f=_latest_outdoor_f(conn, now_ts=now_s), force_off=force_off
            )
        except ValueError as exc:
            log_h = _f_opt(eff_heat)
            log_c = _f_opt(eff_cool)
            log_h = float(dev["heat_sp"]) if log_h is None else log_h
            log_c = float(dev["cool_sp"]) if log_c is None else log_c
            record_control_log(
                conn, ts=now_s, source=source, mode=str(eff_mode), heat_sp=log_h, cool_sp=log_c,
                preset_id=eff_preset, reason=reason, dry_run=dry_run, status="rejected", error=str(exc),
            )
            return CommandResult(
                ok=False, dry_run=dry_run, mode=str(eff_mode), heat_sp=log_h, cool_sp=log_c,
                preset_id=eff_preset, message=str(exc), error="safety_rejected",
            )

        cur_mode = MODE_CODE_TO_NAME.get(dev["mode_code"])
        if cur_mode is not None and eff_mode != cur_mode:
            action_type = "mode"
        elif eff_preset > 0:
            action_type = "preset"
        else:
            action_type = "temp"

        frame = build_thermostat_frame(
            dev, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f,
            preset_id=eff_preset, action_type=action_type, now_ts=now_s,
        )

        if dry_run:
            record_control_log(
                conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f,
                preset_id=eff_preset, reason=reason, dry_run=True, status="dry_run",
            )
            return CommandResult(
                ok=True, dry_run=True, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
                message=f"Dry-run: would set {eff_mode} ({eff_heat_f:.0f}° / {eff_cool_f:.0f}°).",
                payload=frame, ack=False,
            )

        expected = {
            "mac_address": dev["mac_address"],
            "mode_code": MODE_NAME_TO_CODE[eff_mode],
            "heat_sp": eff_heat_f,
            "cool_sp": eff_cool_f,
        }

        ack = False
        sent_via_collector = False
        if collector is not None and hasattr(collector, "send_frame"):
            try:
                sig = inspect.signature(collector.send_frame)
                accepts_expected = "expected" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if accepts_expected:
                    ack = await collector.send_frame(frame, ack_timeout=ACK_TIMEOUT_S, expected=expected)
                else:
                    ack = await collector.send_frame(frame, ack_timeout=ACK_TIMEOUT_S)
                sent_via_collector = True
            except ConnectionError:
                log.info("collector websocket unavailable; falling back to direct websocket send")
            except (CloudError, aiohttp.ClientError, TimeoutError, OSError) as exc:
                err = redact(f"{type(exc).__name__}: {exc}")
                log.warning("thermostat command via collector failed: %s", err)
                record_control_log(
                    conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f,
                    preset_id=eff_preset, reason=reason, dry_run=False, status="error", error=err,
                )
                return CommandResult(
                    ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
                    message=f"Could not send command: {err}", payload=frame, ack=False, error=err,
                )

        if not sent_via_collector:
            shared_client = getattr(collector, "client", None) if collector is not None else None
            if shared_client is not None:
                client = shared_client
            else:
                if http is None:
                    return CommandResult(
                        ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
                        message="Live HTTP session unavailable (is HVAC Insight service running?).", error="no_http",
                    )
                session_path = config.data_dir() / "session.json"
                client = CieloClient(http, session_path)
            if not client.logged_in:
                return CommandResult(
                    ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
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
                            if _ack_matches(data, expected, dev["mac_address"]):
                                ack = True
                                break
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                            break
            except (CloudError, aiohttp.ClientError, TimeoutError, ConnectionError, OSError) as exc:
                err = redact(f"{type(exc).__name__}: {exc}")
                log.warning("thermostat command failed: %s", err)
                record_control_log(
                    conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f,
                    preset_id=eff_preset, reason=reason, dry_run=False, status="error", error=err,
                )
                return CommandResult(
                    ok=False, dry_run=False, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
                    message=f"Could not send command: {err}", payload=frame, ack=False, error=err,
                )

        # Record manual override window if command came from manual UI
        if source == "manual":
            ovr_h = config.get_float(conn, "autopilot_override_hours") or 3.0
            config.set_setting(conn, "autopilot_override_until", str(int(now_s + ovr_h * 3600)))

        status = "sent_ack" if ack else "sent"
        record_control_log(
            conn, ts=now_s, source=source, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f,
            preset_id=eff_preset, reason=reason, dry_run=False, status=status,
        )
        return CommandResult(
            ok=True, dry_run=False, mode=eff_mode, heat_sp=eff_heat_f, cool_sp=eff_cool_f, preset_id=eff_preset,
            message=f"Sent {eff_mode} ({eff_heat_f:.0f}° / {eff_cool_f:.0f}°)" + (" — confirmed by thermostat." if ack else " — sent to cloud."),
            payload=frame, ack=ack,
        )
