"""Turn cloud messages and device records into Samples and config snapshots.

Everything here is tolerant: unknown or malformed fields become None, never an
exception (the raw event is stored elsewhere regardless).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

# Only 1 ("heat") is verified against the real thermostat.
MODE_NAMES = {0: "off", 1: "heat", 2: "cool", 3: "auto"}


def mode_name(mode: int | None) -> str:
    return MODE_NAMES.get(mode, "unknown") if mode is not None else "unknown"


@dataclass(frozen=True)
class Sample:
    ts: int
    indoor_temp: float | None
    indoor_rh: float | None
    mode: int | None
    heat_sp: float | None
    cool_sp: float | None
    equipment_status: int | None
    stage: int | None
    fan_running: bool | None
    aux_power: bool | None
    preset_id: int | None
    hold_active: bool | None
    action_source: str | None
    status_changed_ts: int | None


def _float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _int(v: Any) -> int | None:
    f = _float(v)
    return int(f) if f is not None else None


def _ts_seconds(v: Any) -> int | None:
    """Normalize a cloud Unix timestamp: treat <= 0 as missing, and convert milliseconds (> 1e12) to seconds."""
    n = _int(v)
    if n is None or n <= 0:
        return None
    if n > 1_000_000_000_000:
        n //= 1000
    return n


def _on_off(v: Any) -> bool | None:
    if not isinstance(v, str):
        return None
    v = v.strip().lower()
    if v == "on":
        return True
    if v == "off":
        return False
    return None


def _flag(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    f = _float(v)
    return None if f is None else f != 0


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def _dict(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _norm_mac(v: Any) -> str:
    return str(v).upper().replace(":", "").replace("-", "") if v is not None else ""


def mac_matches(msg_mac: Any, target_mac: str) -> bool:
    """True when ``msg_mac`` matches ``target_mac``, treating a backup-redacted ``"removed"`` MAC as matching."""
    nm = _norm_mac(msg_mac)
    if not nm:
        return False
    if nm == "REMOVED":
        return True
    nt = _norm_mac(target_mac)
    return nt == "REMOVED" or nm == nt


def _norm_equipment_status(raw_status: int | None, raw_power: bool | None = None) -> tuple[int | None, str | None]:
    """Normalize SmartHVAC ``equipment_status`` (0=idle, 1=heating, 2=cooling, >2=active) to ``0``/``1`` + direction."""
    if raw_status is None:
        if raw_power is True:
            return 1, None
        if raw_power is False:
            return 0, None
        return None, None
    if raw_status <= 0:
        return 0, None
    if raw_status == 1:
        return 1, "heat"
    if raw_status == 2:
        return 1, "cool"
    return 1, None


def _auto_action_source(
    mode: int | None,
    indoor_temp: float | None,
    heat_sp: float | None,
    cool_sp: float | None,
    equipment_status: int | None,
    aux_power: bool | None,
    raw_action_source: str | None,
    raw_direction: str | None = None,
) -> str | None:
    if mode == 3 and equipment_status == 1:
        from hvac.analysis.direction import infer_auto_direction, mark

        if raw_direction == "cool":
            return mark("cool")
        inferred = infer_auto_direction(indoor_temp, heat_sp, cool_sp, equipment_status, aux_power)
        if inferred is not None:
            return mark(inferred)
        if raw_direction == "heat":
            return mark("heat")
    return raw_action_source


def is_offline(source: str, msg: Any, mac: str) -> bool:
    """The cloud says the thermostat ``mac`` is not connected to it: ``deviceStatus`` (records) or
    ``device_status`` (websocket) is 0. An online thermostat reports 1. The rest of such a message is the last state
    the cloud heard, not what the equipment is doing now. A missing or unreadable field means online."""
    if not isinstance(msg, dict):
        return False
    if source == "record":
        return _int(msg.get("deviceStatus")) == 0
    if msg.get("message_type") != "StateUpdate" or not mac_matches(msg.get("mac_address"), mac):
        return False
    return _int(msg.get("device_status")) == 0


def parse_live(msg: dict, mac: str, received_at: int) -> Sample | None:
    """Sample from a websocket StateUpdate for ``mac``; None for anything else."""
    if not isinstance(msg, dict):
        return None
    if msg.get("message_type") != "StateUpdate" or not mac_matches(msg.get("mac_address"), mac):
        return None
    action = msg.get("action")
    if not isinstance(action, dict) or "equipment_status" not in action:
        return None
    env = _dict(msg.get("lat_env_var"))
    manual = _dict(action.get("manual_settings"))
    indoor_temp = _float(env.get("temperature"))
    mode = _int(action.get("mode"))
    auto_h = _float(manual.get("auto_heat_set_point")) if mode == 3 else None
    auto_c = _float(manual.get("auto_cool_set_point")) if mode == 3 else None
    heat_sp = auto_h if auto_h is not None else _float(manual.get("heat_set_point"))
    cool_sp = auto_c if auto_c is not None else _float(manual.get("cool_set_point"))
    equipment_status, raw_dir = _norm_equipment_status(
        _int(action.get("equipment_status")), _on_off(action.get("equipment_power"))
    )
    aux_power = _on_off(action.get("aux_power"))
    action_source = _auto_action_source(
        mode, indoor_temp, heat_sp, cool_sp, equipment_status, aux_power, _str(action.get("action_source")), raw_dir
    )
    return Sample(
        ts=received_at,
        indoor_temp=indoor_temp,
        indoor_rh=_float(env.get("humidity")),
        mode=mode,
        heat_sp=heat_sp,
        cool_sp=cool_sp,
        equipment_status=equipment_status,
        stage=_int(action.get("equipment_stage")),
        fan_running=_on_off(action.get("fan_running")),
        aux_power=aux_power,
        preset_id=_int(action.get("active_preset_id")),
        hold_active=_flag(action.get("hold_settings_active")),
        action_source=action_source,
        status_changed_ts=_ts_seconds(action.get("equipment_status_timestamp")),
    )


def parse_record(dev: dict, received_at: int) -> Sample:
    """Sample from a REST device record (always returns a Sample)."""
    dev = _dict(dev)
    env = _dict(dev.get("latEnv"))
    pref = _dict(dev.get("preferences"))
    manual = _dict(pref.get("manualSettings"))
    indoor_temp = _float(env.get("temp"))
    mode = _int(pref.get("mode"))
    auto_h = _float(manual.get("autoHeatSetPoint")) if mode == 3 else None
    auto_c = _float(manual.get("autoCoolSetPoint")) if mode == 3 else None
    heat_sp = auto_h if auto_h is not None else _float(manual.get("heatSetPoint"))
    cool_sp = auto_c if auto_c is not None else _float(manual.get("coolSetPoint"))
    equipment_status, raw_dir = _norm_equipment_status(
        _int(pref.get("equipmentStatus")), _on_off(pref.get("equipmentPower"))
    )
    aux_power = _on_off(pref.get("auxPower"))
    action_source = _auto_action_source(
        mode, indoor_temp, heat_sp, cool_sp, equipment_status, aux_power, _str(pref.get("actionSource")), raw_dir
    )
    return Sample(
        ts=received_at,
        indoor_temp=indoor_temp,
        indoor_rh=_float(env.get("humidity")),
        mode=mode,
        heat_sp=heat_sp,
        cool_sp=cool_sp,
        equipment_status=equipment_status,
        stage=_int(pref.get("equipmentStage")),
        fan_running=_on_off(pref.get("fanRunning")),
        aux_power=aux_power,
        preset_id=_int(pref.get("activePresetId")),
        hold_active=_flag(pref.get("holdSettingsActive")),
        action_source=action_source,
        status_changed_ts=_ts_seconds(pref.get("equipmentStatusTimestamp")),
    )


def _dump(v: Any) -> str:
    return json.dumps(v, sort_keys=True)


def _sorted_presets(v: Any) -> Any:
    if not isinstance(v, list):
        return v
    try:
        return sorted(v, key=lambda p: (str(_dict(p).get("id")), _dump(p)))
    except TypeError:
        return v


def config_snapshot(dev: dict) -> dict[str, str]:
    """Settings that rarely change, as order-independent JSON strings."""
    dev = _dict(dev)
    pref = _dict(dev.get("preferences"))
    return {
        "equipmentSettings": _dump(dev.get("equipmentSettings")),
        "thresholdSettings": _dump(dev.get("thresholdSettings")),
        "tempCalibrationOffset": _dump(pref.get("tempCalibrationOffset")),
        "humCalibrationOffset": _dump(pref.get("humCalibrationOffset")),
        "presets": _dump(_sorted_presets(dev.get("presets"))),
    }


def same_state(a: Sample, b: Sample) -> bool:
    """True when two samples are equal ignoring their timestamp."""
    return replace(a, ts=0) == replace(b, ts=0)
