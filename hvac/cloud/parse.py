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


def is_offline(source: str, msg: Any, mac: str) -> bool:
    """The cloud says the thermostat ``mac`` is not connected to it: ``deviceStatus`` (records) or
    ``device_status`` (websocket) is 0. An online thermostat reports 1. The rest of such a message is the last state
    the cloud heard, not what the equipment is doing now. A missing or unreadable field means online."""
    if not isinstance(msg, dict):
        return False
    if source == "record":
        return _int(msg.get("deviceStatus")) == 0
    if msg.get("message_type") != "StateUpdate" or _norm_mac(msg.get("mac_address")) != _norm_mac(mac):
        return False
    return _int(msg.get("device_status")) == 0


def parse_live(msg: dict, mac: str, received_at: int) -> Sample | None:
    """Sample from a websocket StateUpdate for ``mac``; None for anything else."""
    if not isinstance(msg, dict):
        return None
    if msg.get("message_type") != "StateUpdate" or _norm_mac(msg.get("mac_address")) != _norm_mac(mac):
        return None
    action = msg.get("action")
    if not isinstance(action, dict) or "equipment_status" not in action:
        return None
    env = _dict(msg.get("lat_env_var"))
    manual = _dict(action.get("manual_settings"))
    return Sample(
        ts=received_at,
        indoor_temp=_float(env.get("temperature")),
        indoor_rh=_float(env.get("humidity")),
        mode=_int(action.get("mode")),
        heat_sp=_float(manual.get("heat_set_point")),
        cool_sp=_float(manual.get("cool_set_point")),
        equipment_status=_int(action.get("equipment_status")),
        stage=_int(action.get("equipment_stage")),
        fan_running=_on_off(action.get("fan_running")),
        aux_power=_on_off(action.get("aux_power")),
        preset_id=_int(action.get("active_preset_id")),
        hold_active=_flag(action.get("hold_settings_active")),
        action_source=_str(action.get("action_source")),
        status_changed_ts=_int(action.get("equipment_status_timestamp")),
    )


def parse_record(dev: dict, received_at: int) -> Sample:
    """Sample from a REST device record (always returns a Sample)."""
    dev = _dict(dev)
    env = _dict(dev.get("latEnv"))
    pref = _dict(dev.get("preferences"))
    manual = _dict(pref.get("manualSettings"))
    return Sample(
        ts=received_at,
        indoor_temp=_float(env.get("temp")),
        indoor_rh=_float(env.get("humidity")),
        mode=_int(pref.get("mode")),
        heat_sp=_float(manual.get("heatSetPoint")),
        cool_sp=_float(manual.get("coolSetPoint")),
        equipment_status=_int(pref.get("equipmentStatus")),
        stage=_int(pref.get("equipmentStage")),
        fan_running=_on_off(pref.get("fanRunning")),
        aux_power=_on_off(pref.get("auxPower")),
        preset_id=_int(pref.get("activePresetId")),
        hold_active=_flag(pref.get("holdSettingsActive")),
        action_source=_str(pref.get("actionSource")),
        status_changed_ts=_int(pref.get("equipmentStatusTimestamp")),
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
