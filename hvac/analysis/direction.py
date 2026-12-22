"""Which way an auto (heat_cool) thermostat is working.

``sample.mode`` keeps what the thermostat says (3 = auto). Sources that can see which equipment runs also put
``mark("heat"|"cool")`` in ``sample.action_source`` and carry it on while the equipment is idle. Everything that asks
"heating or cooling?" goes through ``effective_mode_name``. Without a mark the answer stays "auto".
"""
from __future__ import annotations

from hvac.cloud.parse import mode_name

AUTO = 3
_PREFIX = "direction:"
MARKS = (_PREFIX + "heat", _PREFIX + "cool")


def mark(direction: str | None) -> str | None:
    return None if direction is None else _PREFIX + direction


def direction_of(action_source) -> str | None:
    """"heat" or "cool" from a sample's ``action_source``; None for anything else (the SmartHVAC cloud uses the
    column for who changed a setting)."""
    return action_source[len(_PREFIX):] if isinstance(action_source, str) and action_source in MARKS else None


def infer_auto_direction(
    indoor_temp: float | None,
    heat_sp: float | None,
    cool_sp: float | None,
    equipment_status: int | None,
    aux_power: bool | None = None,
) -> str | None:
    """Infer ``"heat"`` or ``"cool"`` when an AUTO-mode thermostat is actively running (``equipment_status == 1``)."""
    if equipment_status != 1:
        return None
    if aux_power is True:
        return "heat"
    if indoor_temp is None:
        return None
    if heat_sp is not None and indoor_temp <= heat_sp + 0.5:
        if cool_sp is None or indoor_temp < cool_sp - 0.5 or abs(indoor_temp - heat_sp) <= abs(cool_sp - indoor_temp):
            return "heat"
    if cool_sp is not None and indoor_temp >= cool_sp - 0.5:
        return "cool"
    if heat_sp is not None and cool_sp is not None:
        return "heat" if abs(indoor_temp - heat_sp) <= abs(cool_sp - indoor_temp) else "cool"
    if heat_sp is not None and indoor_temp <= heat_sp + 1.5:
        return "heat"
    if cool_sp is not None and indoor_temp >= cool_sp - 1.5:
        return "cool"
    return None


def effective_mode_name(mode: int | None, action_source) -> str:
    return (direction_of(action_source) if mode == AUTO else None) or mode_name(mode)
