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


def effective_mode_name(mode: int | None, action_source) -> str:
    return (direction_of(action_source) if mode == AUTO else None) or mode_name(mode)
