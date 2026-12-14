"""Thermostat and power readings from Home Assistant's REST API.

Only ``GET /api/config`` and ``GET /api/states[/<entity>]`` are ever sent, so nothing in Home Assistant can be changed.
The long-lived access token is a file in the data folder (never a setting), bound to the address it was given for:
it is not sent anywhere else, and redirects are not followed with it.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import sqlite3
import time
import zlib
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from hvac import config
from hvac.cloud.parse import Sample
from hvac.sources import base
from hvac.sources.poll import poll_forever

log = logging.getLogger("hvac.sources.home_assistant")

POLL_S = 30
TOKEN_FILE = "ha_token"
_TOKEN = re.compile(r"^[!-~]{1,4096}$")   # printable ASCII without spaces: what can go in a header

_MODES = {"off": 0, "heat": 1, "cool": 2, "heat_cool": 3, "auto": 3}
_RUNNING = {"heating": 1, "cooling": 1, "preheating": 1, "defrosting": 1, "drying": 1, "idle": 0, "off": 0, "fan": 0}
_PRESETS = {"none": 0, "home": 1, "away": 2, "sleep": 3, "eco": 4, "boost": 5, "comfort": 6, "activity": 7}
_NO_VALUE = (None, "", "unknown", "unavailable", "none")

SIGN_IN_HINT = ("Home Assistant refused the access token. Open the Setup page, paste a new long-lived access token, "
                "save and restart HVAC Insight.")


class HomeAssistantError(Exception):
    """A plain reason, safe to show and log (it never carries the token)."""


class AuthFailed(HomeAssistantError):
    pass


# ---- the address and the token ------------------------------------------------------------------------------------------
def clean_url(text: str) -> str:
    """An http(s) address without credentials, query or fragment; no trailing slash. ValueError otherwise."""
    text = (text or "").strip()
    problem = "give the address as http://... or https://..., for example http://homeassistant.local:8123"
    if not text or any(c.isspace() or ord(c) < 32 for c in text) or "?" in text or "#" in text:
        raise ValueError(problem)
    parts = urlsplit(text)
    parts.port  # noqa: B018  (raises ValueError for a port that is not a number up to 65535)
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        raise ValueError(problem)
    return text.rstrip("/")


def clean_entity(text: str, domain: str) -> str:
    text = (text or "").strip()
    if text and not re.fullmatch(domain + r"\.[a-z0-9_]{1,200}", text):
        raise ValueError(f"must be a {domain} entity such as {domain}.example")
    return text


def _origin(url: str) -> str | None:
    try:
        parts = urlsplit(clean_url(url))
    except ValueError:
        return None
    return f"{parts.scheme}://{parts.netloc.lower()}"


def _token_path() -> Path:
    return config.data_dir() / TOKEN_FILE


def check_token(token: str) -> str:
    token = (token or "").strip()
    if not _TOKEN.match(token):
        raise ValueError("the access token must be one line without spaces; copy it again from Home Assistant")
    return token


def save_token(token: str, url: str) -> None:
    """Store the token with the address it belongs to (ValueError for a bad token or address)."""
    token, origin = check_token(token), _origin(url)
    if origin is None:
        raise ValueError("the Home Assistant address is not valid")
    path = _token_path()
    temp = path.with_name(TOKEN_FILE + ".tmp")
    temp.write_text(f"{token}\n{origin}\n", encoding="utf-8")
    try:
        os.chmod(temp, 0o600)
    except OSError:
        pass
    os.replace(temp, path)


def load_token(url: str, saved_url: str | None = None) -> str | None:
    """The stored token if it may be sent to ``url``. A file written by hand (the token alone) counts for the
    ``saved_url`` setting only."""
    try:
        lines = _token_path().read_text(encoding="utf-8-sig").split("\n")
    except (OSError, UnicodeDecodeError):
        return None
    token = lines[0].strip()
    bound = lines[1].strip() if len(lines) > 1 else ""
    want = _origin(url)
    if not _TOKEN.match(token) or want is None:
        return None
    allowed = bound or (_origin(saved_url) if saved_url else None)
    return token if want == allowed else None


# ---- the API (GET only) -------------------------------------------------------------------------------------------------
class HomeAssistantClient:
    def __init__(self, http, url: str, token: str):
        self.http = http
        self.url = url.rstrip("/")
        self._token = token

    async def get(self, path: str):
        try:
            async with self.http.get(self.url + path, headers={"Authorization": f"Bearer {self._token}"},
                                     allow_redirects=False) as response:
                status = response.status
                body = await response.json(content_type=None) if status == 200 else None
        except ValueError:
            raise HomeAssistantError("did not understand the answer; is this the address of Home Assistant?") from None
        except Exception as exc:  # no detail from the exception: it could repeat what was sent
            raise HomeAssistantError(f"could not reach Home Assistant ({type(exc).__name__})") from None
        if status in (401, 403):
            raise AuthFailed("Home Assistant refused the access token")
        if 300 <= status < 400:
            raise HomeAssistantError(f"Home Assistant answered with a redirect (HTTP {status}); enter the address it "
                                     "redirects to (often https)")
        if status == 404:
            raise HomeAssistantError(f"Home Assistant has nothing at {path}")
        if status != 200:
            raise HomeAssistantError(f"Home Assistant answered HTTP {status}")
        return body

    async def temperature_unit(self) -> str:
        body = await self.get("/api/config")
        units = body.get("unit_system") if isinstance(body, dict) else None
        unit = units.get("temperature") if isinstance(units, dict) else None
        if unit not in ("°C", "°F"):
            raise HomeAssistantError("Home Assistant did not say which temperature unit it uses")
        return unit

    async def state(self, entity: str):
        try:
            return await self.get(f"/api/states/{entity}")
        except HomeAssistantError as exc:
            if "has nothing at" in str(exc):
                raise HomeAssistantError(f"Home Assistant has no entity {entity}") from None
            raise

    async def states(self) -> list[dict]:
        body = await self.get("/api/states")
        if not isinstance(body, list):
            raise HomeAssistantError("did not understand the list of entities")
        return [s for s in body if isinstance(s, dict) and isinstance(s.get("entity_id"), str)]


# ---- mapping ------------------------------------------------------------------------------------------------------------
def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return None if value.lower() in _NO_VALUE[1:4] else value


def _aux(attributes: dict, action: str | None) -> bool | None:
    running = attributes.get("equipment_running")   # ecobee: "heatPump,auxHeat1,fan"
    if isinstance(running, str):
        return "aux" in running.lower()
    if action in ("aux", "aux_heating", "emergency"):
        return True
    flag = attributes.get("aux_heat")
    if isinstance(flag, bool):
        return flag
    return {"on": True, "off": False}.get(str(flag).lower())


def _preset(name: str | None) -> int | None:
    if name is None:
        return None
    key = name.lower()
    return _PRESETS[key] if key in _PRESETS else 100 + zlib.crc32(key.encode("utf-8")) % 100000


def parse_climate(state, unit: str, ts: int) -> Sample | None:
    """A ``climate`` entity as a Sample (°F); None when Home Assistant cannot reach the thermostat."""
    state = state if isinstance(state, dict) else {}
    attributes = state.get("attributes")
    attributes = attributes if isinstance(attributes, dict) else {}
    raw_mode = state.get("state")
    if raw_mode == "unavailable" or not state:
        return None
    mode = _MODES.get(raw_mode) if isinstance(raw_mode, str) else None

    def temp(key: str) -> float | None:
        value = _number(attributes.get(key))
        if value is None:
            return None
        return round(value * 9 / 5 + 32, 1) if unit == "°C" else value

    target, low, high = temp("temperature"), temp("target_temp_low"), temp("target_temp_high")
    heat_sp = cool_sp = None
    if mode == 1:
        heat_sp = target if target is not None else low
    elif mode == 2:
        cool_sp = target if target is not None else high
    elif mode == 3:
        heat_sp, cool_sp = (low if low is not None else target), high

    action = _text(attributes.get("hvac_action"))
    action = action.lower() if action else None
    running = _RUNNING.get(action) if action else (0 if raw_mode == "off" else None)
    if action in ("aux", "aux_heating", "emergency"):
        running = 1
    fan_mode = _text(attributes.get("fan_mode"))
    if running == 1 or action == "fan" or (fan_mode or "").lower() == "on":
        fan = True
    else:
        fan = False if action in _RUNNING else None
    preset = _text(attributes.get("preset_mode"))
    if preset is None and attributes.get("preset_mode") == "none":
        preset = "none"
    return Sample(
        ts=ts, indoor_temp=temp("current_temperature"), indoor_rh=_number(attributes.get("current_humidity")),
        mode=mode, heat_sp=heat_sp, cool_sp=cool_sp, equipment_status=running, stage=None, fan_running=fan,
        aux_power=_aux(attributes, action), preset_id=_preset(preset),
        hold_active=True if preset and "hold" in preset.lower() else None, action_source=None, status_changed_ts=None,
    )


def parse_power(state) -> float | None:
    """A power sensor's value in watts, or None."""
    state = state if isinstance(state, dict) else {}
    attributes = state.get("attributes")
    unit = attributes.get("unit_of_measurement") if isinstance(attributes, dict) else None
    value = _number(state.get("state"))
    scale = {"W": 1.0, "kW": 1000.0}.get(unit) if isinstance(unit, str) else None
    return None if value is None or scale is None else value * scale


def _changed_at(state) -> float | None:
    try:
        return datetime.fromisoformat(state["last_updated"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def merge_zones(samples: list[Sample]) -> Sample:
    """Several zone thermostats on one unit as one reading: it runs when any zone calls."""
    if len(samples) == 1:
        return samples[0]

    def mean(name: str) -> float | None:
        values = [v for s in samples if (v := getattr(s, name)) is not None]
        return round(sum(values) / len(values), 1) if values else None

    def any_of(name: str):
        values = [v for s in samples if (v := getattr(s, name)) is not None]
        return max(values) if values else None

    modes = [s.mode for s in samples if s.mode]
    return replace(samples[0], indoor_temp=mean("indoor_temp"), indoor_rh=mean("indoor_rh"), heat_sp=mean("heat_sp"),
                   cool_sp=mean("cool_sp"), mode=modes[0] if modes else samples[0].mode,
                   equipment_status=any_of("equipment_status"), fan_running=any_of("fan_running"),
                   aux_power=any_of("aux_power"))


# ---- the thermostat -----------------------------------------------------------------------------------------------------
class HomeAssistantThermostat(base.SourceBase):
    provider = "home_assistant"

    def __init__(self, conn: sqlite3.Connection, http, url: str, token: str | None, entity: str,
                 poll_s: float = POLL_S, now: Callable[[], float] = time.time):
        super().__init__(conn, now=now)
        self.api = HomeAssistantClient(http, url, token) if url and token else None
        self.entity = entity
        self.poll_s = poll_s
        self._unit: str | None = None
        self._previous: tuple[int | None, int | None] | None = None   # (equipment_status, since when)
        self.status.update(source=self.provider, sign_in_hint=SIGN_IN_HINT)

    def _fail(self, message: str, **kind) -> bool:
        self._unit = None   # ask again after trouble: Home Assistant may have been reconfigured
        self.note_error(message, **kind)
        return False

    def _since(self, sample: Sample, state, ts: int) -> int | None:
        """When the running state last changed; None when nobody knows (first reading, or after a gap)."""
        recent = self._last_event is not None and ts - self._last_event <= self.gap_after_s
        previous = self._previous
        if previous is None and recent:
            row = self.conn.execute(
                "SELECT equipment_status, status_changed_ts FROM sample ORDER BY ts DESC, rowid DESC LIMIT 1").fetchone()
            previous = None if row is None else (row[0], row[1])
        if not recent or previous is None or previous[0] is None or sample.equipment_status is None:
            return None
        if previous[0] == sample.equipment_status:
            return previous[1]
        changed = _changed_at(state)
        return int(min(max(changed, self._last_event), ts)) if changed is not None else ts

    async def poll_once(self) -> bool:
        try:
            if self._unit is None:
                self._unit = await self.api.temperature_unit()
            entities = [e.strip() for e in self.entity.split(",") if e.strip()]
            states = [await self.api.state(e) for e in entities]
            ts = int(self.now())
            parsed = [parse_climate(s, self._unit, ts) for s in states]
            if any(p is None for p in parsed):   # a missing zone would look like the unit running less
                missing = ", ".join(e for e, p in zip(entities, parsed) if p is None)
                return self._fail(f"{missing} is unavailable in Home Assistant")
            sample, state = merge_zones(parsed), states[0]
            sample = replace(sample, status_changed_ts=self._since(sample, state, ts))
            self.record(sample)
            self._previous = (sample.equipment_status, sample.status_changed_ts)
            return True
        except AuthFailed as exc:
            return self._fail(str(exc), auth=True)
        except HomeAssistantError as exc:
            return self._fail(str(exc), network="reach" in str(exc))
        except Exception as exc:
            log.exception("could not record a Home Assistant reading")
            return self._fail(f"could not record the reading ({type(exc).__name__}); see the log")

    async def run(self, stop: asyncio.Event) -> None:
        if self.api is None or not self.entity:
            self.note_error("Home Assistant is not set up yet: open the Setup page, enter the address and token, "
                            "choose the thermostat, save and restart")
            await stop.wait()
            return
        await poll_forever(stop, self.poll_once, self.poll_s)


# ---- power --------------------------------------------------------------------------------------------------------------
class HomeAssistantPower:
    """Writes the configured power sensors (circuit -> entity) every ``poll_s`` seconds."""

    def __init__(self, conn: sqlite3.Connection, api: HomeAssistantClient | None, entities: dict[str, str],
                 poll_s: float = POLL_S, now: Callable[[], float] = time.time):
        self.conn = conn
        self.api = api
        self.entities = {circuit: entity for circuit, entity in entities.items() if entity}
        self.poll_s = poll_s
        self.now = now
        self.status: dict = {"last_error": None}

    async def poll_once(self) -> dict[str, float]:
        written: dict[str, float] = {}
        error = None
        for circuit, entity in self.entities.items():
            try:
                watts = parse_power(await self.api.state(entity))
                if watts is not None:
                    base.write_power(self.conn, int(self.now()), circuit, watts)
                    written[circuit] = watts
            except HomeAssistantError as exc:
                error = str(exc)
                if isinstance(exc, AuthFailed) or "reach" in error:
                    break   # the others would fail the same way
            except Exception as exc:
                log.exception("could not record a power reading")
                error = f"could not record the reading ({type(exc).__name__})"
        if error and error != self.status["last_error"]:
            log.warning("home_assistant power: %s", error)
        self.status["last_error"] = error
        return written

    async def run(self, stop: asyncio.Event) -> None:
        if self.api is None or not self.entities:
            self.status["last_error"] = "Home Assistant power is not set up yet (see the Setup page)"
            log.warning(self.status["last_error"])
            await stop.wait()
            return

        async def once() -> bool:
            await self.poll_once()
            return self.status["last_error"] is None

        await poll_forever(stop, once, self.poll_s)
