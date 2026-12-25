"""Thermostat and power readings from Home Assistant's REST API.

Only ``GET /api/config`` and ``GET /api/states[/<entity>]`` are ever sent, so nothing in Home Assistant can be changed.
The long-lived access token is a file in the data folder (never a setting), bound to the address it was given for:
it is not sent anywhere else, and redirects are not followed with it.
"""
from __future__ import annotations

import asyncio
import json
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
from hvac.analysis.direction import MARKS, direction_of, mark
from hvac.cloud.parse import Sample
from hvac.sources import base
from hvac.sources.poll import poll_forever

log = logging.getLogger("hvac.sources.home_assistant")

POLL_S = 30
TOKEN_FILE = "ha_token"
_TOKEN = re.compile(r"^[!-~]{1,4096}$")   # printable ASCII without spaces: what can go in a header

_MODES = {"off": 0, "fan_only": 0, "heat": 1, "cool": 2, "dry": 2, "heat_cool": 3, "auto": 3}
_RUNNING = {"heating": 1, "cooling": 1, "preheating": 1, "defrosting": 1, "drying": 1, "idle": 0, "off": 0, "fan": 0}
_PRESETS = {"none": 0, "home": 1, "away": 2, "sleep": 3, "eco": 4, "boost": 5, "comfort": 6, "activity": 7,
            "away_indefinitely": 8, "temp": 9, "vacation": 10}
_HOLDS = ("temp", "vacation", "away_indefinitely", "indefinite", "next_transition")   # ecobee's names for a hold
PRESET_NAMES_KEY = "preset_names"   # setting: {preset id: the name Home Assistant gave}
_HEATING_ACTIONS = ("heating", "preheating", "defrosting", "aux", "aux_heating", "emergency")
TEMP_RANGE_F = (-60.0, 160.0)
MAX_WATTS = 100_000.0
NOISE_WATTS = 5.0   # a CT clamp at rest can read a few watts below zero
_NO_VALUE = (None, "", "unknown", "unavailable", "none")

SIGN_IN_HINT = ("Home Assistant refused the access token. Open the Setup page, paste a new long-lived access token and "
                "save; it is used within a minute.")


class HomeAssistantError(Exception):
    """A plain reason, safe to show and log (it never carries the token)."""


class AuthFailed(HomeAssistantError):
    pass


# ---- the address and the token ------------------------------------------------------------------------------------------
def clean_url(text: str) -> str:
    """An http(s) address without credentials, query or fragment; no trailing slash. ValueError otherwise."""
    import ipaddress

    text = (text or "").strip()
    problem = "give the address as http://... or https://..., for example http://homeassistant.local:8123"
    if not text or any(c.isspace() or ord(c) < 32 for c in text) or "?" in text or "#" in text:
        raise ValueError(problem)
    parts = urlsplit(text)
    parts.port  # noqa: B018  (raises ValueError for a port that is not a number up to 65535)
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        raise ValueError(problem)
    try:
        ip = ipaddress.ip_address(parts.hostname.split("%", 1)[0])
    except ValueError:
        ip = None
    if ip is not None:
        mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
        if ip.is_link_local or ip == ipaddress.ip_address("fd00:ec2::254") or (mapped is not None and mapped.is_link_local):
            raise ValueError("link-local or cloud metadata addresses are not allowed")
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
    import tempfile

    path = _token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=TOKEN_FILE + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{token}\n{origin}\n")
        try:
            os.chmod(temp_name, 0o600)
        except OSError:
            pass
        for attempt in range(5):
            try:
                os.replace(temp_name, path)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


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
TEMP_UNIT_TTL_S = 3600


class HomeAssistantClient:
    def __init__(self, http, url: str, token: str | None, now: Callable[[], float] = time.time):
        self.http = http
        self.url = url.rstrip("/")
        self._token = token
        self._now = now
        self._cached_unit: str | None = None
        self._cached_unit_at: float | None = None
        self._from_file: bool = bool(token) and _token_path().exists() and load_token(self.url, saved_url=self.url) == token

    def refresh_token(self) -> bool:
        """Take up the token saved for this address, if there is one; True when the token changed.
        Clears a file-backed token from memory if the token file is deleted. For the long-running pollers,
        so that a token saved (or deleted) on the Setup page works without a restart."""
        saved = load_token(self.url, saved_url=self.url)
        if saved is None:
            if self._from_file and not _token_path().exists():
                self._token = None
                self._cached_unit = None
                self._cached_unit_at = None
                self._from_file = False
            return False
        changed = saved != self._token
        self._from_file = True
        if changed:
            self._token = saved
            self._cached_unit = None
            self._cached_unit_at = None
        return changed

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    async def get(self, path: str):
        if not self._token:
            raise AuthFailed("Home Assistant access token is missing")
        try:
            async with self.http.get(self.url + path, headers={"Authorization": f"Bearer {self._token}"},
                                     allow_redirects=False) as response:
                status = response.status
                if status == 200:
                    if hasattr(response, "content") and hasattr(response.content, "read"):
                        raw = await response.content.read(10 * 1024 * 1024 + 1)
                        if len(raw) > 10 * 1024 * 1024:
                            raise HomeAssistantError("Home Assistant response was too large")
                        body = json.loads(raw)
                    else:
                        body = await response.json(content_type=None)
                else:
                    body = None
        except HomeAssistantError:
            raise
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

    def has_cached_unit(self) -> bool:
        now_t = float(self._now())
        return (
            self._cached_unit in ("°C", "°F")
            and self._cached_unit_at is not None
            and 0 <= now_t - self._cached_unit_at < TEMP_UNIT_TTL_S
        )

    async def temperature_unit(self, *, force: bool = False) -> str:
        if not force and self.has_cached_unit():
            return self._cached_unit  # type: ignore[return-value]
        body = await self.get("/api/config")
        units = body.get("unit_system") if isinstance(body, dict) else None
        unit = units.get("temperature") if isinstance(units, dict) else None
        if unit not in ("°C", "°F"):
            raise HomeAssistantError("Home Assistant did not say which temperature unit it uses")
        self._cached_unit = unit
        self._cached_unit_at = float(self._now())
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


def _equipment(attributes: dict) -> set[str] | None:
    """What ecobee says is running ("heatPump,auxHeat1,fan") as lower-case names; None when not told."""
    running = attributes.get("equipment_running")
    if not isinstance(running, str):
        return None
    return {name.strip().lower() for name in running.split(",") if name.strip()}


def _direction(equipment: set[str] | None, action: str | None) -> str | None:
    """Whether the compressor or backup heat is heating or cooling right now. The equipment names win: ecobee also has
    humidifiers, dehumidifiers and water heaters ("compHotWater"), none of which count."""
    if equipment is not None:
        if any(n.startswith("compcool") for n in equipment):
            return "cool"
        return "heat" if any(n.startswith(("heatpump", "auxheat")) for n in equipment) else None
    if action == "cooling":
        return "cool"
    return "heat" if action in _HEATING_ACTIONS else None


def _aux(attributes: dict, action: str | None) -> bool | None:
    equipment = _equipment(attributes)
    if equipment is not None:
        return any(n.startswith("auxheat") for n in equipment)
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


def _held(preset: str | None) -> bool | None:
    key = (preset or "").lower()
    return True if key in _HOLDS or "hold" in key else None


def _stage(equipment: set[str] | None, running: int | None) -> int | None:
    """Active conditioning stage from ``equipment_running`` (e.g. ``heatPump2``, ``compCool2``, ``auxHeat2``)."""
    if equipment is None or running != 1:
        return None
    if any(n.startswith(("heatpump2", "compcool2", "auxheat2", "heatpump3", "compcool3", "auxheat3")) for n in equipment):
        return 2
    if any(n.startswith(("heatpump", "compcool", "auxheat")) for n in equipment):
        return 1
    return None


def _within(value: float | None, low: float, high: float) -> float | None:
    return value if value is not None and low <= value <= high else None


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
        return _within(round(value * 9 / 5 + 32, 1) if unit == "°C" else value, *TEMP_RANGE_F)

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
    equipment = _equipment(attributes)
    direction = _direction(equipment, action)
    if equipment is not None:
        running = int(direction is not None)
    else:   # "drying" counts here: without names it is the compressor of a mini split in dry mode
        running = _RUNNING.get(action) if action else (0 if raw_mode in ("off", "fan_only") else None)
        if action in ("aux", "aux_heating", "emergency"):
            running = 1
    stage = _stage(equipment, running)
    fan_mode = _text(attributes.get("fan_mode"))
    if running == 1 or action == "fan" or "fan" in (equipment or ()) or (fan_mode or "").lower() == "on":
        fan = True
    else:
        fan = False if equipment is not None or action in _RUNNING else None
    preset = _text(attributes.get("preset_mode"))
    if preset is None and attributes.get("preset_mode") == "none":
        preset = "none"
    return Sample(
        ts=ts, indoor_temp=temp("current_temperature"),
        indoor_rh=_within(_number(attributes.get("current_humidity")), 0.0, 100.0),
        mode=mode, heat_sp=heat_sp, cool_sp=cool_sp, equipment_status=running, stage=stage, fan_running=fan,
        aux_power=_aux(attributes, action), preset_id=_preset(preset),
        hold_active=_held(preset), action_source=mark(direction), status_changed_ts=None,
    )


def read_power(state) -> tuple[float | None, str]:
    """(watts, "") from a power sensor's state, or (None, why there is no reading)."""
    state = state if isinstance(state, dict) else {}
    attributes = state.get("attributes")
    unit = attributes.get("unit_of_measurement") if isinstance(attributes, dict) else None
    raw = state.get("state")
    if raw in ("unavailable", "unknown", None, ""):
        return None, f"Home Assistant reports it {'unknown' if raw == 'unknown' else 'unavailable'}"
    value = _number(raw)
    scale = {"W": 1.0, "kW": 1000.0}.get(unit) if isinstance(unit, str) else None
    if scale is None:
        return None, f"it is not a power sensor: its unit is {unit or 'missing'}, not W or kW"
    if value is None:
        return None, "its value is not a number"
    watts = value * scale
    if -NOISE_WATTS <= watts < 0:
        return 0.0, ""
    if not 0 <= watts <= MAX_WATTS:
        hint = " (is a clamp the wrong way round?)" if watts < 0 else ""
        return None, f"it reads {watts:.0f} W, which is not a plausible power draw{hint}"
    return watts, ""


def parse_power(state) -> float | None:
    """A power sensor's value in watts, or None."""
    return read_power(state)[0]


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

    # one unit does one thing: a calling zone says which; idle zones set to different modes are as good as auto
    calling = next((s for s in samples if s.equipment_status == 1 and direction_of(s.action_source)), None)
    modes = sorted({s.mode for s in samples if s.mode})
    if calling is not None:
        mode = calling.mode or (1 if direction_of(calling.action_source) == "heat" else 2)
    elif len(modes) > 1:
        mode = 3
    else:
        mode = modes[0] if modes else samples[0].mode
    return replace(samples[0], indoor_temp=mean("indoor_temp"), indoor_rh=mean("indoor_rh"), heat_sp=mean("heat_sp"),
                   cool_sp=mean("cool_sp"), mode=mode, equipment_status=any_of("equipment_status"),
                   stage=any_of("stage"),
                   fan_running=any_of("fan_running"), aux_power=any_of("aux_power"), hold_active=any_of("hold_active"),
                   action_source=None if calling is None else calling.action_source)


# ---- the thermostat -----------------------------------------------------------------------------------------------------
class HomeAssistantThermostat(base.SourceBase):
    provider = "home_assistant"

    def __init__(self, conn: sqlite3.Connection, http, url: str, token: str | None, entity: str,
                 poll_s: float = POLL_S, now: Callable[[], float] = time.time):
        super().__init__(conn, now=now)
        self.api = HomeAssistantClient(http, url, token, now=now) if url else None
        self.entity = entity
        self.poll_s = poll_s
        # which way the equipment last ran: carried onto idle readings in auto
        row = conn.execute("SELECT action_source FROM sample WHERE action_source IN (?, ?) ORDER BY ts DESC, rowid DESC "
                           "LIMIT 1", MARKS).fetchone()
        self._mark: str | None = None if row is None else row[0]
        self._previous: tuple[int | None, int | None] | None = None   # (equipment_status, since when)
        self.status.update(source=self.provider, sign_in_hint=SIGN_IN_HINT)

    def _fail(self, message: str, **kind) -> bool:
        self.note_error(message, **kind)
        return False

    def _since(self, sample: Sample, states, ts: int) -> int | None:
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
        zone_states = states if isinstance(states, list) else [states]
        times = [t for st in zone_states if (t := _changed_at(st)) is not None]
        changed = max(times) if times else None
        return int(min(max(changed, self._last_event), ts)) if changed is not None else ts

    def _remember_presets(self, states) -> None:
        """Keep the name behind each preset number, for the pages."""
        found = {}
        for state in states:
            attributes = state.get("attributes") if isinstance(state, dict) else None
            name = _text(attributes.get("preset_mode")) if isinstance(attributes, dict) else None
            if name is not None:
                found[str(_preset(name))] = name[:60]
        if not found:
            return
        try:
            known = json.loads(config.get_setting(self.conn, PRESET_NAMES_KEY) or "{}")
        except ValueError:
            known = {}
        merged = known | found
        if merged != known:
            config.set_setting(self.conn, PRESET_NAMES_KEY, json.dumps(merged, sort_keys=True))

    async def poll_once(self) -> bool:
        try:
            self.api.refresh_token()
            was_cached = self.api.has_cached_unit()
            unit = await self.api.temperature_unit()
            entities = [e.strip() for e in self.entity.split(",") if e.strip()]
            states = [await self.api.state(e) for e in entities]
            ts = int(self.now())
            parsed = [parse_climate(s, unit, ts) for s in states]
            if any(p is None for p in parsed):   # a missing zone would look like the unit running less
                missing = ", ".join(e for e, p in zip(entities, parsed) if p is None)
                return self._fail(f"{missing} is unavailable in Home Assistant")
            if was_cached:
                suspect_c = unit == "°F" and any(
                    (p.heat_sp is not None and p.heat_sp < 40.0)
                    or (p.cool_sp is not None and p.cool_sp < 45.0)
                    or (p.indoor_temp is not None and p.indoor_temp < 40.0)
                    for p in parsed if p is not None
                )
                suspect_f = unit == "°C" and any(
                    (p.heat_sp is not None and p.heat_sp > 105.0)
                    or (p.cool_sp is not None and p.cool_sp > 110.0)
                    or (p.indoor_temp is not None and p.indoor_temp > 110.0)
                    for p in parsed if p is not None
                )
                if suspect_c or suspect_f:
                    refreshed_unit = await self.api.temperature_unit(force=True)
                    if refreshed_unit != unit:
                        unit = refreshed_unit
                        parsed = [parse_climate(s, unit, ts) for s in states]
                        if any(p is None for p in parsed):
                            missing = ", ".join(e for e, p in zip(entities, parsed) if p is None)
                            return self._fail(f"{missing} is unavailable in Home Assistant")
            sample = merge_zones(parsed)
            if sample.action_source is not None:
                self._mark = sample.action_source
            elif sample.mode == 3:
                sample = replace(sample, action_source=self._mark)
            self._remember_presets(states)
            sample = replace(sample, status_changed_ts=self._since(sample, states, ts))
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
        missing = ("Home Assistant is not set up yet: open the Setup page, enter the address and token, "
                   "choose the thermostat, save and restart")
        if self.api is None or not self.entity:
            self.note_error(missing)
            await stop.wait()
            return
        if not self.api.has_token and not self.api.refresh_token():
            self.note_error("there is no Home Assistant access token yet: open the Setup page, paste one and save")
            if not await _wait_for_token(self.api, stop, self.poll_s):
                return
        await poll_forever(stop, self.poll_once, self.poll_s, changed=self.api.refresh_token)


async def _wait_for_token(api: HomeAssistantClient, stop: asyncio.Event, poll_s: float) -> bool:
    """Wait until a token is saved; False if asked to stop first."""
    while not stop.is_set():
        if api.refresh_token():
            return True
        try:
            await asyncio.wait_for(stop.wait(), poll_s)
        except TimeoutError:
            pass
    return False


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
        circuits = {circuit: {"entity": entity, "ok": False, "message": "not checked"}
                    for circuit, entity in self.entities.items()}
        if self.api is not None:
            self.api.refresh_token()
        for circuit, entity in self.entities.items():
            try:
                watts, why = read_power(await self.api.state(entity))
                if watts is not None:
                    base.write_power(self.conn, int(self.now()), circuit, watts)
                    written[circuit] = watts
                    why = f"reading {watts:.0f} W"
                circuits[circuit].update(ok=watts is not None, message=why)
            except HomeAssistantError as exc:
                error = str(exc)
                circuits[circuit]["message"] = error
                if isinstance(exc, AuthFailed) or "reach" in error:
                    for later in circuits.values():
                        if later["message"] == "not checked":
                            later["message"] = error
                    break   # the others would fail the same way
            except Exception as exc:
                log.exception("could not record a power reading")
                error = f"could not record the reading ({type(exc).__name__})"
                circuits[circuit]["message"] = error
        if error and error != self.status["last_error"]:
            log.warning("home_assistant power: %s", error)
        self.status["last_error"] = error
        base.try_set_power_status(self.conn, int(self.now()), circuits)
        return written

    async def run(self, stop: asyncio.Event) -> None:
        if self.api is None or not self.entities:
            self.status["last_error"] = "Home Assistant power is not set up yet (see the Setup page)"
            log.warning(self.status["last_error"])
            await stop.wait()
            return
        if not self.api.has_token and not self.api.refresh_token():
            why = "there is no Home Assistant access token yet (see the Setup page)"
            self.status["last_error"] = why
            base.try_set_power_status(self.conn, int(self.now()), {
                circuit: {"entity": entity, "ok": False, "message": why} for circuit, entity in self.entities.items()})
            if not await _wait_for_token(self.api, stop, self.poll_s):
                return

        async def once() -> bool:
            await self.poll_once()
            return self.status["last_error"] is None

        await poll_forever(stop, once, self.poll_s, changed=self.api.refresh_token)
