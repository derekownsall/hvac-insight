"""Power from a Shelly monitor on the local network. Read-only GET requests.

Generation 1 devices answer ``/status`` (``emeters`` for the EM and 3EM, ``meters`` for plugs and relays); Gen2 and
later answer ``/rpc/Shelly.GetStatus``, which holds the same readings as ``EM.GetStatus``, ``EM1.GetStatus``,
``Switch.GetStatus`` and ``PM1.GetStatus`` in one request. ``/shelly`` says which generation it is.

A channel is a number (0 is the first clamp or relay), ``a``/``b``/``c`` for the phases of a three-phase meter,
or ``total`` for their sum.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
import time
from collections.abc import Callable

from hvac.sources import base
from hvac.sources.poll import poll_forever

log = logging.getLogger("hvac.sources.shelly")

POLL_S = 30
_HOST = re.compile(r"^(?:[A-Za-z0-9](?:[A-Za-z0-9\-.]{0,251}[A-Za-z0-9.])?|\[[0-9A-Fa-f:]+\])(?::\d{1,5})?$")
_CHANNEL = re.compile(r"^(?:\d{1,2}|a|b|c|total)$")
_PHASES = ("a", "b", "c")


class ShellyError(Exception):
    pass


def clean_host(text: str) -> str:
    """An IP address or host name, optionally with a port; a pasted http:// in front is dropped."""
    import ipaddress

    text = (text or "").strip()
    text = re.sub(r"^https?://", "", text, flags=re.IGNORECASE).rstrip("/")
    if not _HOST.match(text):
        raise ValueError("give the Shelly's address on your network, such as 192.168.1.50")
    if text.startswith("["):
        end_bracket = text.find("]")
        host_only = text[1:end_bracket]
        rest = text[end_bracket + 1:]
        port_text = rest[1:] if rest.startswith(":") else ""
    else:
        host_only, _, port_text = text.partition(":")
    if port_text:
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ValueError("port must be between 1 and 65535")
    try:
        ip = ipaddress.ip_address(host_only.split("%", 1)[0])
    except ValueError:
        ip = None
    if ip is not None:
        mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
        if ip.is_link_local or ip == ipaddress.ip_address("fd00:ec2::254") or (mapped is not None and mapped.is_link_local):
            raise ValueError("link-local or cloud metadata addresses are not allowed")
    return text


def clean_channel(text: str) -> str:
    text = (text or "").strip().lower()
    if text and not _CHANNEL.match(text):
        raise ValueError("the channel is a number such as 0 or 1, a phase a, b or c, or total")
    return text


def _watts(source, key: str) -> float | None:
    if not isinstance(source, dict) or source.get("is_valid") is False:
        return None
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _gen1(status: dict, channel: str) -> float | None:
    meters = status.get("emeters") or status.get("meters")
    if not isinstance(meters, list):
        return None
    if channel == "total":
        values = [_watts(m, "power") for m in meters]
        return sum(values) if values and None not in values else None
    index = _PHASES.index(channel) if channel in _PHASES else int(channel)
    return _watts(meters[index], "power") if index < len(meters) else None


def _gen2(status: dict, channel: str) -> float | None:
    three_phase = status.get("em:0")
    if channel == "total":
        return _watts(three_phase, "total_act_power")
    if channel in _PHASES:
        return _watts(three_phase, f"{channel}_act_power")
    index = int(channel)
    if f"em1:{index}" in status:
        return _watts(status[f"em1:{index}"], "act_power")
    if isinstance(three_phase, dict) and index < 3:
        return _watts(three_phase, f"{_PHASES[index]}_act_power")
    for component in ("pm1", "switch"):
        if f"{component}:{index}" in status:
            return _watts(status[f"{component}:{index}"], "apower")
    return None


class ShellyClient:
    def __init__(self, http, host: str):
        self.http = http
        self.base = "http://" + clean_host(host)
        self._generation: int | None = None

    async def _get(self, path: str) -> dict:
        try:
            async with self.http.get(self.base + path, allow_redirects=False) as response:
                status = response.status
                if status == 200:
                    if hasattr(response, "content") and hasattr(response.content, "read"):
                        raw = await response.content.read(512 * 1024 + 1)
                        if len(raw) > 512 * 1024:
                            raise ShellyError("the Shelly response was too large")
                        body = json.loads(raw)
                    else:
                        body = await response.json(content_type=None)
                else:
                    body = None
        except ShellyError:
            raise
        except ValueError:
            raise ShellyError("did not understand the answer; is this the address of a Shelly?") from None
        except Exception as exc:
            raise ShellyError(f"could not reach the Shelly ({type(exc).__name__})") from None
        if status == 401:
            raise ShellyError("the Shelly asks for a password; turn authentication off in its settings")
        if status != 200:
            raise ShellyError(f"the Shelly answered HTTP {status}")
        if not isinstance(body, dict):
            raise ShellyError("did not understand the answer; is this the address of a Shelly?")
        return body

    async def read(self, channels: dict[str, str]) -> dict[str, float]:
        """Watts per circuit for the circuits that have a channel and a reading."""
        if self._generation is None:
            info = await self._get("/shelly")
            generation = info.get("gen", 1)
            self._generation = generation if isinstance(generation, int) else 1
        try:
            if self._generation >= 2:
                status, pick = await self._get("/rpc/Shelly.GetStatus"), _gen2
            else:
                status, pick = await self._get("/status"), _gen1
        except ShellyError:
            self._generation = None  # device at this IP may have been replaced
            raise
        out = {}
        for circuit, channel in channels.items():
            watts = pick(status, clean_channel(channel)) if channel else None
            if watts is not None:
                if -5.0 <= watts < 0:
                    watts = 0.0
                elif not (0.0 <= watts <= 50000.0):
                    continue
                out[circuit] = watts
        return out


class ShellyPower:
    def __init__(self, conn: sqlite3.Connection, client: ShellyClient | None, channels: dict[str, str],
                 poll_s: float = POLL_S, now: Callable[[], float] = time.time):
        self.conn = conn
        self.client = client
        self.channels = {circuit: channel for circuit, channel in channels.items() if channel}
        self.poll_s = poll_s
        self.now = now
        self.status: dict = {"last_error": None}

    async def poll_once(self) -> bool:
        error = None
        found: dict[str, float] = {}
        try:
            found = await self.client.read(self.channels)
            for circuit, watts in found.items():
                base.write_power(self.conn, int(self.now()), circuit, watts)
        except ShellyError as exc:
            error = str(exc)
        except Exception as exc:
            log.exception("could not record a Shelly reading")
            error = f"could not record the reading ({type(exc).__name__})"
        if error and error != self.status["last_error"]:
            log.warning("shelly: %s", error)
        self.status["last_error"] = error
        base.try_set_power_status(self.conn, int(self.now()), {
            circuit: {"entity": f"Shelly channel {channel}", "ok": circuit in found and error is None,
                      "message": error or (f"reading {found[circuit]:.0f} W" if circuit in found
                                           else "the Shelly has no reading for this channel")}
            for circuit, channel in self.channels.items()})
        return error is None

    async def run(self, stop: asyncio.Event) -> None:
        if self.client is None or not self.channels:
            self.status["last_error"] = "the Shelly is not set up yet (see the Setup page)"
            log.warning(self.status["last_error"])
            await stop.wait()
            return
        await poll_forever(stop, self.poll_once, self.poll_s)
