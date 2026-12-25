"""Which connections the settings ask for, and the objects that run them."""
from __future__ import annotations

import asyncio
import contextlib
import sqlite3

import aiohttp

from hvac import config
from hvac.sources import base
from hvac.sources import home_assistant as ha
from hvac.sources import shelly

THERMOSTAT_SOURCES = ("smarthvac", "home_assistant", "csv")
POWER_SOURCES = ("none", "home_assistant", "shelly")
HA_POWER_KEYS = {"heat_pump": "ha_power_heat_pump", "air_handler": "ha_power_air_handler",
                 "whole_home": "ha_power_whole_home"}
SHELLY_CHANNEL_KEYS = {"heat_pump": "shelly_heat_pump_channel", "air_handler": "shelly_air_handler_channel"}
CONNECTION_KEYS = ("thermostat_source", "power_source", "ha_url", "ha_climate_entity", *HA_POWER_KEYS.values(),
                   "shelly_host", *SHELLY_CHANNEL_KEYS.values())


def clean_setting(key: str, text: str) -> str:
    """The text to store for a connection setting (ValueError with a plain reason)."""
    text = text.strip()
    if key in ("thermostat_source", "power_source"):
        choices = THERMOSTAT_SOURCES if key == "thermostat_source" else POWER_SOURCES
        if text not in choices:
            raise ValueError("must be one of " + ", ".join(choices))
        return text
    if key in SHELLY_CHANNEL_KEYS.values():
        return shelly.clean_channel(text)
    if not text:
        return ""
    if key == "ha_url":
        return ha.clean_url(text)
    if key == "ha_climate_entity":   # several zone thermostats on one unit are separated by commas
        return ",".join(ha.clean_entity(part.strip(), "climate") for part in text.split(",") if part.strip())
    if key in HA_POWER_KEYS.values():
        return ha.clean_entity(text, "sensor")
    if key == "shelly_host":
        return shelly.clean_host(text)
    return text


def snapshot(conn: sqlite3.Connection) -> dict[str, str]:
    return {key: config.get_setting(conn, key) for key in CONNECTION_KEYS}


@contextlib.asynccontextmanager
async def http_session(shared=None):
    """The running app's HTTP session, or a short-lived one (for the Setup page's device queries)."""
    if shared is not None:
        yield shared
        return
    from hvac.runner import build_connector

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15), connector=build_connector()) as session:
        yield session


class NoLiveSource:
    """The thermostat "connection" when readings only come from imported files."""

    def __init__(self):
        self.status: dict = {
            "connected": False, "last_event_ts": None, "last_error": None, "auth_failed": False,
            "parse_error_ts": [], "live": False, "source": "csv",
        }

    async def run(self, stop: asyncio.Event) -> None:
        await stop.wait()


def _ha_client(conn: sqlite3.Connection, http) -> ha.HomeAssistantClient | None:
    url = config.get_setting(conn, "ha_url")
    # without a token too: the pollers wait for one to be saved
    return ha.HomeAssistantClient(http, url, ha.load_token(url, saved_url=url)) if url else None


def build_thermostat(conn: sqlite3.Connection, http):
    """The object the runner treats as ``ctx.collector`` (``status`` and ``run(stop)``)."""
    kind = config.get_setting(conn, "thermostat_source")
    if kind == "csv":
        return NoLiveSource()
    if kind == "home_assistant":
        url = config.get_setting(conn, "ha_url")
        token = ha.load_token(url, saved_url=url) if url else None
        return ha.HomeAssistantThermostat(conn, http, url, token, config.get_setting(conn, "ha_climate_entity"))
    from hvac.cloud.client import CieloClient
    from hvac.collector import Collector

    client = CieloClient(http, config.data_dir() / "session.json")
    return Collector(conn, client, config.get_setting(conn, "device_mac"))


def build_power(conn: sqlite3.Connection, http):
    """The power poller the settings ask for, or None."""
    kind = config.get_setting(conn, "power_source")
    if kind == "none":
        base.set_power_status(conn, 0, {})   # nothing is being checked: forget what an earlier choice said
    if kind == "home_assistant":
        entities = {circuit: config.get_setting(conn, key) for circuit, key in HA_POWER_KEYS.items()}
        return ha.HomeAssistantPower(conn, _ha_client(conn, http), entities)
    if kind == "shelly":
        try:
            client = shelly.ShellyClient(http, config.get_setting(conn, "shelly_host"))
        except ValueError:
            client = None
        channels = {circuit: config.get_setting(conn, key) for circuit, key in SHELLY_CHANNEL_KEYS.items()}
        return shelly.ShellyPower(conn, client, channels)
    return None
