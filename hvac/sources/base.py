"""The contract every connection follows.

A thermostat source turns readings into ``Sample`` records and hands them to ``SourceBase.record``, which
stores a raw event first and then parses it (so ``replay`` rebuilds them), and records data gaps. A power
source calls ``write_power``. Sources only read; none ever sends a command to a device.

The runner treats the chosen thermostat source as ``ctx.collector``: it needs ``status`` and ``run(stop)``.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict

from hvac import collector
from hvac.cloud.parse import Sample

log = logging.getLogger("hvac.sources")

# power(circuit): the outdoor unit / heat pump, the indoor air handler, or the whole house
CIRCUITS = ("heat_pump", "air_handler", "whole_home")


def store_sample(conn: sqlite3.Connection, provider: str, sample: Sample, received_at: int) -> int:
    """Raw event first, then the sample row (only if the state changed). Returns the raw event id."""
    payload = {"provider": provider, "sample": asdict(sample)}
    raw_id = collector.store_raw(conn, "live", payload, received_at)
    collector.ingest(conn, raw_id, "live", payload, received_at, "")
    return raw_id


def write_power(conn: sqlite3.Connection, ts: int, circuit: str, watts: float) -> None:
    if circuit not in CIRCUITS:
        raise ValueError(f"unknown circuit {circuit!r}")
    with conn:
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?,?,?)", (int(ts), circuit, float(watts)))


class SourceBase:
    """A thermostat source. Subclasses implement ``run(stop)`` and call ``record`` / ``note_error``."""

    provider = "base"

    def __init__(self, conn: sqlite3.Connection, gap_after_s: int = 600, now: Callable[[], float] = time.time):
        self.conn = conn
        self.gap_after_s = gap_after_s
        self.now = now
        self.status: dict = {
            "connected": False, "last_event_ts": None, "last_error": None, "auth_failed": False,
            "parse_error_ts": [],
        }
        row = conn.execute("SELECT MAX(received_at) FROM raw_event WHERE source IN ('live', 'record')").fetchone()
        self._last_event: int | None = row[0]
        self._cause = "unknown"

    def record(self, sample: Sample) -> None:
        ts = int(self.now())
        if self._last_event is not None and ts - self._last_event > self.gap_after_s:
            with self.conn:
                self.conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)",
                                  (self._last_event, ts, self._cause))
        store_sample(self.conn, self.provider, sample, ts)
        self._last_event = ts
        self._cause = "unknown"
        self.status.update(connected=True, last_event_ts=ts, last_error=None, auth_failed=False)

    def note_error(self, message: str, *, auth: bool = False, network: bool = False) -> None:
        self._cause = "sign-in" if auth else "network" if network else "cloud"
        self.status.update(connected=False, last_error=message, auth_failed=auth or self.status["auth_failed"])
        log.warning("%s: %s", self.provider, message)

    async def run(self, stop: asyncio.Event) -> None:
        raise NotImplementedError
