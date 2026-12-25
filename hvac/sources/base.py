"""The contract every connection follows.

A thermostat source turns readings into ``Sample`` records and hands them to ``SourceBase.record``, which
stores a raw event first and then parses it (so ``replay`` rebuilds them), and records data gaps. A power
source calls ``write_power``. Sources only read; none ever sends a command to a device.

The runner treats the chosen thermostat source as ``ctx.collector``: it needs ``status`` and ``run(stop)``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict

from hvac import collector, config
from hvac.cloud.parse import Sample, same_state

log = logging.getLogger("hvac.sources")

# power(circuit): the outdoor unit / heat pump, the indoor air handler, or the whole house
CIRCUITS = ("heat_pump", "air_handler", "whole_home")
HEARTBEAT_EVERY_S = 290  # keep <= 300 s between stored raw_event / power heartbeats (< 600 s gap cutoff)


def store_sample(conn: sqlite3.Connection, provider: str, sample: Sample, received_at: int) -> int:
    """Raw event first, then the sample row (only if the state changed). Returns the raw event id."""
    ts_i = int(received_at)
    if provider == "csv":
        # Historical CSV imports must never close or delete a live open "thermostat offline" gap.
        payload = {"provider": provider, "sample": asdict(sample)}
        raw_id = collector.store_raw(conn, "live", payload, ts_i)
        prev = collector._latest_sample(conn, ts_i)
        if prev is None or not same_state(sample, prev):
            with conn:
                collector._insert_sample(conn, sample, raw_id)
        return raw_id
    if collector.offline_since(conn) is None:
        prev = collector._latest_sample(conn, ts_i)
        if prev is not None and same_state(sample, prev):
            last_raw = conn.execute(
                "SELECT id, received_at, payload_json FROM raw_event WHERE source = 'live' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if last_raw is not None and 0 <= ts_i - int(last_raw["received_at"]) < HEARTBEAT_EVERY_S:
                try:
                    lp = json.loads(last_raw["payload_json"])
                except ValueError:
                    lp = None
                if isinstance(lp, dict) and lp.get("provider") == provider:
                    return int(last_raw["id"])
    payload = {"provider": provider, "sample": asdict(sample)}
    raw_id = collector.store_raw(conn, "live", payload, ts_i)
    collector.ingest(conn, raw_id, "live", payload, ts_i, "")
    return raw_id


def write_power(conn: sqlite3.Connection, ts: int, circuit: str, watts: float) -> None:
    if circuit not in CIRCUITS:
        raise ValueError(f"unknown circuit {circuit!r}")
    ts_i, w_f = int(ts), float(watts)
    prev = conn.execute(
        "SELECT ts, watts FROM power WHERE circuit = ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (circuit,),
    ).fetchone()
    if prev is not None and prev[1] is not None:
        dt = ts_i - int(prev[0])
        prev_w = float(prev[1])
        if 0 <= dt < HEARTBEAT_EVERY_S and abs(w_f - prev_w) < max(10.0, 0.02 * abs(prev_w)):
            return
    with conn:
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?,?,?)", (ts_i, circuit, w_f))


# What the power poller last made of each circuit, kept in the database so the pages can say why one gives nothing.
POWER_STATUS_KEY = "power_status"
POWER_STATUS_STALE_S = 15 * 60
CIRCUIT_LABELS = {"heat_pump": "Heat pump", "air_handler": "Air handler", "whole_home": "Whole home"}


def set_power_status(conn: sqlite3.Connection, ts: int, circuits: dict[str, dict]) -> None:
    """``circuits``: circuit -> {"entity", "ok", "message"}. Empty forgets the status."""
    config.set_setting(conn, POWER_STATUS_KEY, json.dumps({"ts": int(ts), "circuits": circuits}) if circuits else "")


def try_set_power_status(conn: sqlite3.Connection, ts: int, circuits: dict[str, dict]) -> None:
    """The same for a poller: a status that cannot be written must not stop it."""
    try:
        set_power_status(conn, ts, circuits)
    except sqlite3.Error:
        log.warning("could not store the power sensor status", exc_info=True)


def power_status(conn: sqlite3.Connection, now_s: int) -> list[dict]:
    """[{circuit, label, entity, ok, message, checked}] (``checked`` in epoch ms); empty when none is being read."""
    try:
        stored = json.loads(config.get_setting(conn, POWER_STATUS_KEY) or "{}")
        ts, circuits = int(stored["ts"]), dict(stored["circuits"])
    except (ValueError, KeyError, TypeError):
        return []
    stale = now_s - ts > POWER_STATUS_STALE_S
    return [{"circuit": c, "label": CIRCUIT_LABELS.get(c, c), "entity": v.get("entity"),
             "ok": bool(v.get("ok")) and not stale,
             "message": "it has not been checked lately; is HVAC Insight's power reader running?" if stale
             else v.get("message"), "checked": ts * 1000}
            for c, v in circuits.items()]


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
        row = conn.execute(
            "SELECT id, received_at FROM raw_event WHERE source IN ('live', 'record') ORDER BY received_at DESC, id DESC LIMIT 1"
        ).fetchone()
        self._last_event: int | None = None if row is None else int(row["received_at"])
        self._last_stored_ts: int | None = self._last_event
        self._last_raw_id: int | None = None if row is None else int(row["id"])
        self._last_sample: Sample | None = None
        self._cause = "unknown"

    def _flush_suppressed(self) -> None:
        """Persist the latest suppressed unchanged reading so an outage after a suppressed window never looks longer
        than it was (and never turns a sub-gap outage into a false gap on replay or restart)."""
        if (
            self._last_sample is None
            or self._last_event is None
            or (self._last_stored_ts is not None and self._last_event <= self._last_stored_ts)
        ):
            return
        payload = {"provider": self.provider, "sample": asdict(self._last_sample)}
        raw_id = collector.store_raw(self.conn, "live", payload, self._last_event)
        self._last_raw_id = raw_id
        self._last_stored_ts = self._last_event

    def record(self, sample: Sample) -> None:
        ts = int(self.now())
        if (
            self._last_stored_ts is not None
            and ts - self._last_stored_ts > self.gap_after_s
            and self._last_event is not None
            and self._last_event > self._last_stored_ts
        ):
            self._flush_suppressed()
        heard = collector.note_heard(self.conn, self._last_event, ts, self._cause, self.gap_after_s)
        raw_id = store_sample(self.conn, self.provider, sample, ts)
        if raw_id != self._last_raw_id:
            self._last_raw_id = raw_id
            self._last_stored_ts = ts
        self._last_event = heard
        self._last_sample = sample
        self._cause = "unknown"
        self.status.update(connected=True, last_event_ts=ts, last_error=None, auth_failed=False)

    def note_error(self, message: str, *, auth: bool = False, network: bool = False) -> None:
        try:
            self._flush_suppressed()
        except sqlite3.Error:
            log.debug("could not flush suppressed heartbeat before error", exc_info=True)
        self._cause = "sign-in" if auth else "network" if network else "cloud"
        self.status.update(connected=False, last_error=message, auth_failed=auth or self.status["auth_failed"])
        log.warning("%s: %s", self.provider, message)

    async def run(self, stop: asyncio.Event) -> None:
        raise NotImplementedError
