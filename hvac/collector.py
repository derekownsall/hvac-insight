"""Collector: websocket live feed + periodic record poll -> raw events -> samples.

Order of work for every message: store the raw event first, then parse. A parser
bug can therefore never lose data, and `replay` can rebuild every derived row.
This module only reads from the cloud (the keep-alive "ping" goes through
`hvac.cloud.client.ping`).
"""
from __future__ import annotations

import asyncio
import bisect
import json
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dataclasses import replace
import aiohttp

from hvac import config
from hvac.analysis.direction import AUTO, direction_of
from hvac.cloud.client import AuthError, CieloClient, CloudError, ping, pong, redact
from hvac.cloud.parse import Sample, config_snapshot, is_offline, mac_matches, parse_live, parse_record, same_state

log = logging.getLogger("hvac.collector")

SPIKE_TZ = "America/New_York"
SPIKE_SOURCE = {"ws_in": "live", "rest_device": "record", "discover_device": "record"}
THERMOSTAT_TYPE = "THERMOSTAT-ECO"
WS_SILENT_S = 1800  # no websocket frame at all for this long: assume the connection is half-open and reconnect
STABLE_S = 60  # a connection must last this long before the reconnect delay starts over
STALE_WINDOW_S = 3600  # an update older than the stored one is dropped only if it arrives this soon
_CAUSE_RANK = {"unknown": 0, "network": 1, "cloud": 2, "sign-in": 3}
MIN_PLAUSIBLE_TS = 1735689600  # 2025-01-01 UTC: a PC clock before this is not set (the app did not exist)
CLOCK_SLACK_S = 300            # a stamp this much later than the clock is from the future: the clock was wrong
_RECENT_EVENTS = 2000          # how far back (in messages) to look for the newest believable one
OFFLINE_CAUSE = "thermostat offline"
_CSV_ROW = '{"provider": "csv",%'   # how a stored row of an imported CSV file begins
_CONFIG_PREFIX = "Thermostat configuration changed: "
_CONFIG_DETAILS = "Detected from the device record; see config_change for old and new values."
REBUILD_PENDING_KEY = "rebuild_pending"  # setting: a replay ran; the next analysis run rebuilds every day


def _norm_mac(v) -> str:
    return str(v).upper().replace(":", "").replace("-", "") if v is not None else ""


# ---- gaps and the PC clock ---------------------------------------------------
def offline_since(conn: sqlite3.Connection) -> int | None:
    """Since when the thermostat has been offline (an open gap), or None."""
    return conn.execute("SELECT MIN(start_ts) FROM gap WHERE end_ts IS NULL AND cause = ?", (OFFLINE_CAUSE,)).fetchone()[0]


def _newest_heard(conn: sqlite3.Connection, limit: int, before_id: int | None) -> int | None:
    return conn.execute(
        "SELECT MAX(received_at) FROM (SELECT received_at FROM raw_event WHERE source IN ('live', 'record')"
        " AND id < ? AND received_at BETWEEN ? AND ? ORDER BY id DESC LIMIT ?)",
        (before_id if before_id is not None else 2**62, MIN_PLAUSIBLE_TS, limit, _RECENT_EVENTS),
    ).fetchone()[0]


def note_heard(
    conn: sqlite3.Connection, last: int | None, ts: int, cause: str, gap_after_s: int, before_id: int | None = None
) -> int | None:
    """A message arrived at ``ts`` (by the PC clock): record the silence before it as a gap. Returns the new
    "last heard" time. ``before_id``: the raw row of this message, if it is already stored.

    The PC clock can be wrong. An unset clock is ignored; a clock put back makes no gap; and once a clock that ran
    ahead is right again, the gap it made (one that spans the present, which is impossible) is removed."""
    if ts < MIN_PLAUSIBLE_TS:
        return last
    if conn.execute("SELECT 1 FROM gap WHERE start_ts <= ? AND end_ts > ? LIMIT 1", (ts, ts + CLOCK_SLACK_S)).fetchone():
        with conn:
            conn.execute("DELETE FROM gap WHERE start_ts <= ? AND end_ts > ?", (ts, ts + CLOCK_SLACK_S))
    if last is not None and (ts - last > gap_after_s or last > ts + CLOCK_SLACK_S):
        last = _newest_heard(conn, ts + CLOCK_SLACK_S, before_id)
        if last is not None and ts - last > gap_after_s:
            with conn:
                conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (last, ts, cause))
    return ts


# ---- raw first, then parse ---------------------------------------------------
def store_raw(conn: sqlite3.Connection, source: str, payload: dict | str, received_at: int) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?, ?, ?)",
            (int(received_at), source, json.dumps(payload)),
        )
    return cur.lastrowid


def _latest_sample(conn: sqlite3.Connection, at_or_before: int) -> Sample | None:
    row = conn.execute(
        "SELECT * FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (at_or_before,)
    ).fetchone()
    if row is None:
        return None
    values = {k: row[k] for k in Sample.__dataclass_fields__}
    for k in ("fan_running", "aux_power", "hold_active"):
        values[k] = None if values[k] is None else bool(values[k])
    return Sample(**values)


def _bool_int(v: bool | None) -> int | None:
    return None if v is None else int(v)


def _insert_sample(conn: sqlite3.Connection, s: Sample, raw_id: int) -> None:
    conn.execute(
        "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, stage,"
        " fan_running, aux_power, preset_id, hold_active, action_source, status_changed_ts, raw_event_id)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            s.ts, s.indoor_temp, s.indoor_rh, s.mode, s.heat_sp, s.cool_sp, s.equipment_status, s.stage,
            _bool_int(s.fan_running), _bool_int(s.aux_power), s.preset_id, _bool_int(s.hold_active),
            s.action_source, s.status_changed_ts, raw_id,
        ),
    )


def _local_date(conn: sqlite3.Connection, ts: int) -> str:
    try:
        tz = ZoneInfo(config.get_setting(conn, "tz") or SPIKE_TZ)
    except Exception:
        tz = ZoneInfo(SPIKE_TZ)
    return datetime.fromtimestamp(ts, tz).date().isoformat()


def _check_config(conn: sqlite3.Connection, dev: dict, received_at: int) -> None:
    snap = config_snapshot(dev)
    raw_prev = config.get_setting(conn, "last_config_json")
    try:
        prev = json.loads(raw_prev) if raw_prev else None
    except ValueError:
        prev = None
    with conn:
        if isinstance(prev, dict):
            changed = [f for f in snap if prev.get(f) != snap[f]]
            for f in changed:
                conn.execute(
                    "INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)",
                    (received_at, f, prev.get(f), snap[f]),
                )
            if changed:
                conn.execute(
                    "INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,1)",
                    (
                        _local_date(conn, received_at),
                        "configuration",
                        _CONFIG_PREFIX + ", ".join(changed),
                        _CONFIG_DETAILS,
                    ),
                )
        conn.execute(
            "INSERT INTO setting(key, value) VALUES ('last_config_json', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (json.dumps(snap, sort_keys=True),),
        )


def _carry_auto_direction(sample: Sample, prev: Sample | None) -> Sample:
    """When an AUTO-mode thermostat is idle, keep the last active heating/cooling direction."""
    if sample.mode == AUTO and direction_of(sample.action_source) is None:
        if prev is not None and direction_of(prev.action_source) is not None:
            return replace(sample, action_source=prev.action_source)
    return sample


def ingest(conn: sqlite3.Connection, raw_id: int, source: str, payload, received_at: int, mac: str) -> None:
    """Parse one stored raw event into `sample` / `config_change` / `log_entry` (and the offline gaps)."""
    measured_now = source != "import"
    csv = isinstance(payload, dict) and payload.get("provider") == "csv"
    if source == "import":
        if not isinstance(payload, dict) or payload.get("kind") not in SPIKE_SOURCE:
            return
        source = SPIKE_SOURCE[payload["kind"]]
        payload = payload.get("data")
    sample: Sample | None = None
    dev: dict | None = None
    offline = False
    if source == "live" and isinstance(payload, dict) and "provider" in payload:
        sample = Sample(**payload["sample"])   # a non-SmartHVAC source (hvac.sources) already parsed it
    elif source == "live":
        offline = is_offline(source, payload, mac)
        sample = parse_live(payload, mac, received_at)
    elif source == "record":
        if not isinstance(payload, dict) or not payload:
            return
        if payload.get("macAddress") and mac and not mac_matches(payload["macAddress"], mac):
            return
        offline = is_offline(source, payload, mac)
        if payload.get("heartbeat") is True:
            if not offline and received_at >= MIN_PLAUSIBLE_TS and measured_now and offline_since(conn) is not None:
                with conn:
                    conn.execute("UPDATE gap SET end_ts = ? WHERE end_ts IS NULL AND cause = ? AND start_ts <= ?",
                                 (received_at, OFFLINE_CAUSE, received_at))
                    conn.execute("DELETE FROM gap WHERE end_ts IS NULL AND cause = ? AND start_ts > ?",
                                 (OFFLINE_CAUSE, received_at))
            return
        dev = payload
        sample = parse_record(dev, received_at)
    if not csv and received_at < MIN_PLAUSIBLE_TS:
        sample = None   # the PC clock was not set: the raw event is kept, but it cannot be placed in time
    elif offline:
        sample = None   # the cloud is repeating the last state it heard: time from here on is unknown
        if measured_now and offline_since(conn) is None:
            with conn:
                conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,NULL,?)", (received_at, OFFLINE_CAUSE))
    elif sample is not None and measured_now and offline_since(conn) is not None:
        with conn:
            conn.execute("UPDATE gap SET end_ts = ? WHERE end_ts IS NULL AND cause = ? AND start_ts <= ?",
                         (received_at, OFFLINE_CAUSE, received_at))
            conn.execute("DELETE FROM gap WHERE end_ts IS NULL AND cause = ? AND start_ts > ?",
                         (OFFLINE_CAUSE, received_at))  # clock stepped back past the open gap's start
    if sample is not None:
        if sample.status_changed_ts is not None and sample.status_changed_ts <= 0:
            sample = replace(sample, status_changed_ts=None)
        prev = _latest_sample(conn, received_at)
        if not csv:
            sample = _carry_auto_direction(sample, prev)
        prev_sc = prev.status_changed_ts if (prev is not None and prev.status_changed_ts is not None and prev.status_changed_ts > 0) else None
        cur_sc = sample.status_changed_ts
        stale = (
            prev is not None
            and prev_sc is not None
            and cur_sc is not None
            and cur_sc < prev_sc
            and received_at - prev.ts < STALE_WINDOW_S
        )
        if not stale and (prev is None or not same_state(sample, prev)):
            with conn:
                _insert_sample(conn, sample, raw_id)
    if dev is not None:
        _check_config(conn, dev, received_at)


def _is_keepalive_pong(payload: Any) -> bool:
    """True for exact keep-alive pong replies from the Cielo WebSocket."""
    if isinstance(payload, str):
        return payload.strip().lower() == "pong"
    if isinstance(payload, dict) and len(payload) == 1:
        t = payload.get("type")
        return isinstance(t, str) and t.strip().lower() == "pong"
    return False


def _ack_matches(payload: dict, expected: dict | None, default_mac: str) -> bool:
    """True when an incoming WebSocket dict confirms a thermostat command."""
    mac = (expected.get("mac_address") if expected else None) or default_mac
    if mac and payload.get("mac_address") is not None and not mac_matches(payload.get("mac_address"), mac):
        return False
    status = payload.get("status")
    if isinstance(status, str) and status.lower() in ("error", "fail", "failed"):
        return False
    msg_type = payload.get("message_type")
    if status == "success" or msg_type in ("ActionAck", "Ack"):
        return True
    if msg_type == "StateUpdate":
        if not expected:
            return True
        act = payload.get("action")
        if not isinstance(act, dict):
            return False
        exp_mode = expected.get("mode_code")
        if exp_mode is not None:
            try:
                got_mode = int(float(act.get("mode")))
            except (TypeError, ValueError, OverflowError):
                return False
            if got_mode != int(exp_mode):
                return False
        ms = act.get("manual_settings") if isinstance(act.get("manual_settings"), dict) else {}

        def _f(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        if exp_mode == 3:
            gh, gc = _f(ms.get("auto_heat_set_point")), _f(ms.get("auto_cool_set_point"))
            if "heat_sp" in expected and gh is not None and abs(gh - float(expected["heat_sp"])) > 0.5:
                return False
            if "cool_sp" in expected and gc is not None and abs(gc - float(expected["cool_sp"])) > 0.5:
                return False
        elif exp_mode == 1:
            gh = _f(ms.get("heat_set_point"))
            if "heat_sp" in expected and gh is not None and abs(gh - float(expected["heat_sp"])) > 0.5:
                return False
        elif exp_mode == 2:
            gc = _f(ms.get("cool_set_point"))
            if "cool_sp" in expected and gc is not None and abs(gc - float(expected["cool_sp"])) > 0.5:
                return False
        return True
    return False


# ---- the running collector ---------------------------------------------------
class Collector:
    def __init__(
        self,
        conn: sqlite3.Connection,
        client: CieloClient,
        mac: str,
        record_every_s: int = 300,
        gap_after_s: int = 600,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ):
        self.conn = conn
        self.client = client
        self.mac = mac
        self.record_every_s = record_every_s
        self.gap_after_s = gap_after_s
        self.now = now
        self._sleep = sleep
        self.status: dict = {
            "connected": False, "last_event_ts": None, "last_error": None, "auth_failed": False,
            "parse_error_ts": [],  # when messages failed to parse, newest hour only (the connection alert reads it)
        }
        self._cause = "unknown"
        self._last_event: int | None = None
        self._last_config: dict[str, str] | None = None
        self._last_full_record_ts: int | None = None
        self._ws: Any = None
        self._ack_waiters: list[dict[str, Any]] = []
        self._send_lock = asyncio.Lock()

    def _mono(self) -> float:
        """Monotonic clock for interval timing in production while preserving injectable ``self.now`` in tests."""
        return time.monotonic() if self.now is time.time else self.now()

    async def send_frame(self, payload: dict, ack_timeout: float = 6.0, expected: dict | None = None) -> bool:
        """Send a JSON command frame over the active collector WebSocket and wait for a matching StateUpdate/Ack."""
        async with self._send_lock:
            ws = self._ws
            if ws is None or getattr(ws, "closed", False):
                raise ConnectionError("collector websocket is not connected")
            waiter: dict[str, Any] = {
                "event": asyncio.Event(),
                "expected": expected,
                "acked": False,
                "disconnected": False,
            }
            self._ack_waiters.append(waiter)
            try:
                await ws.send_json(payload)
                try:
                    await asyncio.wait_for(waiter["event"].wait(), timeout=ack_timeout)
                except asyncio.TimeoutError:
                    return False
                if waiter["acked"]:
                    return True
                if waiter["disconnected"]:
                    raise ConnectionError("collector websocket disconnected before ACK")
                return False
            finally:
                if waiter in self._ack_waiters:
                    self._ack_waiters.remove(waiter)

    # -- bookkeeping --
    def _note_error(self, exc: BaseException) -> None:
        if isinstance(exc, AuthError):
            cause = "sign-in"
            self.status["auth_failed"] = True
        elif isinstance(exc, CloudError):
            cause = "cloud"
        else:
            cause = "network"
        if _CAUSE_RANK[cause] >= _CAUSE_RANK[self._cause]:
            self._cause = cause
        message = redact(str(exc))   # an error from below may quote the websocket address, which carries the token
        self.status["last_error"] = f"{type(exc).__name__}: {message}"
        log.warning("collector error (%s): %s", cause, message)

    def _note_event(self, ts: int, raw_id: int) -> None:
        self._last_event = note_heard(self.conn, self._last_event, ts, self._cause, self.gap_after_s, raw_id)
        self._cause = "unknown"
        self.status["last_event_ts"] = ts
        self.status["auth_failed"] = False
        self.status["last_error"] = None

    def handle(self, source: str, payload: dict | str) -> int | None:
        """Store the raw event, then parse it. A parser failure never loses the raw event.

        A live message that is not a thermostat update (for example a reply to the keep-alive) says nothing about the
        thermostat: it is kept apart, does not end a silence or clear the last error, and has no raw event id."""
        ts = int(self.now())
        if source == "live" and not (isinstance(payload, dict) and payload.get("message_type") == "StateUpdate"):
            raw_text = json.dumps(payload)
            if len(raw_text) > 16384:
                raw_text = raw_text[:16384]
            with self.conn:
                self.conn.execute("INSERT INTO unrecognized_message(received_at, payload_json) VALUES (?, ?)",
                                  (ts, raw_text))
                if not getattr(self, "_last_prune", 0) or ts - self._last_prune >= 3600:
                    self._last_prune = ts
                    self.conn.execute("DELETE FROM unrecognized_message WHERE received_at < ?", (ts - 30 * 86400,))
                    self.conn.execute(
                        "DELETE FROM unrecognized_message WHERE rowid NOT IN "
                        "(SELECT rowid FROM unrecognized_message ORDER BY rowid DESC LIMIT 1000)"
                    )
            return None
        raw_id = store_raw(self.conn, source, payload, ts)
        matches_this_device = True
        if self.mac and isinstance(payload, dict):
            msg_mac = payload.get("mac_address") if source == "live" else payload.get("macAddress")
            if msg_mac is not None and not mac_matches(msg_mac, self.mac):
                matches_this_device = False
        if matches_this_device:
            self._note_event(ts, raw_id)
        try:
            ingest(self.conn, raw_id, source, payload, ts, self.mac)
        except Exception as exc:  # parser/db trouble: the raw row is already safe
            log.exception("could not parse raw event %s", raw_id)
            self.status["last_error"] = f"parse: {redact(repr(exc))}"
            recent = [t for t in self.status["parse_error_ts"] if t > ts - 3600]
            self.status["parse_error_ts"] = [*recent, ts]
        return raw_id

    async def _wait(self, stop: asyncio.Event, seconds: float) -> None:
        if self._sleep is not None:
            await self._sleep(seconds)
            return
        try:
            await asyncio.wait_for(stop.wait(), seconds)
        except TimeoutError:
            pass

    # -- websocket --
    async def _ws_session(self, ws, stop: asyncio.Event) -> bool:
        """Read until closed, stopped, or a token refresh is due. True = planned reconnect."""
        last_ping = last_frame = self._mono()
        while not stop.is_set():
            if self.client.needs_refresh():
                return True
            if self._mono() - last_ping >= 240:
                await asyncio.wait_for(ping(ws), timeout=10.0)
                last_ping = self._mono()
            try:
                msg = await ws.receive(timeout=5)
            except asyncio.TimeoutError:
                if self._mono() - last_frame >= WS_SILENT_S:
                    # after a NAT timeout or a sleep/resume the socket can look open for ever; a fresh one is cheap
                    log.info("no websocket frame for %d s; reconnecting", WS_SILENT_S)
                    return True
                continue
            if msg.type == aiohttp.WSMsgType.TEXT:
                last_frame = self._mono()
                try:
                    payload = json.loads(msg.data)
                except ValueError:
                    payload = msg.data
                if _is_keepalive_pong(payload):
                    continue
                if self._ack_waiters and isinstance(payload, dict):
                    for waiter in list(self._ack_waiters):
                        if _ack_matches(payload, waiter["expected"], self.mac):
                            waiter["acked"] = True
                            waiter["event"].set()
                self.handle("live", payload)
            elif msg.type == aiohttp.WSMsgType.PING:
                last_frame = self._mono()
                await pong(ws, msg.data)
            elif msg.type in (aiohttp.WSMsgType.PONG, aiohttp.WSMsgType.BINARY):
                last_frame = self._mono()
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR,
            ):
                label = getattr(msg.type, "name", str(msg.type))
                code = f" {msg.data}" if msg.type == aiohttp.WSMsgType.CLOSE and msg.data is not None else ""
                if msg.type == aiohttp.WSMsgType.CLOSE:
                    extra = f" {redact(str(msg.extra))}" if getattr(msg, "extra", None) else ""
                    rapid = (self._mono() - getattr(self, "_ws_connected_at", 0.0)) < STABLE_S
                    if rapid:
                        self._rapid_closes = getattr(self, "_rapid_closes", 0) + 1
                    else:
                        self._rapid_closes = 0
                    if self._rapid_closes >= 3:
                        self._note_error(ConnectionError(f"websocket closed repeatedly ({label}{code}{extra})"))
                    else:
                        log.info("websocket closed by server (%s%s%s); reconnecting", label, code, extra)
                    return False
                exc_detail = ""
                if msg.type == aiohttp.WSMsgType.ERROR and hasattr(ws, "exception"):
                    ws_exc = ws.exception()
                    if ws_exc:
                        exc_detail = f": {redact(str(ws_exc))}"
                self._note_error(ConnectionError(f"websocket closed ({label}{code}{exc_detail})"))
                return False
        return False

    async def _ws_loop(self, stop: asyncio.Event) -> None:
        backoff = 10
        while not stop.is_set():
            ws = None
            planned = False
            connected_at = None
            try:
                ws = await self.client.ws_connect()
                self._ws = ws
                self.status["connected"] = True
                connected_at = self._mono()
                self._ws_connected_at = connected_at
                planned = await self._ws_session(ws, stop)
            except Exception as exc:
                self._note_error(exc)
            finally:
                self._ws = None
                self.status["connected"] = False
                for waiter in list(self._ack_waiters):
                    if not waiter["acked"]:
                        waiter["disconnected"] = True
                        waiter["event"].set()
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
            if stop.is_set():
                return
            if connected_at is not None and self._mono() - connected_at >= STABLE_S:
                backoff = 10   # not on connect: a server that accepts and drops would be retried every 10 s for ever
            await self._wait(stop, 2 if planned else backoff)
            if not planned:
                backoff = min(backoff * 2, 300)

    # -- record poll --
    def _pick_device(self, devices: list) -> dict | None:
        devices = [d for d in devices if isinstance(d, dict)]
        if len(devices) == 1:
            return devices[0]
        for d in devices:
            if d.get("deviceType") == THERMOSTAT_TYPE:
                return d
        return None

    def _note_devices(self, devices: list) -> None:
        """Keep the account's thermostat names, so the Heat pumps page can offer them."""
        found = [{"mac": str(d["macAddress"]), "name": str(d.get("deviceName") or d["macAddress"])}
                 for d in devices if isinstance(d, dict) and d.get("macAddress")]
        if found and json.dumps(found) != config.get_setting(self.conn, "mrcool_devices"):
            config.set_setting(self.conn, "mrcool_devices", json.dumps(found))
            self.conn.commit()

    def _stored_config(self) -> dict[str, str] | None:
        if self._last_config is not None:
            return self._last_config
        raw_prev = config.get_setting(self.conn, "last_config_json")
        if not raw_prev:
            return None
        try:
            parsed = json.loads(raw_prev)
        except ValueError:
            return None
        if isinstance(parsed, dict):
            self._last_config = parsed
            return parsed
        return None

    async def poll_once(self) -> None:
        raw = await self.client.devices_raw()
        data = raw.get("data") if isinstance(raw, dict) else None
        devices = data.get("listDevices") if isinstance(data, dict) else None
        devices = devices if isinstance(devices, list) else []
        self._note_devices(devices)
        if not self.mac or _norm_mac(self.mac) == "REMOVED":
            picked = self._pick_device(devices)
            if picked and picked.get("macAddress"):
                self.mac = picked["macAddress"]
                config.set_setting(self.conn, "device_mac", self.mac)
        mine = next(
            (d for d in devices if isinstance(d, dict) and _norm_mac(d.get("macAddress")) == _norm_mac(self.mac)),
            None,
        ) if self.mac and _norm_mac(self.mac) != "REMOVED" else None
        if mine is None:
            self.status["last_error"] = "thermostat not found in the device list"
            return
        ts = int(self.now())
        online = not is_offline("record", mine, self.mac) and offline_since(self.conn) is None
        prev_sample = _latest_sample(self.conn, ts) if online else None
        parsed_sample = _carry_auto_direction(parse_record(mine, ts), prev_sample) if online else None
        snap = config_snapshot(mine)
        prev_cfg = self._stored_config()
        recent_full = (
            self._last_full_record_ts is not None
            and 0 <= ts - self._last_full_record_ts < 3600
        )
        if (
            online
            and recent_full
            and prev_sample is not None
            and parsed_sample is not None
            and same_state(parsed_sample, prev_sample)
            and prev_cfg == snap
        ):
            compact = {
                "macAddress": mine.get("macAddress") or self.mac,
                "deviceStatus": mine.get("deviceStatus", 1),
                "heartbeat": True,
            }
            self.handle("record", compact)
            return
        self._last_config = snap
        self._last_full_record_ts = ts
        self.handle("record", mine)

    async def _poll_loop(self, stop: asyncio.Event) -> None:
        fail_streak = 0
        while not stop.is_set():
            try:
                await self.poll_once()
                fail_streak = 0
            except Exception as exc:
                self._note_error(exc)
                if isinstance(exc, AuthError):
                    fail_streak = 0  # do not hammer auth endpoint on expired credentials
                else:
                    fail_streak += 1
            if stop.is_set():
                return
            if fail_streak > 0:
                delay = min(self.record_every_s, 15.0 * (2 ** (fail_streak - 1)), 60.0)
            else:
                delay = self.record_every_s
            await self._wait(stop, delay)

    async def run_polling(self, stop: asyncio.Event) -> None:
        """For a further heat pump: read its record now and then, with no second websocket on the account."""
        row = self.conn.execute("SELECT MAX(received_at) FROM raw_event WHERE source IN ('live', 'record')").fetchone()
        self._last_event = row[0]
        await self._poll_loop(stop)

    async def run(self, stop: asyncio.Event) -> None:
        row = self.conn.execute(
            "SELECT MAX(received_at) FROM raw_event WHERE source IN ('live', 'record')"
        ).fetchone()
        self._last_event = row[0]
        async with asyncio.TaskGroup() as tg:
            tg.create_task(self._ws_loop(stop))
            tg.create_task(self._poll_loop(stop))


# ---- import and replay -------------------------------------------------------
def _spike_ts(t: str) -> int:
    """Spike timestamps are naive local time in America/New_York."""
    return int(datetime.fromisoformat(t).replace(tzinfo=ZoneInfo(SPIKE_TZ)).astimezone(timezone.utc).timestamp())


def _find_mac(conn: sqlite3.Connection) -> str:
    mac = config.get_setting(conn, "device_mac")
    if mac and _norm_mac(mac) != "REMOVED":
        return mac
    saw_removed = bool(mac)
    for row in conn.execute("SELECT source, payload_json FROM raw_event WHERE source IN ('record', 'import') ORDER BY id DESC"):
        try:
            p = json.loads(row["payload_json"])
        except ValueError:
            continue
        if row["source"] == "import" and isinstance(p, dict):
            p = p.get("data") if p.get("kind") in ("rest_device", "discover_device") else None
        if isinstance(p, dict) and p.get("macAddress"):
            candidate = str(p["macAddress"])
            if _norm_mac(candidate) != "REMOVED":
                return candidate
            saw_removed = True
    return "removed" if saw_removed else ""


def import_raw(conn: sqlite3.Connection, path: Path) -> int:
    """Import a spike `.jsonl` recording. Returns the number of events newly stored."""
    mac = _find_mac(conn)
    count = 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                kind = rec["kind"]
                received_at = _spike_ts(rec["t"])
            except (ValueError, KeyError, TypeError):
                continue
            if kind not in SPIKE_SOURCE:
                continue
            payload = {"kind": kind, "data": rec.get("data")}
            if conn.execute(
                "SELECT 1 FROM raw_event WHERE source='import' AND received_at=? AND payload_json=?",
                (received_at, json.dumps(payload)),
            ).fetchone():
                continue  # already imported
            raw_id = store_raw(conn, "import", payload, received_at)
            if not mac and kind != "ws_in" and isinstance(payload["data"], dict):
                mac = payload["data"].get("macAddress") or ""
            try:
                ingest(conn, raw_id, "import", payload, received_at, mac)
            except Exception:
                log.exception("could not parse imported event %s", raw_id)
            count += 1
    return count


class _Held:
    """The connection as ``ingest`` sees it during a replay: its ``with conn:`` blocks do not commit."""

    def __init__(self, conn: sqlite3.Connection):
        self.execute = conn.execute

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def replay(conn: sqlite3.Connection, now: float | None = None) -> int:
    """Rebuild every derived row from `raw_event`. Returns the number of events processed.

    One transaction: a replay that is killed partway leaves everything as it was. Automatic log entries keep their
    edits and attached files. Afterwards the next analysis run rebuilds every day (``REBUILD_PENDING_KEY``)."""
    mac = _find_mac(conn)
    limit = int(time.time() if now is None else now) + CLOCK_SLACK_S
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        count = _replay(conn, _Held(conn), mac, limit)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return count


def _replay(conn: sqlite3.Connection, held: _Held, mac: str, limit: int) -> int:
    old_entries = conn.execute("SELECT id, date, title, details FROM log_entry WHERE auto = 1 ORDER BY id").fetchall()
    last_entry = conn.execute("SELECT MAX(id) FROM log_entry").fetchone()[0] or 0
    conn.execute("DELETE FROM sample")
    conn.execute("DELETE FROM config_change")
    conn.execute("DELETE FROM setting WHERE key = 'last_config_json'")
    conn.execute("DELETE FROM gap WHERE cause = ?", (OFFLINE_CAUSE,))
    heard: list[tuple[int, bool]] = []   # (received_at, from a CSV file) of the live readings kept
    count = 0
    last_id = 0
    while True:
        rows = conn.execute(
            "SELECT id, received_at, source, payload_json, payload_json LIKE ? AS csv FROM raw_event"
            " WHERE id > ? ORDER BY id LIMIT 1000",
            (_CSV_ROW, last_id),
        ).fetchall()
        if not rows:
            break
        for row in rows:
            last_id = row["id"]
            count += 1
            live = row["source"] != "import"
            if live and not row["csv"]:
                if row["received_at"] > limit:
                    continue
                if row["received_at"] < MIN_PLAUSIBLE_TS:
                    continue
            try:
                payload = json.loads(row["payload_json"])
            except Exception:
                log.exception("could not replay raw event %s", row["id"])
                continue
            if live and not row["csv"] and mac and isinstance(payload, dict) and "provider" not in payload:
                row_mac = payload.get("macAddress") if row["source"] == "record" else payload.get("mac_address")
                if row_mac is not None and not mac_matches(row_mac, mac):
                    continue
            if live:
                heard.append((row["received_at"], bool(row["csv"])))
            conn.execute("SAVEPOINT one_event")
            try:
                ingest(held, row["id"], row["source"], payload, row["received_at"], mac)
            except Exception:
                conn.execute("ROLLBACK TO one_event")
                log.exception("could not replay raw event %s", row["id"])
            conn.execute("RELEASE one_event")
    _repair_gaps(conn, sorted(heard))
    _keep_old_entries(conn, old_entries, last_entry)
    conn.execute("INSERT INTO setting(key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE SET value = '1'",
                 (REBUILD_PENDING_KEY,))
    return count


def _repair_gaps(conn: sqlite3.Connection, heard: list[tuple[int, bool]], gap_after_s: int = 600) -> None:
    """Make the silence gaps agree with the messages: drop impossible ones (past the newest message, backwards, from
    an unset clock, or with a message inside), then add any silence that has none. A kept gap keeps its cause."""
    if not heard:
        return
    times = [t for t, _ in heard]
    newest = times[-1] + CLOCK_SLACK_S
    dropped = []
    for g in conn.execute("SELECT id, start_ts, end_ts, cause FROM gap WHERE cause IS NOT ?", (OFFLINE_CAUSE,)).fetchall():
        a, b = g["start_ts"], g["end_ts"]
        inside = bisect.bisect_right(times, a)
        bad = (b is None or b <= a or a < MIN_PLAUSIBLE_TS
               or (b > newest and g["cause"] != "not in the imported file")
               or (inside < len(times) and times[inside] < b))
        if bad:
            conn.execute("DELETE FROM gap WHERE id = ?", (g["id"],))
            dropped.append((a, newest if b is None else b, g["cause"]))
    for (a, a_csv), (b, b_csv) in zip(heard, heard[1:]):
        if b - a <= gap_after_s or (a_csv and b_csv):   # holes within a CSV file are the importer's to record
            continue
        if conn.execute("SELECT 1 FROM gap WHERE start_ts < ? AND end_ts > ? LIMIT 1", (b, a)).fetchone():
            continue
        cause = next((c for x, y, c in dropped if x < b and y > a and c not in (None, "unknown")), "unknown")
        conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (a, b, cause))


def _keep_old_entries(conn: sqlite3.Connection, old: list, last_entry: int) -> None:
    """The replay wrote the automatic log entries again. Where one existed already, keep the old row (it may have
    been edited or carry files) and drop the new copy. An old entry nothing regenerates is removed only if it was
    never touched."""
    unused = list(old)
    for new in conn.execute("SELECT id, date, title FROM log_entry WHERE id > ? ORDER BY id", (last_entry,)).fetchall():
        same_day = [o for o in unused if o["date"] == new["date"]]
        match = next((o for o in same_day if o["title"] == new["title"]), same_day[0] if same_day else None)
        if match is not None:
            unused.remove(match)
            conn.execute("DELETE FROM log_entry WHERE id = ?", (new["id"],))
    for o in unused:
        if (o["title"] or "").startswith(_CONFIG_PREFIX) and o["details"] == _CONFIG_DETAILS:
            conn.execute("DELETE FROM log_entry WHERE id = ? AND id NOT IN (SELECT log_entry_id FROM attachment)",
                         (o["id"],))
