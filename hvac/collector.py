"""Collector: websocket live feed + periodic record poll -> raw events -> samples.

Order of work for every message: store the raw event first, then parse. A parser
bug can therefore never lose data, and `replay` can rebuild every derived row.
This module only reads from the cloud (the keep-alive "ping" goes through
`hvac.cloud.client.ping`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp

from hvac import config
from hvac.cloud.client import AuthError, CieloClient, CloudError, ping
from hvac.cloud.parse import Sample, config_snapshot, parse_live, parse_record, same_state

log = logging.getLogger("hvac.collector")

SPIKE_TZ = "America/New_York"
SPIKE_SOURCE = {"ws_in": "live", "rest_device": "record", "discover_device": "record"}
THERMOSTAT_TYPE = "THERMOSTAT-ECO"
WS_SILENT_S = 1800  # no websocket frame at all for this long: assume the connection is half-open and reconnect
STALE_WINDOW_S = 3600  # an update older than the stored one is dropped only if it arrives this soon
_CAUSE_RANK = {"unknown": 0, "network": 1, "cloud": 2, "sign-in": 3}


def _norm_mac(v) -> str:
    return str(v).upper().replace(":", "").replace("-", "") if v is not None else ""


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
                        "Thermostat configuration changed: " + ", ".join(changed),
                        "Detected from the device record; see config_change for old and new values.",
                    ),
                )
        conn.execute(
            "INSERT INTO setting(key, value) VALUES ('last_config_json', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (json.dumps(snap, sort_keys=True),),
        )


def ingest(conn: sqlite3.Connection, raw_id: int, source: str, payload, received_at: int, mac: str) -> None:
    """Parse one stored raw event into `sample` / `config_change` / `log_entry`."""
    if source == "import":
        if not isinstance(payload, dict) or payload.get("kind") not in SPIKE_SOURCE:
            return
        source = SPIKE_SOURCE[payload["kind"]]
        payload = payload.get("data")
    sample: Sample | None = None
    dev: dict | None = None
    if source == "live" and isinstance(payload, dict) and "provider" in payload:
        sample = Sample(**payload["sample"])   # a non-SmartHVAC source (hvac.sources) already parsed it
    elif source == "live":
        sample = parse_live(payload, mac, received_at)
    elif source == "record":
        if not isinstance(payload, dict) or not payload:
            return
        if payload.get("macAddress") and mac and _norm_mac(payload["macAddress"]) != _norm_mac(mac):
            return
        dev = payload
        sample = parse_record(dev, received_at)
    if sample is not None:
        prev = _latest_sample(conn, received_at)
        stale = (
            prev is not None
            and prev.status_changed_ts is not None
            and sample.status_changed_ts is not None
            and sample.status_changed_ts < prev.status_changed_ts
            and received_at - prev.ts < STALE_WINDOW_S
        )
        if not stale and (prev is None or not same_state(sample, prev)):
            with conn:
                _insert_sample(conn, sample, raw_id)
    if dev is not None:
        _check_config(conn, dev, received_at)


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
        self.status["last_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("collector error (%s): %s", cause, exc)

    def _note_event(self, ts: int) -> None:
        if self._last_event is not None and ts - self._last_event > self.gap_after_s:
            with self.conn:
                self.conn.execute(
                    "INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)",
                    (self._last_event, ts, self._cause),
                )
        self._last_event = ts
        self._cause = "unknown"
        self.status["last_event_ts"] = ts
        self.status["auth_failed"] = False
        self.status["last_error"] = None

    def handle(self, source: str, payload: dict | str) -> int:
        """Store the raw event, then parse it. A parser failure never loses the raw event."""
        ts = int(self.now())
        raw_id = store_raw(self.conn, source, payload, ts)
        self._note_event(ts)
        try:
            ingest(self.conn, raw_id, source, payload, ts, self.mac)
        except Exception as exc:  # parser/db trouble: the raw row is already safe
            log.exception("could not parse raw event %s", raw_id)
            self.status["last_error"] = f"parse: {exc!r}"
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
        last_ping = last_frame = self.now()
        while not stop.is_set():
            if self.now() - last_ping >= 240:
                await ping(ws)
                last_ping = self.now()
            try:
                msg = await ws.receive(timeout=5)
            except asyncio.TimeoutError:
                if self.client.needs_refresh():
                    return True
                if self.now() - last_frame >= WS_SILENT_S:
                    # after a NAT timeout or a sleep/resume the socket can look open for ever; a fresh one is cheap
                    log.info("no websocket frame for %d s; reconnecting", WS_SILENT_S)
                    return True
                continue
            last_frame = self.now()
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except ValueError:
                    payload = msg.data
                self.handle("live", payload)
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR,
            ):
                self._note_error(ConnectionError(f"websocket closed ({msg.type})"))
                return False
        return False

    async def _ws_loop(self, stop: asyncio.Event) -> None:
        backoff = 10
        while not stop.is_set():
            ws = None
            planned = False
            try:
                ws = await self.client.ws_connect()
                self.status["connected"] = True
                backoff = 10
                planned = await self._ws_session(ws, stop)
            except Exception as exc:
                self._note_error(exc)
            finally:
                self.status["connected"] = False
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
            if stop.is_set():
                return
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

    async def poll_once(self) -> None:
        raw = await self.client.devices_raw()
        data = raw.get("data") if isinstance(raw, dict) else None
        devices = data.get("listDevices") if isinstance(data, dict) else None
        devices = devices if isinstance(devices, list) else []
        self._note_devices(devices)
        if not self.mac:
            picked = self._pick_device(devices)
            if picked and picked.get("macAddress"):
                self.mac = picked["macAddress"]
                config.set_setting(self.conn, "device_mac", self.mac)
        mine = next(
            (d for d in devices if isinstance(d, dict) and _norm_mac(d.get("macAddress")) == _norm_mac(self.mac)),
            None,
        ) if self.mac else None
        if mine is None:
            self.status["last_error"] = "thermostat not found in the device list"
            return
        self.handle("record", mine)

    async def _poll_loop(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.poll_once()
            except Exception as exc:
                self._note_error(exc)
            if stop.is_set():
                return
            await self._wait(stop, self.record_every_s)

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
    if mac:
        return mac
    for row in conn.execute("SELECT source, payload_json FROM raw_event WHERE source IN ('record', 'import')"):
        try:
            p = json.loads(row["payload_json"])
        except ValueError:
            continue
        if row["source"] == "import" and isinstance(p, dict):
            p = p.get("data") if p.get("kind") in ("rest_device", "discover_device") else None
        if isinstance(p, dict) and p.get("macAddress"):
            return p["macAddress"]
    return ""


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


def replay(conn: sqlite3.Connection) -> int:
    """Rebuild every derived row from `raw_event`. Returns the number of events processed."""
    mac = _find_mac(conn)
    with conn:
        conn.execute("DELETE FROM sample")
        conn.execute("DELETE FROM config_change")
        conn.execute("DELETE FROM log_entry WHERE auto = 1 AND category = 'configuration'")
        conn.execute("DELETE FROM setting WHERE key = 'last_config_json'")
    count = 0
    last_id = 0
    while True:
        rows = conn.execute(
            "SELECT id, received_at, source, payload_json FROM raw_event WHERE id > ? ORDER BY id LIMIT 1000",
            (last_id,),
        ).fetchall()
        if not rows:
            return count
        for row in rows:
            last_id = row["id"]
            count += 1
            try:
                payload = json.loads(row["payload_json"])
                ingest(conn, row["id"], row["source"], payload, row["received_at"], mac)
            except Exception:
                log.exception("could not replay raw event %s", row["id"])
