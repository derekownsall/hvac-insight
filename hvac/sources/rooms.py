"""Optional room and outdoor thermometers.

A sensor is added by name; its readings (°F) go to ``room_sample``. They arrive from Home Assistant (GET only), from a
program that posts them to the app, or from a CSV file. With no sensor added, nothing here does anything.
Removing a sensor keeps its readings; adding the same name again brings them back.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import sqlite3
from bisect import bisect_right
from zoneinfo import ZoneInfo

from hvac import config
from hvac.sources import csv_import
from hvac.sources import home_assistant as ha

log = logging.getLogger("hvac.sources.rooms")

PLACES = ("inside", "outside")
SOURCES = ("home_assistant", "push", "csv")
MAX_SENSORS = 30
DEFAULT_TARGETS = (68.0, 76.0)   # comfort temperatures: heating, cooling
_TARGET_LIMITS = ((55, 80), (65, 85))
KEEP_EVERY_S = 300     # an unchanged Home Assistant reading is stored this often
_COMPARE_WITHIN_S = 2 * 3600
_WEEK_S = 7 * 86400


# ---- the list of sensors ---------------------------------------------------------------------------------------------
def sensors(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT id, name, place, source, entity, humidity_entity, zone, target_heat, target_cool, system "
                        "FROM room_sensor ORDER BY place, name")
    return [dict(r) for r in rows]


def get(conn: sqlite3.Connection, sensor_id: str) -> dict | None:
    return next((s for s in sensors(conn) if s["id"] == sensor_id), None)


def add(conn: sqlite3.Connection, name: str, place: str, source: str, *, entity: str = "",
        humidity_entity: str = "", system: int = 1) -> dict:
    """Add a sensor (ValueError with a plain reason). Its id comes from the name."""
    name = " ".join(str(name or "").split())
    if not name or len(name) > 60:
        raise ValueError("give the thermometer a name of 1 to 60 characters")
    if place not in PLACES:
        raise ValueError("say whether it is inside or outside")
    if source not in SOURCES:
        raise ValueError("choose how its readings arrive")
    if source == "home_assistant":
        entity = ha.clean_entity(str(entity or ""), "sensor")
        humidity_entity = ha.clean_entity(str(humidity_entity or ""), "sensor")
        if not entity:
            raise ValueError("choose the temperature sensor in Home Assistant")
    else:
        entity = humidity_entity = ""
    system = _system(conn, system)
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "sensor"
    for _ in range(MAX_SENSORS + 5):
        taken = {s["id"] for s in sensors(conn)}
        if len(taken) >= MAX_SENSORS:
            raise ValueError(f"no more than {MAX_SENSORS} thermometers")
        sensor_id, n = base, 1
        while sensor_id in taken:
            n += 1
            sensor_id = f"{base}_{n}"
        try:
            with conn:
                conn.execute("INSERT INTO room_sensor(id, name, place, source, entity, humidity_entity, system) "
                             "VALUES (?,?,?,?,?,?,?)", (sensor_id, name, place, source, entity, humidity_entity, system))
            return get(conn, sensor_id)
        except sqlite3.IntegrityError:
            continue
    raise ValueError("could not allocate a unique thermometer id")


def _system(conn: sqlite3.Connection, value) -> int:
    """The number of an existing heat pump (ValueError otherwise)."""
    try:
        number = int(value or 1)
    except (TypeError, ValueError):
        number = 0
    if number != 1 and not conn.execute("SELECT 1 FROM heat_system WHERE id = ?", (number,)).fetchone():
        raise ValueError("no such heat pump")
    return number


def update(conn: sqlite3.Connection, sensor_id: str, zone: str, target_heat, target_cool, system=None) -> None:
    """Change a thermometer's zone (blank = the thermostat's) and comfort temperatures."""
    zone = " ".join(str(zone or "").split())
    if len(zone) > 40:
        raise ValueError("a zone name has at most 40 characters")
    targets = []
    for value, (low, high), season in zip((target_heat, target_cool), _TARGET_LIMITS, ("winter", "summer")):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if not low <= number <= high:
            raise ValueError(f"the {season} temperature must be {low} to {high} °F")
        targets.append(number)
    with conn:
        conn.execute("UPDATE room_sensor SET zone = ?, target_heat = ?, target_cool = ? WHERE id = ?",
                     (zone, *targets, sensor_id))
        if system is not None:
            conn.execute("UPDATE room_sensor SET system = ? WHERE id = ?", (_system(conn, system), sensor_id))


def remove(conn: sqlite3.Connection, sensor_id: str) -> None:
    with conn:
        conn.execute("DELETE FROM room_sensor WHERE id = ?", (sensor_id,))


# ---- readings --------------------------------------------------------------------------------------------------------
def _within(value, low: float, high: float) -> float | None:
    if value is None or not math.isfinite(value) or not low <= value <= high:
        return None
    return round(float(value), 2)


def record(conn: sqlite3.Connection, sensor_id: str, ts: int, temp_f: float | None, rh: float | None) -> bool:
    """Store one reading. False if the temperature or time is impossible or this time is already there."""
    temp = _within(temp_f, *csv_import.TEMP_LIMITS)
    if temp is None or not csv_import.MIN_TS <= ts <= csv_import.MAX_TS:
        return False
    if conn.execute("SELECT 1 FROM room_sample WHERE sensor_id = ? AND ts = ?", (sensor_id, int(ts))).fetchone():
        return False
    with conn:
        conn.execute("INSERT INTO room_sample(ts, sensor_id, temp, rh) VALUES (?,?,?,?)",
                     (int(ts), sensor_id, temp, _within(rh, 0.0, 100.0)))
    return True


def latest(conn: sqlite3.Connection, sensor_id: str) -> sqlite3.Row | None:
    # a row with an impossible time (stored before times were checked) is never read back
    return conn.execute("SELECT ts, temp, rh FROM room_sample WHERE sensor_id = ? AND ts BETWEEN ? AND ? "
                        "ORDER BY ts DESC LIMIT 1", (sensor_id, csv_import.MIN_TS, csv_import.MAX_TS)).fetchone()


def between(conn: sqlite3.Connection, sensor_id: str, start: int, end: int) -> list[sqlite3.Row]:
    return conn.execute("SELECT ts, temp, rh FROM room_sample WHERE sensor_id = ? AND ts BETWEEN ? AND ? ORDER BY ts",
                        (sensor_id, max(start, csv_import.MIN_TS), min(end, csv_import.MAX_TS))).fetchall()


async def poll_home_assistant(conn: sqlite3.Connection, client: ha.HomeAssistantClient, now: int) -> None:
    """One reading from each Home Assistant sensor. A sensor that cannot be read is skipped.

    When polling 3 or more entity IDs, fetch ``GET /api/states`` once per cycle and fall back to per-entity
    requests if the bulk endpoint is unavailable (e.g. in minimal fake servers).
    """
    ha_sensors = [s for s in sensors(conn) if s["source"] == "home_assistant"]
    if not ha_sensors:
        return
    needed = {s["entity"] for s in ha_sensors if s["entity"]} | {
        s["humidity_entity"] for s in ha_sensors if s["humidity_entity"]
    }
    bulk_states: dict[str, dict] | None = None
    if len(needed) >= 3:
        try:
            bulk_states = {st["entity_id"]: st for st in await client.states()}
        except ha.AuthFailed:
            raise
        except ha.HomeAssistantError:
            bulk_states = None

    for s in ha_sensors:
        try:
            if bulk_states is not None:
                state = bulk_states.get(s["entity"])
                if state is None:
                    log.debug("sensor %s: %s not in /api/states", s["id"], s["entity"])
                    continue
            else:
                state = await client.state(s["entity"])
            attributes = state.get("attributes") if isinstance(state, dict) else None
            unit = attributes.get("unit_of_measurement") if isinstance(attributes, dict) else None
            temp = ha._number(state.get("state")) if isinstance(state, dict) else None
            if temp is None or unit not in ("°C", "°F"):
                continue
            if unit == "°C":
                temp = temp * 9 / 5 + 32
            rh = None
            if s["humidity_entity"]:
                if bulk_states is not None:
                    humidity = bulk_states.get(s["humidity_entity"])
                    if humidity is None:
                        log.debug("sensor %s: %s not in /api/states; recording temp without humidity",
                                  s["id"], s["humidity_entity"])
                    else:
                        rh = ha._number(humidity.get("state")) if isinstance(humidity, dict) else None
                else:
                    try:
                        humidity = await client.state(s["humidity_entity"])
                        rh = ha._number(humidity.get("state")) if isinstance(humidity, dict) else None
                    except ha.AuthFailed:
                        raise
                    except ha.HomeAssistantError as exc:
                        log.debug("sensor %s humidity (%s): %s; recording temp without humidity",
                                  s["id"], s["humidity_entity"], exc)
        except ha.AuthFailed:
            raise
        except ha.HomeAssistantError as exc:
            log.debug("sensor %s: %s", s["id"], exc)
            continue
        last = latest(conn, s["id"])
        if last is not None and now - last["ts"] < KEEP_EVERY_S and last["temp"] == _within(temp, -60.0, 160.0) \
                and last["rh"] == _within(rh, 0.0, 100.0):
            continue
        record(conn, s["id"], now, temp, rh)


def import_csv(conn: sqlite3.Connection, sensor_id: str, text: str, celsius: bool = False,
               now: float | None = None) -> dict:
    """Readings from a file with a time column, a temperature column and optionally humidity. ``bad`` counts rows that
    are unreadable, impossible or (when ``now`` is given) in the future."""
    header, rows, _, delimiter = csv_import._table(text)
    time_at = csv_import._find(header, ("timestamp", "datetime", "time", "date"))
    temp_at = csv_import._find(header, ("temperature", "temp", "indoortemp", "indoortemperature"))
    rh_at = csv_import._find(header, ("humidity", "rh", "relativehumidity"))
    if time_at is None or temp_at is None:
        raise ValueError("the file needs a time column (timestamp, time or date) and a temperature column")
    date_at = csv_import._find(header, ("date",))
    try:
        tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    except Exception:
        tz = ZoneInfo("America/New_York")
    unit = csv_import._unit(header[temp_at])[1]
    celsius = celsius if unit is None else unit == "c"
    result = {"rows": len(rows), "added": 0, "already": 0, "bad": 0}
    latest = None if now is None else now + csv_import.FUTURE_SLACK_S

    def cell(row: list[str], i: int | None) -> str:
        return row[i].strip() if i is not None and i < len(row) else ""

    def stamp(row: list[str]) -> str:
        text = cell(row, time_at)
        return f"{cell(row, date_at)} {text}" if date_at is not None and date_at != time_at else text

    stamps = [stamp(row) for row in rows]
    dmy = csv_import.day_first(stamps, latest=latest)
    times = [csv_import._parse_time(t, dmy) for t in stamps]
    decimal_comma = delimiter != ","
    previous = None
    with csv_import.IMPORT_LOCK:
        conn.execute("BEGIN IMMEDIATE")
        pending = 0
        try:
            for i in csv_import.oldest_first(times):
                when = times[i]
                temp = csv_import._fahrenheit(csv_import._number(cell(rows[i], temp_at), decimal_comma), celsius)
                temp_ok = _within(temp, *csv_import.TEMP_LIMITS)
                if when is None or not 1999 <= when.year <= 2100 or temp_ok is None:
                    result["bad"] += 1
                    continue
                previous = ts = csv_import._epoch(when, tz, previous)
                if not csv_import.MIN_TS <= ts <= csv_import.MAX_TS or (latest is not None and ts > latest):
                    result["bad"] += 1
                    continue
                if conn.execute(
                    "SELECT 1 FROM room_sample WHERE sensor_id = ? AND ts = ?", (sensor_id, int(ts))
                ).fetchone():
                    result["already"] += 1
                    continue
                rh_val = _within(csv_import._number(cell(rows[i], rh_at).removesuffix("%"), decimal_comma), 0.0, 100.0)
                conn.execute(
                    "INSERT INTO room_sample(ts, sensor_id, temp, rh) VALUES (?,?,?,?)",
                    (int(ts), sensor_id, temp_ok, rh_val),
                )
                result["added"] += 1
                pending += 1
                if pending >= 500:
                    conn.commit()
                    conn.execute("BEGIN IMMEDIATE")
                    pending = 0
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return result


# ---- what the pages show ---------------------------------------------------------------------------------------------
def _difference(conn: sqlite3.Connection, sensor: dict, now: int, readings: sqlite3.Connection | None = None) -> float | None:
    """Mean of (this sensor - the reference) over the last week: the thermostat for a room, the weather service
    outside. Each reading is compared with the latest reference value from the two hours before it."""
    own = between(conn, sensor["id"], now - _WEEK_S, now)
    if sensor["place"] == "inside":
        sql = "SELECT ts, indoor_temp FROM sample WHERE ts BETWEEN ? AND ? AND indoor_temp IS NOT NULL ORDER BY ts"
    else:
        sql = (
            "SELECT ts, temp FROM weather WHERE source <> 'forecast' AND ts BETWEEN ? AND ? AND temp IS NOT NULL "
            "ORDER BY ts, CASE source WHEN 'obs' THEN 0 WHEN 'archive' THEN 1 WHEN 'station' THEN 2 ELSE 0 END"
        )
    ref = (readings or conn).execute(sql, (now - _WEEK_S - _COMPARE_WITHIN_S, now)).fetchall()
    times = [r[0] for r in ref]
    diffs = []
    for r in own:
        i = bisect_right(times, r["ts"]) - 1
        if i >= 0 and r["ts"] - times[i] <= _COMPARE_WITHIN_S:
            diffs.append(r["temp"] - ref[i][1])
    return round(sum(diffs) / len(diffs), 1) if diffs else None


def summary(conn: sqlite3.Connection, now: int) -> list[dict]:
    from hvac import systems

    out = []
    for s in sensors(conn):
        last = latest(conn, s["id"])
        readings = conn if s["system"] == 1 or s["place"] != "inside" else systems.open_system(conn, s["system"])
        try:
            out.append(s | {
                "ts": None if last is None else last["ts"] * 1000,
                "temp": None if last is None else last["temp"],
                "rh": None if last is None else last["rh"],
                "difference": _difference(conn, s, now, readings),
                "compared_with": "the thermostat" if s["place"] == "inside" else "the weather service",
            })
        finally:
            if readings is not conn:
                readings.close()
    return out


async def run(conn_factory, http, stop: asyncio.Event, clock) -> None:
    """Runner job: read the Home Assistant sensors once a minute. Sensors added later are picked up."""
    refused = False
    while not stop.is_set():
        conn = conn_factory()
        try:
            url = config.get_setting(conn, "ha_url")
            token = ha.load_token(url, saved_url=url) if url else None
            if token and any(s["source"] == "home_assistant" for s in sensors(conn)):
                await poll_home_assistant(conn, ha.HomeAssistantClient(http, url, token), int(clock()))
                refused = False
        except ha.AuthFailed:
            if not refused:
                log.warning("thermometers: Home Assistant refused the access token")
                refused = True
        finally:
            conn.close()
        try:
            await asyncio.wait_for(stop.wait(), 60)
        except TimeoutError:
            pass
