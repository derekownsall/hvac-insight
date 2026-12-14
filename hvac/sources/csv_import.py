"""Past readings from a CSV file: a generic export or an ecobee monthly report.

Each reading is stored like any other (raw event first, ``base.store_sample``) with the row's own time, so analyses and
``replay`` treat it like recorded data. Three rules keep the history honest:

* re-importing adds nothing (a time already imported is left alone);
* what a live connection recorded wins (rows within 10 minutes of it are left out);
* a hole in the data is recorded as a gap, so it stays unknown instead of looking like idle time.

A runtime-in-seconds column keeps runtime exact: a part-interval run is placed at the end of its interval when it
starts a cycle and at the start otherwise, so neighbouring intervals join into one cycle.
"""
from __future__ import annotations

import bisect
import csv
import io
import json
import math
import re
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from hvac import config
from hvac.cloud.parse import Sample
from hvac.sources import base

PROVIDER = "csv"
PRESETS = ("auto", "generic", "ecobee")
GAP_AFTER_S = 600
LIVE_MARGIN_S = 600
FUTURE_SLACK_S = 3600
MAX_BYTES = 25 * 1024 * 1024

# generic field -> header names recognised without a mapping (compared without case, spaces or punctuation)
FIELDS = {
    "timestamp": ("timestamp", "datetime", "time", "ts", "dateandtime"),
    "date": ("date",),
    "time": ("time",),
    "indoor_temp": ("indoortemp", "indoortemperature", "temperature", "temp", "currenttemp", "roomtemp"),
    "mode": ("mode", "hvacmode", "systemmode"),
    "heat_setpoint": ("heatsetpoint", "heatsettemp", "heatsp"),
    "cool_setpoint": ("coolsetpoint", "coolsettemp", "coolsp"),
    "running": ("running", "isrunning", "equipmentrunning"),
    "runtime": ("runtime", "runtimeseconds", "runtimes", "runtimesec"),
    "humidity": ("humidity", "indoorhumidity", "indoorrh", "rh"),
}
_MODES = {"off": 0, "0": 0, "heat": 1, "1": 1, "heating": 1, "auxheatonly": 1, "emergency": 1, "emergencyheat": 1,
          "cool": 2, "2": 2, "cooling": 2, "auto": 3, "3": 3, "heatcool": 3}
_TRUE = {"1", "true", "yes", "on", "running", "heating", "cooling"}
_FALSE = {"0", "false", "no", "off", "idle"}
_FORMATS = ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%y %H:%M:%S", "%m/%d/%y %H:%M",
            "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M")


class CsvError(ValueError):
    """Why the file cannot be used, in words for the person importing it."""


@dataclass
class _Row:
    ts: int
    temp: float | None = None
    rh: float | None = None
    mode: int | None = None
    heat_sp: float | None = None
    cool_sp: float | None = None
    running: bool | None = None
    runtime: float | None = None
    stage: int | None = None
    aux: bool | None = None
    fan: bool | None = None


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _number(text: str) -> float | None:
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _fahrenheit(value: float | None, celsius: bool) -> float | None:
    return round(value * 9 / 5 + 32, 1) if celsius and value is not None else value


def _parse_time(text: str) -> datetime | None:
    text = text.strip()
    if not text:
        return None
    number = _number(text)
    if number is not None:
        try:
            return datetime.fromtimestamp(number, timezone.utc) if 1e8 < number < 1e11 else None
        except (OverflowError, OSError, ValueError):
            return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for fmt in _FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _epoch(when: datetime, tz: ZoneInfo, previous: int | None) -> int:
    """UTC seconds; a time without an offset is local. In the hour that happens twice in autumn, a time that
    would go backwards is taken as the second one."""
    if when.tzinfo is not None:
        return int(when.timestamp())
    first = int(when.replace(tzinfo=tz).timestamp())
    if previous is not None and first <= previous:
        second = int(when.replace(tzinfo=tz, fold=1).timestamp())
        if second > previous:
            return second
    return first


def _table(text: str) -> tuple[list[str], list[list[str]], bool]:
    """(header, rows, had '#' comment lines)."""
    lines = text.lstrip("﻿").splitlines()
    commented = False
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
        commented = commented or lines[0].lstrip().startswith("#")
        lines.pop(0)
    if not lines:
        raise CsvError("the file is empty")
    first = lines[0]
    delimiter = max(",;\t", key=first.count)
    try:
        rows = [r for r in csv.reader(lines, delimiter=delimiter) if any(c.strip() for c in r)]
    except csv.Error as exc:
        raise CsvError(f"the file is not readable as CSV ({exc})") from None
    if not rows:
        raise CsvError("the file is empty")
    return [c.strip() for c in rows[0]], rows[1:], commented


# ---- the two layouts ----------------------------------------------------------------------------------------------------
def _find(header: list[str], names: tuple[str, ...]) -> int | None:
    normal = [_norm(h) for h in header]
    for name in names:
        if name in normal:
            return normal.index(name)
    return None


def _generic_columns(header: list[str], mapping: dict[str, str]) -> dict[str, int]:
    unknown = sorted(set(mapping) - set(FIELDS))
    if unknown:
        raise CsvError(f"unknown field {', '.join(unknown)}; the fields are {', '.join(FIELDS)}")
    columns: dict[str, int] = {}
    for field, wanted in mapping.items():
        index = _find(header, (_norm(wanted),))
        if index is None:
            raise CsvError(f"the file has no column named {wanted!r}")
        columns[field] = index
    for field, names in FIELDS.items():
        if field in columns:
            continue
        index = _find(header, names)
        if index is not None and index not in columns.values():
            columns[field] = index
    if "date" in columns and "timestamp" not in columns and "time" not in columns:
        columns["timestamp"] = columns.pop("date")
    if "date" in columns and "time" in columns:
        columns.pop("timestamp", None)
    elif "timestamp" not in columns:
        raise CsvError("no time column found: name one 'timestamp', or map it (timestamp=Your column)")
    if not {"indoor_temp", "running", "runtime", "mode"} & set(columns):
        raise CsvError("no temperature, mode or running column found; map your columns (indoor_temp=Your column)")
    return columns


def _generic(header, rows, mapping, celsius, tz):
    columns = _generic_columns(header, mapping)
    previous = None
    for cells in rows:
        def cell(field: str) -> str:
            index = columns.get(field)
            return cells[index].strip() if index is not None and index < len(cells) else ""

        text = f"{cell('date')} {cell('time')}".strip() if "date" in columns else cell("timestamp")
        when = _parse_time(text)
        if when is None:
            yield None
            continue
        previous = ts = _epoch(when, tz, previous)
        runtime = _number(cell("runtime"))
        flag = cell("running").lower()
        row = _Row(
            ts=ts, temp=_fahrenheit(_number(cell("indoor_temp")), celsius), rh=_number(cell("humidity")),
            mode=_MODES.get(_norm(cell("mode"))), heat_sp=_fahrenheit(_number(cell("heat_setpoint")), celsius),
            cool_sp=_fahrenheit(_number(cell("cool_setpoint")), celsius),
            running=True if flag in _TRUE else False if flag in _FALSE else None,
            runtime=max(runtime, 0.0) if runtime is not None else None,
        )
        empty = row.temp is None and row.mode is None and row.running is None and row.runtime is None
        yield None if empty else row


def _is_ecobee(header: list[str], commented: bool) -> bool:
    names = [_norm(h) for h in header]
    return "date" in names and "time" in names and (commented or any(h.lower().endswith("(sec)") for h in header))


def _ecobee(header, rows, tz):
    names = [_norm(h) for h in header]

    def column(*prefixes: str) -> tuple[int | None, bool]:
        for prefix in prefixes:
            for index, name in enumerate(names):
                if name.startswith(prefix):
                    return index, header[index].lower().replace(" ", "").endswith("(c)")
        return None, False

    date_i, time_i = _find(header, ("date",)), _find(header, ("time",))
    if date_i is None or time_i is None:
        raise CsvError("this is not an ecobee report: it has no Date and Time columns")
    temp_i, temp_c = column("currenttemp", "thermostattemperature")
    heat_i, heat_c = column("heatsettemp")
    cool_i, cool_c = column("coolsettemp")
    rh_i, _ = column("currenthumidity", "thermostathumidity")
    setting_i, _ = column("systemsetting")
    system_i, _ = column("systemmode")
    fan_i = next((i for i, h in enumerate(header) if re.fullmatch(r"fan\s*\(sec\)", h, re.IGNORECASE)), None)
    runtime = {
        i: name for i, (h, name) in enumerate(zip(header, names))
        if "(sec" in h.lower() and re.search("heat|cool|aux|comp", name) and not re.search("fan|humid|vent|econ", name)
    }
    if temp_i is None and not runtime:
        raise CsvError("this ecobee report has neither temperature nor runtime columns")
    previous = None
    for cells in rows:
        def cell(index: int | None) -> str:
            return cells[index].strip() if index is not None and index < len(cells) else ""

        when = _parse_time(f"{cell(date_i)} {cell(time_i)}")
        if when is None:
            yield None
            continue
        previous = ts = _epoch(when, tz, previous)
        seconds = {name: _number(cell(i)) for i, name in runtime.items()}
        known = {name: value for name, value in seconds.items() if value is not None}
        on = {name for name, value in known.items() if value > 0}
        mode = _MODES.get(_norm(cell(setting_i)))
        if mode is None:
            system = _norm(cell(system_i))
            mode = 0 if system == "off" else 1 if system.startswith("heat") else 2 if system.startswith("cool") else None
        aux_names = [name for name in known if "aux" in name]
        fan = _number(cell(fan_i))
        row = _Row(
            ts=ts, temp=_fahrenheit(_number(cell(temp_i)), temp_c), rh=_number(cell(rh_i)), mode=mode,
            heat_sp=_fahrenheit(_number(cell(heat_i)), heat_c), cool_sp=_fahrenheit(_number(cell(cool_i)), cool_c),
            runtime=max(max(known.values()), 0.0) if known else None,
            stage=(2 if any(n.endswith("2sec") and "aux" not in n for n in on) else 1) if on else None,
            aux=any(known[n] > 0 for n in aux_names) if aux_names else None,
            fan=None if fan is None else fan > 0,
        )
        yield None if row.temp is None and row.runtime is None else row


# ---- rows to samples ----------------------------------------------------------------------------------------------------
def _interval(rows: list[_Row]) -> int:
    steps = [b.ts - a.ts for a, b in zip(rows, rows[1:]) if b.ts > a.ts]
    return int(statistics.median(steps)) if steps else 300


def _sample(row: _Row, ts: int, running: bool | None) -> Sample:
    mode = row.mode
    return Sample(
        ts=ts, indoor_temp=row.temp, indoor_rh=row.rh, mode=mode, heat_sp=row.heat_sp, cool_sp=row.cool_sp,
        equipment_status=None if running is None else int(running), stage=row.stage if running else None,
        fan_running=row.fan, aux_power=(row.aux and running) if row.aux is not None else None,
        preset_id=None, hold_active=None, action_source=None, status_changed_ts=None,
    )


def _events(rows: list[_Row], interval: int) -> list[list[Sample]]:
    """The samples each row becomes: one, or two when it ran for part of its interval."""
    out: list[list[Sample]] = []
    ran_to_end = False
    for i, row in enumerate(rows):
        joined = i > 0 and row.ts - rows[i - 1].ts <= interval
        continuing = ran_to_end and joined
        ran_to_end = False
        if row.runtime is None:
            ran_to_end = bool(row.running)
            out.append([_sample(row, row.ts, row.running)])
        elif row.runtime >= interval - 1:
            ran_to_end = True
            out.append([_sample(row, row.ts, True)])
        elif row.runtime <= 0:
            out.append([_sample(row, row.ts, False)])
        else:
            seconds = max(int(round(row.runtime)), 1)
            following = rows[i + 1] if i + 1 < len(rows) else None
            goes_on = following is not None and following.ts - row.ts <= interval and (following.runtime or 0) > 0
            if goes_on and not continuing:
                ran_to_end = True
                out.append([_sample(row, row.ts, False), _sample(row, row.ts + interval - seconds, True)])
            else:
                out.append([_sample(row, row.ts, True), _sample(row, row.ts + seconds, False)])
    return out


# ---- storing ------------------------------------------------------------------------------------------------------------
def _existing(conn: sqlite3.Connection, lo: int, hi: int) -> tuple[set[int], list[int]]:
    """Times already imported from CSV, and (sorted) the times recorded some other way, within [lo, hi]."""
    imported: set[int] = set()
    live: list[int] = []
    for received_at, source, payload in conn.execute(
            "SELECT received_at, source, payload_json FROM raw_event WHERE received_at BETWEEN ? AND ? "
            "ORDER BY received_at", (lo, hi)):
        is_csv = False
        if source == "live":
            try:
                is_csv = json.loads(payload).get("provider") == PROVIDER
            except (ValueError, AttributeError):
                pass
        if is_csv:
            imported.add(received_at)
        else:
            live.append(received_at)
    return imported, live


def _near(sorted_times: list[int], ts: int, margin: int) -> bool:
    i = bisect.bisect_left(sorted_times, ts - margin)
    return i < len(sorted_times) and sorted_times[i] <= ts + margin


def _record_gaps(conn: sqlite3.Connection, added: set[int], gap_after_s: int) -> None:
    """Recompute the gaps around the newly added times: a gap now filled goes away, a new hole is recorded."""
    lo, hi = min(added), max(added)
    before = conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at < ?", (lo,)).fetchone()[0]
    after = conn.execute("SELECT MIN(received_at) FROM raw_event WHERE received_at > ?", (hi,)).fetchone()[0]
    times = [r[0] for r in conn.execute(
        "SELECT DISTINCT received_at FROM raw_event WHERE received_at BETWEEN ? AND ? ORDER BY received_at",
        (lo if before is None else before, hi if after is None else after))]
    with conn:
        for a, b in zip(times, times[1:]):
            if a not in added and b not in added:
                continue
            conn.execute("DELETE FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)", (b, a))
            if b - a > gap_after_s:
                conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (a, b, "not in the imported file"))


def import_text(conn: sqlite3.Connection, text: str, preset: str = "auto", mapping: dict[str, str] | None = None,
                celsius: bool = False, now: float | None = None) -> dict:
    """Store the readings of a CSV file. Returns counts of rows: ``rows`` in the file, ``added``, ``already``
    imported, ``overlap`` with live recording, ``bad`` (unreadable, empty or in the future), plus ``preset``,
    ``first_ts`` and ``last_ts`` of what was added. Raises CsvError (and stores nothing) if the file is unusable."""
    if preset not in PRESETS:
        raise CsvError(f"unknown preset {preset!r}; use {', '.join(PRESETS)}")
    mapping = dict(mapping or {})
    header, cells, commented = _table(text)
    if preset == "auto":
        preset = "ecobee" if not mapping and _is_ecobee(header, commented) else "generic"
    try:
        tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    except Exception:
        tz = ZoneInfo("America/New_York")
    parsed = _ecobee(header, cells, tz) if preset == "ecobee" else _generic(header, cells, mapping, celsius, tz)
    latest = (datetime.now(timezone.utc).timestamp() if now is None else now) + FUTURE_SLACK_S
    result = {"preset": preset, "rows": len(cells), "added": 0, "already": 0, "overlap": 0, "bad": 0,
              "first_ts": None, "last_ts": None}
    by_time: dict[int, _Row] = {}
    for row in parsed:
        if row is None or not 0 < row.ts <= latest:
            result["bad"] += 1
        elif row.ts in by_time:
            result["already"] += 1
        else:
            by_time[row.ts] = row
    rows = [by_time[ts] for ts in sorted(by_time)]
    if not rows:
        raise CsvError("no usable rows: check the time column and that there are readings in the file")

    interval = _interval(rows)
    imported, live = _existing(conn, rows[0].ts - LIVE_MARGIN_S, rows[-1].ts + interval + LIVE_MARGIN_S)
    added: set[int] = set()
    synchronous = conn.execute("PRAGMA synchronous").fetchone()[0]
    conn.execute("PRAGMA synchronous=NORMAL")  # thousands of small commits; WAL stays consistent
    try:
        for row, samples in zip(rows, _events(rows, interval)):
            if _near(live, row.ts, LIVE_MARGIN_S):
                result["overlap"] += 1
                continue
            new = [s for s in samples if s.ts not in imported]
            if not new or row.ts in imported:
                result["already"] += 1
                continue
            for sample in new:
                base.store_sample(conn, PROVIDER, sample, sample.ts)
                added.add(sample.ts)
            result["added"] += 1
    finally:
        conn.execute(f"PRAGMA synchronous={int(synchronous)}")
    if added:
        _record_gaps(conn, added, max(GAP_AFTER_S, 3 * interval))
        result["first_ts"], result["last_ts"] = min(added), max(added)
    return result


def decode(data: bytes) -> str:
    encodings = ("utf-16",) if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CsvError("the file is not a text file")


def import_file(conn: sqlite3.Connection, path: Path, **kwargs) -> dict:
    return import_text(conn, decode(Path(path).read_bytes()), **kwargs)


def refresh_after_import(conn: sqlite3.Connection, first_ts: int, now: float | None = None) -> None:
    """Rebuild cycles and days so the imported history shows at once, and have the nightly run refit what it covers."""
    import pandas as pd

    from hvac.analysis import engine

    moment = pd.Timestamp(datetime.now(timezone.utc) if now is None else datetime.fromtimestamp(now, timezone.utc))
    try:
        tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    except Exception:
        tz = ZoneInfo("America/New_York")
    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    if first is None:
        return
    engine._refresh_derived(conn, moment, tz, True, pd.Timestamp(int(first), unit="s", tz="UTC"))
    engine.day_changed(conn, datetime.fromtimestamp(first_ts, tz).date().isoformat())
    engine.kinds_changed(conn, engine.ANALYSES)
