"""Past readings from a CSV file: a generic export or an ecobee monthly report.

Each reading is stored like any other (raw event first, ``base.store_sample``) with the row's own time, so analyses and
``replay`` treat it like recorded data. Three rules keep the history honest:

* re-importing adds nothing (a time already imported is left alone);
* what a live connection recorded wins (rows within 10 minutes of it are left out);
* a hole in the data is recorded as a gap, so it stays unknown instead of looking like idle time.

Days and months written as numbers are read one way for the whole file, never row by row, and a file that could be
read either way is refused until the order is chosen. ``remove_imported`` takes imported rows out again; it never
touches what a live connection recorded.

A runtime-in-seconds column keeps runtime exact: a part-interval run is placed at the end of its interval when it
starts a cycle and at the start otherwise, so neighbouring intervals join into one cycle.
"""
from __future__ import annotations

import bisect
import csv
import io
import json
import logging
import math
import re
import sqlite3
import statistics
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from hvac import collector, config
from hvac.analysis.direction import mark
from hvac.cloud.parse import Sample, is_offline, mac_matches, parse_record, same_state
from hvac.sources import base

log = logging.getLogger("hvac.sources.csv")

PROVIDER = "csv"
PRESETS = ("auto", "generic", "ecobee")
GAP_AFTER_S = 600
LIVE_MARGIN_S = 600
FUTURE_SLACK_S = 3600
MAX_BYTES = 25 * 1024 * 1024
MIN_TS = 946_684_800           # 2000-01-01: nothing older is a real reading (a clock that was reset)
MAX_TS = 4_102_444_800         # 2100-01-01
TEMP_LIMITS = (-60.0, 160.0)   # °F
DATE_ORDERS = ("auto", "mdy", "dmy")
IMPORT_LOCK = threading.RLock()   # "is this time already there?" and the insert must not interleave between imports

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
_FORMATS = ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M")
_CLOCKS = ("%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p", "%H:%M:%S.%f")
_NUMERIC_DATE = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?![\d.])[T,]?\s*(.*)$")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")
_BLANK = {"", "-", "--", "na", "n/a", "nan", "null", "none", "unknown", "unavailable"}
# a unit at the end of a column name: "(°C)", "[F]", "(%)", "°F", "_c"
_UNIT_SUFFIX = re.compile(r"(?:\s*[(\[]\s*(?:°|º|deg(?:rees)?\.?)?\s*(?P<a>[cf]|%(?:\s*rh)?|seconds|secs|sec|s)\s*[)\]]"
                          r"|\s*[°º]\s*(?P<b>[cf])|[_ ](?:deg[_ ]?)?(?P<c>[cf]))\s*$", re.IGNORECASE)
_LABELS = {"indoor_temp": "indoor temperature", "heat_setpoint": "heat setpoint", "cool_setpoint": "cool setpoint",
           "humidity": "humidity", "runtime": "runtime"}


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
    direction: str | None = None   # "heat"/"cool": which runtime column ran last


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _unit(header: str) -> tuple[str, str | None]:
    """(the column name without a trailing unit, "c" or "f" if the unit was a temperature scale)."""
    m = _UNIT_SUFFIX.search(header)
    if m is None:
        return header, None
    unit = (m["a"] or m["b"] or m["c"]).lower()
    return header[:m.start()], unit if unit in ("c", "f") else None


def _float(text: str, decimal_comma: bool = True) -> float | None:
    """The number a cell holds (possibly infinite), or None. "20,5" is twenty and a half; in a comma-separated
    file three digits after the comma would be a thousands separator instead, so those are not read."""
    text = text.strip()
    if _DECIMAL_COMMA.match(text) and (decimal_comma or len(text.partition(",")[2]) < 3):
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _number(text: str, decimal_comma: bool = True) -> float | None:
    value = _float(text, decimal_comma)
    return value if value is not None and math.isfinite(value) else None


def _fahrenheit(value: float | None, celsius: bool) -> float | None:
    return round(value * 9 / 5 + 32, 1) if celsius and value is not None else value


def _parse_time(text: str, day_first: bool = False) -> datetime | None:
    text = text.strip()
    if not text:
        return None
    number = _number(text, False)
    if number is not None and not _NUMERIC_DATE.match(text):
        try:
            return datetime.fromtimestamp(number, timezone.utc) if 1e8 < number < 1e11 else None
        except (OverflowError, OSError, ValueError):
            return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    m = _NUMERIC_DATE.match(text)
    if m:
        first, second, year = int(m[1]), int(m[3]), int(m[4]) + (2000 if len(m[4]) == 2 else 0)
        day, month = (first, second) if day_first or m[2] == "." else (second, first)   # dotted dates are day first
        for fmt in _CLOCKS:
            try:
                clock = datetime.strptime(m[5], fmt)
                return datetime(year, month, day, clock.hour, clock.minute, clock.second)
            except ValueError:
                continue
        return None
    for fmt in _FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def day_first(stamps: list[str], date_order: str = "auto", latest: float | None = None) -> bool:
    """Whether numbers such as 05/01/2026 in these times are day/month, decided for the whole file at once. CsvError
    when the file mixes the two, contradicts the chosen order, or could be read either way with different results."""
    if date_order not in DATE_ORDERS:
        raise CsvError(f"unknown date order {date_order!r}; use {', '.join(DATE_ORDERS)}")
    found = []
    for stamp in stamps:
        m = _NUMERIC_DATE.match(stamp.strip())
        if m and m[2] != ".":
            found.append((int(m[1]), int(m[3]), int(m[4]) + (2000 if len(m[4]) == 2 else 0), m[0].split()[0]))
    if not found:
        return date_order == "dmy"
    proof_dmy = next((t for a, b, _, t in found if a > 12 >= b), None)
    proof_mdy = next((t for a, b, _, t in found if b > 12 >= a), None)
    if proof_dmy and proof_mdy:
        raise CsvError(f"the file mixes day/month and month/day dates ({proof_dmy} and {proof_mdy}); "
                       "export it again with one date order")
    if date_order != "auto":
        wrong = proof_dmy if date_order == "mdy" else proof_mdy
        if wrong:
            raise CsvError(f"the date {wrong} cannot be read with the chosen date order; choose the other one")
        return date_order == "dmy"
    if proof_dmy or proof_mdy:
        return bool(proof_dmy)
    if all(a == b for a, b, _, _ in found):
        return False
    # Every number is 12 or less. Past readings cannot be in the future, and neighbouring rows are days apart at
    # most, not months: take an order only when one of these rules the other out.
    limit = datetime.fromtimestamp(latest, timezone.utc).date() + timedelta(days=1) if latest else date.max
    future, jumps = [], []
    for dmy in (False, True):
        days = []
        for a, b, year, _ in found:
            try:
                days.append(date(year, b, a) if dmy else date(year, a, b))
            except ValueError:
                continue
        future.append(sum(d > limit for d in days))
        jumps.append(sum(abs((y - x).days) for x, y in zip(days, days[1:])))
    if bool(future[0]) != bool(future[1]):
        return bool(future[0])
    for dmy in (0, 1):
        if jumps[dmy] < jumps[1 - dmy] and jumps[dmy] * 5 <= jumps[1 - dmy]:
            return bool(dmy)
    raise CsvError(f"the dates could be day/month or month/day (such as {found[0][3]}); choose the date order "
                   "(Setup page: Date order; command line: --date-order dmy or mdy)")


def oldest_first(times: list[datetime | None]) -> list[int]:
    """The row numbers in time order of the file: reversed for a newest-first export, so that the repeated autumn
    hour can be told apart."""
    seen = [t.replace(tzinfo=None) for t in times if t is not None]
    down = sum(b < a for a, b in zip(seen, seen[1:]))
    up = sum(b > a for a, b in zip(seen, seen[1:]))
    order = list(range(len(times)))
    return order[::-1] if down > up else order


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


def _table(text: str) -> tuple[list[str], list[list[str]], bool, str]:
    """(header, rows, had '#' comment lines, delimiter)."""
    lines = text.lstrip("﻿").splitlines()
    commented, skipped = False, 0
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
        commented = commented or lines[0].lstrip().startswith("#")
        lines.pop(0)
        skipped += 1
    if not lines:
        raise CsvError("the file is empty")
    delimiter = max(",;\t", key=lines[0].count)
    reader = csv.reader(lines, delimiter=delimiter)
    rows, at = [], 0
    try:
        for row in reader:
            width = len(rows[0]) if rows else len(row)
            # a field that runs over lines which look like rows of their own is a quote that was never closed
            if reader.line_num - at > 1 and any(line.count(delimiter) >= max(width - 1, 1)
                                                for line in lines[at + 1:reader.line_num]):
                raise CsvError(f"a quote mark on line {skipped + at + 1} is not closed, so the lines after it would be lost")
            at = reader.line_num
            if any(c.strip() for c in row):
                rows.append(row)
    except csv.Error as exc:
        raise CsvError(f"the file is not readable as CSV near line {skipped + at + 1} ({exc})") from None
    if not rows:
        raise CsvError("the file is empty")
    return [c.strip() for c in rows[0]], rows[1:], commented, delimiter


# ---- the two layouts ----------------------------------------------------------------------------------------------------
class _Values:
    """Reads the numeric cells of one file and keeps count of what could not be used."""

    def __init__(self, decimal_comma: bool):
        self.decimal_comma = decimal_comma
        self.seen: dict[str, list] = {}   # field -> [used, unreadable, impossible, an unreadable example]
        self.notes: list[str] = []

    def number(self, field: str, text: str, celsius: bool = False) -> float | None:
        text = text.strip()
        if text.lower() in _BLANK:
            return None
        counts = self.seen.setdefault(field, [0, 0, 0, ""])
        humidity = field == "humidity"
        value = _float(text.removesuffix("%") if humidity else text, self.decimal_comma)
        if value is None:
            counts[1] += 1
            counts[3] = counts[3] or text[:30]
            return None
        low, high = (-math.inf, math.inf)
        if field in ("indoor_temp", "heat_setpoint", "cool_setpoint"):
            value, (low, high) = _fahrenheit(value, celsius), TEMP_LIMITS
        elif humidity:
            low, high = 0.0, 100.0
        if not math.isfinite(value) or not low <= value <= high:
            counts[2] += 1
            return None
        counts[0] += 1
        return value

    def warnings(self) -> list[str]:
        """What to tell the person; CsvError when a column has values and not one of them can be used."""
        out = list(self.notes)
        for field, (used, unreadable, impossible, example) in self.seen.items():
            label = _LABELS.get(field, field)
            limits = "0 to 100 %" if field == "humidity" else f"{TEMP_LIMITS[0]:g} to {TEMP_LIMITS[1]:g} °F"
            if not used and unreadable and not impossible:
                raise CsvError(f"the {label} column has no readable numbers (such as {example!r}); nothing was imported")
            if not used and impossible and field == "indoor_temp":
                raise CsvError(f"no {label} in the file is between {limits} (is the °C box right?); nothing was imported")
            if unreadable:
                out.append(f"{unreadable} values in the {label} column are not numbers (such as {example!r}) "
                           "and were left out.")
            if impossible:
                out.append(f"{impossible} {label} values outside {limits} were left out.")
        return out


def _find(header: list[str], names: tuple[str, ...]) -> int | None:
    for normal in ([_norm(h) for h in header], [_norm(_unit(h)[0]) for h in header]):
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


def _generic(header, mapping, celsius, values: _Values):
    """(the time text of a row, the reading a row holds, the columns used)."""
    columns = _generic_columns(header, mapping)

    def cell(cells: list[str], field: str) -> str:
        index = columns.get(field)
        return cells[index].strip() if index is not None and index < len(cells) else ""

    scale = {}   # a unit in the column's name says more than the box
    for field in ("indoor_temp", "heat_setpoint", "cool_setpoint"):
        unit = _unit(header[columns[field]])[1] if field in columns else None
        scale[field] = celsius if unit is None else unit == "c"
        if unit == "f" and celsius:
            values.notes.append(f"Column {header[columns[field]]!r} says °F, so it was not converted.")

    def stamp(cells: list[str]) -> str:
        return f"{cell(cells, 'date')} {cell(cells, 'time')}".strip() if "date" in columns else cell(cells, "timestamp")

    def reading(cells: list[str], ts: int) -> _Row | None:
        def number(field: str) -> float | None:
            return values.number(field, cell(cells, field), scale.get(field, False))

        runtime = number("runtime")
        flag = cell(cells, "running").lower()
        row = _Row(
            ts=ts, temp=number("indoor_temp"), rh=number("humidity"), mode=_MODES.get(_norm(cell(cells, "mode"))),
            heat_sp=number("heat_setpoint"), cool_sp=number("cool_setpoint"),
            running=True if flag in _TRUE else False if flag in _FALSE else None,
            runtime=max(runtime, 0.0) if runtime is not None else None,
        )
        empty = row.temp is None and row.mode is None and row.running is None and row.runtime is None
        return None if empty else row

    return stamp, reading, set(columns.values())


def _is_ecobee(header: list[str], commented: bool) -> bool:
    names = [_norm(h) for h in header]
    return "date" in names and "time" in names and (commented or any(h.lower().endswith("(sec)") for h in header))


def _ecobee(header, values: _Values):
    names = [_norm(h) for h in header]

    def column(*prefixes: str) -> tuple[int | None, bool]:
        for prefix in prefixes:
            for index, name in enumerate(names):
                if name.startswith(prefix):
                    return index, _unit(header[index])[1] == "c"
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
    last_direction = None

    def stamp(cells: list[str]) -> str:
        return " ".join(cells[i].strip() for i in (date_i, time_i) if i < len(cells)).strip()

    def reading(cells: list[str], ts: int) -> _Row | None:
        nonlocal last_direction

        def cell(index: int | None) -> str:
            return cells[index].strip() if index is not None and index < len(cells) else ""

        seconds = {name: _number(cell(i), values.decimal_comma) for i, name in runtime.items()}
        known = {name: value for name, value in seconds.items() if value is not None}
        on = {name for name, value in known.items() if value > 0}
        mode = _MODES.get(_norm(cell(setting_i)))
        if mode is None:
            system = _norm(cell(system_i))
            mode = 0 if system == "off" else 1 if system.startswith("heat") else 2 if system.startswith("cool") else None
        aux_names = [name for name in known if "aux" in name]
        fan = _number(cell(fan_i), values.decimal_comma)
        if any("cool" in name for name in on):
            last_direction = "cool"
        elif any("heat" in name or "aux" in name for name in on):
            last_direction = "heat"
        row = _Row(
            ts=ts, temp=values.number("indoor_temp", cell(temp_i), temp_c), rh=values.number("humidity", cell(rh_i)),
            mode=mode, heat_sp=values.number("heat_setpoint", cell(heat_i), heat_c),
            cool_sp=values.number("cool_setpoint", cell(cool_i), cool_c),
            runtime=max(max(known.values()), 0.0) if known else None,
            stage=(2 if any(n.endswith("2sec") and "aux" not in n for n in on) else 1) if on else None,
            aux=any(known[n] > 0 for n in aux_names) if aux_names else None,
            fan=None if fan is None else fan > 0, direction=last_direction,
        )
        return None if row.temp is None and row.runtime is None else row

    return stamp, reading, None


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
        preset_id=None, hold_active=None, action_source=mark(row.direction), status_changed_ts=None,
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
            conn.execute(
                "DELETE FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?) "
                "AND NOT (end_ts IS NULL AND cause = ?)",
                (b, a, collector.OFFLINE_CAUSE),
            )
            if b - a > gap_after_s:
                conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (a, b, "not in the imported file"))


def import_text(conn: sqlite3.Connection, text: str, preset: str = "auto", mapping: dict[str, str] | None = None,
                celsius: bool = False, now: float | None = None, date_order: str = "auto", replace: bool = False) -> dict:
    """Store the readings of a CSV file. Returns counts of rows: ``rows`` in the file, ``added``, ``already``
    imported, ``overlap`` with live recording, ``bad`` (unreadable, empty or in the future), plus ``preset``,
    ``first_ts`` and ``last_ts`` of what was added, ``warnings``, ``ignored`` (columns not used) and, with ``replace``
    (earlier imports within this file's time range are taken out first), ``replaced``. ``changed_from`` is the first
    time that changed, for ``refresh_after_import``. Raises CsvError (and stores nothing) if the file is unusable."""
    if preset not in PRESETS:
        raise CsvError(f"unknown preset {preset!r}; use {', '.join(PRESETS)}")
    mapping = dict(mapping or {})
    header, cells, commented, delimiter = _table(text)
    if preset == "auto":
        preset = "ecobee" if not mapping and _is_ecobee(header, commented) else "generic"
    try:
        tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    except Exception:
        tz = ZoneInfo("America/New_York")
    values = _Values(delimiter != ",")
    stamp, reading, used = _ecobee(header, values) if preset == "ecobee" else _generic(header, mapping, celsius, values)
    latest = (datetime.now(timezone.utc).timestamp() if now is None else now) + FUTURE_SLACK_S
    stamps = [stamp(c) for c in cells]
    dmy = day_first(stamps, date_order, latest)
    times = [_parse_time(t, dmy) for t in stamps]
    result = {"preset": preset, "rows": len(cells), "added": 0, "already": 0, "overlap": 0, "bad": 0,
              "first_ts": None, "last_ts": None, "replaced": 0, "changed_from": None, "warnings": [],
              "ignored": [] if used is None else [h for i, h in enumerate(header) if h and i not in used]}
    by_time: dict[int, _Row] = {}
    previous = None
    for i in oldest_first(times):
        when, row = times[i], None
        if when is not None and 1999 <= when.year <= 2100:
            previous = ts = _epoch(when, tz, previous)
            if MIN_TS <= ts <= latest:
                row = reading(cells[i], ts)
        if row is None:
            result["bad"] += 1
        elif row.ts in by_time:
            result["already"] += 1
        else:
            by_time[row.ts] = row
    result["warnings"] = values.warnings()
    rows = [by_time[ts] for ts in sorted(by_time)]
    if not rows:
        raise CsvError("no usable rows: check the time column and that there are readings in the file")

    with IMPORT_LOCK:
        _store(conn, rows, replace, result)
    return result


def _store(conn: sqlite3.Connection, rows: list[_Row], replace: bool, result: dict) -> None:
    interval = _interval(rows)
    if replace:
        result["replaced"], result["changed_from"], _ = _remove(conn, rows[0].ts, rows[-1].ts + interval - 1)
    imported, live = _existing(conn, rows[0].ts - LIVE_MARGIN_S, rows[-1].ts + interval + LIVE_MARGIN_S)
    added: set[int] = set()
    synchronous = conn.execute("PRAGMA synchronous").fetchone()[0]
    conn.execute("PRAGMA synchronous=NORMAL")  # thousands of small rows; batch commits keep WAL contention low

    class _Batched:
        def __init__(self, real):
            self._real = real

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __getattr__(self, name):
            return getattr(self._real, name)

    batched = _Batched(conn)
    pending = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        for row, samples in zip(rows, _events(rows, interval)):
            if _near(live, row.ts, LIVE_MARGIN_S):
                result["overlap"] += 1
                continue
            new = [s for s in samples if s.ts not in imported]
            if not new or row.ts in imported:
                result["already"] += 1
                continue
            for sample in new:
                base.store_sample(batched, PROVIDER, sample, sample.ts)
                added.add(sample.ts)
                pending += 1
            result["added"] += 1
            if pending >= 500:
                conn.commit()
                conn.execute("BEGIN IMMEDIATE")
                pending = 0
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.execute(f"PRAGMA synchronous={int(synchronous)}")
    if added:
        _record_gaps(conn, added, max(GAP_AFTER_S, 3 * interval))
        result["first_ts"], result["last_ts"] = min(added), max(added)
        result["changed_from"] = min(added) if result["changed_from"] is None else min(result["changed_from"], min(added))


def _remove(conn: sqlite3.Connection, lo: int | None = None, hi: int | None = None) -> tuple[int, int | None, int | None]:
    """Take imported readings (all, or those within [lo, hi]) out, with their samples, and set the gaps back to what
    the remaining readings show. Days and run periods are cleared for ``refresh_after_import`` to build again.
    Returns (how many, first time, last time)."""
    found = conn.execute(
        "SELECT id, received_at FROM raw_event WHERE source = 'live' AND received_at BETWEEN ? AND ? AND "
        "CASE WHEN json_valid(payload_json) THEN json_extract(payload_json, '$.provider') END = ? ORDER BY received_at",
        (-(2 ** 62) if lo is None else lo, 2 ** 62 if hi is None else hi, PROVIDER)).fetchall()
    if not found:
        return 0, None, None
    times = [r[1] for r in found]
    with conn:
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS gone(id INTEGER PRIMARY KEY)")
        conn.execute("DELETE FROM temp.gone")
        conn.executemany("INSERT INTO temp.gone(id) VALUES (?)", [(r[0],) for r in found])
        conn.execute("DELETE FROM sample WHERE raw_event_id IN (SELECT id FROM temp.gone)")
        conn.execute("DELETE FROM raw_event WHERE id IN (SELECT id FROM temp.gone)")
        conn.execute("DELETE FROM day")
        conn.execute("DELETE FROM cycle")
        conn.execute("DELETE FROM model_fit WHERE window_start <= ? AND window_end >= ?", (times[-1], times[0]))
    _restore_live(conn, times)
    _restore_gaps(conn, times)
    return len(found), times[0], times[-1]


def _restore_live(conn: sqlite3.Connection, times: list[int]) -> None:
    """A live reading that only repeated an imported one got no sample of its own; give it one now."""
    mac = collector._find_mac(conn)
    reached = None
    for ts in times:
        if reached is not None and ts < reached:
            continue
        row = conn.execute("SELECT id, received_at, source, payload_json FROM raw_event WHERE received_at > ? "
                           "ORDER BY received_at, id LIMIT 1", (ts,)).fetchone()
        if row is None:
            return
        reached = row["received_at"]
        try:
            payload = json.loads(row["payload_json"])
            if row["source"] == "live":
                collector.ingest(conn, row["id"], "live", payload, reached, mac)   # adds nothing if nothing changed
            elif row["source"] == "record":   # not through ingest: that would log its configuration again
                if not isinstance(payload, dict) or not payload or payload.get("heartbeat") is True:
                    continue
                if payload.get("macAddress") and mac and not mac_matches(payload["macAddress"], mac):
                    continue
                if is_offline("record", payload, mac):
                    continue
                sample, before = parse_record(payload, reached), collector._latest_sample(conn, reached)
                if sample is not None and (before is None or not same_state(sample, before)):
                    with conn:
                        collector._insert_sample(conn, sample, row["id"])
        except Exception:
            log.warning("could not read raw event %s again", row["id"], exc_info=True)


def _restore_gaps(conn: sqlite3.Connection, removed: list[int]) -> None:
    """The holes between what is left, wherever something was taken out."""
    lo, hi = removed[0], removed[-1]
    before = conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at < ?", (lo,)).fetchone()[0]
    after = conn.execute("SELECT MIN(received_at) FROM raw_event WHERE received_at > ?", (hi,)).fetchone()[0]
    times = [r[0] for r in conn.execute(
        "SELECT DISTINCT received_at FROM raw_event WHERE received_at BETWEEN ? AND ? ORDER BY received_at",
        (lo if before is None else before, hi if after is None else after))]
    first, last = conn.execute("SELECT MIN(received_at), MAX(received_at) FROM raw_event").fetchone()
    with conn:
        if first is None:
            conn.execute("DELETE FROM gap")
            return
        if before is None:   # history now starts later
            conn.execute("DELETE FROM gap WHERE end_ts IS NOT NULL AND end_ts <= ?", (first,))
        if after is None:
            conn.execute("DELETE FROM gap WHERE end_ts IS NOT NULL AND start_ts >= ?", (last,))
        for a, b in zip(times, times[1:]):
            if bisect.bisect_right(removed, a) >= bisect.bisect_left(removed, b):
                continue
            conn.execute(
                "DELETE FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?) "
                "AND NOT (end_ts IS NULL AND cause = ?)",
                (b, a, collector.OFFLINE_CAUSE),
            )
            if b - a > GAP_AFTER_S:
                conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (a, b, "not recorded"))


def remove_imported(conn: sqlite3.Connection, now: float | None = None) -> dict:
    """Take every imported reading out of this database. What a live connection recorded stays."""
    with IMPORT_LOCK:
        removed, first, last = _remove(conn)
        if removed:
            refresh_after_import(conn, first, now)
    return {"removed": removed, "first_ts": first, "last_ts": last,
            "message": f"{removed} imported readings were removed. Live readings were not touched."}


def parse_mapping(text: str) -> dict[str, str]:
    """Column names typed as ``field=Column name``, one per line (or separated by semicolons)."""
    columns = {}
    for item in text.replace(";", "\n").splitlines():
        field, sep, column = item.partition("=")
        if not item.strip():
            continue
        if not sep or not field.strip() or not column.strip():
            raise CsvError(f"column names are written field=Column name, one per line, not {item[:60]!r}")
        columns[field.strip()] = column.strip()
    return columns


def describe(result: dict) -> str:
    """What an import did, in words."""
    text = (f"{result['rows']} rows read: {result['added']} added, {result['already']} already there, "
            f"{result['overlap']} left out because they were recorded live, {result['bad']} unusable.")
    if result["replaced"]:
        text += f" {result['replaced']} readings imported earlier for the same times were replaced."
    if result["warnings"]:
        text += " " + " ".join(result["warnings"])
    if result["ignored"]:
        more = " and others" if len(result["ignored"]) > 10 else ""
        text += f" Columns not used: {', '.join(result['ignored'][:10])}{more}."
    return text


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
    with IMPORT_LOCK:   # two rebuilds at once would store run periods twice
        _refresh(conn, first_ts, now)


def _refresh(conn: sqlite3.Connection, first_ts: int, now: float | None) -> None:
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
