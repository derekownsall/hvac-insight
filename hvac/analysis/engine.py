"""Analysis engine: a registry of analyses, the nightly run that feeds them, and the ``model_fit`` cache.

``run_nightly`` first brings the derived tables up to date (``rebuild_cycles``, then ``build_days`` /
``save_days``), then runs every registered analysis on its trailing window and, when it asks for
them, on rolling windows, and stores each result in ``model_fit``. No window ever reaches back past
the last thermostat configuration change (``EngineInput.baseline_start``): a model fitted across a
change describes neither house state.

Which days are rebuilt: the last 14 local days, or from the day after the newest stored day when the
app was off for longer, or everything the first time (no stored days) and with ``rebuild=True``. Weather
older than that has settled (archive data replaces forecast/observed values after a few days).

An analysis that raises is logged and stored as a refusal: one broken analysis never stops the others
or the nightly job. The same holds for the derived-table refresh and for building a window's input: a
failure there is logged, recorded in the ``last_analysis_run`` setting (the Health page shows it) and the
run goes on with the tables it has.

``model_fit`` holds two kinds of rows. *Rolling* windows (past windows on a fixed grid of local days, each
computed once) and the *trailing* window of the latest run, which replaces last night's trailing row, so the
table stays bounded and trend code can ask for the independent rolling windows only
(``history(..., rolling_only=True)``). Tagging a day (``day_changed``) fixes that day's ``excluded_reason`` at
once and records the date in the ``analysis_dirty_from`` setting: the next run recomputes every stored
rolling window that contains the date, then clears the mark. A changed input that affects every window of some
analyses (the heat pump's rated capacities) is recorded with ``kinds_changed`` in ``analysis_stale_kinds``: the next
run recomputes every stored rolling window of those kinds, then clears that mark.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from hvac import config
from hvac.analysis.changepoint import fit_5p, fit_cooling, fit_heating
from hvac.analysis.changepoint import fit_cooling_night, fit_heating_night
from hvac.analysis.cycles import rebuild_cycles
from hvac.analysis import humidity, normal_year, rc_model
from hvac.analysis import solar
from hvac.analysis.daily import build_days, refresh_exclusion, save_days
from hvac.analysis.frames import (
    BASELINE_FIELDS,
    as_utc_ts,
    hourly_frame,
    load_config_changes,
    load_cycles,
    load_days,
    load_gaps,
    load_samples,
    load_tags,
    local_day_bounds,
)
from hvac.analysis.stats import AnalysisResult
from hvac.collector import CLOCK_SLACK_S, MIN_PLAUSIBLE_TS, REBUILD_PENDING_KEY
from hvac.weather.store import load_weather

log = logging.getLogger(__name__)

DEFAULT_WINDOW_DAYS = 60
REBUILD_DAYS = 14
RUN_HOUR_LOCAL = 2
STALE_AFTER_S = 24 * 3600
MAX_CACHED_INPUTS = 4   # analysis inputs held in memory at once during a run
MIN_ROLLING_DAYS = 14   # a rolling window cut short by a configuration change to less than this is skipped
_EPOCH = pd.Timestamp(0, unit="s", tz="UTC")
_RESERVED_METRIC_KEYS = {"details", "n", "ok", "refusal", "rolling"}
DIRTY_KEY = "analysis_dirty_from"       # setting: earliest local date whose exclusion changed since the last full run
STALE_KINDS_KEY = "analysis_stale_kinds"  # setting: JSON list of kinds whose every stored window is out of date
LAST_RUN_KEY = "last_analysis_run"      # setting: JSON about the latest nightly run (shown on the Health page)
UNFINISHED_KEY = "analysis_unfinished"  # setting: a run started and has not finished (stopped or killed)
FUTURE_S = 86400                        # a result stamped this far after the clock was made by a clock that was wrong
_IS_FUTURE = "(COALESCE(created_at, 0) > ?)"   # sorts such rows last: shown only when there is nothing else


@dataclass
class EngineInput:
    """Everything an analysis may need for one window [start, end]; ``baseline_start`` is the last
    configuration change at or before ``end`` (else the first sample), and ``start`` is never earlier."""

    conn: sqlite3.Connection
    start: datetime
    end: datetime
    days: pd.DataFrame
    cycles: pd.DataFrame
    samples: pd.DataFrame
    weather_1h: pd.DataFrame
    hours: pd.DataFrame
    settings: dict[str, str]
    baseline_start: datetime


@dataclass(frozen=True)
class _Spec:
    window_days: int
    rolling_step_days: int | None


ANALYSES: dict[str, Callable[[EngineInput], AnalysisResult]] = {}
_SPECS: dict[str, _Spec] = {}


def register_analysis(
    kind: str,
    fn: Callable[[EngineInput], AnalysisResult],
    window_days: int | None = None,
    rolling_step_days: int | None = None,
) -> None:
    """Register an analysis. It runs nightly on the trailing ``window_days`` (None: 60) and, if
    ``rolling_step_days`` is set, on past windows of that length stepped every ``rolling_step_days``
    from the first day of data (each past window is computed once)."""
    ANALYSES[kind] = fn
    _SPECS[kind] = _Spec(int(window_days or DEFAULT_WINDOW_DAYS), rolling_step_days)


# ---------------------------------------------------------------------------------- storage
def _future() -> int:
    return int(datetime.now(timezone.utc).timestamp()) + FUTURE_S


def _save(conn: sqlite3.Connection, kind: str, result: AnalysisResult, ws: int, we: int, created: int, rolling: bool | None = None) -> None:
    """Store one result. ``rolling`` True/False marks a rolling or a trailing window (a trailing save replaces the
    older trailing rows); None stores the row unmarked and prunes nothing (direct callers such as test fixtures)."""
    d = json.loads(result.to_json())  # strict JSON: NaN, timestamps and sets already cleaned
    metrics = {**d["metrics"], "details": d["details"], "n": d["n"], "ok": d["ok"], "refusal": d["refusal"], **({} if rolling is None else {"rolling": rolling})}
    with conn:
        conn.execute("DELETE FROM model_fit WHERE kind = ? AND window_start = ? AND window_end = ?", (kind, ws, we))
        if rolling is False:  # the trailing window replaces last night's (only rows marked trailing; rolling and older rows stay)
            conn.execute(
                "DELETE FROM model_fit WHERE kind = ? AND window_end < ? AND json_extract(metrics_json, '$.rolling') = 0", (kind, we)
            )
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (kind, ws, we, json.dumps(d["values"]), json.dumps(d["intervals"]), json.dumps(metrics), d["grade"], created),
        )


def _load(row: sqlite3.Row) -> AnalysisResult:
    metrics = json.loads(row["metrics_json"] or "{}")
    return AnalysisResult(
        kind=row["kind"],
        ok=bool(metrics.get("ok", False)),
        refusal=metrics.get("refusal"),
        n=int(metrics.get("n", 0)),
        grade=row["grade"] or "insufficient",
        values=json.loads(row["params_json"] or "{}"),
        intervals={k: (v[0], v[1]) for k, v in json.loads(row["cov_json"] or "{}").items()},
        metrics={k: v for k, v in metrics.items() if k not in _RESERVED_METRIC_KEYS},
        details=metrics.get("details", {}),
    )


_COLUMNS = "id, kind, window_start, window_end, params_json, cov_json, metrics_json, grade"


def latest(conn: sqlite3.Connection, kind: str) -> AnalysisResult | None:
    """The newest stored result of ``kind`` (the one whose window ends last), or None."""
    row = _newest(conn, kind)
    return None if row is None else _shown(conn, kind, row)


def _newest(conn: sqlite3.Connection, kind: str) -> sqlite3.Row | None:
    return conn.execute(
        f"SELECT {_COLUMNS} FROM model_fit WHERE kind = ? ORDER BY {_IS_FUTURE}, window_end DESC, id DESC LIMIT 1",
        (kind, _future()),
    ).fetchone()


def latest_window(conn: sqlite3.Connection, kind: str) -> tuple[pd.Timestamp, pd.Timestamp, AnalysisResult] | None:
    """Like ``latest`` but with the window: (window_start, window_end, result), or None."""
    row = _newest(conn, kind)
    if row is None:
        return None
    stamp = lambda v: pd.NaT if v is None else pd.Timestamp(int(v), unit="s", tz="UTC")  # noqa: E731
    return stamp(row["window_start"]), stamp(row["window_end"]), _shown(conn, kind, row)


def history(conn: sqlite3.Connection, kind: str, *, rolling_only: bool = False) -> list[tuple[pd.Timestamp, pd.Timestamp, AnalysisResult]]:
    """Stored windows of ``kind`` as (window_start, window_end, result), oldest end first: the rolling windows
    plus the latest trailing one. ``rolling_only=True`` leaves out the trailing window and any row stored before
    rows were marked (run ``python -m hvac analyze --rebuild`` once to mark them): the rolling windows are the
    independent points a trend or change-point test should use, and the trailing one overlaps the newest of them."""
    rows = conn.execute(f"SELECT {_COLUMNS}, {_IS_FUTURE} AS future FROM model_fit WHERE kind = ? ORDER BY window_end, id",
                        (_future(), kind)).fetchall()
    if not all(r["future"] for r in rows):
        rows = [r for r in rows if not r["future"]]
    stamp = lambda v: pd.NaT if v is None else pd.Timestamp(int(v), unit="s", tz="UTC")  # noqa: E731
    if rolling_only:
        rows = [r for r in rows if json.loads(r["metrics_json"] or "{}").get("rolling") is True]
    return [(stamp(r["window_start"]), stamp(r["window_end"]), _shown(conn, kind, r)) for r in rows]


# ---------------------------------------------------------------------------------- inputs
def _settings(conn: sqlite3.Connection) -> dict[str, str]:
    out = dict(config.DEFAULTS)
    out.update({r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM setting")})
    return out


def _tz(settings: dict[str, str]) -> ZoneInfo:
    try:
        return ZoneInfo(settings.get("tz") or "America/New_York")
    except Exception:
        log.warning("invalid tz setting %r; using America/New_York", settings.get("tz"))
        return ZoneInfo("America/New_York")


def _ts(seconds) -> pd.Timestamp | None:
    return None if seconds is None else pd.Timestamp(int(seconds), unit="s", tz="UTC")


def _baseline(conn: sqlite3.Connection, end: pd.Timestamp, first_sample: pd.Timestamp | None) -> pd.Timestamp:
    """Last configuration change at or before ``end``; else the first sample; else the epoch."""
    marks = ",".join("?" * len(BASELINE_FIELDS))
    row = conn.execute(
        f"SELECT MAX(ts) FROM config_change WHERE ts <= ? AND field IN ({marks})", (int(end.timestamp()), *BASELINE_FIELDS)
    ).fetchone()
    change = _ts(row[0]) if row is not None else None
    return change or first_sample or _EPOCH


def _samples(conn: sqlite3.Connection, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """``load_samples``, with "known until" taken from messages that are not stamped in the future."""
    samples = load_samples(conn, start, end)
    limit = int(max(end, pd.Timestamp.now(tz="UTC")).timestamp()) + CLOCK_SLACK_S
    samples.attrs["known_until"] = _ts(
        conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?", (limit,)).fetchone()[0])
    return samples


def _make_input(conn: sqlite3.Connection, ws: pd.Timestamp, we: pd.Timestamp, baseline: pd.Timestamp, settings: dict[str, str]) -> EngineInput:
    samples = _samples(conn, ws, we)
    gaps = load_gaps(conn, ws, we)
    weather = load_weather(conn, ws, we, "1h")
    hours = hourly_frame(samples, weather, ws, we, gaps=gaps, known_until=samples.attrs.get("known_until"))
    return EngineInput(
        conn=conn, start=ws.to_pydatetime(), end=we.to_pydatetime(), days=load_days(conn, ws, we),
        cycles=load_cycles(conn, ws, we), samples=samples, weather_1h=weather, hours=hours,
        settings=settings, baseline_start=baseline.to_pydatetime(),
    )


def _refresh_derived(conn: sqlite3.Connection, now: pd.Timestamp, tz: ZoneInfo, rebuild: bool, first_sample: pd.Timestamp) -> None:
    """Rebuild cycles, then daily rows, from the start of the first local day that needs it."""
    tzname = str(tz)
    first_midnight = local_day_bounds(first_sample.tz_convert(tz).date(), tzname)[0]
    if rebuild:
        start, cycle_start = first_midnight, _EPOCH
    else:
        recent = local_day_bounds(now.tz_convert(tz).date() - timedelta(days=REBUILD_DAYS), tzname)[0]
        last = conn.execute("SELECT MAX(date) FROM day").fetchone()[0]
        start = first_midnight
        if last is not None:
            start = min(recent, local_day_bounds(pd.Timestamp(last).date() - timedelta(days=1), tzname)[0])
        first_day = conn.execute("SELECT MIN(date) FROM day").fetchone()[0]
        if first_day is not None and pd.Timestamp(first_day).date() > first_sample.tz_convert(tz).date():
            start = first_midnight  # samples were added before the first stored day (an import): build those days too
        if conn.execute("SELECT 1 FROM day WHERE date >= ? AND data_json NOT LIKE ? LIMIT 1",
                        (first_sample.tz_convert(tz).date().isoformat(), '%"out_w"%')).fetchone():
            start = first_midnight  # days stored before the outdoor moisture was kept: build them again, once
        start = max(start, first_midnight)
        cycle_start = start
    rebuild_cycles(conn, cycle_start, now)
    samples = _samples(conn, start, now)
    days = build_days(
        samples, load_cycles(conn, start, now), load_gaps(conn, start, now), load_weather(conn, start, now, "1h"),
        load_tags(conn, start, now), load_config_changes(conn, start, now, baseline_only=True), tzname,
    )
    save_days(conn, days)


_NEEDS_ALL_HEAT = ("cp_heat", "cp_heat_night", "cp_5p", "rc_heat", normal_year.KIND)


def unseen_refusal(conn: sqlite3.Connection, kind: str) -> AnalysisResult | None:
    """A heating figure is refused while the home has a heat source the app gets no data from."""
    unseen = config.get_setting(conn, "unseen_heat")
    if not unseen or kind not in _NEEDS_ALL_HEAT:
        return None
    return AnalysisResult.refuse(kind, f"there is a heat source the app cannot see ({unseen}), so this would be wrong")


_NORMAL_YEAR_HEATING = ("heating_hours", "runtime_share", "full_capacity_share", "heating_hours_rc", "heating_extrapolated_share")


def _shown(conn: sqlite3.Connection, kind: str, row: sqlite3.Row) -> AnalysisResult:
    """A stored row as the pages may show it. An unseen heater does not cool the house, so the typical year keeps its
    cooling hours and loses only the heating ones (``details["heating_note"]`` says why)."""
    refused = unseen_refusal(conn, kind)
    if refused is None:
        return _load(row)
    if kind == normal_year.KIND:
        result = _load(row)
        if result.ok and result.values.get("cooling_hours") is not None:
            for key in _NORMAL_YEAR_HEATING:
                result.values[key] = None
                result.intervals.pop(key, None)
            result.details.pop("extrapolation_note", None)
            result.details["heating_note"] = refused.refusal
            return result
    return refused


def _window_results(kind: str, inp: EngineInput) -> AnalysisResult:
    try:
        result = ANALYSES[kind](inp)
        if not isinstance(result, AnalysisResult):
            raise TypeError(f"analysis returned {type(result).__name__}, not AnalysisResult")
        return result
    except Exception as exc:
        log.exception("analysis %r failed", kind)
        return AnalysisResult.refuse(kind, f"this analysis failed unexpectedly ({type(exc).__name__}); see the log")


def day_changed(conn: sqlite3.Connection, date: str) -> None:
    """A tag on local day ``date`` (YYYY-MM-DD) was added, accepted, dismissed or deleted: recompute that day's
    ``excluded_reason`` now, and note the date so the next run recomputes the stored windows that contain it."""
    refresh_exclusion(conn, date)
    with conn:
        dates = sorted(set(_dirty_dates(conn)) | {date})
        stored = dates[0] if len(dates) == 1 else json.dumps(dates)
        conn.execute(
            "INSERT INTO setting(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (DIRTY_KEY, stored),
        )


def kinds_changed(conn: sqlite3.Connection, kinds) -> None:
    """An input every window of ``kinds`` depends on changed (e.g. the rated capacities): the next run recomputes all
    their stored rolling windows. The trailing windows are recomputed every night anyway."""
    with conn:
        merged = sorted(stale_kinds(conn) | {str(k) for k in kinds})
        conn.execute(
            "INSERT INTO setting(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (STALE_KINDS_KEY, json.dumps(merged)),
        )


def stale_kinds(conn: sqlite3.Connection) -> set[str]:
    row = conn.execute("SELECT value FROM setting WHERE key = ?", (STALE_KINDS_KEY,)).fetchone()
    try:
        value = json.loads(row[0]) if row is not None and row[0] else []
    except ValueError:
        return set()
    return {str(k) for k in value} if isinstance(value, list) else set()


def _dirty_dates(conn: sqlite3.Connection) -> list[str]:
    row = conn.execute("SELECT value FROM setting WHERE key = ?", (DIRTY_KEY,)).fetchone()
    if row is None or not row[0]:
        return []
    raw = row[0]
    if raw.startswith("["):
        try:
            vals = json.loads(raw)
            return sorted({str(v) for v in vals if v}) if isinstance(vals, list) else []
        except ValueError:
            return []
    return [raw]


def _dirty_from(conn: sqlite3.Connection) -> str | None:
    dates = _dirty_dates(conn)
    return dates[0] if dates else None


def _record_run(conn: sqlite3.Connection, info: dict) -> None:
    try:
        with conn:
            conn.execute(
                "INSERT INTO setting(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (LAST_RUN_KEY, json.dumps(info)),
            )
    except sqlite3.Error:
        log.exception("could not record the analysis run status")


def last_run(conn: sqlite3.Connection) -> dict | None:
    """What the latest nightly run reported: ``{"at", "error", "input_errors"}``, or None if none was recorded."""
    row = conn.execute("SELECT value FROM setting WHERE key = ?", (LAST_RUN_KEY,)).fetchone()
    try:
        out = json.loads(row[0]) if row is not None and row[0] else None
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def _contains_day(dirty: str | list[str] | None, ws: pd.Timestamp, we: pd.Timestamp, tzname: str) -> bool:
    if not dirty:
        return False
    dates = [dirty] if isinstance(dirty, str) else dirty
    for d in dates:
        try:
            a, b = local_day_bounds(pd.Timestamp(d).date(), tzname)
        except ValueError:
            return True
        if ws < b and we > a:
            return True
    return False


def _set_flag(conn: sqlite3.Connection, key: str, on: bool) -> None:
    with conn:
        if on:
            conn.execute("INSERT INTO setting(key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE SET value = '1'", (key,))
        else:
            conn.execute("DELETE FROM setting WHERE key = ?", (key,))


def _flag(conn: sqlite3.Connection, key: str) -> bool:
    return conn.execute("SELECT 1 FROM setting WHERE key = ? AND value = '1'", (key,)).fetchone() is not None


def _drop_future_results(conn: sqlite3.Connection, now: pd.Timestamp, tz: ZoneInfo) -> None:
    """Results and days a wrong PC clock produced. Both are derived, so they can simply be made again."""
    last = max(now, pd.Timestamp.now(tz="UTC"))
    with conn:
        conn.execute("DELETE FROM model_fit WHERE created_at > ?", (_future(),))
        conn.execute("DELETE FROM day WHERE date > ?", ((last.tz_convert(tz).date() + timedelta(days=1)).isoformat(),))


_ANALYSIS_LOCKS_GUARD = threading.Lock()
_ANALYSIS_LOCKS: dict[str, threading.Lock] = {}


def _analysis_lock(conn: sqlite3.Connection) -> threading.Lock:
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    key = path if path else f":mem:{id(conn)}"
    with _ANALYSIS_LOCKS_GUARD:
        lock = _ANALYSIS_LOCKS.get(key)
        if lock is None:
            lock = _ANALYSIS_LOCKS[key] = threading.Lock()
        return lock


def run_nightly(
    conn: sqlite3.Connection, now: datetime, rebuild: bool = False, should_stop: Callable[[], bool] | None = None
) -> dict[str, AnalysisResult]:
    """Refresh cycles and days, run every registered analysis and store the results.

    Returns the trailing-window result per kind. See the module note for what is rebuilt and for
    the window rules. With ``rebuild=True`` everything derived is rebuilt from the first sample and
    rolling windows are recomputed. A failure while refreshing the derived tables or while building a
    window's input does not stop the run (see the module note); it is recorded for the Health page.
    ``should_stop`` is polled between windows: when it returns True the run ends early (the app is shutting down)."""
    with _analysis_lock(conn):
        return _run_nightly_locked(conn, now, rebuild=rebuild, should_stop=should_stop)


def _run_nightly_locked(
    conn: sqlite3.Connection, now: datetime, rebuild: bool = False, should_stop: Callable[[], bool] | None = None
) -> dict[str, AnalysisResult]:
    stopping = should_stop or (lambda: False)
    now_ts = as_utc_ts(now)
    settings = _settings(conn)
    tz = _tz(settings)
    tzname = str(tz)
    _set_flag(conn, UNFINISHED_KEY, True)
    rebuild_pending = _flag(conn, REBUILD_PENDING_KEY)   # a replay rewrote the samples: every day is out of date
    rebuild = rebuild or rebuild_pending
    _drop_future_results(conn, now_ts, tz)
    first = _ts(conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0])
    info: dict = {"at": int(datetime.now(timezone.utc).timestamp()), "error": None, "input_errors": []}
    dirty = _dirty_dates(conn)
    stale_raw = conn.execute("SELECT value FROM setting WHERE key = ?", (STALE_KINDS_KEY,)).fetchone()
    stale_set = stale_kinds(conn)
    if first is not None:
        try:
            _refresh_derived(conn, now_ts, tz, rebuild, first)
        except Exception as exc:
            log.exception("could not refresh the cycle and day tables; analysing the tables as they are")
            info["error"] = f"could not rebuild the daily tables ({type(exc).__name__}: {exc}); results may be out of date"

    created = int(datetime.now(timezone.utc).timestamp())
    # windows are shared between kinds, but a year of samples each adds up: only the most recently used are kept
    inputs: OrderedDict[tuple[pd.Timestamp, pd.Timestamp], EngineInput | Exception] = OrderedDict()

    def run(kind: str, ws: pd.Timestamp, we: pd.Timestamp, baseline: pd.Timestamp, rolling: bool) -> AnalysisResult:
        key = (ws, we)
        if key in inputs:
            inputs.move_to_end(key)
        else:
            while len(inputs) >= MAX_CACHED_INPUTS:
                inputs.popitem(last=False)
            try:
                inputs[key] = _make_input(conn, ws, we, baseline, settings)
            except Exception as exc:
                log.exception("could not build the analysis input for %s .. %s", ws, we)
                inputs[key] = exc.with_traceback(None)   # a traceback would hold on to the data
        built = inputs[key]
        if isinstance(built, Exception):
            info["input_errors"].append(kind)
            result = AnalysisResult.refuse(kind, f"the data for this analysis could not be prepared ({type(built).__name__}); see the log")
        else:
            result = _window_results(kind, built)
        _save(conn, kind, result, int(ws.timestamp()), int(we.timestamp()), created, rolling=rolling)
        return result

    out: dict[str, AnalysisResult] = {}
    anchor_date = None if first is None else first.tz_convert(tz).date()
    for kind, spec in list(_SPECS.items()):
        if stopping():
            log.info("analysis run stopped early: the app is shutting down")
            return out
        base = _baseline(conn, now_ts, first)
        ws = max(now_ts - pd.Timedelta(days=spec.window_days), base)
        out[kind] = run(kind, ws, now_ts, base, False)
        if spec.rolling_step_days and anchor_date is not None:
            step = pd.Timedelta(days=spec.rolling_step_days)
            we_date = anchor_date + timedelta(days=spec.window_days)
            while True:
                # rolling windows are whole local days (a UTC step would drift an hour after a DST change)
                we = local_day_bounds(we_date, tzname)[0]
                if we > now_ts - step or stopping():
                    break
                rb = _baseline(conn, we, first)
                rws = max(local_day_bounds(we_date - timedelta(days=spec.window_days), tzname)[0], rb)
                done = conn.execute(
                    "SELECT 1 FROM model_fit WHERE kind = ? AND window_start = ? AND window_end = ?",
                    (kind, int(rws.timestamp()), int(we.timestamp())),
                ).fetchone()
                # a tag on one of its days changed the days it may use, or an input of every window changed
                stale = kind in stale_set or _contains_day(dirty, rws, we, tzname)
                if (rebuild or stale or done is None) and we - rws >= pd.Timedelta(days=MIN_ROLLING_DAYS):
                    run(kind, rws, we, rb, True)
                we_date += timedelta(days=spec.rolling_step_days)
    if not stopping():
        if dirty and _dirty_dates(conn) == dirty:  # a tag changed during the run keeps its mark for the next one
            with conn:
                conn.execute("DELETE FROM setting WHERE key = ?", (DIRTY_KEY,))
        now_raw = conn.execute("SELECT value FROM setting WHERE key = ?", (STALE_KINDS_KEY,)).fetchone()
        if stale_raw is not None and now_raw is not None and now_raw[0] == stale_raw[0]:  # changed during the run: keep it
            with conn:
                conn.execute("DELETE FROM setting WHERE key = ?", (STALE_KINDS_KEY,))
    info["input_errors"] = sorted(set(info["input_errors"]))
    _record_run(conn, info)
    with conn:
        conn.execute("DELETE FROM setting WHERE key IN ('cold_outlook', 'hot_outlook')")
    if not stopping():
        _set_flag(conn, UNFINISHED_KEY, False)
        if rebuild_pending and info["error"] is None:
            _set_flag(conn, REBUILD_PENDING_KEY, False)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error:
        log.debug("WAL checkpoint after nightly analysis skipped", exc_info=True)
    log.info("analysis run finished: %s", ", ".join(f"{k}={'ok' if r.ok else 'refused'}" for k, r in out.items()))
    return out


# ---------------------------------------------------------------------------------- schedule
def seconds_until_next_run(now: datetime, tz: str = "America/New_York") -> float:
    """Seconds from ``now`` to the next 02:00 local time (strictly in the future)."""
    zone = ZoneInfo(tz)
    local = as_utc_ts(now).tz_convert(zone)
    for add in (0, 1, 2):
        candidate = datetime.combine(local.date() + timedelta(days=add), time(RUN_HOUR_LOCAL), tzinfo=zone)
        wait = (candidate.astimezone(timezone.utc) - local.to_pydatetime().astimezone(timezone.utc)).total_seconds()
        if wait > 0:
            return wait
    return 24 * 3600.0  # unreachable


def _prepare(conn_factory: Callable[[], sqlite3.Connection]) -> tuple[float | None, str]:
    """(age in seconds of the newest stored analysis or None if never run, tz setting). Worker thread."""
    conn = conn_factory()
    try:
        row = conn.execute("SELECT MAX(created_at) FROM model_fit WHERE created_at <= ?", (_future(),)).fetchone()
        age = None if row is None or row[0] is None else datetime.now(timezone.utc).timestamp() - float(row[0])
        if _flag(conn, UNFINISHED_KEY) or _flag(conn, REBUILD_PENDING_KEY):
            age = None   # the last run did not finish: catch up now
        return age, config.get_setting(conn, "tz") or "America/New_York"
    finally:
        conn.close()


def _run_once(conn_factory: Callable[[], sqlite3.Connection], should_stop: Callable[[], bool] | None = None) -> None:
    from hvac import systems

    conn = conn_factory()
    try:
        run_nightly(conn, datetime.now(timezone.utc), should_stop=should_stop)
        others = systems.all_systems(conn)[1:]
        if others:   # the main database carries the "not finished" mark for all of them
            _set_flag(conn, UNFINISHED_KEY, True)
        for s in others:   # each further heat pump, in its own database
            other = systems.open_system(conn, s["id"])
            try:
                run_nightly(other, datetime.now(timezone.utc), should_stop=should_stop)
            finally:
                other.close()
        if others and not (should_stop and should_stop()):
            _set_flag(conn, UNFINISHED_KEY, False)
    finally:
        conn.close()


def _record_failure(conn_factory: Callable[[], sqlite3.Connection], exc: Exception) -> None:
    try:
        conn = conn_factory()
    except Exception:
        return
    try:
        _record_run(conn, {"at": int(datetime.now(timezone.utc).timestamp()), "error": f"the nightly run failed ({type(exc).__name__}: {exc})", "input_errors": []})
    finally:
        conn.close()


async def _safe_run(ctx) -> None:
    try:
        await asyncio.to_thread(_run_once, ctx.conn_factory, ctx.stop.is_set)
    except Exception as exc:
        log.exception("nightly analysis run failed; will try again at the next scheduled time")
        await asyncio.to_thread(_record_failure, ctx.conn_factory, exc)


async def analysis_job(ctx) -> None:
    """Runner job: run the analyses at 02:00 local every day, and once at start-up if the last run is
    more than 24 hours old (or there never was one). Runs until ``ctx.stop`` is set."""
    age, tz = await asyncio.to_thread(_prepare, ctx.conn_factory)
    if age is None or age > STALE_AFTER_S:
        await _safe_run(ctx)
    while not ctx.stop.is_set():
        _, tz = await asyncio.to_thread(_prepare, ctx.conn_factory)  # a changed time zone moves the schedule
        now_utc = datetime.now(timezone.utc)
        wait = seconds_until_next_run(now_utc, tz)
        target_utc = now_utc + timedelta(seconds=wait)
        while not ctx.stop.is_set():
            rem = (target_utc - datetime.now(timezone.utc)).total_seconds()
            if rem <= 0:
                break
            try:
                await asyncio.wait_for(ctx.stop.wait(), min(rem, 60.0))
                return
            except TimeoutError:
                pass
        if ctx.stop.is_set():
            return
        await _safe_run(ctx)


# ---------------------------------------------------------------------------------- built-in analyses
register_analysis("cp_heat", lambda inp: fit_heating(inp.days, hours=inp.hours, tz=inp.settings.get("tz") or "America/New_York"), window_days=60, rolling_step_days=30)
register_analysis("cp_cool", lambda inp: fit_cooling(inp.days, hours=inp.hours, tz=inp.settings.get("tz") or "America/New_York"), window_days=60, rolling_step_days=30)
register_analysis("cp_5p", lambda inp: fit_5p(inp.days), window_days=365)
register_analysis(humidity.AIR_EXCHANGE, humidity.run_air_exchange, window_days=60, rolling_step_days=30)
register_analysis(humidity.MOISTURE_SUMMER, humidity.run_moisture_summer)
register_analysis("rc_heat", rc_model.run_rc_heat, window_days=30, rolling_step_days=30)
register_analysis("rc_cool", rc_model.run_rc_cool, window_days=30, rolling_step_days=30)

from hvac.analysis import setbacks  # noqa: E402  (after rc_heat is registered: the simulated setbacks reuse its stored fit)

register_analysis(setbacks.MEASURED, setbacks.run_measured, window_days=setbacks.WINDOW_DAYS)
register_analysis(setbacks.SIMULATED, setbacks.run_simulated, window_days=setbacks.WINDOW_DAYS)
register_analysis(setbacks.MEASURED_COOL, setbacks.run_measured_cool, window_days=setbacks.WINDOW_DAYS)
register_analysis(setbacks.SIMULATED_COOL, setbacks.run_simulated_cool, window_days=setbacks.WINDOW_DAYS)
register_analysis("cp_heat_night", lambda inp: fit_heating_night(inp.hours, days=inp.days, tz=inp.settings.get("tz") or "America/New_York"), window_days=60, rolling_step_days=30)
register_analysis("cp_cool_night", lambda inp: fit_cooling_night(inp.hours, days=inp.days, tz=inp.settings.get("tz") or "America/New_York"), window_days=60, rolling_step_days=30)
register_analysis(solar.SOLAR, solar.run_solar, window_days=90)
register_analysis(solar.SUN_PAIRS, solar.run_sun_pairs, window_days=90)
register_analysis(solar.SUN_PAIRS_COOL, solar.run_sun_pairs_cool, window_days=90)

from hvac.analysis import towt  # noqa: E402

register_analysis(towt.KIND, towt.run_expected, window_days=180)

register_analysis(normal_year.KIND, normal_year.normal_year, window_days=60, rolling_step_days=30)

from hvac.analysis import equipment  # noqa: E402  (its capacity trend reads the stored rc_heat windows, so it runs after them)

register_analysis(equipment.KIND, equipment.run_equipment, window_days=equipment.WINDOW_DAYS)

from hvac.analysis import coldlimit  # noqa: E402  (after rc_heat and cp_heat: the limits read their stored results)

register_analysis(coldlimit.EMPIRICAL, coldlimit.run_empirical, window_days=365)
register_analysis(coldlimit.PHYSICAL, coldlimit.run_physical, window_days=30)

from hvac.analysis import hotlimit  # noqa: E402  (the cooling mirror: reads rc_cool and cp_cool)

register_analysis(hotlimit.EMPIRICAL, hotlimit.run_empirical, window_days=365)
register_analysis(hotlimit.PHYSICAL, hotlimit.run_physical, window_days=30)

from hvac.analysis import power  # noqa: E402

register_analysis(power.KIND, power.run_power, window_days=power.WINDOW_DAYS)
