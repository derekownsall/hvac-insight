"""Core JSON API: now, timeline, days, data health, settings and the CSV exports.

Every timestamp in a response is UTC epoch milliseconds (`ts`, `start`, `end`); the page converts
them to the `tz` setting. Days are ISO local dates. Missing values are null, never NaN.
"""
from __future__ import annotations

import csv
import io
import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import Response

from hvac import alerts, config, systems
from hvac.analysis import changepoint, engine
from hvac.analysis import coldlimit, hotlimit, power, solar
from hvac.analysis.daily import DAY_COLUMNS
from hvac.analysis.frames import (
    SAMPLE_COLUMNS,
    load_cycles,
    load_days,
    load_gaps,
    load_samples,
    local_day_bounds,
    secs,
    state_on_grid,
)
from hvac.analysis.direction import AUTO, effective_mode_name
from hvac.cloud.parse import mode_name
from hvac.collector import CLOCK_SLACK_S, offline_since
from hvac.sources import base as sources_base, rooms
from hvac.sources.factory import CONNECTION_KEYS, clean_setting
from hvac.weather.store import load_weather
from hvac.web.app import (
    can_listen,
    db_session,
    epoch_ms,
    get_tz,
    main_session,
    now_utc,
    register_router,
    render_result,
    time_range,
    served_system,
)

router = APIRouter()

STALE_AFTER_S = 15 * 60          # a state we have not heard about for this long is not "current"
OUTAGE_AFTER_S = 10 * 60         # silence this long is a connection outage (same as the collector's gap rule)
MAX_POINTS = 4000                # samples per timeline response (the brief allows 5000)
MAX_WEATHER_POINTS = 2500
HEALTH_DAYS = 90
RAW_EVENT_TEXT_BYTES = 2048
_ONE_MIN = pd.Timedelta(minutes=1)


# ---- helpers -----------------------------------------------------------------------------------------
def _collector(request: Request):
    ctx = request.app.state.ctx
    number = served_system(request)
    if number != 1:   # the running collector's status is heat pump 1's
        with main_session(request) as main:
            source = systems.get(main, number)["source"]
        # uploaded files have no live connection to lose
        return SimpleNamespace(status={"live": False, "source": source}) if source == "csv" else None
    return None if ctx is None else ctx.collector


def _heard(conn: sqlite3.Connection, collector, now_s: int) -> int | None:
    """Last time we know the thermostat cloud sent anything: collector, newest raw event, newest sample."""
    seen = []
    if collector is not None and collector.status.get("last_event_ts") is not None:
        seen.append(int(collector.status["last_event_ts"]))
    for sql in ("SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?", "SELECT MAX(ts) FROM sample WHERE ts <= ?"):
        value = conn.execute(sql, (now_s,)).fetchone()[0]
        if value is not None:
            seen.append(int(value))
    seen = [t for t in seen if t <= now_s + CLOCK_SLACK_S]   # a later stamp came from a wrong PC clock
    if not seen:
        return None
    offline = offline_since(conn)   # messages about an offline thermostat are not news from it
    return max(seen) if offline is None else min(max(seen), offline)


def _connection(collector, heard_s: int | None, now_s: int) -> dict:
    status = dict(collector.status) if collector is not None else {}
    silent = None if heard_s is None else max(now_s - heard_s, 0)
    live = status.get("live") is not False   # False: readings only come from imported files
    return {
        "known": collector is not None,
        "live": live,
        "source": status.get("source"),
        "sign_in_hint": status.get("sign_in_hint"),
        "connected": bool(status.get("connected")) if collector is not None and live else None,
        "auth_failed": bool(status.get("auth_failed")),
        "last_error": status.get("last_error"),
        "last_event": None if heard_s is None else heard_s * 1000,
        "silent_s": silent,
        "ongoing_outage": live and silent is not None and silent > OUTAGE_AFTER_S,
    }


def _clock(ts_ms: int | None, tz: ZoneInfo) -> str:
    return "?" if ts_ms is None else datetime.fromtimestamp(ts_ms / 1000, tz).strftime("%b %d %H:%M").replace(" 0", " ")


def _banner(conn: dict, tz: ZoneInfo) -> dict | None:
    if conn["auth_failed"]:
        if conn["sign_in_hint"]:
            return {"level": "error", "text": "Sign-in needed: nothing new is being recorded. " + conn["sign_in_hint"]}
        return {
            "level": "error",
            "text": "Sign-in needed: the thermostat cloud refused the saved login, so nothing new is being recorded. "
            "Run \"python -m hvac login\" on this PC to sign in again; the running app picks it up within a few minutes.",
        }
    if conn["last_event"] is None:
        return {"level": "info", "text": "No data received from the thermostat yet."}
    if conn["ongoing_outage"]:
        minutes = conn["silent_s"] // 60
        ago = f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"
        why = f" Last error: {conn['last_error']}." if conn["source"] == "home_assistant" and conn["last_error"] else ""
        return {"level": "error", "text": f"Connection down: nothing heard from the thermostat since {_clock(conn['last_event'], tz)} ({ago} ago).{why}"}
    if conn["known"] and conn["connected"] is False:
        if conn["source"] == "home_assistant":
            why = conn["last_error"] or "Home Assistant is not answering right now"
            return {"level": "warn", "text": f"No new readings: {why.rstrip('.')}. HVAC Insight keeps trying."}
        return {"level": "warn", "text": "The live connection is not up right now; the collector is retrying (records are still polled)."}
    return None


# ---- /api/now -------------------------------------------------------------------------------------------
def _today(conn: sqlite3.Connection, tz: ZoneInfo, now: pd.Timestamp, heard_s: int | None) -> dict:
    day = now.tz_convert(tz).date()
    a, b = local_day_bounds(day, tz)
    end = min(now, b).floor("min")
    before = _yesterday(conn, tz, day, max(end - a, pd.Timedelta(0)))
    out = {"date": day.isoformat(), "runtime_min": 0.0, "coverage_pct": None, "elapsed_h": round(max(end - a, pd.Timedelta(0)) / pd.Timedelta(hours=1), 2), "yesterday": before}
    if end - a < _ONE_MIN:
        return out
    samples = load_samples(conn, a, end)
    if len(samples) == 0:
        out["coverage_pct"] = 0.0
        return out
    known_until = None if heard_s is None else pd.Timestamp(heard_s, unit="s", tz="UTC")
    grid = state_on_grid(samples, "1min", a, end, gaps=load_gaps(conn, a, end), known_until=known_until)
    out["runtime_min"] = round(float(grid["run_frac"].fillna(0.0).sum()), 1)
    out["coverage_pct"] = round(float(grid["coverage"].mean()) * 100, 1)
    return out


def _yesterday(conn: sqlite3.Connection, tz: ZoneInfo, today, elapsed: pd.Timedelta) -> dict | None:
    """Yesterday's runtime, in all and up to this time of day; None unless nearly the whole day was recorded."""
    a, b = local_day_bounds(today - timedelta(days=1), tz)
    samples = load_samples(conn, a, b)
    if len(samples) == 0:
        return None
    grid = state_on_grid(samples, "1min", a, b, gaps=load_gaps(conn, a, b))
    if float(grid["coverage"].mean()) < 0.9:   # a half-recorded day would look like a quiet one
        return None
    run = grid["run_frac"].fillna(0.0)
    return {"runtime_min": round(float(run.sum()), 1), "by_now_min": round(float(run[grid.index < a + elapsed].sum()), 1)}


def _outdoor(conn: sqlite3.Connection, now: pd.Timestamp) -> dict | None:
    w = load_weather(conn, now - pd.Timedelta(hours=4), now)
    w = w[(w.index <= now) & w["temp"].notna()]
    if w.empty or now - w.index[-1] > pd.Timedelta(hours=3):
        return None
    row = w.iloc[-1]
    return {"ts": epoch_ms(w.index[-1])} | {c: row[c] for c in ("temp", "rh", "wind", "cloud", "ghi", "sun_elevation", "snow_depth")}


def _sun_today(conn: sqlite3.Connection, tz: ZoneInfo, now: pd.Timestamp) -> dict:
    """Sun so far today (kWh/m2) and the heating runtime it saved, ``-sun_coef * sun`` of the heating baseline."""
    kwh = solar.sun_so_far_kwh(conn, tz, now)
    return {"sun_kwh": kwh, "sun_saved_min": solar.sun_saved_min(engine.latest(conn, "cp_heat"), kwh),
            "sun_added_min": solar.sun_added_min(engine.latest(conn, "cp_cool"), kwh)}


def _heat_progress(result: dict) -> dict | None:
    """How far the heating model is from its first and full estimates, while it is waiting for days."""
    if result["ok"] or "usable heating days" not in result["message"]:
        return None
    return {"have": result["n"], "early": changepoint.EARLY_MIN_DAYS, "full": changepoint.MIN_DAYS}


def _cool_progress(result: dict) -> dict | None:
    """The same for the cooling model."""
    if result["ok"] or "usable cooling days" not in result["message"]:
        return None
    return {"have": result["n"], "early": changepoint.EARLY_MIN_DAYS, "full": changepoint.MIN_DAYS}


def _cooling_weather(conn: sqlite3.Connection, tz: ZoneInfo, now: pd.Timestamp, state: dict | None) -> bool:
    """The thermostat is set to cool, or the heat pump cooled in the last two weeks."""
    if state is not None and state["mode_name"] == "cool":
        return True
    since = (now.tz_convert(tz).date() - timedelta(days=14)).isoformat()
    return conn.execute("SELECT 1 FROM day WHERE date >= ? AND date <= ? AND json_extract(data_json, '$.runtime_cool_min') > 0 LIMIT 1",
                        (since, now.tz_convert(tz).date().isoformat())).fetchone() is not None


def _normal_year(conn: sqlite3.Connection) -> dict:
    """The typical-year rating, with the reason it has no heating hours when it has only cooling ones."""
    result = engine.latest(conn, "normal_year")
    shown = render_result(result)
    if shown["ok"]:
        shown["heating_note"] = result.details.get("heating_note")
    return shown


def build_now(conn: sqlite3.Connection, collector, now: pd.Timestamp) -> dict:
    tz = get_tz(conn)
    now_s = int(now.timestamp())
    heard = _heard(conn, collector, now_s)
    link = _connection(collector, heard, now_s)
    row = conn.execute(
        "SELECT ts, indoor_temp, indoor_rh, mode, action_source, heat_sp, cool_sp, equipment_status, stage, fan_running, aux_power,"
        " preset_id, hold_active, status_changed_ts FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s,),
    ).fetchone()
    state = running_since = None
    if row is not None:
        fresh = link["silent_s"] is not None and link["silent_s"] <= STALE_AFTER_S
        mode = effective_mode_name(row["mode"], row["action_source"])   # auto: what the equipment last did
        running = None if row["equipment_status"] is None or not fresh else bool(row["equipment_status"] == 1)
        changed = row["status_changed_ts"] if row["status_changed_ts"] is not None and row["status_changed_ts"] <= row["ts"] else row["ts"]
        state = {
            "ts": row["ts"] * 1000, "fresh": fresh, "running": running, "mode_name": mode,
            "auto": row["mode"] == AUTO, "indoor_temp": row["indoor_temp"], "indoor_rh": row["indoor_rh"],
            "heat_sp": row["heat_sp"], "cool_sp": row["cool_sp"],
            "setpoint": row["cool_sp"] if mode == "cool" else None if mode == "auto" else row["heat_sp"],
            "stage": row["stage"], "aux_power": None if row["aux_power"] is None else bool(row["aux_power"]),
            "fan_running": None if row["fan_running"] is None else bool(row["fan_running"]),
            "hold_active": None if row["hold_active"] is None else bool(row["hold_active"]),
            "preset_id": row["preset_id"],
        }
        running_since = changed * 1000 if running else None
        if running is False and row["status_changed_ts"] is not None:
            state["idle_since"] = changed * 1000
    out = {
        "now": now_s * 1000,
        "tz": tz.key,
        "state": state,
        "running_since": running_since,
        "today": _today(conn, tz, now, heard),
        "outdoor": _outdoor(conn, now),
        "collector": link,
        "banner": _banner(link, tz),
        "heat_loss": render_result(engine.latest(conn, "cp_heat")),
        "heat_gain": render_result(engine.latest(conn, "cp_cool")),
        "sun": _sun_today(conn, tz, now),
        "normal_year": _normal_year(conn),
        "cold": coldlimit.now_summary(conn, now, tz.key),
        "hot": hotlimit.now_summary(conn, now, tz.key),
    }
    out["heat_progress"] = _heat_progress(out["heat_loss"])
    out["cooling_weather"] = _cooling_weather(conn, tz, now, state)
    out["cool_progress"] = _cool_progress(out["heat_gain"]) if out["cooling_weather"] else None
    measured = power.now_summary(conn, now, tz.key)
    if measured is not None:   # only with a power monitor
        out["power"] = measured
    return out


@router.get("/api/now")
def api_now(request: Request):
    with db_session(request) as conn:
        return build_now(conn, _collector(request), now_utc(request))


# ---- /api/timeline ----------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[first, last] index pairs of each run of True."""
    if not mask.any():
        return []
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.nonzero(edges == 1)[0].tolist(), (np.nonzero(edges == -1)[0] - 1).tolist()))


def _bands(starts, ends, t0: pd.Timestamp, t1: pd.Timestamp, **extra) -> list[dict]:
    out = []
    for i, (a, b) in enumerate(zip(starts, ends)):
        a, b = max(a, t0), min(b, t1)
        if b > a:
            out.append({"start": epoch_ms(a), "end": epoch_ms(b)} | {k: v[i] for k, v in extra.items()})
    return out


def _rooms(conn: sqlite3.Connection, start: int, end: int, step_s: int) -> list[dict]:
    """Each optional thermometer's readings in the window, at most one per chart step."""
    out = []
    for s in rooms.sensors(conn):
        kept = {r["ts"] // step_s: r for r in rooms.between(conn, s["id"], start, end)}
        out.append({"id": s["id"], "name": s["name"], "place": s["place"],
                    "ts": [r["ts"] * 1000 for r in kept.values()], "temp": [r["temp"] for r in kept.values()]})
    return out


def build_timeline(
    conn: sqlite3.Connection, t0: pd.Timestamp, t1: pd.Timestamp, tz: ZoneInfo, now: pd.Timestamp, heard_s: int | None, model: bool = False
) -> dict:
    step_min = max(1, math.ceil((t1 - t0) / _ONE_MIN / MAX_POINTS))
    samples = load_samples(conn, t0, t1)
    gaps = load_gaps(conn, t0, t1)
    grid = state_on_grid(samples, f"{step_min}min", t0, t1, gaps=gaps)
    f = lambda col: grid[col].astype("float64").tolist()  # noqa: E731
    cool = (grid["mode_name"] == "cool").to_numpy()
    setpoint = np.where(cool, grid["cool_sp"].astype("float64"), grid["heat_sp"].astype("float64"))
    series = {
        "ts": [int(x * 1000) for x in secs(grid.index)], "indoor": f("indoor_temp"), "humidity": f("indoor_rh"),
        "setpoint": setpoint.tolist(), "mode": grid["mode_name"].tolist(),
    }

    # equipment run bands: an open cycle runs up to now (or the end of the window)
    cycles = load_cycles(conn, t0, t1)
    open_end = min(now, t1)
    ends = cycles["end"].fillna(open_end) if len(cycles) else cycles["end"]
    running = _bands(
        cycles["start"], ends, t0, t1, mode=cycles["mode"].tolist(), stage=[None if pd.isna(s) else int(s) for s in cycles["stage"]],
        aux=cycles["aux"].astype(bool).tolist(), complete=cycles["complete"].astype(bool).tolist(),
    ) if len(cycles) else []

    gap_bands = _bands(gaps["start"], gaps["end"].fillna(open_end), t0, t1, cause=gaps["cause"].tolist()) if len(gaps) else []
    if heard_s is not None and (now - pd.Timestamp(heard_s, unit="s", tz="UTC")).total_seconds() > OUTAGE_AFTER_S:
        gap_bands += _bands([pd.Timestamp(heard_s, unit="s", tz="UTC")], [open_end], t0, t1, cause=["silent now"])

    # weather: radiation rows are labelled at the end of their hour, so a row's night/day describes the hour before it
    w = load_weather(conn, t0, t1)
    w = w[(w.index >= t0) & (w.index <= t1)]
    night = [
        {"start": epoch_ms(w.index[a] - pd.Timedelta(hours=1)), "end": epoch_ms(w.index[b])}
        for a, b in _runs((w["sun_elevation"] < 0).to_numpy())
    ] if len(w) else []
    stride = max(1, math.ceil(len(w) / MAX_WEATHER_POINTS))
    wt = w.iloc[::stride]
    weather = {"ts": [epoch_ms(t) for t in wt.index]} | {c: wt[c].astype("float64").tolist() for c in ("temp", "wind", "ghi", "sun_elevation", "snow_depth")}

    d0 = t0.tz_convert(tz).date().isoformat()
    d1 = (t1 - pd.Timedelta(seconds=1)).tz_convert(tz).date().isoformat()

    def day_span(d: str) -> dict:
        a, b = local_day_bounds(datetime.fromisoformat(d).date(), tz)
        return {"start": epoch_ms(a), "end": epoch_ms(b)}

    tags = [
        {"date": r["date"], "tag": r["tag"], "note": r["note"] or "", "state": _tag_state(r), **day_span(r["date"])}
        for r in conn.execute(
            "SELECT date, tag, note, suggested, accepted FROM day_tag WHERE date BETWEEN ? AND ? AND accepted IS NOT 0"
            " AND (accepted = 1 OR suggested = 1) ORDER BY date, tag", (d0, d1))
    ]
    log = [
        {"id": r["id"], "date": r["date"], "category": r["category"], "title": r["title"], "auto": bool(r["auto"]), "ts": day_span(r["date"])["start"]}
        for r in conn.execute("SELECT id, date, category, title, auto FROM log_entry WHERE date BETWEEN ? AND ? ORDER BY date, id", (d0, d1))
    ]
    out = {
        "start": epoch_ms(t0), "end": epoch_ms(t1), "tz": tz.key, "step_s": step_min * 60,
        "series": series, "weather": weather,
        "bands": {"running": running, "night": night, "gaps": gap_bands},
        "tags": tags, "log": log,
        "rooms": _rooms(conn, int(t0.timestamp()), int(t1.timestamp()), step_min * 60),
    }
    if model:  # the thermal model's one-step prediction of the indoor reading (Task 17)
        from hvac.web.api_performance import model_overlay  # local: api_performance imports the app module

        out["model"], values = model_overlay(conn, samples, gaps, grid.index, t0, t1, tz, now)
        if values is not None:
            series["model"] = values
    return out


def _tag_state(row) -> str:
    return "accepted" if row["accepted"] == 1 else "dismissed" if row["accepted"] == 0 else "suggested"


@router.get("/api/timeline")
def api_timeline(request: Request, start: str | None = None, end: str | None = None, model: int = 0):
    with db_session(request) as conn:
        t0, t1 = time_range(request, conn, start, end, default_days=3)
        now = now_utc(request)
        return build_timeline(conn, t0, t1, get_tz(conn), now, _heard(conn, _collector(request), int(now.timestamp())), bool(model))


# ---- /api/days -----------------------------------------------------------------------------------------------
def _day_tags(conn: sqlite3.Connection, d0: str, d1: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in conn.execute("SELECT date, tag, note, suggested, accepted FROM day_tag WHERE date BETWEEN ? AND ? ORDER BY date, tag", (d0, d1)):
        out.setdefault(r["date"], []).append({"tag": r["tag"], "note": r["note"] or "", "state": _tag_state(r)})
    return out


def _expected_by_date(conn: sqlite3.Connection) -> tuple[dict[str, dict], set[str]]:
    """The latest expected-vs-actual result's per-day entries and drift-alarm dates (empty if it never ran or refused)."""
    result = engine.latest(conn, "expected")
    if result is None or not result.ok:
        return {}, set()
    return {d["date"]: d for d in result.details.get("days", [])}, set(result.details.get("cusum_alarms", []))


def _flags(entry: dict | None, date_: str, drift: set[str]) -> list[str]:
    out = []
    if entry and entry.get("flag"):
        out.append("more runtime than expected" if entry["flag"] == "high" else "less runtime than expected")
    if date_ in drift:
        out.append("drift alarm: needs more or less runtime than it used to for this weather")
    return out


def _expected_meta(conn: sqlite3.Connection) -> dict:
    result = engine.latest(conn, "expected")
    shown = render_result(result)
    ok = result is not None and result.ok
    shown["mode"] = result.details.get("mode") if ok else None
    shown["metrics"] = dict(result.metrics) if ok else {}
    shown["modes"] = result.details.get("modes", {}) if ok else {}
    return shown


def _days(request: Request, conn: sqlite3.Connection, start, end, default_days: int) -> tuple[list[dict], ZoneInfo]:
    t0, t1 = time_range(request, conn, start, end, default_days, until_end_of_today=True)
    tz = get_tz(conn)
    df = load_days(conn, t0, t1 - pd.Timedelta(seconds=1))
    d0, d1 = t0.tz_convert(tz).date().isoformat(), (t1 - pd.Timedelta(seconds=1)).tz_convert(tz).date().isoformat()
    tags = _day_tags(conn, d0, d1)
    expected, drift = _expected_by_date(conn)
    rows = []
    for stamp, rec in df.iterrows():
        d = stamp.date().isoformat()
        e = expected.get(d)
        rows.append({"date": d} | {k: v for k, v in rec.items()} | {"tags": tags.get(d, []), "flags": _flags(e, d, drift), "expected": e})
    return rows, tz


@router.get("/api/days")
def api_days(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        rows, tz = _days(request, conn, start, end, 90)
        return {"tz": tz.key, "days": rows, "expected": _expected_meta(conn)}


def _csv(rows: list[list], header: list[str], filename: str) -> Response:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(header)
    for row in rows:
        w.writerow(["" if v is None or (isinstance(v, float) and not math.isfinite(v)) or v is pd.NA else v for v in row])
    return Response(
        buf.getvalue(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/api/export/days.csv")
def export_days(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        rows, _ = _days(request, conn, start, end, 20000)
    out = []
    for r in rows:
        out.append([r["date"], *[r.get(c) for c in DAY_COLUMNS], ";".join(t["tag"] for t in r["tags"] if t["state"] == "accepted")])
    return _csv(out, ["date", *DAY_COLUMNS, "tags"], "hvac-days.csv")


@router.get("/api/export/samples.csv")
def export_samples(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        t0, t1 = time_range(request, conn, start, end, 20000, until_end_of_today=True)
        tz = get_tz(conn)
        cols = ", ".join(SAMPLE_COLUMNS)
        found = conn.execute(
            f"SELECT ts, {cols} FROM sample WHERE ts BETWEEN ? AND ? ORDER BY ts, rowid", (int(t0.timestamp()), int(t1.timestamp()))
        ).fetchall()
    mode_at = SAMPLE_COLUMNS.index("mode") + 1
    rows = []
    for r in found:
        when = datetime.fromtimestamp(r[0], timezone.utc)
        rows.append([when.isoformat(), when.astimezone(tz).isoformat(), *r[1:], mode_name(r[mode_at])])
    return _csv(rows, ["ts_utc", "ts_local", *SAMPLE_COLUMNS, "mode_name"], "hvac-samples.csv")


# ---- /api/health ---------------------------------------------------------------------------------------------------
def _truncate(text: str, limit: int) -> tuple[str, bool]:
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text, False
    return raw[:limit].decode("utf-8", errors="ignore"), True


ANALYSIS_STALE_AFTER_S = 36 * 3600


def _analysis_status(conn: sqlite3.Connection, now_s: int) -> dict:
    """How the nightly analysis run went: its own error, kinds whose input could not be built, how old the newest
    result is, and whether a tag change is waiting for the next run."""
    info = engine.last_run(conn) or {}
    newest = conn.execute("SELECT MAX(created_at) FROM model_fit").fetchone()[0]
    age = None if newest is None else now_s - int(newest)
    problems = []
    if info.get("error"):
        problems.append(str(info["error"]))
    if info.get("input_errors"):
        problems.append("the data could not be prepared for: " + ", ".join(info["input_errors"]))
    stale = age is not None and age > ANALYSIS_STALE_AFTER_S
    if stale:
        problems.append(f"the analyses were last run {age // 3600} hours ago (they should run every night)")
    return {
        "last_run": None if info.get("at") is None else int(info["at"]) * 1000,
        "newest_result": None if newest is None else int(newest) * 1000,
        "stale": stale, "problems": problems,
        "pending_recompute_from": engine._dirty_from(conn),
    }


WEATHER_STALE_AFTER_S = 3 * 3600   # it is fetched every 15 minutes


def _weather_status(conn: sqlite3.Connection, now_s: int) -> dict:
    ok = config.get_setting(conn, "weather_last_ok")
    error = config.get_setting(conn, "weather_last_error") or None
    last = int(ok) if ok.isdigit() else None
    problem = None
    if last is not None and now_s - last > WEATHER_STALE_AFTER_S:
        problem = f"the weather has not been fetched for {(now_s - last) // 3600} hours"
    elif last is None and error:
        problem = "the weather has never been fetched"
    return {"last_success": None if last is None else last * 1000, "last_error": error, "problem": problem}


def build_health(conn: sqlite3.Connection, collector, now: pd.Timestamp) -> dict:
    tz = get_tz(conn)
    now_s = int(now.timestamp())
    today = now.tz_convert(tz).date()
    first = (today - pd.Timedelta(days=HEALTH_DAYS - 1)).isoformat()
    coverage = [
        {"date": r["date"], "coverage_pct": r["coverage_pct"], "excluded_reason": r["excluded_reason"]}
        for r in conn.execute("SELECT date, coverage_pct, excluded_reason FROM day WHERE date BETWEEN ? AND ? ORDER BY date", (first, today.isoformat()))
    ]
    heard = _heard(conn, collector, now_s)
    link = _connection(collector, heard, now_s)
    open_end = now
    gaps = []
    g = load_gaps(conn, now - pd.Timedelta(days=HEALTH_DAYS), now)
    for a, b, cause in zip(g["start"], g["end"], g["cause"]):
        ongoing = pd.isna(b)
        end = open_end if ongoing else b
        gaps.append({"start": epoch_ms(a), "end": None if ongoing else epoch_ms(b), "minutes": round((end - a) / _ONE_MIN, 1), "cause": cause})
    row = conn.execute("SELECT id, received_at, source, payload_json FROM raw_event ORDER BY id DESC LIMIT 1").fetchone()
    last_raw = None
    if row is not None:
        text, cut = _truncate(row["payload_json"], RAW_EVENT_TEXT_BYTES)
        last_raw = {"id": row["id"], "received_at": row["received_at"] * 1000, "source": row["source"], "text": text, "truncated": cut}
    from hvac.web.api_performance import title  # local: api_performance imports the app module

    models = []
    for kind in sorted(engine.ANALYSES):
        if kind == power.KIND and not power.has_data(conn):
            continue   # no power monitor: nothing to report on
        ws, we, result = engine.latest_window(conn, kind) or (pd.NaT, pd.NaT, None)
        shown = render_result(result)
        models.append({
            "kind": kind, "title": title(kind), "ok": shown["ok"], "grade": shown["grade"], "n": shown["n"], "message": shown["message"],
            "window_start": epoch_ms(ws), "window_end": epoch_ms(we),
        })
    count, first_ts, last_ts = conn.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM sample").fetchone()
    return {
        "tz": tz.key, "connection": link, "banner": _banner(link, tz), "coverage": coverage, "gaps": gaps,
        "power_status": sources_base.power_status(conn, now_s),
        "last_raw_event": last_raw, "models": models, "analysis": _analysis_status(conn, now_s), "weather": _weather_status(conn, now_s),
        "samples": {"count": count, "first": None if first_ts is None else first_ts * 1000, "last": None if last_ts is None else last_ts * 1000},
    }


@router.get("/api/health")
def api_health(request: Request):
    with db_session(request) as conn:
        out = build_health(conn, _collector(request), now_utc(request))
    if served_system(request) != 1:   # the weather is fetched for the home, not for one heat pump
        with main_session(request) as main:
            out["weather"] = _weather_status(main, int(now_utc(request).timestamp()))
    return out


# ---- /api/settings ---------------------------------------------------------------------------------------------------
_NUMBER_RANGES = {
    "lat": (-90.0, 90.0), "lon": (-180.0, 180.0), "house_front_bearing": (0.0, 360.0),
    "rated_btuh_47": (1.0, 1e6), "rated_btuh_17": (1.0, 1e6), "rated_btuh_5": (1.0, 1e6),
    "rated_cooling_btuh": (1.0, 1e6), "seer2": (1.0, 60.0), "eer2": (1.0, 60.0), "hspf2": (1.0, 30.0), "cop_5f": (0.5, 10.0),
    "electricity_price": (0.001, 5.0),
}
# read once at start-up (tz also fixes the nightly schedule and how stored days are keyed: run `rebuild` after changing it)
_RESTART_KEYS = ("web_host", "web_port", "tz", "device_mac", *CONNECTION_KEYS)
_TOPIC = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_HOST = re.compile(r"^[A-Za-z0-9.:\-]{1,253}$")
_MUTES = re.compile(r"^[a-z0-9_]+(,[a-z0-9_]+)*$")
_MAC = re.compile(r"^[0-9A-Fa-f:\-]{0,32}$")
# a host name, or *. and at least two labels
_ALLOWED_HOST = re.compile(r"^(\*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]{1,253})$")


def _number(key: str, value) -> str:
    lo, hi = _NUMBER_RANGES[key]
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise HTTPException(422, f"{key} must be a number between {lo:g} and {hi:g}") from None
    if not math.isfinite(number) or not lo <= number <= hi:
        raise HTTPException(422, f"{key} must be a number between {lo:g} and {hi:g}")
    return f"{number:.10g}"


def _url(key: str, text: str) -> str:
    parsed = re.match(r"^(https?)://[^\s/]+(/\S*)?$", text)
    if not parsed:
        raise HTTPException(422, f"{key} must be a web address starting with http:// or https://")
    return text.rstrip("/") if key == "ntfy_server" else text


def validate_setting(key: str, value) -> str:
    """The text to store for ``value`` of setting ``key`` (a 422 if it is not acceptable)."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise HTTPException(422, f"{key} must be text or a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise HTTPException(422, f"{key} must be a finite number")
    text = str(value).strip()
    if any(ord(c) < 32 for c in text):
        raise HTTPException(422, f"{key} must not contain control characters")
    if len(text) > 300:
        raise HTTPException(422, f"{key} is too long")
    if key in CONNECTION_KEYS:
        try:
            return clean_setting(key, text)
        except ValueError as exc:
            raise HTTPException(422, f"{key}: {exc}") from None
    if key in _NUMBER_RANGES:
        return "" if text == "" else _number(key, text)
    if key == "web_port":
        if not re.fullmatch(r"\d{1,5}", text) or not 1 <= int(text) <= 65535:
            raise HTTPException(422, "web_port must be a whole number from 1 to 65535")
        return str(int(text))
    if key == "tz":
        try:
            ZoneInfo(text)
        except Exception:
            raise HTTPException(422, "tz must be an IANA time zone name such as America/New_York") from None
        return text
    if key in ("ntfy_server", "dashboard_url"):
        return _url(key, text)
    if key == "ntfy_topic" and text and not _TOPIC.match(text):
        raise HTTPException(422, "ntfy_topic may only use letters, digits, - and _ (up to 64)")
    if key == "web_host" and not (_HOST.match(text) and can_listen(text)):
        raise HTTPException(422, "web_host must be an address of this computer, such as 127.0.0.1 or 0.0.0.0")
    if key == "web_allowed_hosts" and not all(_ALLOWED_HOST.match(n) for n in re.split(r"[,\s]+", text) if n):
        raise HTTPException(422, "web_allowed_hosts must be host names separated by commas, such as nas.lan")
    if key == "alerts_muted" and text and not _MUTES.match(text):
        raise HTTPException(422, "alerts_muted must be a comma-separated list of alert names")
    if key == "device_mac" and not _MAC.match(text):
        raise HTTPException(422, "device_mac must be a MAC address")
    return text


def _settings_view(conn: sqlite3.Connection) -> dict:
    return {k: config.get_setting(conn, k) for k in config.DEFAULTS}


@router.get("/api/settings")
def get_settings(request: Request):
    with db_session(request) as conn:
        return {"settings": _settings_view(conn), "defaults": dict(config.DEFAULTS), "restart_keys": list(_RESTART_KEYS)}


@router.put("/api/settings")
def put_settings(request: Request, payload: dict = Body(...)):
    unknown = sorted(k for k in payload if k not in config.DEFAULTS)
    if unknown:
        raise HTTPException(422, f"unknown setting: {', '.join(map(str, unknown))}")
    with db_session(request) as conn:
        # The Settings page sends every field back. An address that is stored but not up at the moment (Tailscale not
        # started yet) must not stop the other fields from being saved, so an unchanged web_host is left alone.
        if str(payload.get("web_host", "")).strip() == config.get_setting(conn, "web_host"):
            payload = {k: v for k, v in payload.items() if k != "web_host"}
        clean = {k: validate_setting(k, v) for k, v in payload.items()}  # all checked before any is stored
        before = _settings_view(conn)
        for k, v in clean.items():
            config.set_setting(conn, k, v)
        after = _settings_view(conn)
    return {"settings": after, "restart_required": [k for k in _RESTART_KEYS if before[k] != after[k]]}


# ---- /api/alerts -------------------------------------------------------------------------------------------------------
@router.get("/api/alerts")
def get_alerts(request: Request):
    """The 50 most recent alerts, newest first. ``state``: sent, muted, or not_sent (no topic / ntfy unreachable)."""
    with db_session(request) as conn:
        rows = conn.execute("SELECT id, kind, ts, message, sent, muted FROM alert ORDER BY ts DESC, id DESC LIMIT 50").fetchall()
        topic = bool(config.get_setting(conn, "ntfy_topic"))
    return {
        "topic_set": topic,
        "alerts": [
            {"id": r["id"], "kind": r["kind"], "ts": r["ts"] * 1000, "message": r["message"] or "",
             "state": "muted" if r["muted"] else "sent" if r["sent"] else "not_sent"}
            for r in rows
        ],
    }


@router.post("/api/alerts/test")
async def post_test_alert(request: Request):
    """Send one test notification through the configured ntfy topic and say plainly what happened."""
    ctx = request.app.state.ctx
    with db_session(request) as conn:
        s = {k: config.get_setting(conn, k) for k in ("ntfy_server", "ntfy_topic", "dashboard_url")}
        if not s["ntfy_topic"]:
            return {"sent": False, "message": "No ntfy topic is set. Enter one above, press Save, then try again."}
        if ctx is None or ctx.http is None:
            return {"sent": False, "message": "Phone alerts can only be sent while HVAC Insight is running."}
        alert = alerts.Alert("test", "HVAC Insight test alert", "This is a test. Phone alerts are working.", priority=3)
        sent = await alerts.send_ntfy(ctx.http, s["ntfy_server"], s["ntfy_topic"], alert, s["dashboard_url"])
        alerts._record(conn, alert, int(now_utc(request).timestamp()), sent=sent, muted=False)
    if sent:
        return {"sent": True, "message": f"Test alert sent to topic {s['ntfy_topic']}. Check your phone."}
    return {"sent": False, "message": f"The ntfy server {s['ntfy_server']} did not accept the alert. Check the server address and your internet connection."}


register_router(router)
