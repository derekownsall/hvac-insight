"""Core JSON API: now, timeline, days, data health, settings and the CSV exports.

Every timestamp in a response is UTC epoch milliseconds (`ts`, `start`, `end`); the page converts
them to the `tz` setting. Days are ISO local dates. Missing values are null, never NaN.
"""
from __future__ import annotations

import asyncio
import csv
from dataclasses import replace
import inspect
import io
import ipaddress
import json
import math
import re
import sqlite3
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from hvac import alerts, config, cost, systems
from hvac.analysis import changepoint, engine, humidity, rc_model, towt
from hvac.analysis import coldlimit, forecast_strip, hotlimit, power, ratings, solar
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
from hvac.analysis.stats import _clean
from hvac.cloud.parse import mode_name
from hvac.collector import CLOCK_SLACK_S, offline_since
from hvac.sources import base as sources_base, rooms
from hvac.sources.factory import CONNECTION_KEYS, clean_setting
from hvac.weather.store import load_weather
from hvac.web import jobs
from hvac.web.app import (
    can_listen,
    connection_factory,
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
STATION_FRESH_S = 60 * 60
HEALTH_DAYS = 90
RAW_EVENT_TEXT_BYTES = 2048
_ONE_MIN = pd.Timedelta(minutes=1)
_NOW_CACHE_LOCK = threading.Lock()
_YESTERDAY_CACHE: OrderedDict[tuple, tuple[float, np.ndarray, np.ndarray] | None] = OrderedDict()
_BUILD_NOW_CACHE: OrderedDict[tuple, str] = OrderedDict()
_MAX_YESTERDAY_CACHE = 32
_MAX_BUILD_NOW_CACHE = 8
_FC7_ACCEPTS_COLD: tuple[object, bool] = (None, False)


def _forecast_7d(conn: sqlite3.Connection, now: pd.Timestamp, tz_name: str, cold_info: dict | None = None) -> dict:
    global _FC7_ACCEPTS_COLD
    fn = forecast_strip.forecast_7d
    if _FC7_ACCEPTS_COLD[0] is not fn:
        _FC7_ACCEPTS_COLD = (fn, "cold_info" in inspect.signature(fn).parameters)
    if cold_info is not None and _FC7_ACCEPTS_COLD[1]:
        return fn(conn, now, tz_name, cold_info=cold_info)
    return fn(conn, now, tz_name)


# ---- helpers -----------------------------------------------------------------------------------------
def _collector(request: Request):
    ctx = request.app.state.ctx
    number = served_system(request)
    if number != 1:   # the running collector's status is heat pump 1's
        with main_session(request) as main:
            sys_row = systems.get(main, number)
        if sys_row is None:
            return None
        source = sys_row["source"]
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
    elapsed_min = max((end - a).total_seconds() / 60.0, 0.0)
    cycles = int(conn.execute(
        "SELECT COUNT(*) FROM cycle WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)",
        (int(end.timestamp()), int(a.timestamp())),
    ).fetchone()[0]) if end > a else 0
    out = {
        "date": day.isoformat(), "runtime_min": 0.0, "coverage_pct": None,
        "elapsed_h": round(elapsed_min / 60.0, 2), "yesterday": before,
        "cycles": cycles, "duty_pct": None,
    }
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
    if elapsed_min > 0:
        out["duty_pct"] = round(min(100.0, out["runtime_min"] / elapsed_min * 100.0), 1)
    return out


def _yesterday(conn: sqlite3.Connection, tz: ZoneInfo, today, elapsed: pd.Timedelta) -> dict | None:
    """Yesterday's runtime, in all and up to this time of day; None unless nearly the whole day was recorded."""
    a, b = local_day_bounds(today - timedelta(days=1), tz)
    a_s, b_s = int(a.timestamp()), int(b.timestamp())
    db_path = conn.execute("PRAGMA database_list").fetchone()[2] or ""
    sig_s = conn.execute("SELECT COUNT(*), MAX(ts) FROM sample WHERE ts BETWEEN ? AND ?", (a_s - 7200, b_s)).fetchone()
    if not sig_s or sig_s[0] == 0:
        return None
    cacheable = bool(db_path)
    hit = False
    cached = None
    cache_key = None
    if cacheable:
        sig_g = conn.execute(
            "SELECT COUNT(*), MAX(start_ts), MAX(COALESCE(end_ts, 0)) FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)",
            (b_s, a_s),
        ).fetchone()
        cache_key = (db_path, tz.key, today.isoformat(), tuple(sig_s), tuple(sig_g))
        with _NOW_CACHE_LOCK:
            hit = cache_key in _YESTERDAY_CACHE
            cached = _YESTERDAY_CACHE[cache_key] if hit else None
            if hit:
                _YESTERDAY_CACHE.move_to_end(cache_key)
    if not hit:
        samples = load_samples(conn, a, b)
        if len(samples) == 0:
            cached = None
        else:
            grid = state_on_grid(samples, "1min", a, b, gaps=load_gaps(conn, a, b))
            if float(grid["coverage"].mean()) < 0.9:   # a half-recorded day would look like a quiet one
                cached = None
            else:
                run = grid["run_frac"].fillna(0.0)
                cached = (round(float(run.sum()), 1), np.asarray(secs(grid.index), dtype="float64").copy(), run.to_numpy(dtype="float64", copy=True))
        if cacheable and cache_key is not None:
            with _NOW_CACHE_LOCK:
                _YESTERDAY_CACHE[cache_key] = cached
                while len(_YESTERDAY_CACHE) > _MAX_YESTERDAY_CACHE:
                    _YESTERDAY_CACHE.popitem(last=False)
    if cached is None:
        return None
    full_min, idx_s, run_vals = cached
    cutoff_s = (a + elapsed).timestamp()
    return {"runtime_min": full_min, "by_now_min": round(float(run_vals[idx_s < cutoff_s].sum()), 1)}


_OUTDOOR_COLS = ("cloud", "snow_depth", "sun_elevation", "ghi", "wind", "rh")


def _outdoor(conn: sqlite3.Connection, now: pd.Timestamp) -> dict | None:
    sid = config.get_setting(conn, "nws_station")
    w15 = None
    w1h = None

    def get_w15():
        nonlocal w15
        if w15 is None:
            df = load_weather(conn, now - pd.Timedelta(hours=4), now, "15min")
            w15 = df[(df.index <= now) & df["temp"].notna()]
        return w15

    def get_w1h():
        nonlocal w1h
        if w1h is None:
            df = load_weather(conn, now - pd.Timedelta(hours=4), now, "1h")
            w1h = df[(df.index <= now) & df["temp"].notna()]
        return w1h

    if sid and sid.lower() != "off":
        now_s = int(now.timestamp())
        st_row = conn.execute(
            "SELECT ts, temp, rh, wind FROM weather"
            " WHERE source = 'station' AND temp IS NOT NULL AND ts BETWEEN ? AND ?"
            " ORDER BY ts DESC, CASE resolution WHEN '15m' THEN 0 ELSE 1 END"
            " LIMIT 1",
            (now_s - STATION_FRESH_S, now_s),
        ).fetchone()
        if st_row is not None:
            ts = pd.Timestamp(st_row[0], unit="s", tz="UTC")
            out: dict = {
                "ts": epoch_ms(ts),
                "temp": st_row[1],
                "rh": st_row[2],
                "wind": st_row[3],
                "cloud": None,
                "ghi": None,
                "sun_elevation": None,
                "snow_depth": None,
                "station": sid,
            }
            for getter in (get_w15, get_w1h):
                if all(out[c] is not None and not pd.isna(out[c]) for c in _OUTDOOR_COLS):
                    break
                frame = getter()
                if frame.empty:
                    continue
                fallback = frame.iloc[-1]
                for c in _OUTDOOR_COLS:
                    if (out[c] is None or pd.isna(out[c])) and pd.notna(fallback.get(c)):
                        out[c] = fallback[c]
            return out
    f15 = get_w15()
    if not f15.empty and now - f15.index[-1] <= pd.Timedelta(hours=3):
        ts = f15.index[-1]
        row = f15.iloc[-1].copy()
        if any(pd.isna(row.get(c)) for c in _OUTDOOR_COLS):
            f1h = get_w1h()
            if not f1h.empty:
                fallback = f1h.iloc[-1]
                for c in _OUTDOOR_COLS:
                    if pd.isna(row.get(c)) and pd.notna(fallback.get(c)):
                        row[c] = fallback[c]
    else:
        f1h = get_w1h()
        if not f1h.empty and now - f1h.index[-1] <= pd.Timedelta(hours=3):
            ts = f1h.index[-1]
            row = f1h.iloc[-1]
        else:
            return None
    return {"ts": epoch_ms(ts)} | {c: row[c] for c in ("temp", "rh", "wind", "cloud", "ghi", "sun_elevation", "snow_depth")}


def _sun_today(conn: sqlite3.Connection, tz: ZoneInfo, now: pd.Timestamp, *, cp_heat=None, cp_cool=None) -> dict:
    """Sun so far today (kWh/m2) and the heating runtime it saved, ``-sun_coef * sun`` of the heating baseline."""
    kwh = solar.sun_so_far_kwh(conn, tz, now)
    h_fit = cp_heat if cp_heat is not None else engine.latest(conn, "cp_heat")
    c_fit = cp_cool if cp_cool is not None else engine.latest(conn, "cp_cool")
    return {"sun_kwh": kwh, "sun_saved_min": solar.sun_saved_min(h_fit, kwh),
            "sun_added_min": solar.sun_added_min(c_fit, kwh)}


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


_UNLOCK_TARGETS = (
    ("expected", "Expected runtime", towt.MIN_DAYS, "heating days"),
    ("rc_heat", "Thermal model (heating)", rc_model.MIN_DAYS, "indoor-temp days"),
    ("air_exchange", "Air-exchange index", humidity.MIN_DAYS, "cold RH days"),
    ("cp_heat", "Heating baseline", changepoint.MIN_DAYS, "heating days"),
    ("cp_heat_night", "Night-time heating", changepoint.MIN_DAYS, "heating nights"),
)


def _unlocking_soon(conn: sqlite3.Connection, preloaded: dict | None = None) -> list[dict]:
    """Top 3 waiting models closest to unlocking, for the Now page."""
    items: list[dict] = []
    cache = preloaded or {}
    for kind, label, need, unit in _UNLOCK_TARGETS:
        result = cache[kind] if kind in cache else engine.latest(conn, kind)
        if result is None or result.ok:
            continue
        have = int(result.n or 0)
        if 0 < have < need:
            items.append({
                "kind": kind, "title": label, "have": have, "need": need, "unit": unit,
                "pct": round(min(100.0, have / need * 100.0), 1), "message": result.refusal,
            })
    items.sort(key=lambda x: x["have"] / x["need"], reverse=True)
    return items[:3]


def _yesterday_expected(conn: sqlite3.Connection, today, expected_result=None) -> dict | None:
    """Yesterday's actual vs expected runtime when the expected-runtime model covers yesterday."""
    y_str = (today - timedelta(days=1)).isoformat()
    if expected_result is None:
        entry = _expected_by_date(conn)[0].get(y_str)
    elif not expected_result.ok:
        entry = None
    else:
        entry = next((d for d in expected_result.details.get("days", []) if d.get("date") == y_str), None)
    if not entry:
        return None
    actual, expected = entry.get("actual"), entry.get("expected")
    if actual is None or expected is None or expected <= 0:
        return None
    return {
        "date": y_str,
        "actual_min": round(float(actual), 1),
        "expected_min": round(float(expected), 1),
        "diff_pct": round((float(actual) - float(expected)) / float(expected) * 100.0, 1),
        "flag": entry.get("flag"),
    }


def _normal_year(conn: sqlite3.Connection) -> dict:
    """The typical-year rating, with the reason it has no heating hours when it has only cooling ones."""
    result = engine.latest(conn, "normal_year")
    shown = render_result(result)
    if shown["ok"]:
        shown["heating_note"] = result.details.get("heating_note")
    return shown


def _now_db_sig(conn: sqlite3.Connection, db_path: str, now_s: int) -> tuple:
    top_sample = conn.execute(
        "SELECT ts, equipment_status, status_changed_ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, aux_power"
        " FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s,),
    ).fetchone()
    counts = conn.execute(
        "SELECT"
        " (SELECT COUNT(*) FROM sample),"
        " (SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(start_ts), 0) || ':' || COALESCE(MAX(COALESCE(end_ts, 0)), 0) FROM cycle),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(start_ts), 0) || ':' || COALESCE(MAX(COALESCE(end_ts, 0)), 0) FROM gap),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(ts), 0) || ':' || COALESCE(MAX(fetched_at), 0) FROM weather),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0) || ':' || COALESCE(MAX(created_at), 0) FROM model_fit),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(date), '') FROM day),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(ts), 0) FROM power),"
        " (SELECT COUNT(*) || ':' || COALESCE(MAX(added_at), 0) || ':' || COALESCE(SUM(confirmed), 0) FROM bill)",
        (now_s,),
    ).fetchone()
    settings = tuple(conn.execute("SELECT key, value FROM setting ORDER BY key").fetchall())
    return (db_path, None if top_sample is None else tuple(top_sample), tuple(counts), settings)


def build_now(conn: sqlite3.Connection, collector, now: pd.Timestamp) -> dict:
    now_s = int(now.timestamp())
    db_path = conn.execute("PRAGMA database_list").fetchone()[2] or ""
    cache_key = None
    if db_path:   # never cache :memory: DBs (id(conn) can be reused after GC)
        coll_sig = None if collector is None else tuple(sorted((str(k), repr(v)) for k, v in (collector.status or {}).items()))
        cache_key = (now_s // 15, coll_sig, _now_db_sig(conn, db_path, now_s))
        with _NOW_CACHE_LOCK:
            cached_json = _BUILD_NOW_CACHE.get(cache_key)
            if cached_json is not None:
                _BUILD_NOW_CACHE.move_to_end(cache_key)
                cached = json.loads(cached_json)
                cached["now"] = now_s * 1000
                return cached
    tz = get_tz(conn)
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
        running = None if row["equipment_status"] is None or not fresh else bool(row["equipment_status"] >= 1)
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
    cp_heat = engine.latest(conn, "cp_heat")
    cp_cool = engine.latest(conn, "cp_cool")
    rc_heat = engine.latest(conn, "rc_heat")
    expected_res = engine.latest(conn, "expected")
    cold_info = coldlimit.now_summary(conn, now, tz.key)
    out = {
        "now": now_s * 1000,
        "tz": tz.key,
        "state": state,
        "running_since": running_since,
        "today": _today(conn, tz, now, heard),
        "outdoor": _outdoor(conn, now),
        "collector": link,
        "banner": _banner(link, tz),
        "heat_loss": render_result(cp_heat),
        "heat_gain": render_result(cp_cool),
        "sun": _sun_today(conn, tz, now, cp_heat=cp_heat, cp_cool=cp_cool),
        "normal_year": _normal_year(conn),
        "cold": cold_info,
        "hot": hotlimit.now_summary(conn, now, tz.key),
    }
    out["heat_progress"] = _heat_progress(out["heat_loss"])
    out["cooling_weather"] = _cooling_weather(conn, tz, now, state)
    out["cool_progress"] = _cool_progress(out["heat_gain"]) if out["cooling_weather"] else None
    out["unlocking"] = _unlocking_soon(conn, {"cp_heat": cp_heat, "expected": expected_res, "rc_heat": rc_heat})
    out["yesterday_expected"] = _yesterday_expected(conn, now.tz_convert(tz).date(), expected_res)
    out["ratings"] = ratings.scorecard(conn)
    fc7 = _forecast_7d(conn, now, tz.key, cold_info=cold_info)
    out["forecast_7d"] = fc7
    out["advisor"] = forecast_strip.preheat_advisor(conn, now, tz.key, fc7)
    measured = power.now_summary(conn, now, tz.key)
    if measured is not None:   # only with a power monitor
        out["power"] = measured
    cleaned = _clean(out)
    if cache_key is not None:
        encoded = json.dumps(cleaned, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        with _NOW_CACHE_LOCK:
            _BUILD_NOW_CACHE[cache_key] = encoded
            while len(_BUILD_NOW_CACHE) > _MAX_BUILD_NOW_CACHE:
                _BUILD_NOW_CACHE.popitem(last=False)
    return cleaned


@router.get("/api/now")
def api_now(request: Request):
    with db_session(request) as conn:
        return build_now(conn, _collector(request), now_utc(request))


@router.get("/api/ratings")
def api_ratings(request: Request):
    with db_session(request) as conn:
        return ratings.scorecard(conn)


def build_report(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    """Data bundle for the 1-page printable House & Heat-Pump Report (/report and /api/report)."""
    tz = get_tz(conn)
    today = now.tz_convert(tz).date()
    cp_heat = engine.latest(conn, "cp_heat")
    ny = engine.latest(conn, "normal_year")
    rc = engine.latest(conn, "rc_heat")
    cold_info = coldlimit.now_summary(conn, now, tz.key)
    lim = cold_info.get("limit") if isinstance(cold_info, dict) else None
    rate = cost.per_running_hour(conn, today)
    draw = cost.power_draw(conn)
    price_info = cost.price(conn, today)
    fc7 = _forecast_7d(conn, now, tz.key, cold_info=cold_info)
    adv = forecast_strip.preheat_advisor(conn, now, tz.key, fc7)
    sc = ratings.scorecard(conn)

    normals = {}
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "{}")
    except ValueError:
        normals = {}

    year_hours = ny.values.get("heating_hours") if (ny is not None and ny.ok) else None
    year_cost = (year_hours * rate["per_hour"]) if (year_hours is not None and rate is not None) else None

    eq_parts = []
    b47 = config.get_float(conn, "rated_btuh_47")
    hspf2 = config.get_float(conn, "hspf2")
    seer2 = config.get_float(conn, "seer2")
    cop5 = config.get_float(conn, "cop_5f")
    if b47:
        eq_parts.append(f"{b47:,.0f} BTU/h @ 47 °F")
    if hspf2:
        eq_parts.append(f"HSPF2 {hspf2:g}")
    if seer2:
        eq_parts.append(f"SEER2 {seer2:g}")
    if cop5:
        eq_parts.append(f"COP 5 °F {cop5:g}")

    span_row = conn.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM day").fetchone()
    data_span = f"{span_row[0]} to {span_row[1]} ({span_row[2]} days)" if span_row and span_row[0] else None

    limit_kind = lim.get("limit_kind") if lim else None
    limit_note = (
        "Cannot-hold limit (measured)" if limit_kind == "cannot_hold"
        else "Continuous-run threshold" if limit_kind == "continuous_run"
        else "From thermal model" if (lim and lim.get("kind") == "cold_limit_phys")
        else "Needs colder days"
    )
    sb = normals.get("station_bias") if isinstance(normals, dict) else None
    tmy_cal = bool(isinstance(sb, dict) and sb.get("applied"))

    return {
        "generated_at": now.tz_convert(tz).strftime("%b %d, %Y %I:%M %p %Z").replace(" 0", " "),
        "kpis": {
            "hli": cp_heat.values.get("heat_loss_index") if (cp_heat is not None and cp_heat.ok) else None,
            "hli_days": int(cp_heat.n) if (cp_heat is not None and cp_heat.ok) else None,
            "cold_limit_f": lim.get("limit_f") if lim else None,
            "cold_limit_note": limit_note,
            "year_hours": year_hours,
            "year_cost": year_cost,
            "kw": rate["kw"] if rate else None,
            "per_hour": rate["per_hour"] if rate else None,
            "price": rate["price"] if rate else None,
        },
        "scorecard": [*(sc.get("equipment") or []), *(sc.get("house") or [])],
        "forecast": fc7,
        "advisor": adv,
        "meta": {
            "floor_area_sqft": config.get_float(conn, "floor_area_sqft"),
            "station": config.get_setting(conn, "nws_station") or None,
            "tmy_calibrated": tmy_cal,
            "design_temp_99": normals.get("design_temp_99") if isinstance(normals, dict) else None,
            "hdd65": normals.get("hdd65_annual") if isinstance(normals, dict) else None,
            "equipment": " · ".join(eq_parts) if eq_parts else None,
            "power_source": draw["source"] if draw else None,
            "price_source": price_info["source"] if price_info else None,
            "tau_h": rc.values.get("tau_h") if (
                rc is not None and rc.ok and rc.grade != "insufficient" and not (rc.details or {}).get("physics_warning")
            ) else None,
            "data_span": data_span,
        },
    }


@router.get("/api/report")
def api_report(request: Request):
    with db_session(request) as conn:
        return build_report(conn, now_utc(request))


@router.get("/report", response_class=HTMLResponse, include_in_schema=False)
def page_report(request: Request):
    with db_session(request) as conn:
        data = build_report(conn, now_utc(request))
    return request.app.state.templates.TemplateResponse(request, "report.html", {"r": data})


@router.get("/api/status")
def api_status(request: Request):
    with db_session(request) as conn:
        now_s = int(now_utc(request).timestamp())
        collector = _collector(request)
        link = _connection(collector, _heard(conn, collector, now_s), now_s)
    return {
        "live": link.get("live", True),
        "connected": link.get("connected"),
        "ongoing_outage": bool(link.get("ongoing_outage")),
        "silent_s": link.get("silent_s"),
    }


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


def _days(
    request: Request,
    conn: sqlite3.Connection,
    start,
    end,
    default_days: int,
    *,
    include_cost: bool = True,
) -> tuple[list[dict], ZoneInfo]:
    t0, t1 = time_range(request, conn, start, end, default_days, until_end_of_today=True)
    tz = get_tz(conn)
    df = load_days(conn, t0, t1 - pd.Timedelta(seconds=1))
    d0, d1 = t0.tz_convert(tz).date().isoformat(), (t1 - pd.Timedelta(seconds=1)).tz_convert(tz).date().isoformat()
    tags = _day_tags(conn, d0, d1)
    expected, drift = _expected_by_date(conn) if include_cost else ({}, set())

    heat_kw: float | None = None
    cool_kw: float | None = None
    bill_rates: list[tuple[str, str, float]] = []
    fallback_rate: float | None = None
    if include_cost and len(df):
        h_draw = cost.power_draw(conn)
        c_draw = cost._cooling_draw(conn)
        heat_kw = float(h_draw["kw"]) if h_draw and h_draw.get("kw") else None
        cool_kw = float(c_draw["kw"]) if c_draw and c_draw.get("kw") else None
        if heat_kw is not None or cool_kw is not None:
            bill_rates = [
                (str(r["start_date"]), str(r["end_date"]), float(r["price_per_kwh"]))
                for r in conn.execute(
                    "SELECT start_date, end_date, price_per_kwh FROM bill "
                    "WHERE confirmed = 1 AND price_per_kwh IS NOT NULL ORDER BY end_date DESC"
                ).fetchall()
            ]
            fallback_rate = bill_rates[0][2] if bill_rates else config.get_float(conn, "electricity_price")

    def _price_for(iso_day: str) -> float | None:
        for bs, be, bp in bill_rates:
            if bs <= iso_day <= be:
                return bp
        return fallback_rate

    rows = []
    for stamp, rec in df.iterrows():
        d = stamp.date().isoformat()
        e = expected.get(d)
        est_cost = None
        if include_cost and (heat_kw is not None or cool_kw is not None):
            hm_raw = rec.get("runtime_heat_min")
            cm_raw = rec.get("runtime_cool_min")
            hm = float(hm_raw) if hm_raw is not None and pd.notna(hm_raw) else 0.0
            cm = float(cm_raw) if cm_raw is not None and pd.notna(cm_raw) else 0.0
            if hm > 0 or cm > 0:
                p = _price_for(d)
                if p is not None:
                    total_c = 0.0
                    any_c = False
                    if hm > 0 and heat_kw is not None:
                        total_c += (hm / 60.0) * heat_kw * p
                        any_c = True
                    if cm > 0 and cool_kw is not None:
                        total_c += (cm / 60.0) * cool_kw * p
                        any_c = True
                    if any_c:
                        est_cost = round(total_c, 2)
        rows.append({"date": d, "est_cost": est_cost} | {k: v for k, v in rec.items()} | {"tags": tags.get(d, []), "flags": _flags(e, d, drift), "expected": e})
    return rows, tz


@router.get("/api/days")
def api_days(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        rows, tz = _days(request, conn, start, end, 90, include_cost=True)
        return {"tz": tz.key, "days": rows, "expected": _expected_meta(conn)}


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_cell(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)) or v is pd.NA:
        return ""
    if isinstance(v, str) and v.startswith(_FORMULA_PREFIXES):
        return "'" + v
    return v


@router.get("/api/export/days.csv")
def export_days(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        t0, t1 = time_range(request, conn, start, end, 20000, until_end_of_today=True)
        tz = get_tz(conn)
    factory = jobs.conn_factory_of(request)
    header = ["date", *DAY_COLUMNS, "tags"]

    def _stream():
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(header)
        yield buf.getvalue()
        conn = factory()
        try:
            df = load_days(conn, t0, t1 - pd.Timedelta(seconds=1))
            d0 = t0.tz_convert(tz).date().isoformat()
            d1 = (t1 - pd.Timedelta(seconds=1)).tz_convert(tz).date().isoformat()
            tags = _day_tags(conn, d0, d1)
        finally:
            conn.close()
        buf.seek(0)
        buf.truncate(0)
        count = 0
        for stamp, rec in df.iterrows():
            d = stamp.date().isoformat()
            accepted = ";".join(t["tag"] for t in tags.get(d, []) if t["state"] == "accepted")
            w.writerow([_csv_cell(v) for v in (d, *(rec.get(c) for c in DAY_COLUMNS), accepted)])
            count += 1
            if count % 500 == 0:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate(0)
        if buf.tell():
            yield buf.getvalue()

    return StreamingResponse(
        _stream(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hvac-days.csv"'},
    )


@router.get("/api/export/cycles.csv")
def export_cycles(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        t0, t1 = time_range(request, conn, start, end, 20000, until_end_of_today=True)
        tz = get_tz(conn)
        s0, s1 = int(t0.timestamp()), int(t1.timestamp())
    factory = jobs.conn_factory_of(request)
    header = [
        "start_local", "end_local", "duration_min", "mode", "aux", "indoor_start_f",
        "indoor_end_f", "outdoor_f", "setpoint_f", "complete", "defrost_suspected",
    ]

    def _stream():
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(header)
        yield buf.getvalue()
        conn = factory()
        try:
            cur = conn.execute(
                "SELECT start_ts, end_ts, mode, aux, indoor_start, indoor_end, out_temp, setpoint, complete, defrost_suspected "
                "FROM cycle WHERE start_ts BETWEEN ? AND ? ORDER BY start_ts",
                (s0, s1),
            )
            while batch := cur.fetchmany(2000):
                buf.seek(0)
                buf.truncate(0)
                for r in batch:
                    st = datetime.fromtimestamp(int(r["start_ts"]), timezone.utc).astimezone(tz).isoformat()
                    et = datetime.fromtimestamp(int(r["end_ts"]), timezone.utc).astimezone(tz).isoformat() if r["end_ts"] else ""
                    dur = round((int(r["end_ts"]) - int(r["start_ts"])) / 60.0, 2) if (r["end_ts"] and r["end_ts"] > r["start_ts"]) else ""
                    w.writerow([_csv_cell(v) for v in (
                        st, et, dur, r["mode"], int(r["aux"] or 0), r["indoor_start"], r["indoor_end"],
                        r["out_temp"], r["setpoint"], int(r["complete"] or 0), int(r["defrost_suspected"] or 0),
                    )])
                yield buf.getvalue()
        finally:
            conn.close()

    return StreamingResponse(
        _stream(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hvac-cycles.csv"'},
    )


@router.get("/api/export/samples.csv")
def export_samples(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        t0, t1 = time_range(request, conn, start, end, 20000, until_end_of_today=True)
        tz = get_tz(conn)
        s0, s1 = int(t0.timestamp()), int(t1.timestamp())
    factory = jobs.conn_factory_of(request)
    cols = ", ".join(SAMPLE_COLUMNS)
    mode_at = SAMPLE_COLUMNS.index("mode") + 1
    header = ["ts_utc", "ts_local", *SAMPLE_COLUMNS, "mode_name"]

    def _stream():
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\r\n")
        w.writerow(header)
        yield buf.getvalue()
        conn = factory()
        try:
            cur = conn.execute(
                f"SELECT ts, {cols} FROM sample WHERE ts BETWEEN ? AND ? ORDER BY ts, rowid", (s0, s1)
            )
            while batch := cur.fetchmany(2000):
                buf.seek(0)
                buf.truncate(0)
                for r in batch:
                    when = datetime.fromtimestamp(r[0], timezone.utc)
                    w.writerow([_csv_cell(v) for v in (when.isoformat(), when.astimezone(tz).isoformat(), *r[1:], mode_name(r[mode_at]))])
                yield buf.getvalue()
        finally:
            conn.close()

    return StreamingResponse(
        _stream(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hvac-samples.csv"'},
    )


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
    st_id = config.get_setting(conn, "nws_station")
    st_ok = config.get_setting(conn, "station_last_ok")
    st_info = None
    if st_id and st_id.lower() != "off":
        st_info = {
            "id": st_id,
            "name": config.get_setting(conn, "nws_station_name") or st_id,
            "last_success": int(st_ok) * 1000 if st_ok.isdigit() else None,
            "last_error": config.get_setting(conn, "station_last_error") or None,
        }
    return {"last_success": None if last is None else last * 1000, "last_error": error, "problem": problem, "station": st_info}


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
        from hvac import backup

        text, cut = _truncate(backup.redact_json_text(row["payload_json"]), RAW_EVENT_TEXT_BYTES)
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
        "ntfy_error": config.get_setting(conn, "ntfy_last_error") or None,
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


@router.post("/api/analysis/run")
def api_analysis_run(request: Request, rebuild: bool = False):
    if getattr(request.app.state, "demo", False):
        return {"job": None, "status": "done", "ok": True, "fitted": 0, "total": 0, "demo": True}
    ctx = request.app.state.ctx
    should_stop = ctx.stop.is_set if ctx is not None and getattr(ctx, "stop", None) is not None else None
    now_fn = request.app.state.now
    with db_session(request) as conn:
        db_path = conn.execute("PRAGMA database_list").fetchone()[2]

    def _run(c: sqlite3.Connection) -> dict:
        run_now = now_fn()
        if hasattr(run_now, "to_pydatetime"):
            run_now = run_now.to_pydatetime()
        results = engine.run_nightly(c, now=run_now, rebuild=rebuild, should_stop=should_stop)
        fitted = sum(1 for r in results.values() if r.ok)
        return {"ok": True, "fitted": fitted, "total": len(results), "rebuild": rebuild}

    work = jobs.run_with_connection(jobs.conn_factory_of(request), _run)
    try:
        job = jobs.jobs_of(request.app).submit(("analysis_run", db_path, bool(rebuild)), work, reuse_done=False)
    except jobs.QueueFullError as exc:
        raise HTTPException(429, str(exc)) from None
    return jobs.respond(job)


@router.post("/api/weather/refresh")
async def api_weather_refresh(request: Request):
    """Trigger an immediate Open-Meteo + NWS station refresh (demo-safe, 60s cooldown)."""
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "message": "Weather refresh is disabled in demo mode."}
    ctx = request.app.state.ctx
    if ctx is None or ctx.http is None:
        return {"ok": False, "message": "Weather refresh requires the live background service."}
    from hvac.weather.fetcher import WeatherJobs

    lock = getattr(request.app.state, "weather_refresh_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        request.app.state.weather_refresh_lock = lock
    now_ts = float(now_utc(request).timestamp())
    last_req = getattr(request.app.state, "weather_refresh_last_ts", None)
    if last_req is not None and 0.0 <= now_ts - last_req < 60.0:
        wait_s = max(1, int(60.0 - (now_ts - last_req)))
        return {"ok": False, "message": f"Weather was just refreshed. Try again in {wait_s}s."}
    async with lock:
        now_ts = float(now_utc(request).timestamp())
        last_req = getattr(request.app.state, "weather_refresh_last_ts", None)
        if last_req is not None and 0.0 <= now_ts - last_req < 60.0:
            wait_s = max(1, int(60.0 - (now_ts - last_req)))
            return {"ok": False, "message": f"Weather was just refreshed. Try again in {wait_s}s."}
        request.app.state.weather_refresh_last_ts = now_ts
        conn = ctx.conn_factory()
        try:
            fetcher = WeatherJobs(conn, ctx.http, now_fn=lambda: float(now_utc(request).timestamp()))
            ok_om = await fetcher._guarded("recent", fetcher.refresh_recent)
            ok_st = await fetcher._guarded_station(fetcher.refresh_station)
        finally:
            conn.close()
    if ok_om or ok_st:
        return {"ok": True, "message": "Weather refreshed." + ("" if ok_st else " (Station fetch skipped/failed; Open-Meteo updated.)")}
    return {"ok": False, "message": "Weather refresh failed. Check your internet connection or the log."}


@router.get("/api/analysis/jobs/{job_id}")
def api_analysis_job(request: Request, job_id: str):
    with db_session(request) as conn:
        db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    job = jobs.jobs_of(request.app).get(job_id)
    if job is None or len(job.key) < 2 or job.key[0] != "analysis_run" or job.key[1] != db_path:
        raise HTTPException(404, jobs.LOST_MESSAGE)
    return jobs.respond(job)


# ---- /api/settings ---------------------------------------------------------------------------------------------------
_NUMBER_RANGES = {
    "lat": (-90.0, 90.0), "lon": (-180.0, 180.0), "elevation_m": (-100.0, 9000.0), "floor_area_sqft": (100.0, 20000.0), "house_front_bearing": (0.0, 360.0),
    "duct_efficiency": (0.5, 1.0),
    "indoor_freeze_f": (35.0, 65.0), "indoor_overheat_f": (75.0, 105.0),
    "filter_interval_run_hours": (50.0, 2000.0), "filter_interval_days": (14.0, 730.0),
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


_BLOCKED_METADATA_HOSTS = {"metadata.google.internal", "metadata.goog", "instance-data"}
_BLOCKED_METADATA_IPS = {"100.100.100.200", "fd00:ec2::254"}


def _url(key: str, text: str) -> str:
    parsed = re.match(r"^(https?)://[^\s/]+(/\S*)?$", text)
    if not parsed:
        raise HTTPException(422, f"{key} must be a web address starting with http:// or https://")
    parts = urlsplit(text)
    if "@" in parts.netloc:
        raise HTTPException(422, f"{key} must not contain credentials")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise HTTPException(422, f"{key} must include a host name")
    if key in ("ntfy_server", "heartbeat_url"):
        if host in _BLOCKED_METADATA_HOSTS:
            raise HTTPException(422, f"{key} points to a blocked metadata host")
        ip_obj = None
        try:
            ip_obj = ipaddress.ip_address(host)
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                ip_obj = ip_obj.ipv4_mapped
        except ValueError:
            ip_obj = None
        if ip_obj is not None:
            if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast or str(ip_obj) in _BLOCKED_METADATA_IPS:
                raise HTTPException(422, f"{key} cannot target link-local, metadata, or unspecified addresses")
        if parts.scheme == "http":
            is_local = host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")
            if not is_local and ip_obj is not None:
                is_local = (ip_obj.is_private or ip_obj.is_loopback) and not ip_obj.is_link_local
            if not is_local:
                raise HTTPException(422, f"{key} must use https:// for non-local servers")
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
    if key == "digest_hour":
        if text == "" or text.lower() == "off":
            return "off" if text else ""
        if not re.fullmatch(r"\d{1,2}", text) or not 0 <= int(text) <= 23:
            raise HTTPException(422, "digest_hour must be 0-23 or 'off'")
        return str(int(text))
    if key == "nws_station":
        from hvac.weather import station as wx_station

        try:
            return wx_station.clean_station(text)
        except ValueError as exc:
            raise HTTPException(422, f"{key}: {exc}") from None
    if key == "tz":
        try:
            ZoneInfo(text)
        except Exception:
            raise HTTPException(422, "tz must be an IANA time zone name such as America/New_York") from None
        return text
    if key == "housing_type":
        if text == "":
            return "site_built"
        if text not in ("site_built", "manufactured_hud"):
            raise HTTPException(422, "housing_type must be 'site_built' or 'manufactured_hud'")
        return text
    if key == "heartbeat_url":
        return "" if text == "" else _url(key, text)
    if key == "sensor_token":
        if len(text) > 128:
            raise HTTPException(422, "sensor_token must be at most 128 characters")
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


_SECRET_KEYS = ("ntfy_topic", "sensor_token", "heartbeat_url")
_CLEAR_SECRET_KEYS = ("clear_ntfy_topic", "clear_sensor_token", "clear_heartbeat_url")


def _raw_settings(conn: sqlite3.Connection) -> dict:
    return {k: config.get_setting(conn, k) for k in config.DEFAULTS}


def _masked_settings(raw: dict) -> tuple[dict, bool, bool, bool]:
    masked = {**raw, "ntfy_topic": "", "sensor_token": "", "heartbeat_url": ""}
    return masked, bool(raw.get("ntfy_topic")), bool(raw.get("sensor_token")), bool(raw.get("heartbeat_url"))


@router.get("/api/settings")
def get_settings(request: Request):
    with db_session(request) as conn:
        masked, ntfy_set, sensor_set, heartbeat_set = _masked_settings(_raw_settings(conn))
        return {
            "settings": masked,
            "ntfy_topic_set": ntfy_set,
            "sensor_token_set": sensor_set,
            "heartbeat_url_set": heartbeat_set,
            "defaults": dict(config.DEFAULTS),
            "restart_keys": list(_RESTART_KEYS),
        }


@router.put("/api/settings")
def put_settings(request: Request, payload: dict = Body(...)):
    unknown = sorted(k for k in payload if k not in config.DEFAULTS and k not in _CLEAR_SECRET_KEYS)
    if unknown:
        raise HTTPException(422, f"unknown setting: {', '.join(map(str, unknown))}")
    with db_session(request) as conn:
        items = {k: v for k, v in payload.items() if k not in _CLEAR_SECRET_KEYS}
        for sk, ck in (("ntfy_topic", "clear_ntfy_topic"), ("sensor_token", "clear_sensor_token"), ("heartbeat_url", "clear_heartbeat_url")):
            clear_flag = bool(payload.get(ck))
            if sk in items:
                if isinstance(items[sk], str) and items[sk].strip() == "":
                    if not clear_flag:
                        items.pop(sk, None)
                    else:
                        items[sk] = ""
            elif clear_flag:
                items[sk] = ""
        # The Settings page sends every field back. An address that is stored but not up at the moment (Tailscale not
        # started yet) must not stop the other fields from being saved, so an unchanged web_host is left alone.
        if "web_host" in items and isinstance(items["web_host"], str) and items["web_host"].strip() == config.get_setting(conn, "web_host"):
            items = {k: v for k, v in items.items() if k != "web_host"}
        clean = {k: validate_setting(k, v) for k, v in items.items()}  # all checked before any is stored
        before = _raw_settings(conn)
        for k, v in clean.items():
            config.set_setting(conn, k, v)
        after = _raw_settings(conn)
        masked_after, ntfy_set, sensor_set, heartbeat_set = _masked_settings(after)
    return {
        "settings": masked_after,
        "ntfy_topic_set": ntfy_set,
        "sensor_token_set": sensor_set,
        "heartbeat_url_set": heartbeat_set,
        "restart_required": [k for k in _RESTART_KEYS if before[k] != after[k]],
    }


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


class _ShortRows:
    def __init__(self, rows: list, lastrowid: int | None = None, rowcount: int = -1):
        self._rows = rows
        self._idx = 0
        self.lastrowid = lastrowid
        self.rowcount = rowcount

    def fetchone(self):
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchall(self):
        rest = self._rows[self._idx:]
        self._idx = len(self._rows)
        return rest

    def __iter__(self):
        return iter(self._rows[self._idx:])


class _ShortConn:
    """Short-lived SQLite connection wrapper so no DB connection stays open across HTTP/WS awaits."""

    def __init__(self, factory):
        self._factory = factory
        self._tx: sqlite3.Connection | None = None

    def __enter__(self):
        self._tx = self._factory()
        self._tx.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        conn = self._tx
        self._tx = None
        if conn is not None:
            try:
                return conn.__exit__(exc_type, exc, tb)
            finally:
                conn.close()
        return False

    def execute(self, sql: str, parameters=()):
        if self._tx is not None:
            return self._tx.execute(sql, parameters)
        conn = self._factory()
        try:
            cur = conn.execute(sql, parameters)
            rows = cur.fetchall() if cur.description is not None else []
            res = _ShortRows(rows, lastrowid=cur.lastrowid, rowcount=cur.rowcount)
            if conn.in_transaction:
                conn.commit()
            return res
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def commit(self) -> None:
        if self._tx is not None:
            self._tx.commit()

    def rollback(self) -> None:
        if self._tx is not None:
            self._tx.rollback()

    def close(self) -> None:
        if self._tx is not None:
            try:
                self._tx.close()
            finally:
                self._tx = None


@router.post("/api/alerts/test")
async def post_test_alert(request: Request):
    """Send one test notification through the configured ntfy topic and say plainly what happened."""
    ctx = request.app.state.ctx
    factory = connection_factory(request)

    def _read_ntfy():
        conn = factory()
        try:
            return {k: config.get_setting(conn, k) for k in ("ntfy_server", "ntfy_topic", "dashboard_url")}
        finally:
            conn.close()

    s = await asyncio.to_thread(_read_ntfy)
    if not s["ntfy_topic"]:
        return {"sent": False, "message": "No ntfy topic is set. Enter one above, press Save, then try again."}
    if ctx is None or ctx.http is None:
        return {"sent": False, "message": "Phone alerts can only be sent while HVAC Insight is running."}
    alert = alerts.Alert("test", "HVAC Insight test alert", "This is a test. Phone alerts are working.", priority=3)
    sent = await alerts.send_ntfy(ctx.http, s["ntfy_server"], s["ntfy_topic"], alert, s["dashboard_url"])
    now_s = int(now_utc(request).timestamp())

    def _write_record():
        conn = factory()
        try:
            alerts._record(conn, alert, now_s, sent=sent, muted=False)
        finally:
            conn.close()

    await asyncio.to_thread(_write_record)
    if sent:
        return {"sent": True, "message": "Test alert sent to your configured ntfy topic. Check your phone."}
    return {"sent": False, "message": f"The ntfy server {s['ntfy_server']} did not accept the alert. Check the server address and your internet connection."}


@router.get("/api/alerts/rules")
def get_alert_rules(request: Request):
    """All registered alert rules with mute state, active episode flag, cooldown, and latest firing."""
    with db_session(request) as conn:
        rules = alerts.rules_summary(conn)
        topic = bool(config.get_setting(conn, "ntfy_topic"))
        last_error = config.get_setting(conn, "ntfy_last_error") or ""
    return {"topic_set": topic, "ntfy_last_error": last_error, "rules": rules}


@router.put("/api/alerts/rules/{kind}")
def put_alert_rule(request: Request, kind: str, payload: dict = Body(...)):
    """Toggle mute state or clear an active episode for one alert rule (backed by ``alerts_muted``)."""
    valid_kinds = set(alerts.RULES.keys()) | {"daily_digest"}
    if kind not in valid_kinds:
        raise HTTPException(404, f"unknown alert rule: {kind}")
    with db_session(request) as conn:
        if "muted" in payload:
            want_mute = bool(payload["muted"])
            current = alerts.muted_kinds({"alerts_muted": config.get_setting(conn, "alerts_muted")})
            if "all" in current and not want_mute:
                current = (valid_kinds - {kind})
            elif want_mute:
                current.add(kind)
            else:
                current.discard(kind)
            config.set_setting(conn, "alerts_muted", ",".join(sorted(current)))
        if payload.get("clear_active") and kind in alerts.RULES:
            alerts._set_active(conn, kind, False)
            config.set_setting(conn, alerts._cleared_key(kind), "")
        summary = [r for r in alerts.rules_summary(conn) if r["kind"] == kind]
    return {"rule": summary[0] if summary else None}


@router.post("/api/alerts/check")
async def post_check_alerts(request: Request):
    """Run all alert rules on demand in a worker thread (skipped in demo mode)."""
    ctx = request.app.state.ctx
    if getattr(request.app.state, "demo", False):
        return {"ok": False, "announced": 0, "message": "Alert checks are disabled in demo mode."}
    if ctx is None:
        return {"ok": False, "announced": 0, "message": "Alert checks require the running collector context."}
    now_dt = now_utc(request).to_pydatetime()
    factory = jobs.conn_factory_of(request)
    raw_status = getattr(getattr(ctx, "collector", None), "status", None)
    cstatus = dict(raw_status) if isinstance(raw_status, dict) else {}

    def _compute():
        wconn = factory()
        try:
            rctx = alerts.build_context(wconn, now_dt, cstatus)
            return rctx, alerts.compute_outcomes(wconn, rctx)
        finally:
            wconn.close()

    built_ctx, outcomes = await asyncio.to_thread(_compute)
    if ctx.http is None and built_ctx.settings.get("ntfy_topic"):
        return {"ok": False, "announced": 0, "message": "Alert delivery requires the live HTTP service."}
    short_conn = _ShortConn(factory)
    rctx = replace(built_ctx, conn=short_conn)
    announced = await alerts.evaluate(short_conn, rctx, ctx.http, outcomes=outcomes, send_digest=False)
    return {
        "ok": True,
        "announced": len(announced),
        "message": f"Checked {len(outcomes)} rules: {len(announced)} alert(s) triggered." if announced else f"Checked {len(outcomes)} rules: all clear.",
    }


register_router(router)
