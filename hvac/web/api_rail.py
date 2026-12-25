"""The temperature rail's default markers, shown on every page.

``GET /api/rail`` returns ``{"markers": [{"temp", "label", "kind"}, ...]}``: the outdoor temperature now, the
heating balance point (latest ``cp_heat``), the cold limit (latest ``cold_limit_phys``, else ``cold_limit_emp``),
the typical-year 99% design temperature and tonight's forecast low. For heat: the hot limit (``hot_limit_phys``,
else ``hot_limit_emp``), the design high and, in cooling weather, today's (or tomorrow's) high. A balance point from an early estimate (few days,
``details.early``) carries ``"approx": true``. Anything not known yet is left out, and a
part that fails is left out too (the rail is on every page, so it never turns a page into an error).
Read-only: nothing here touches the thermostat or the network.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
from collections import OrderedDict

import pandas as pd
from fastapi import APIRouter, Request

from hvac import config
from hvac.analysis import coldlimit, engine, hotlimit
from hvac.web.app import db_session, get_tz, now_utc, register_router, served_system

log = logging.getLogger(__name__)
router = APIRouter()

_RAIL_CACHE_LOCK = threading.Lock()
_RAIL_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_MAX_RAIL_CACHE = 16
_RAIL_TTL_S = 30


def _num(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _value(conn: sqlite3.Connection, kind: str, key: str) -> float | None:
    r = engine.latest(conn, kind)
    return _num(r.values.get(key)) if r is not None and r.ok else None


def _design(conn: sqlite3.Connection) -> float | None:
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "null")
    except ValueError:
        return None
    return _num(normals.get("design_temp_99")) if isinstance(normals, dict) else None


def _rail_cache_key(conn: sqlite3.Connection, now: pd.Timestamp, system_id: int) -> tuple | None:
    db_path = conn.execute("PRAGMA database_list").fetchone()[2] or ""
    if not db_path:
        return None
    row = conn.execute(
        "SELECT"
        " (SELECT MAX(ts) FROM sample),"
        " (SELECT MAX(ts) FROM weather),"
        " (SELECT MAX(fetched_at) FROM weather),"
        " (SELECT MAX(id) FROM model_fit),"
        " (SELECT MAX(created_at) FROM model_fit),"
        " (SELECT value FROM setting WHERE key = 'tz'),"
        " (SELECT value FROM setting WHERE key = 'normals_json'),"
        " (SELECT value FROM setting WHERE key = 'nws_station')"
    ).fetchone()
    return (db_path, system_id, int(now.timestamp()) // _RAIL_TTL_S, tuple(row))


def build_rail(conn: sqlite3.Connection, now: pd.Timestamp, *, system_id: int = 1) -> dict:
    from hvac.web.api_core import _outdoor

    cache_key = _rail_cache_key(conn, now, system_id)
    if cache_key is not None:
        with _RAIL_CACHE_LOCK:
            hit = _RAIL_CACHE.get(cache_key)
            if hit is not None:
                _RAIL_CACHE.move_to_end(cache_key)
                return {"markers": [dict(m) for m in hit["markers"]]}

    def outdoor():
        o = _outdoor(conn, now)
        return _num(o["temp"]) if o else None

    def tonight():
        night = coldlimit.tonight(conn, now, get_tz(conn).key, None)
        return _num(night.get("low_f")) if night.get("ok") else None

    def limit():
        for kind in (coldlimit.PHYSICAL, coldlimit.EMPIRICAL):
            r = engine.latest(conn, kind)
            if r is not None and r.ok:
                v = _num(r.values.get("limit_f"))
                if v is not None:
                    is_cont = (r.details or {}).get("limit_kind") == "continuous_run"
                    return (v, False, "steady run below" if is_cont else "heat pump falls behind")
        return None

    def hot_limit():
        best = hotlimit.best_limit(conn)
        return _num(best["limit_f"]) if best else None

    def today_high():
        if not hotlimit.cooling_weather(conn, now):
            return None
        hot = hotlimit.hot_day(conn, now, get_tz(conn).key, None)
        return (_num(hot.get("high_f")), False, hot["day"] + "'s high") if hot.get("ok") else None

    def design_high():
        try:
            normals = json.loads(config.get_setting(conn, "normals_json") or "null")
        except ValueError:
            return None
        return _num(normals.get("design_temp_1")) if isinstance(normals, dict) else None

    def balance():
        r = engine.latest(conn, "cp_heat")
        if r is None or not r.ok:
            return None
        early = r.details.get("early") if isinstance(r.details, dict) else False
        return _num(r.values.get("balance_point")), bool(early)

    parts = [
        ("now", "now outside", outdoor),
        ("balance", "heating starts", balance),
        ("coldlimit", "heat pump falls behind", limit),
        ("design", "design low", lambda: _design(conn)),
        ("low", "tonight's low", tonight),
        ("hotlimit", "falls behind in heat", hot_limit),
        ("design", "design high", design_high),
        ("high", "today's high", today_high),
    ]
    markers = []
    for kind, label, get in parts:
        try:
            temp = get()
        except Exception:
            log.exception("rail marker %s failed", kind)
            continue
        approx = False
        if isinstance(temp, tuple) and len(temp) == 3:   # the part names its own label
            temp, approx, label = temp
        elif isinstance(temp, tuple):
            temp, approx = temp
        if temp is not None:
            marker = {"temp": round(temp, 1), "label": label, "kind": kind}
            if approx:   # an early estimate (few days): drawn as approximate
                marker["approx"] = True
                marker["label"] = "heating starts (early)"
            markers.append(marker)
    result = {"markers": markers}
    if cache_key is not None:
        with _RAIL_CACHE_LOCK:
            _RAIL_CACHE[cache_key] = {"markers": [dict(m) for m in markers]}
            while len(_RAIL_CACHE) > _MAX_RAIL_CACHE:
                _RAIL_CACHE.popitem(last=False)
    return result


@router.get("/api/rail")
def api_rail(request: Request):
    system_id = served_system(request)
    with db_session(request) as conn:
        return build_rail(conn, now_utc(request), system_id=system_id)


register_router(router)
