"""Power and cost page: measured electricity, what it costs, and what the draw says about the heat pump.

``GET /api/power`` gives the last 30 days (computed now) and the stored nightly ``power`` analysis: months, running watts
against outdoor temperature, compressor load, the kWh-per-degree-day baseline, rising draw and standby. Before the first
nightly run with power readings the analysis is computed for the request. Without a monitor it says just that.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac import tariff
from hvac.analysis import engine, power
from hvac.analysis.stats import AnalysisResult
from hvac.web.app import db_session, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()

NO_MONITOR = "No power monitor yet."


def _result(conn: sqlite3.Connection, now: pd.Timestamp) -> AnalysisResult:
    stored = engine.latest(conn, power.KIND)
    if stored is not None and stored.ok:
        return stored
    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    first = None if first is None else pd.Timestamp(int(first), unit="s", tz="UTC")
    base = engine._baseline(conn, now, first)
    start = max(now - pd.Timedelta(days=power.WINDOW_DAYS), base)
    return power.run_power(engine._make_input(conn, start, now, base, engine._settings(conn)))


def build_power(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    tz = get_tz(conn).key
    if not power.has_data(conn):
        return {"monitor": False, "message": NO_MONITOR, "tz": tz}
    result = _result(conn, now)
    d = result.details if result.ok else {}
    newest = power.last_reading(conn, now)
    return {
        "monitor": True, "message": None, "tz": tz,
        "priced": tariff.price_per_kwh(conn, now.tz_convert(tz).date()) is not None,
        "last_reading": None if newest is None else newest * 1000,
        "recent": power.recent_summary(conn, now, tz),
        "result": render_result(result),
        **{key: d.get(key, empty) for key, empty in (("months", []), ("bins", []), ("standby", {}))},
        **{key: d.get(key) for key in ("load", "baseline", "baseline_cool", "rising", "rising_cool")},
    }


@router.get("/api/power")
def api_power(request: Request):
    with db_session(request) as conn:
        return build_power(conn, now_utc(request))


@router.get("/power", include_in_schema=False, name="page_power")
def page_power(request: Request):
    with db_session(request) as conn:
        monitor = power.has_data(conn)
    return render_page(request, "power.html", "Power and cost", monitor=monitor)


register_router(router, ("/power", "Power and cost"))
