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
from hvac.analysis import engine, expected, power
from hvac.analysis.stats import AnalysisResult
from hvac.sources import base as sources_base
from hvac.web.app import db_session, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()

NO_MONITOR = "No power monitor yet."


def _result(conn: sqlite3.Connection, now: pd.Timestamp) -> AnalysisResult:
    _, window_end, stored = engine.latest_window(conn, power.KIND) or (None, None, None)
    if stored is not None:
        # a stored refusal stands until the next nightly run; only one made before the monitor reported anything does not
        first_power = conn.execute("SELECT MIN(ts) FROM power").fetchone()[0]
        if stored.ok or (first_power is not None and not pd.isna(window_end) and first_power <= window_end.timestamp()):
            return stored
    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    first = None if first is None else pd.Timestamp(int(first), unit="s", tz="UTC")
    base = engine._baseline(conn, now, first)
    start = max(now - pd.Timedelta(days=power.WINDOW_DAYS), base)
    return power.run_power(engine._make_input(conn, start, now, base, engine._settings(conn)))


def build_power(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    tz = get_tz(conn).key
    sensors = sources_base.power_status(conn, int(now.timestamp()))
    if not power.has_data(conn):
        return {"monitor": False, "message": NO_MONITOR, "tz": tz} | ({"sensors": sensors} if sensors else {})
    result = _result(conn, now)
    d = result.details if result.ok else {}
    newest = power.last_reading(conn, now)
    return {
        "monitor": True, "message": None, "tz": tz, **({"sensors": sensors} if sensors else {}),
        "priced": tariff.price_per_kwh(conn, now.tz_convert(tz).date()) is not None,
        "last_reading": None if newest is None else newest * 1000,
        "recent": power.recent_summary(conn, now, tz),
        "result": render_result(result),
        "expected": expected.build(conn, now),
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
        sensors = sources_base.power_status(conn, int(now_utc(request).timestamp()))
    return render_page(request, "power.html", "Power and cost", monitor=monitor, sensors=sensors)


register_router(router, ("/power", "Power and cost"))
