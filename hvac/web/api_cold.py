"""Hot and cold weather page: how cold and how hot the heat pump can handle, how long the house holds without it, and
whether the next 7 days of forecast are a problem.

``GET /api/cold`` returns the two stored cold-limit estimates (empirical and from the thermal model, values with
intervals and a grade, or the reason they refused), the 99 percent design temperature, the runtime-against-
temperature scatter the empirical limit is read from, tonight's forecast low with the hold time, and the 7-day
forecast table. ``hot`` holds the same for cooling (today's or tomorrow's high rather than tonight's low) and
``season`` says which of the two is the question now. Read-only: nothing here touches the thermostat; the forecast comes from the stored weather.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac.analysis import coldlimit, engine, hotlimit
from hvac.web.app import db_session, now_utc, register_router, render_page, render_result

router = APIRouter()

WINDOW_DAYS = 90


def build_cold(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    first_ts = None if first is None else pd.Timestamp(int(first), unit="s", tz="UTC")
    baseline = engine._baseline(conn, now, first_ts)
    start = max(now - pd.Timedelta(days=WINDOW_DAYS), baseline)
    inp = engine._make_input(conn, start, now, baseline, engine._settings(conn))
    def _pack(res):
        out = render_result(res)
        if res is not None and res.ok and res.details and res.details.get("limit_kind"):
            out["limit_kind"] = res.details["limit_kind"]
        return out

    page = coldlimit.cold_page(inp)
    page["empirical"] = _pack(page["empirical"])
    page["physical"] = _pack(page["physical"])
    hot = hotlimit.hot_page(inp)
    hot["empirical"] = _pack(hot["empirical"])
    hot["physical"] = _pack(hot["physical"])
    page["hot"] = hot
    page["season"] = "cooling" if hotlimit.cooling_weather(conn, now) else "heating"
    return page


@router.get("/api/cold")
def api_cold(request: Request):
    with db_session(request) as conn:
        return build_cold(conn, now_utc(request))


@router.get("/cold", include_in_schema=False, name="page_cold")
def page_cold(request: Request):
    return render_page(request, "cold.html", "Hot and cold weather")


register_router(router, ("/cold", "Hot and cold weather"))
