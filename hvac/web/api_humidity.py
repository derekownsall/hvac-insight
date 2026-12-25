"""Humidity page: air-exchange index trend, the moisture-difference scatter behind it, summer
moisture and indoor comfort hours.

``GET /api/humidity`` returns the latest stored ``air_exchange`` and ``moisture_summer`` results (values
with intervals and a grade, or the reason they refused), the index per fitted window, the daily
points of the latest air-exchange fit and the comfort hours over the last 7 and 30 days.
Read-only: nothing here touches the thermostat or the network.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac.analysis import engine, equipment, humidity
from hvac.analysis.frames import load_samples
from hvac.web.app import db_session, epoch_ms, get_tz, now_utc, register_router, render_page, render_result
from hvac.analysis.stats import _clean

router = APIRouter()

COMFORT_WINDOWS = (7, 30)


def _trend(conn: sqlite3.Connection, tz) -> list[dict]:
    points = []
    for _start, end, result in equipment.trend_history(conn, humidity.AIR_EXCHANGE):   # rolling windows + the newest trailing one
        value = result.values.get("index") if result.ok else None
        if pd.isna(end) or value is None:
            continue
        lo, hi = result.intervals.get("index", (None, None))
        points.append({"window_end": epoch_ms(end), "date": end.tz_convert(tz).date().isoformat(), "value": _clean(value),
                       "lo": _clean(lo), "hi": _clean(hi), "grade": result.grade})
    return points


def _scatter(result) -> dict:
    dw = (result.details.get("dw") if result is not None and result.ok else None) or {}
    return {"dates": dw.get("dates", []), "dW": dw.get("dW", []), "dT": dw.get("dT", [])}


def _slice_samples(samples: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Slice ``samples`` to ``[start, ...)`` while preserving the carry-forward row at ``start`` and ``attrs``."""
    if len(samples) == 0:
        return samples
    in_win = samples[samples.index >= start]
    if len(in_win) == 0 or in_win.index[0] > start:
        prior = samples[samples.index < start]
        if len(prior) > 0:
            carry = prior.iloc[[-1]].copy()
            carry.index = pd.DatetimeIndex([start], name=samples.index.name)
            sliced = pd.concat([carry, in_win]) if len(in_win) > 0 else carry
            sliced.attrs = dict(samples.attrs)
            return sliced
    sliced = in_win.copy()
    sliced.attrs = dict(samples.attrs)
    return sliced


def build_humidity(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    tz = get_tz(conn)
    air, summer = engine.latest(conn, humidity.AIR_EXCHANGE), engine.latest(conn, humidity.MOISTURE_SUMMER)
    max_days = max(COMFORT_WINDOWS)
    samples_all = load_samples(conn, now - pd.Timedelta(days=max_days), now)
    comfort = []
    for d in COMFORT_WINDOWS:
        start = now - pd.Timedelta(days=d)
        sub = samples_all if d == max_days else _slice_samples(samples_all, start)
        c = humidity.comfort_hours(sub, start, now)
        comfort.append({"days": d, **c})
    return {
        "tz": tz.key,
        "air_exchange": render_result(air),
        "moisture_summer": render_result(summer),
        "trend": _trend(conn, tz),
        "scatter": _scatter(air),
        "comfort": comfort,
    }


@router.get("/api/humidity")
def api_humidity(request: Request):
    with db_session(request) as conn:
        return build_humidity(conn, now_utc(request))


@router.get("/humidity", include_in_schema=False, name="page_humidity")
def page_humidity(request: Request):
    return render_page(request, "humidity.html", "Humidity")


register_router(router, ("/humidity", "Humidity"))
