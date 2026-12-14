"""Setbacks page: what lowering the heating setpoint saves, measured and simulated, and the recent events.

``GET /api/setbacks`` returns the latest stored ``setback_measured`` and ``setback_simulated`` results (or the reason they
refused), one table row per preset x outdoor band with both answers side by side, and the setback events found in the
last 120 days with their recovery times. Advice only: nothing here changes a setpoint or talks to the thermostat.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac.analysis import engine, setbacks
from hvac.analysis.frames import load_gaps, load_samples
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.web.app import db_session, epoch_ms, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()

MAX_EVENTS = 60


def _rows(result: AnalysisResult | None) -> dict[tuple[str, str], dict]:
    if result is None or not result.ok:
        return {}
    return {(r["preset"], r["band"]): r for r in result.details.get("rows", [])}


def _cell(row: dict | None) -> dict | None:
    if row is None:
        return None
    keep = ("ok", "pct", "lo", "hi", "refusal", "n", "n_setback", "n_other")
    return {k: _clean(row.get(k)) for k in keep if k in row}


def _table(measured: AnalysisResult | None, simulated: AnalysisResult | None) -> list[dict]:
    m, s = _rows(measured), _rows(simulated)
    keys = set(m) | set(s)
    presets = sorted({p for p, _ in keys}, key=lambda p: (p != "all", p))
    order = ("all", *setbacks.BAND_LABELS)
    out = []
    for p in presets:
        for b in order:
            if (p, b) in keys:
                out.append({"preset": p, "band": b, "measured": _cell(m.get((p, b))), "simulated": _cell(s.get((p, b)))})
    return out


def _events(conn: sqlite3.Connection, now: pd.Timestamp) -> list[dict]:
    start = now - pd.Timedelta(days=setbacks.WINDOW_DAYS)
    ev = setbacks.detect_events(load_samples(conn, start, now), load_gaps(conn, start, now))
    rows = []
    for e in ev.sort_values("start", ascending=False).head(MAX_EVENTS).itertuples(index=False):
        rec = None if pd.isna(e.recovery_end) else (e.recovery_end - e.end) / pd.Timedelta(minutes=1)
        rows.append({
            "start": epoch_ms(e.start), "end": epoch_ms(e.end), "hours": (e.end - e.start) / pd.Timedelta(hours=1),
            "from_sp": e.from_sp, "to_sp": e.to_sp, "preset": setbacks._preset_label(e.preset_id),
            "recovery_min": rec, "recovery_rate_f_per_h": e.recovery_rate_f_per_h,
        })
    return rows


def _render(result: AnalysisResult | None) -> dict:
    """``render_result``, but a refusal that more data will not cure is shown as it is, without "not enough data yet"."""
    out = render_result(result)
    if result is not None and not result.ok and not _about_data(result.refusal or ""):
        out["message"] = result.refusal
    return out


def _about_data(reason: str) -> bool:
    return not reason.startswith(setbacks.NOT_ABOUT_DATA)


def build_setbacks(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    measured, simulated = engine.latest(conn, setbacks.MEASURED), engine.latest(conn, setbacks.SIMULATED)
    return {
        "tz": get_tz(conn).key,
        "measured": _render(measured),
        "simulated": _render(simulated),
        "table": _table(measured, simulated),
        "events": _events(conn, now),
    }


@router.get("/api/setbacks")
def api_setbacks(request: Request):
    with db_session(request) as conn:
        return build_setbacks(conn, now_utc(request))


@router.get("/setbacks", include_in_schema=False, name="page_setbacks")
def page_setbacks(request: Request):
    return render_page(request, "setbacks.html", "Setbacks")


register_router(router, ("/setbacks", "Setbacks"))
