"""Setbacks page: what lowering the heating setpoint (or raising the cooling setpoint) saves, measured and simulated,
and the recent events.

``GET /api/setbacks`` returns the latest stored ``setback_measured`` and ``setback_simulated`` results (or the reason they
refused), one table row per preset x outdoor band with both answers side by side, the same three under ``cooling`` from
``setback_measured_cool`` / ``setback_simulated_cool``, the heating and cooling setback events found in the last 120
days (``mode`` says which) with their recovery times, and ``seen`` (whether there is anything at all to say for each
mode). Advice only: nothing here changes a setpoint or talks to the thermostat.
"""
from __future__ import annotations

import json
import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac import config
from hvac.analysis import engine, setbacks
from hvac.analysis.frames import load_gaps, load_samples
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.sources.home_assistant import PRESET_NAMES_KEY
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


def _table(measured: AnalysisResult | None, simulated: AnalysisResult | None, mode: str = "heat") -> list[dict]:
    m, s = _rows(measured), _rows(simulated)
    keys = set(m) | set(s)
    presets = sorted({p for p, _ in keys}, key=lambda p: (p != "all", p))
    order = ("all", *setbacks.MODES[mode].labels)
    out = []
    for p in presets:
        for b in order:
            if (p, b) in keys:
                out.append({"preset": p, "band": b, "measured": _cell(m.get((p, b))), "simulated": _cell(s.get((p, b)))})
    return out


def _events(conn: sqlite3.Connection, now: pd.Timestamp) -> list[dict]:
    """The setbacks of both modes, newest first (at most ``MAX_EVENTS`` of each)."""
    start = now - pd.Timedelta(days=setbacks.WINDOW_DAYS)
    samples, gaps = load_samples(conn, start, now), load_gaps(conn, start, now)
    rows = []
    for mode in setbacks.MODES:
        ev = setbacks.detect_events(samples, gaps, mode)
        for e in ev.sort_values("start", ascending=False).head(MAX_EVENTS).itertuples(index=False):
            rec = None if pd.isna(e.recovery_end) else (e.recovery_end - e.end) / pd.Timedelta(minutes=1)
            rows.append({
                "mode": mode,
                "start": epoch_ms(e.start), "end": epoch_ms(e.end), "hours": (e.end - e.start) / pd.Timedelta(hours=1),
                "from_sp": e.from_sp, "to_sp": e.to_sp, "preset": setbacks._preset_label(e.preset_id),
                "recovery_min": rec, "recovery_rate_f_per_h": _clean(e.recovery_rate_f_per_h),
            })
    return sorted(rows, key=lambda r: r["start"], reverse=True)


def _render(result: AnalysisResult | None) -> dict:
    """``render_result``, but a refusal that more data will not cure is shown as it is, without "not enough data yet"."""
    out = render_result(result)
    if result is not None and not result.ok and not _about_data(result.refusal or ""):
        out["message"] = result.refusal
    return out


def _about_data(reason: str) -> bool:
    return not reason.startswith(setbacks.NOT_ABOUT_DATA)


def _mode_block(conn: sqlite3.Connection, mode: str) -> dict:
    m = setbacks.MODES[mode]
    measured, simulated = engine.latest(conn, m.measured), engine.latest(conn, m.simulated)
    return {"measured": _render(measured), "simulated": _render(simulated), "table": _table(measured, simulated, mode)}


def _preset_names(conn: sqlite3.Connection) -> dict[str, str]:
    """{preset number: name} from Home Assistant ``ha_preset_names`` or SmartHVAC ``last_config_json.presets``."""
    out: dict[str, str] = {}
    try:
        raw_cfg = config.get_setting(conn, "last_config_json")
        if raw_cfg:
            top = json.loads(raw_cfg)
            pr = top.get("presets") if isinstance(top, dict) else None
            if isinstance(pr, str):
                pr = json.loads(pr)
            if isinstance(pr, list):
                for p in pr:
                    if isinstance(p, dict) and p.get("id") is not None and p.get("title"):
                        out[str(p["id"])] = str(p["title"])
    except (ValueError, TypeError):
        pass
    try:
        ha = json.loads(config.get_setting(conn, PRESET_NAMES_KEY) or "{}")
        if isinstance(ha, dict):
            out.update({str(k): str(v) for k, v in ha.items()})
    except (ValueError, TypeError):
        pass
    return out


def build_setbacks(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    heating, cooling = _mode_block(conn, "heat"), _mode_block(conn, "cool")
    events = _events(conn, now)
    seen = {mode: block["measured"]["ok"] or block["simulated"]["ok"] or any(e["mode"] == mode for e in events)
            for mode, block in (("heat", heating), ("cool", cooling))}
    return {"tz": get_tz(conn).key, **heating, "cooling": cooling, "events": events, "seen": seen,
            "preset_names": _preset_names(conn)}


@router.get("/api/setbacks")
def api_setbacks(request: Request):
    with db_session(request) as conn:
        return build_setbacks(conn, now_utc(request))


@router.get("/setbacks", include_in_schema=False, name="page_setbacks")
def page_setbacks(request: Request):
    return render_page(request, "setbacks.html", "Setbacks")


register_router(router, ("/setbacks", "Setbacks"))
