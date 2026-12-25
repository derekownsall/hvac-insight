"""7-day heating cost & cold-snap forecast strip and pre-heat / setback physics advisor.

Pure analysis over already-stored forecast weather, fitted change-point / RC models, cold limit,
and cost-per-running-hour. Makes no network calls and writes nothing to the database.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac import cost
from hvac.analysis import changepoint, coldlimit, engine, expected
from hvac.analysis.frames import as_utc_ts, local_day_bounds
from hvac.sources.base import CIRCUITS
from hvac.weather.store import load_weather

log = logging.getLogger(__name__)

DEFAULT_TZ = "America/New_York"


def _measured_mean_heat_temp(conn: sqlite3.Connection) -> float:
    """Mean outdoor temperature (degF) during measured non-aux heating runs, defaulting to 40.0 F."""
    newest = [conn.execute("SELECT MAX(ts) FROM power WHERE circuit = ?", (c,)).fetchone()[0] for c in CIRCUITS]
    newest = max((t for t in newest if t is not None), default=None)
    if newest is None:
        return 40.0
    since = int(newest) - cost.LOOK_BACK_S
    row = conn.execute(
        "SELECT AVG(out_temp) FROM cycle "
        "WHERE mode = 'heat' AND COALESCE(aux, 0) = 0 AND end_ts IS NOT NULL AND end_ts > ? AND out_temp IS NOT NULL",
        (since,),
    ).fetchone()
    if row and row[0] is not None and math.isfinite(float(row[0])):
        return float(row[0])
    running = [r for r in cost._running(conn, "heat") if r[1] > since]
    if running:
        w_row = conn.execute(
            "WITH run(a, b) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)) "
            "SELECT AVG(w.temp) FROM run "
            "JOIN weather AS w ON w.resolution = '1h' AND w.ts >= MAX(run.a, ?) - 3600 AND w.ts <= run.b + 3600 "
            "WHERE w.temp IS NOT NULL",
            (json.dumps(running), since),
        ).fetchone()
        if w_row and w_row[0] is not None and math.isfinite(float(w_row[0])):
            return float(w_row[0])
    return 40.0


def _heating_days_mean_temp(conn: sqlite3.Connection) -> float:
    """Runtime-weighted mean outdoor temp across recent heating days (fallback 40.0 F)."""
    rows = conn.execute(
        "SELECT data_json FROM day WHERE excluded_reason IS NULL ORDER BY date DESC LIMIT 120"
    ).fetchall()
    w_sum, wt_sum = 0.0, 0.0
    for r in rows:
        try:
            d = json.loads(r[0] or "{}")
        except ValueError:
            continue
        mins = d.get("runtime_heat_min")
        out_m = d.get("out_mean")
        if (
            isinstance(mins, (int, float)) and isinstance(out_m, (int, float))
            and math.isfinite(mins) and math.isfinite(out_m) and mins > 30.0
        ):
            w_sum += float(mins)
            wt_sum += float(mins) * float(out_m)
    return (wt_sum / w_sum) if w_sum > 0 else 40.0


def _day_label(day, today) -> str:
    delta = (day - today).days
    if delta == 0:
        return "Today"
    if delta == 1:
        return "Tomorrow"
    return day.strftime("%a")


def forecast_7d(conn: sqlite3.Connection, now, tz_name: str = DEFAULT_TZ) -> dict:
    """Predict daily runtime, estimated heating cost, and cold-snap risk for the next 7 local days."""
    tz = ZoneInfo(tz_name or DEFAULT_TZ)
    now_ts = as_utc_ts(now)
    today = now_ts.tz_convert(tz).date()
    start_utc, _ = local_day_bounds(today, tz)
    _, end_utc = local_day_bounds(today + timedelta(days=6), tz)

    wx = load_weather(conn, start_utc, end_utc + timedelta(hours=1), "1h")
    if wx.empty or "temp" not in wx.columns:
        return {"ok": False, "days": [], "total_heat_h": None, "total_cost": None, "cost_basis": None,
                "cold_limit_f": None, "cold_limit_kind": None}

    wx_local = wx.copy()
    # Weather timestamps mark the END of [H-1h, H); shift by -1s so midnight belongs to the day that just ended.
    wx_local["_local_date"] = (pd.DatetimeIndex(wx_local.index) - pd.Timedelta(seconds=1)).tz_convert(tz).date

    rows: list[dict] = []
    for offset in range(7):
        d = today + timedelta(days=offset)
        g = wx_local[wx_local["_local_date"] == d]
        temps = g["temp"].dropna()
        min_hours = 4 if offset == 0 else 12
        if len(temps) < min_hours:
            continue
        wind_s = g["wind"].dropna() if "wind" in g.columns else pd.Series(dtype="float64")
        ghi_s = g["ghi"].dropna() if "ghi" in g.columns else pd.Series(dtype="float64")
        ws_s = g["wall_s"].dropna() if "wall_s" in g.columns else pd.Series(dtype="float64")
        rh_s = g["rh"].dropna() if "rh" in g.columns else pd.Series(dtype="float64")
        day_scale = 24.0 / len(temps) if len(temps) < 24 else 1.0
        rows.append({
            "date": d.isoformat(),
            "label": _day_label(d, today),
            "hours": int(len(temps)),
            "low_f": round(float(temps.min()), 1),
            "high_f": round(float(temps.max()), 1),
            "out_mean": float(temps.mean()),
            "wind_mean": float(wind_s.mean()) if len(wind_s) else float("nan"),
            "sun_kwh": (float(ghi_s.sum()) / 1000.0) * day_scale if len(ghi_s) else float("nan"),
            "wall_s_kwh": (float(ws_s.sum()) / 1000.0) * day_scale if len(ws_s) else float("nan"),
            "out_rh_mean": float(rh_s.mean()) if len(rh_s) else float("nan"),
        })

    if not rows:
        return {"ok": False, "days": [], "total_heat_h": None, "total_cost": None, "cost_basis": None,
                "cold_limit_f": None, "cold_limit_kind": None}

    cp_heat = engine.latest(conn, "cp_heat")
    tb = float(cp_heat.values.get("balance_point") or 58.0) if (cp_heat is not None and cp_heat.ok) else 58.0
    est_mins: list[float | None] = [None] * len(rows)
    if cp_heat is not None and cp_heat.ok:
        df = pd.DataFrame(rows)
        df.index = pd.DatetimeIndex(pd.to_datetime(df["date"]), name="date")
        # If the model uses wind/sun and a forecast day lacks them, fill with the model's reference so it still predicts
        d_meta = cp_heat.details or {}
        if "wind_mean" in df.columns and df["wind_mean"].isna().any():
            df["wind_mean"] = df["wind_mean"].fillna(float(d_meta.get("wind_ref") or 5.0))
        sun_col = d_meta.get("sun_col") or "sun_kwh"
        if sun_col in df.columns and df[sun_col].isna().any():
            df[sun_col] = df[sun_col].fillna(float(d_meta.get("sun_ref") or 0.0))
        try:
            preds = changepoint.predict(cp_heat, df)
            for i, val in enumerate(preds.tolist()):
                if rows[i]["out_mean"] >= tb:
                    est_mins[i] = 0.0
                elif val is not None and math.isfinite(val):
                    est_mins[i] = float(min(1440.0, max(0.0, val)))
        except Exception:
            log.debug("forecast_7d changepoint prediction failed", exc_info=True)

    cold_info = coldlimit.now_summary(conn, now_ts, tz.key)
    lim = cold_info.get("limit") if isinstance(cold_info, dict) else None
    limit_f = float(lim["limit_f"]) if lim and lim.get("limit_f") is not None else None
    limit_kind = lim.get("limit_kind") if lim else None
    eff_limit_f = min(tb - 10.0, limit_f) if limit_f is not None else min(tb - 10.0, 25.0)

    rate = cost.per_running_hour(conn, today)
    draw_info = cost.power_draw(conn) if rate is not None else None
    rated_shape = expected._ratings(conn) if rate is not None else None
    ref_shape_w = 0.0
    if rated_shape is not None and draw_info is not None:
        shape_kind = rated_shape.get("kind") or "variable"
        src_txt = (draw_info.get("source") or "").lower()
        if "certified rating" in src_txt:
            # cost._rated() evaluates the curve at 32 F as 0.5 * (low + full) for variable-speed, full otherwise.
            at32 = expected.at(rated_shape["points"], 32.0)
            ref_shape_w = 0.5 * (at32[0] + at32[1]) if shape_kind == "variable" else at32[1]
        elif "measured" in src_txt:
            ref_temp_f = _measured_mean_heat_temp(conn)
            ref_shape_w = expected.weighted_draw_w(
                rated_shape["points"], ref_temp_f, kind=shape_kind, tb=tb, cold_limit_f=eff_limit_f
            )
        else:
            ref_temp_f = _heating_days_mean_temp(conn)
            ref_shape_w = expected.weighted_draw_w(
                rated_shape["points"], ref_temp_f, kind=shape_kind, tb=tb, cold_limit_f=eff_limit_f
            )

    days_out: list[dict] = []
    total_min = 0.0
    total_cost = 0.0
    has_est = False
    has_cost = False
    for r, mins in zip(rows, est_mins):
        heat_h = round(mins / 60.0, 1) if mins is not None else None
        day_cost = None
        if mins is not None and rate is not None:
            per_hr = rate["per_hour"]
            if ref_shape_w > 0 and rated_shape is not None:
                w_t = expected.weighted_draw_w(
                    rated_shape["points"],
                    float(r["out_mean"]),
                    kind=rated_shape.get("kind") or "variable",
                    tb=tb,
                    cold_limit_f=eff_limit_f,
                )
                per_hr = rate["kw"] * (w_t / ref_shape_w) * rate["price"]
            day_cost = round((mins / 60.0) * per_hr, 2)
        if mins is not None:
            total_min += mins
            has_est = True
        if day_cost is not None:
            total_cost += day_cost
            has_cost = True
        if limit_f is not None and r["low_f"] <= limit_f:
            if limit_kind == "continuous_run":
                risk, risk_label = "caution", "Steady run"
            else:
                risk, risk_label = "problem", "Below limit"
        elif limit_f is not None and r["low_f"] <= limit_f + 5.0:
            risk, risk_label = "caution", "Near steady" if limit_kind == "continuous_run" else "Near limit"
        else:
            risk, risk_label = "ok", None
        days_out.append({
            "date": r["date"],
            "label": r["label"],
            "low_f": r["low_f"],
            "high_f": r["high_f"],
            "mean_f": round(r["out_mean"], 1),
            "heat_h": heat_h,
            "est_cost": day_cost,
            "risk": risk,
            "risk_label": risk_label,
        })

    return {
        "ok": True,
        "days": days_out,
        "total_heat_h": round(total_min / 60.0, 1) if has_est else None,
        "total_cost": round(total_cost, 2) if has_cost else None,
        "cost_basis": {
            "per_hour": round(rate["per_hour"], 3),
            "kw": round(rate["kw"], 2),
            "price": round(rate["price"], 5),
            "rough": bool(rate["rough"]),
        } if rate is not None else None,
        "cold_limit_f": round(limit_f, 1) if limit_f is not None else None,
        "cold_limit_kind": limit_kind,
    }


def preheat_advisor(
    conn: sqlite3.Connection,
    now,
    tz_name: str = DEFAULT_TZ,
    forecast: dict | None = None,
) -> dict | None:
    """Physics-based pre-heat and setback recommendation for the next 24–48 hours."""
    fc = forecast if forecast is not None else forecast_7d(conn, now, tz_name)
    days = fc.get("days") or []
    if not days:
        return None

    near = days[:2]
    coldest = min(near, key=lambda d: float(d["low_f"]))
    low_f = float(coldest["low_f"])
    high_f = float(coldest["high_f"])
    swing_f = max(0.0, high_f - low_f)

    # Do not show heating pre-heat advice in warm summer weather
    if low_f >= 60.0:
        return None

    limit_f = fc.get("cold_limit_f")
    limit_kind = fc.get("cold_limit_kind")
    later_cold = [
        d for d in days[2:]
        if limit_f is not None and float(d["low_f"]) <= limit_f
    ]
    later_note_plain = ""
    later_note_tech = ""
    if later_cold:
        coldest_later = min(later_cold, key=lambda d: float(d["low_f"]))
        kind_desc = "steady continuous run" if limit_kind == "continuous_run" else "below your cold limit"
        later_note_plain = (
            f" Heads up: {coldest_later['label']} dips to {float(coldest_later['low_f']):.0f} °F ({kind_desc})."
        )
        later_note_tech = (
            f" Later in 7d window: {coldest_later['label']} T_min = {float(coldest_later['low_f']):.1f} °F ({limit_kind or 'limit'})."
        )
    rc = engine.latest(conn, "rc_heat")
    tau_h: float | None = None
    if rc is not None and rc.ok and rc.grade != "insufficient" and not (rc.details or {}).get("physics_warning"):
        tv = rc.values.get("tau_h")
        if tv is not None and math.isfinite(tv) and tv > 0:
            tau_h = round(float(tv), 1)

    when_word = "tonight" if coldest["label"] == "Today" else "tomorrow night"
    tau_note_plain = (
        f" Your house holds heat for about {tau_h:.0f} hours (thermal coast time), so warmth banked in the afternoon lasts well into the night."
        if tau_h is not None and tau_h >= 5.0 else ""
    )
    tau_note_tech = (
        f" RC thermal time constant τ = {tau_h:.1f} h."
        if tau_h is not None else " Thermal time constant τ will tighten this recommendation once the 2R2C model unlocks."
    )

    if limit_f is not None and low_f <= limit_f + 2.0:
        severe = low_f <= limit_f
        if tau_h is not None and tau_h < 5.0:
            return {
                "level": "hold_steady",
                "status": "problem" if severe else "caution",
                "headline": f"Hold steady — skip overnight setback before {when_word}'s {low_f:.0f} °F freeze",
                "plain": (
                    f"Outside temperatures drop to {low_f:.0f} °F ({'below' if severe else 'right near'} your heat pump's "
                    f"{limit_f:.0f} °F comfort limit). Because your home has a short thermal coast time ({tau_h:.1f} h), "
                    f"afternoon pre-heating would fade before dawn — instead, hold your comfort setpoint steady and skip overnight setbacks."
                ),
                "tech": (
                    f"Forecast T_min = {low_f:.1f} °F vs. cold limit {limit_f:.1f} °F (diurnal ΔT = {swing_f:.1f} °F from {high_f:.1f} °F). "
                    f"Low thermal mass (τ = {tau_h:.1f} h < 5.0 h) cannot bank afternoon heat into pre-dawn hours; hold setpoint steady without setback."
                ),
                "tau_h": tau_h,
                "target_low_f": low_f,
                "target_high_f": high_f,
                "swing_f": round(swing_f, 1),
            }
        return {
            "level": "preheat",
            "status": "problem" if severe else "caution",
            "headline": f"Pre-heat 2 °F this afternoon before {when_word}'s {low_f:.0f} °F freeze",
            "plain": (
                f"Outside temperatures drop to {low_f:.0f} °F ({'below' if severe else 'right near'} your heat pump's "
                f"{limit_f:.0f} °F comfort limit). Bump the thermostat up 1–2 °F during the warmer {high_f:.0f} °F afternoon "
                f"when the heat pump runs most efficiently, and skip any overnight setback so it doesn't have to fight a morning recovery."
                + tau_note_plain
            ),
            "tech": (
                f"Forecast T_min = {low_f:.1f} °F vs. cold limit {limit_f:.1f} °F (diurnal ΔT = {swing_f:.1f} °F from {high_f:.1f} °F). "
                f"Pre-heating shifts load from low-COP overnight hours into higher-COP afternoon ambient and avoids dawn recovery near capacity saturation."
                + tau_note_tech
            ),
            "tau_h": tau_h,
            "target_low_f": low_f,
            "target_high_f": high_f,
            "swing_f": round(swing_f, 1),
        }

    # Check each day's own diurnal swing (rather than crossing Today's high with Tomorrow's low)
    freezing_days = [d for d in near if float(d["low_f"]) <= 32.0]
    if freezing_days:
        best_swing_day = max(freezing_days, key=lambda d: float(d["high_f"]) - float(d["low_f"]))
        s_low = float(best_swing_day["low_f"])
        s_high = float(best_swing_day["high_f"])
        s_swing = max(0.0, s_high - s_low)
        if s_swing >= 18.0:
            s_when = "tonight" if best_swing_day["label"] == "Today" else "tomorrow night"
            return {
                "level": "hold_steady",
                "status": "caution",
                "headline": f"Hold steady {s_when} — skip deep setbacks",
                "plain": (
                    f"A big {s_swing:.0f} °F temperature drop (from {s_high:.0f} °F down to {s_low:.0f} °F) is coming. "
                    f"Letting the house cool overnight forces the heat pump to work hardest at dawn when outdoor air is coldest and least efficient — "
                    f"keeping a steady temperature (or a light 1 °F setback) saves energy."
                    + tau_note_plain
                ),
                "tech": (
                    f"Large diurnal swing ΔT = {s_swing:.1f} °F ({s_high:.1f} → {s_low:.1f} °F). Deep night setback concentrates recovery into minimum-COP "
                    f"pre-dawn hours and raises inverter draw."
                    + tau_note_tech
                ),
                "tau_h": tau_h,
                "target_low_f": s_low,
                "target_high_f": s_high,
                "swing_f": round(s_swing, 1),
            }

    margin = f" ({low_f - limit_f:+.0f} °F above your {limit_f:.0f} °F {'steady-run threshold' if limit_kind == 'continuous_run' else 'limit'})" if limit_f is not None else ""
    return {
        "level": "normal",
        "status": "ok",
        "headline": "Normal schedule — mild weather over the next 48 h" if later_cold else "Normal schedule — mild weather ahead",
        "plain": (
            f"Lows over the next 48 h stay around {low_f:.0f} °F{margin}. Your heat pump has plenty of headroom, "
            f"so your normal schedule or a modest 1–2 °F overnight setback works well."
            + later_note_plain
        ),
        "tech": (
            f"Next 48 h T_min = {low_f:.1f} °F, T_max = {high_f:.1f} °F (ΔT = {swing_f:.1f} °F)"
            + (f", margin {low_f - limit_f:+.1f} °F above T_limit = {limit_f:.1f} °F." if limit_f is not None else ".")
            + later_note_tech
            + tau_note_tech
        ),
        "tau_h": tau_h,
        "target_low_f": low_f,
        "target_high_f": high_f,
        "swing_f": round(swing_f, 1),
    }
