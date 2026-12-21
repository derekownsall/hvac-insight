"""7-day heating cost & cold-snap forecast strip and pre-heat / setback physics advisor.

Pure analysis over already-stored forecast weather, fitted change-point / RC models, cold limit,
and cost-per-running-hour. Makes no network calls and writes nothing to the database.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac import cost
from hvac.analysis import changepoint, coldlimit, engine
from hvac.analysis.frames import as_utc_ts, local_day_bounds
from hvac.weather.store import load_weather

DEFAULT_TZ = "America/New_York"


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

    wx = load_weather(conn, start_utc, end_utc, "1h")
    if wx.empty or "temp" not in wx.columns:
        return {"ok": False, "days": [], "total_heat_h": None, "total_cost": None, "cost_basis": None,
                "cold_limit_f": None, "cold_limit_kind": None}

    wx_local = wx.copy()
    wx_local["_local_date"] = pd.DatetimeIndex(wx_local.index).tz_convert(tz).date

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
        rows.append({
            "date": d.isoformat(),
            "label": _day_label(d, today),
            "hours": int(len(temps)),
            "low_f": round(float(temps.min()), 1),
            "high_f": round(float(temps.max()), 1),
            "out_mean": float(temps.mean()),
            "wind_mean": float(wind_s.mean()) if len(wind_s) else float("nan"),
            "sun_kwh": float(ghi_s.sum()) / 1000.0 if len(ghi_s) else float("nan"),
            "wall_s_kwh": float(ws_s.sum()) / 1000.0 if len(ws_s) else float("nan"),
            "out_rh_mean": float(rh_s.mean()) if len(rh_s) else float("nan"),
        })

    if not rows:
        return {"ok": False, "days": [], "total_heat_h": None, "total_cost": None, "cost_basis": None,
                "cold_limit_f": None, "cold_limit_kind": None}

    cp_heat = engine.latest(conn, "cp_heat")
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
                if val is not None and math.isfinite(val):
                    est_mins[i] = float(min(1440.0, max(0.0, val)))
        except Exception:
            pass

    rate = cost.per_running_hour(conn, today)
    cold_info = coldlimit.now_summary(conn, now_ts, tz.key)
    lim = cold_info.get("limit") if isinstance(cold_info, dict) else None
    limit_f = float(lim["limit_f"]) if lim and lim.get("limit_f") is not None else None
    limit_kind = lim.get("limit_kind") if lim else None

    days_out: list[dict] = []
    total_min = 0.0
    total_cost = 0.0
    has_est = False
    has_cost = False
    for r, mins in zip(rows, est_mins):
        heat_h = round(mins / 60.0, 1) if mins is not None else None
        day_cost = round((mins / 60.0) * rate["per_hour"], 2) if (mins is not None and rate is not None) else None
        if mins is not None:
            total_min += mins
            has_est = True
        if day_cost is not None:
            total_cost += day_cost
            has_cost = True
        if limit_f is not None and r["low_f"] <= limit_f:
            risk = "problem"
        elif limit_f is not None and r["low_f"] <= limit_f + 5.0:
            risk = "caution"
        else:
            risk = "ok"
        days_out.append({
            "date": r["date"],
            "label": r["label"],
            "low_f": r["low_f"],
            "high_f": r["high_f"],
            "mean_f": round(r["out_mean"], 1),
            "heat_h": heat_h,
            "est_cost": day_cost,
            "risk": risk,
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
    coldest = min(near, key=lambda d: d["low_f"])
    warmest = max(near, key=lambda d: d["high_f"])
    low_f = float(coldest["low_f"])
    high_f = float(warmest["high_f"])
    swing_f = max(0.0, high_f - low_f)

    # Do not show heating pre-heat advice in warm summer weather
    if low_f >= 60.0:
        return None

    limit_f = fc.get("cold_limit_f")
    rc = engine.latest(conn, "rc_heat")
    tau_h: float | None = None
    if rc is not None and rc.ok:
        tv = rc.values.get("tau_h")
        if tv is not None and math.isfinite(tv) and tv > 0:
            tau_h = round(float(tv), 1)

    when_word = "tonight" if coldest["label"] == "Today" else "tomorrow night"
    tau_note_plain = (
        f" Your house holds heat for about {tau_h:.0f} hours (thermal coast time), so warmth banked in the afternoon lasts well into the night."
        if tau_h is not None else ""
    )
    tau_note_tech = (
        f" RC thermal time constant τ = {tau_h:.1f} h."
        if tau_h is not None else " Thermal time constant τ will tighten this recommendation once the 2R2C model unlocks."
    )

    if limit_f is not None and low_f <= limit_f + 2.0:
        severe = low_f <= limit_f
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

    if low_f <= 32.0 and swing_f >= 18.0:
        return {
            "level": "hold_steady",
            "status": "caution",
            "headline": f"Hold steady {when_word} — skip deep setbacks",
            "plain": (
                f"A big {swing_f:.0f} °F temperature drop (from {high_f:.0f} °F down to {low_f:.0f} °F) is coming. "
                f"Letting the house cool overnight forces the heat pump to work hardest at dawn when outdoor air is coldest and least efficient — "
                f"keeping a steady temperature (or a light 1 °F setback) saves energy."
                + tau_note_plain
            ),
            "tech": (
                f"Large diurnal swing ΔT = {swing_f:.1f} °F ({high_f:.1f} → {low_f:.1f} °F). Deep night setback concentrates recovery into minimum-COP "
                f"pre-dawn hours and raises inverter draw."
                + tau_note_tech
            ),
            "tau_h": tau_h,
            "target_low_f": low_f,
            "target_high_f": high_f,
            "swing_f": round(swing_f, 1),
        }

    margin = f" ({low_f - limit_f:+.0f} °F above your {limit_f:.0f} °F limit)" if limit_f is not None else ""
    return {
        "level": "normal",
        "status": "ok",
        "headline": "Normal schedule — mild weather ahead",
        "plain": (
            f"Upcoming lows stay around {low_f:.0f} °F{margin}. Your heat pump has plenty of headroom, "
            f"so your normal schedule or a modest 1–2 °F overnight setback works well."
        ),
        "tech": (
            f"Forecast T_min = {low_f:.1f} °F, T_max = {high_f:.1f} °F (ΔT = {swing_f:.1f} °F)"
            + (f", margin {low_f - limit_f:+.1f} °F above T_limit = {limit_f:.1f} °F." if limit_f is not None else ".")
            + tau_note_tech
        ),
        "tau_h": tau_h,
        "target_low_f": low_f,
        "target_high_f": high_f,
        "swing_f": round(swing_f, 1),
    }
