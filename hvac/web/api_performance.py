"""House performance page: the baseline results (change-point models and whatever joins them later).

``GET /api/performance`` returns the latest stored result per analysis kind as a card (values with
intervals and a grade, or the human-readable reason the analysis refused), the daily points and fit
lines for the runtime-vs-outdoor-temperature scatter, and a monthly trend per kind.

Kinds are shown only once they are registered with the engine, so the page grows as later tasks add
analyses (``rc_heat``, ``cp_heat_night``, ``normal_year``). Months are local months (`tz` setting).

The thermal-model cards (``rc_heat`` / ``rc_cool``) also carry an ``rc`` block: UA, infiltration and internal
gains in BTU/h when the fit was anchored to the rated capacities, else relative to the air's heat capacity
together with the reason absolute values are unavailable; the delivered-heat curve ``q0 + q1 (To - 32)`` with a
band; the chosen structure. ``model_overlay`` supplies the timeline's "model prediction" series.
Read-only: nothing here touches the thermostat or the network.
"""
from __future__ import annotations

import math
import sqlite3

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request

from hvac.analysis import engine, equipment
from hvac.analysis import rc_model as rc
from hvac.analysis.frames import load_days, secs
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.weather.store import load_weather
from hvac.analysis import cooling
from hvac.web.app import db_session, epoch_ms, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()

SCATTER_DAYS = 90
COOLING_DAYS = 3 * 366   # three summers to compare
MAX_FIELDS = 4
FIT_LINE_POINTS = 40
_ORDER = ("cp_heat", "cp_cool", "cp_5p", "rc_heat", "rc_cool", "cp_heat_night", "cp_cool_night", "normal_year")

# kind -> (card title, [(value key, label, unit, digits)]); the first field is also the trend value.
_SPEC: dict[str, tuple[str, list[tuple[str, str, str, int]]]] = {
    "cp_heat": ("Heating baseline", [
        ("heat_loss_index", "Heat-loss index", "min per °F-day", 1),
        ("balance_point", "Balance point", "°F", 1),
        ("wind_coef", "Wind effect", "min per mph·°F-day/24", 2),
        ("sun_coef", "Sun effect", "min per kWh/m²", 1),
    ]),
    "cp_cool": ("Cooling baseline", [
        ("heat_gain_index", "Heat-gain index", "min per °F-day", 1),
        ("balance_point", "Balance point", "°F", 1),
        ("wind_coef", "Wind effect", "min per mph·°F-day/24", 2),
        ("sun_coef", "Sun effect", "min per kWh/m²", 1),
        ("humidity_coef", "Humidity effect", "min per g/kg of moisture in the outside air", 1),
    ]),
    "cp_5p": ("Whole-year baseline", [
        ("heat_slope", "Heating slope", "min per °F-day", 1),
        ("heating_balance_point", "Heating balance point", "°F", 1),
        ("cool_slope", "Cooling slope", "min per °F-day", 1),
        ("cooling_balance_point", "Cooling balance point", "°F", 1),
    ]),
    "normal_year": ("Normal year", [
        ("heating_hours", "Heating run time in a typical year", "hours", 0),
        ("cooling_hours", "Cooling run time in a typical year", "hours", 0),
        ("runtime_share", "Share of the year running", "of 8760 h", 3),
        ("heating_hours_rc", "Heating run time, thermal model", "hours", 0),
        ("cooling_hours_rc", "Cooling run time, thermal model", "hours", 0),
    ]),
}
_TITLES = {
    "rc_heat": "Thermal model (heating)", "rc_cool": "Thermal model (cooling)",
    "cp_heat_night": "Night-time heating baseline", "cp_cool_night": "Night-time cooling baseline",
    "air_exchange": "Air leakage from humidity", "moisture_summer": "Summer moisture", "solar": "Sun through the windows",
    "sun_pairs": "Sunny and overcast days compared (heating)", "sun_pairs_cool": "Sunny and overcast days compared (cooling)",
    "setback_measured": "Turning the heat down, measured", "setback_simulated": "Turning the heat down, thermal model",
    "setback_measured_cool": "Turning the cooling up, measured", "setback_simulated_cool": "Turning the cooling up, thermal model",
    "expected": "Expected daily run time", "equipment": "Heat pump condition",
    "cold_limit_emp": "Cold limit, measured", "cold_limit_phys": "Cold limit, thermal model",
    "hot_limit_emp": "Hot limit, measured", "hot_limit_phys": "Hot limit, thermal model",
    "power": "Power monitor",
}
# plain names for the values of the analyses that have no card of their own above
_LABELS = {
    "heat_loss_index": "Heat-loss index", "heat_gain_index": "Heat-gain index", "balance_point": "Balance point",
    "b0_per_hour": "Run time that does not depend on the weather", "limit_f": "Outdoor limit", "intercept": "Line at 0 °F",
    "slope_per_f": "Change in running share per °F", "n_hours": "Hours used", "cool_short_cycles_per_day": "Short cooling runs a day",
    "short_cycles_per_day": "Short heating runs a day", "cool_long_mild_runs": "Long cooling runs in mild weather",
    "long_mild_runs": "Long heating runs in mild weather", "defrost_cycles": "Possible defrosts (low confidence)",
    "defrost_share_pct": "Share of run time possibly defrosting", "cycles_per_hour": "Heat cycles per run-hour",
    "share_under_10min": "Share of cycles under 10 min", "runtime_share": "Share of the year running",
    "continuous_run_f": "Continuous-run temperature", "cannot_hold_f": "Cannot-hold limit",
    "alarms_recent": "Recent warnings", "train_days": "Days learned from", "band_lo_min": "Usual range, low",
    "band_hi_min": "Usual range, high", "flagged_days": "Unusual days", "indoor_w": "Indoor moisture",
    "outdoor_w": "Outdoor moisture", "w_difference": "Indoor minus outdoor moisture", "indoor_rh_mean": "Indoor humidity",
    "sun_coef": "Sun effect", "sun_coef_heat": "Sun effect on heating", "sun_coef_cool": "Sun effect on cooling",
    "runtime_diff_min": "Difference in run time a day", "clear_runtime_min": "Run time on sunny days",
    "cloudy_runtime_min": "Run time on overcast days", "sun_diff_kwh": "Difference in sunshine",
}
_TERM_COL = {"wind": "wind_mean", "sun": "sun_kwh", "snow": "snow_depth_mean", "setpoint": "setpoint_mean"}
_SNOW_DEPTH_M = 0.01  # same threshold the model uses for "snow on the ground"


def _kinds() -> list[str]:
    known = [k for k in _ORDER if k in engine.ANALYSES]
    return known + sorted(k for k in engine.ANALYSES if k not in _ORDER and k != "power")  # power has its own page


def _fields(kind: str, result: AnalysisResult | None) -> list[dict]:
    """The headline numbers of a card: a fixed list for the built-in kinds; otherwise the first few
    values the result has."""
    if kind in _RC_KINDS:
        specs = [("tau_h", "Time constant", "hours", 1)]  # the rest is in the card's ``rc`` block
    elif kind in _SPEC:
        specs = _SPEC[kind][1]
    else:
        keys = [k for k, v in (result.values if result is not None and result.ok else {}).items() if v is not None]
        specs = [(k, _LABELS.get(k, k.replace("_", " ")), "", 2) for k in keys[:MAX_FIELDS]]
    return [{"key": k, "label": label, "unit": unit, "digits": digits} for k, label, unit, digits in specs]


def title(kind: str) -> str:
    """An analysis's name in plain words (used here and on the Health page)."""
    return _SPEC[kind][0] if kind in _SPEC else _TITLES.get(kind, kind.replace("_", " "))


# ---- thermal model (rc_heat / rc_cool) --------------------------------------------------------------------
_RC_KINDS = ("rc_heat", "rc_cool")
_STRUCTURE_LABELS = {
    "1R1C": "one lumped air mass",
    "2R2C": "air plus a heavy mass (walls, furniture)",
    "2R2C_wind": "air plus a heavy mass, with wind-driven air leakage",
}
_PERIODS = ("night", "morning", "day", "evening")
_CURVE_TO_F = np.linspace(0.0, 60.0, 25)
MODEL_MAX_DAYS = 45  # the timeline's model prediction is only drawn for windows up to this long


def _absolute_reason(why: str | None) -> str:
    """Short, plain reason the absolute values are unavailable (the full sentence goes in ``reason_detail``)."""
    low = (why or "").lower()
    if "only anchored for heating" in low:
        return "absolute values are only available for heating"
    if "rated" in low and "settings" in low:
        return "enter rated capacities in Settings"
    if "continuous" in low and "run" in low:
        return "need continuous runs below 25 °F"
    if "not positive" in low:
        return "the fitted heat output is not positive during cold runs"
    return (why or "absolute values are not available yet").strip()


def _bounds(result: AnalysisResult, key: str, scale: float = 1.0) -> dict:
    lo, hi = result.intervals.get(key, (None, None))
    return {"lo": None if lo is None else _clean(lo * scale), "hi": None if hi is None else _clean(hi * scale)}


def _item(result: AnalysisResult, key: str, scale: float, label: str, unit: str, digits: int) -> dict | None:
    v = result.values.get(key)
    if v is None:
        return None
    return {"label": label, "value": _clean(v * scale), "unit": unit, "digits": digits} | _bounds(result, key, scale)


def _delivered_curve(result: AnalysisResult, scale: float, unit: str) -> dict | None:
    """q0 + q1 (To - 32) over 0-60 F. The band is the 90% interval of the line at each To, combining the intervals of
    q0 (the output at 32 F) and q1 (its slope); they are fitted about 32 F, where they are nearly uncorrelated,
    so they are combined as independent."""
    v = result.values
    q0, q1 = v.get("q0"), v.get("q1")
    if q0 is None or q1 is None:
        return None
    h0 = _half_width(result, "q0")
    h1 = _half_width(result, "q1")
    d = _CURVE_TO_F - 32.0
    q = (q0 + q1 * d) * scale
    band = None if h0 is None or h1 is None else np.hypot(h0, h1 * d) * scale
    pts = [[float(t), _clean(a), None if band is None else _clean(a - b), None if band is None else _clean(a + b)]
           for t, a, b in zip(_CURVE_TO_F, q, band if band is not None else q)]
    return {"unit": unit, "points": pts, "has_band": band is not None}


def _half_width(result: AnalysisResult, key: str) -> float | None:
    iv = result.intervals.get(key)
    if iv is None or iv[0] is None or iv[1] is None:
        return None
    return (iv[1] - iv[0]) / 2.0


def _rc_block(result: AnalysisResult | None) -> dict | None:
    """What the thermal-model card shows beyond time constant: None until the model has been fitted."""
    if result is None or not result.ok:
        return None
    d = result.details or {}
    structure = d.get("structure")
    absolute = "ca_btu_per_f" in result.values
    if absolute:
        ua = _item(result, "ua_btuh_per_f", 1.0, "Heat loss (UA)", "BTU/h per °F", 0)
        inf = _item(result, "ua_inf_btuh_per_f_mph", 1.0, "Wind-driven air leakage", "BTU/h per °F per mph", 1)
        gains = [g for p in _PERIODS if (g := _item(result, f"gain_btuh_{p}", 1.0, p, "BTU/h", 0))]
        scale, unit = result.values["ca_btu_per_f"], "BTU/h"
        reason = detail = None
    else:
        ua = _item(result, "k_ua", 1.0, "Heat loss (UA), relative", "per hour (UA / heat capacity of the air)", 3)
        inf = _item(result, "k_inf", 1.0, "Wind-driven air leakage, relative", "per hour per mph", 4)
        gains = [g for p in _PERIODS if (g := _item(result, f"g_{p}", 1.0, p, "°F per hour", 2))]
        scale, unit = 1.0, "°F per hour (relative)"
        detail = d.get("absolute") if isinstance(d.get("absolute"), str) else None
        reason = _absolute_reason(detail)
    if inf is not None and not result.values.get("k_inf"):
        inf = None  # this structure has no wind term
    return {
        "structure": {"id": structure, "label": _STRUCTURE_LABELS.get(structure, str(structure)), "grade": result.grade},
        "absolute": absolute, "reason": reason, "reason_detail": detail,
        "ua": ua, "infiltration": inf, "gains": gains,
        "delivered": _delivered_curve(result, scale, unit),
    }


# ---- timeline overlay: the model's one-step prediction ----------------------------------------------------
def _onto(grid_index: pd.DatetimeIndex, x_index: pd.DatetimeIndex, pred: np.ndarray) -> np.ndarray:
    """Linear interpolation of the 5-minute prediction onto the timeline grid; unknown stays unknown (no bridging)."""
    out = np.full(len(grid_index), np.nan)
    if len(pred) == 0 or len(grid_index) == 0:
        return out
    pos = (secs(grid_index) - secs(x_index)[0]) / rc.STEP.total_seconds()
    i = np.floor(pos + 1e-9).astype(int)
    frac = np.clip(pos - i, 0.0, 1.0)
    ok = (i >= 0) & (i < len(pred))
    v0 = np.full(len(grid_index), np.nan)
    v1 = np.full(len(grid_index), np.nan)
    v0[ok] = pred[i[ok]]
    v1[ok] = pred[np.minimum(i[ok] + 1, len(pred) - 1)]
    exact = ok & (frac < 1e-6)
    out[exact] = v0[exact]
    both = ok & ~exact & np.isfinite(v0) & np.isfinite(v1)
    out[both] = v0[both] + frac[both] * (v1[both] - v0[both])
    return out


def model_overlay(conn, samples, gaps, grid_index, t0, t1, tz, now) -> tuple[dict, list | None]:
    """(info, values): the stored thermal model's 1-step Kalman prediction of the indoor reading on the timeline
    grid (null where the model has no prediction: gaps, the first point after one, a mode it was not fitted for)."""
    fits: list[tuple[str, rc.RCFit]] = []
    for kind in _RC_KINDS:
        result = engine.latest(conn, kind)
        fit_ = rc.fit_from_result(result, kind[3:]) if result is not None and result.ok else None
        if fit_ is not None:
            fits.append((kind[3:], fit_))
    if not fits:
        why = render_result(engine.latest(conn, "rc_heat"))["message"] or "not enough data yet: the thermal model has not been fitted"
        return {"ok": False, "message": why}, None
    days = (t1 - t0) / pd.Timedelta(days=1)
    if days > MODEL_MAX_DAYS:
        return {"ok": False, "message": f"the model prediction is drawn for windows of up to {MODEL_MAX_DAYS} days; this one is {days:.0f} days"}, None
    wx = load_weather(conn, t0 - pd.Timedelta(hours=2), t1 + pd.Timedelta(hours=2), "5min")
    combined = np.full(len(grid_index), np.nan)
    for mode, fit_ in fits:
        x = rc.build_inputs(samples, wx, t0, t1, tz, mode, gaps=gaps, known_until=samples.attrs.get("known_until"))
        if len(x) == 0:
            continue
        mapped = _onto(grid_index, x.index, rc.predict_one_step(fit_, x))
        combined = np.where(np.isfinite(combined), combined, mapped)
    values = [None if not math.isfinite(v) else round(float(v), 2) for v in combined]
    first = fits[0][1]
    return {
        "ok": True, "message": None, "modes": [m for m, _ in fits], "structure": first.structure,
        "points": sum(v is not None for v in values),
        "note": "each point is the model's forecast of the reading from the previous five minutes of data",
    }, values


# ---- scatter ---------------------------------------------------------------------------------------
def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _scatter_days(days: pd.DataFrame) -> list[dict]:
    rows = []
    for stamp, rec in days.iterrows():
        out = rec.get("out_mean")
        if out is None or pd.isna(out):
            continue
        reason = rec.get("excluded_reason")
        rows.append({
            "date": pd.Timestamp(stamp).date().isoformat(), "out_mean": float(out),
            "runtime_heat_min": _clean(rec.get("runtime_heat_min")), "runtime_cool_min": _clean(rec.get("runtime_cool_min")),
            "season": rec.get("season") if isinstance(rec.get("season"), str) else None,
            "excluded": reason if isinstance(reason, str) and reason else None,
        })
    return rows


def _fit_line(kind: str, result: AnalysisResult | None, days: pd.DataFrame) -> dict | None:
    """The fitted model drawn over the days it was fitted to: the other terms (wind, sun, snow,
    setpoint) are held at those days' averages, so the line passes through the middle of the cloud."""
    if result is None or not result.ok or kind not in ("cp_heat", "cp_cool"):
        return None
    heat = kind == "cp_heat"
    season = "heating" if heat else "cooling"
    df = days[(days["season"] == season) & days["excluded_reason"].isna()] if {"season", "excluded_reason"} <= set(days.columns) else days.iloc[0:0]
    out = _col(df, "out_mean").dropna()
    v = result.values
    tb, b0, slope = v.get("balance_point"), v.get("b0"), v.get("heat_loss_index" if heat else "heat_gain_index")
    model_form = (result.details or {}).get("model_form")
    if len(out) < 2 or None in (b0, slope) or out.max() <= out.min():
        return None
    if tb is None and model_form != "2P":
        return None
    xs = np.linspace(float(out.min()), float(out.max()), FIT_LINE_POINTS)
    if tb is None:
        tb_eff = float((result.details or {}).get("balance_point_prior") or (60.0 if heat else 65.0))
        dd = (tb_eff - xs) if heat else (xs - tb_eff)
    else:
        dd = np.maximum(0.0, (tb - xs) if heat else (xs - tb))
    ys = b0 + slope * dd
    terms = result.details.get("terms") or []
    mean = lambda c: float(_col(df, c).mean())  # noqa: E731
    if "wind" in terms and v.get("wind_coef") is not None:
        m_wind = mean("wind_mean")
        if math.isfinite(m_wind):
            ys = ys + v["wind_coef"] * (m_wind - float(result.details.get("wind_ref", 0.0))) * dd / 24.0
    if "sun" in terms and v.get("sun_coef") is not None:
        sun_col = str(result.details.get("sun_col") or "sun_kwh")
        sun_ref = float(result.details.get("sun_ref", 0.0))
        m_sun = mean(sun_col)
        if math.isfinite(m_sun):
            ys = ys + v["sun_coef"] * (m_sun - sun_ref)
    if "snow" in terms and v.get("snow_coef") is not None:
        snow = _col(df, "snow_depth_mean").dropna()
        ys = ys + v["snow_coef"] * (float((snow > _SNOW_DEPTH_M).mean()) if len(snow) else 0.0)
    if "setpoint" in terms and v.get("setpoint_coef") is not None:
        m_sp = mean("setpoint_mean")
        if math.isfinite(m_sp):
            ys = ys + v["setpoint_coef"] * (m_sp - float(result.details.get("setpoint_ref", 0.0)))
    if "humidity" in terms and v.get("humidity_coef") is not None:
        m_w = mean("out_w")
        if math.isfinite(m_w):
            ys = ys + v["humidity_coef"] * (m_w - float(result.details.get("humidity_ref", 0.0)))
    points = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(xs, ys) if math.isfinite(y)]
    return {"kind": kind, "season": season, "label": title(kind), "points": points}


# ---- trends ----------------------------------------------------------------------------------------
# The trend to watch for an insulation change is the thermal model's UA: sun and wind enter it physically. The
# change-point indexes absorb the season's sun into the slope (a sunny March looks like a better house), so their
# trends carry that warning. (Final review D I6.)
_SEASON_NOTE = "not corrected for the season's sun; compare the same months year to year"
_TREND_SPEC: dict[str, tuple[str, str, str, str, bool]] = {
    "rc_heat": ("k_ua", "Heat loss through the shell (UA, relative)", "per hour",
                "From the thermal model, which accounts for sun and wind physically: the trend to watch for an "
                "insulation or air-sealing change.", True),
    "rc_cool": ("k_ua", "Heat gain through the shell (UA, relative)", "per hour",
                "From the cooling thermal model, which accounts for sun physically.", False),
}


def _trend_info(kind: str, fields: list[dict]) -> dict | None:
    if kind in _TREND_SPEC:
        key, label, unit, note, headline = _TREND_SPEC[kind]
        return {"key": key, "label": label, "unit": unit, "note": note, "headline": headline}
    if not fields:
        return None
    f = fields[0]
    note = f"Change-point baseline, {_SEASON_NOTE}." if kind.startswith("cp_") else None
    return {"key": f["key"], "label": f["label"], "unit": f["unit"], "note": note, "headline": False}


def _trend(conn: sqlite3.Connection, kind: str, key: str, tz) -> list[dict]:
    """One point per local month: the last fitted window that ended in that month, from the rolling windows plus the
    newest trailing one (``equipment.trend_history``: the overlapping nightly trailing windows are left out)."""
    by_month: dict[str, dict] = {}
    for _start, end, result in equipment.trend_history(conn, kind):
        value = result.values.get(key) if result.ok else None
        if pd.isna(end) or value is None:
            continue
        lo, hi = result.intervals.get(key, (None, None))
        by_month[end.tz_convert(tz).strftime("%Y-%m")] = {  # history is oldest first, so the newest of a month wins
            "window_end": epoch_ms(end), "date": end.tz_convert(tz).date().isoformat(),
            "value": _clean(value), "lo": _clean(lo), "hi": _clean(hi), "grade": result.grade,
        }
    return list(by_month.values())


def _model_warnings(kind: str, result: AnalysisResult | None) -> list[str]:
    """Plain-language cautions for fitted models (physically odd signs, wide bands, extrapolated balance points)."""
    if result is None or not result.ok or (result.details or {}).get("rolling"):
        return []
    out: list[str] = []
    v = result.values
    iv = result.intervals
    det = result.details or {}
    if kind in ("cp_heat", "cp_cool"):
        heat = kind == "cp_heat"
        sp = v.get("setpoint_coef")
        if sp is not None and math.isfinite(sp) and ((heat and sp < 0) or (not heat and sp > 0)):
            word = "heating" if heat else "cooling"
            dir_word = "less" if heat else "more"
            out.append(
                f"The setpoint adjustment has an unexpected sign ({sp:+.1f} min/°F): "
                f"raising the {word} setpoint currently predicts {dir_word} runtime. "
                "This usually reflects a short window or setpoint changes lining up with weather."
            )
        sun_iv = iv.get("sun_coef")
        if (sun_iv is not None and len(sun_iv) == 2
                and all(isinstance(x, (int, float)) and math.isfinite(x) for x in sun_iv)
                and sun_iv[0] < 0 < sun_iv[1]):
            out.append(
                f"The sun effect's 90% range still crosses zero ({sun_iv[0]:.0f} to {sun_iv[1]:.0f} min per kWh/m²), "
                "so more sunny and cloudy days are needed to pin it down."
            )
    if kind in ("cp_heat", "cp_cool", "cp_heat_night", "cp_cool_night") and det.get("balance_point_observed") is False:
        tb = v.get("balance_point")
        if det.get("model_form") == "2P" or tb is None:
            out.append("No balance-point bend was seen in this temperature range yet, so the model uses a straight-line (2P) fit until milder days arrive.")
        elif math.isfinite(tb):
            out.append(f"The fitted balance point ({tb:.1f} °F) is outside the temperatures seen in this window.")
    return out


def _day_night_note(by_kind: dict[str, AnalysisResult], heat: bool = True) -> dict | None:
    """Compare daytime and nighttime change-point baselines when both are available."""
    day_k, night_k = ("cp_heat", "cp_heat_night") if heat else ("cp_cool", "cp_cool_night")
    idx_k = "heat_loss_index" if heat else "heat_gain_index"
    day_r, night_r = by_kind.get(day_k), by_kind.get(night_k)
    if not (day_r and day_r.ok and night_r and night_r.ok):
        return None
    d_val, n_val = day_r.values.get(idx_k), night_r.values.get(idx_k)
    d_tb, n_tb = day_r.values.get("balance_point"), night_r.values.get("balance_point")
    if not (d_val and n_val and math.isfinite(d_val) and math.isfinite(n_val) and d_val > 0 and n_val > 0):
        return None
    ratio = max(d_val, n_val) / min(d_val, n_val)
    wide = ratio >= 1.25
    label = "heat-loss" if heat else "heat-gain"
    season = "heating" if heat else "cooling"
    text = (
        f"Day vs. night {season} baseline: the daily model puts the {label} index at {d_val:.1f} min/°F-day"
        + (f" (balance point {d_tb:.1f} °F)" if d_tb is not None and math.isfinite(d_tb) else "")
        + f", while the night-only model puts it at {n_val:.1f} min/°F-day"
        + (f" (balance point {n_tb:.1f} °F)" if n_tb is not None and math.isfinite(n_tb) else "")
        + ". The daily model adjusts for wind, sun, and setpoint; the night-only model drops those terms and excludes daytime solar gains"
        + (" — a wide gap like this is common on a short window and should narrow as more mild and cold days arrive." if wide else ", so the two agree closely.")
    )
    return {"season": season, "wide": wide, "day_value": _clean(d_val), "night_value": _clean(n_val), "text": text}


# ---- the endpoint -------------------------------------------------------------------------------------
def build_performance(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    tz = get_tz(conn)
    days = load_days(conn, now - pd.Timedelta(days=SCATTER_DAYS), now)
    cards, trends, trend_info, fit_lines = [], {}, {}, []
    by_kind: dict[str, AnalysisResult] = {}
    for kind in _kinds():
        result = engine.latest(conn, kind)
        by_kind[kind] = result
        fields = _fields(kind, result)
        card = {"kind": kind, "title": title(kind), "fields": fields, "result": render_result(result),
                "warnings": _model_warnings(kind, result)}
        if kind in _RC_KINDS:
            card["rc"] = _rc_block(result)
        cards.append(card)
        info = _trend_info(kind, fields)
        trend_info[kind] = info
        trends[kind] = _trend(conn, kind, info["key"], tz) if info else []
        line = _fit_line(kind, result, days)
        if line is not None:
            fit_lines.append(line)
    per_gkg = cooling.humidity_cost([r for _start, _end, r in engine.history(conn, "cp_cool")])
    summers = cooling.monthly(load_days(conn, now - pd.Timedelta(days=COOLING_DAYS), now), per_gkg)
    day_night_notes = [n for n in (_day_night_note(by_kind, True), _day_night_note(by_kind, False)) if n is not None]
    return {"tz": tz.key, "cards": cards, "cooling": summers, "scatter": {"days": _scatter_days(days), "fit_lines": fit_lines}, "trends": trends,
            "trend_info": trend_info, "day_night_notes": day_night_notes}


@router.get("/api/performance")
def api_performance(request: Request):
    with db_session(request) as conn:
        return build_performance(conn, now_utc(request))


@router.get("/performance", include_in_schema=False, name="page_performance")
def page_performance(request: Request):
    return render_page(request, "performance.html", "House performance")


register_router(router, ("/performance", "Performance"))
