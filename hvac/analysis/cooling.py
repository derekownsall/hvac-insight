"""Month by month, how well the house cools: plain figures from the daily summaries, so they need no fitted model
and can be set against the same month a year earlier.

Muggy months are harder on an air conditioner, which has to dry the air as well as cool it. Each row says how muggy the
month was (the outdoor dew point of its mean moisture) and, when a cooling baseline has shown what moisture costs this
house (``humidity_cost``), a second minutes-per-degree-day with every day brought to the same ``REFERENCE_DEW_F``.
"""
from __future__ import annotations

import pandas as pd

from hvac.analysis.humidity import dew_point_of_moisture, moisture_gkg
from hvac.analysis.stats import AnalysisResult

REFERENCE_DEW_F = 60.0   # the adjusted figure reads as if the outdoor dew point had been this every day
REFERENCE_GKG = float(moisture_gkg(REFERENCE_DEW_F, 100.0))
MIN_MOISTURE_SHARE = 0.8  # ... of a month's days must have an outdoor moisture figure for it to be adjusted
BASE_F = 65.0          # fixed base for cooling degree-days, so that one summer can be compared with the next
MIN_DEGREE_DAYS = 20   # below this a month is too mild for minutes per degree-day to mean anything


def humidity_cost(results: list[AnalysisResult]) -> float | None:
    """Minutes of cooling a day per g/kg of outdoor moisture, from the newest full cooling baseline (``results`` oldest
    first) whose 90% range for it is wholly above zero; None when none has shown it."""
    for result in reversed(results):
        if not result.ok or result.details.get("early"):
            continue
        coef, iv = result.values.get("humidity_coef"), result.intervals.get("humidity_coef")
        if coef is not None and coef > 0 and iv is not None and iv[0] is not None and iv[0] > 0:
            return float(coef)
    return None


def monthly(days: pd.DataFrame, per_gkg: float | None = None) -> list[dict]:
    """One row per month in which the heat pump cooled, oldest first. Days left out of the fits are left out here.
    ``per_gkg`` (``humidity_cost``) gives the humidity-adjusted figure."""
    if days.empty or not {"season", "runtime_cool_min", "out_mean"} <= set(days.columns):
        return []
    usable = days[(days["season"] == "cooling") & days["excluded_reason"].isna()]
    usable = usable[usable["runtime_cool_min"].notna() & usable["out_mean"].notna()]

    def mean(frame: pd.DataFrame, name: str) -> float | None:
        values = pd.to_numeric(frame[name], errors="coerce").dropna() if name in frame.columns else pd.Series(dtype="float64")
        return float(values.mean()) if len(values) else None

    rows = []
    for month, group in usable.groupby(usable.index.strftime("%Y-%m")):
        run = group["runtime_cool_min"].astype("float64")
        ran = group[run > 0]
        if ran.empty:
            continue
        degree_days = float((group["out_mean"].astype("float64") - BASE_F).clip(lower=0).sum())
        indoor, setpoint = mean(ran, "indoor_mean"), mean(ran, "setpoint_mean")
        hot = mean(group, "out_max") is not None
        hottest = group.loc[pd.to_numeric(group["out_max"], errors="coerce").idxmax()] if hot else None
        moisture = pd.to_numeric(group["out_w"], errors="coerce") if "out_w" in group.columns else pd.Series(dtype="float64")
        known = moisture.dropna()
        wet = len(known) >= MIN_MOISTURE_SHARE * len(group)
        adjusted = None
        if per_gkg is not None and wet and degree_days >= MIN_DEGREE_DAYS:
            # the days without a moisture figure are taken as typical of the month
            minutes = float(run.sum()) - per_gkg * (float(known.mean()) - REFERENCE_GKG) * len(group)
            adjusted = round(minutes / degree_days, 1) if minutes > 0 else None
        rows.append({
            "muggy_dew_point_f": round(dew_point_of_moisture(float(known.mean())), 1) if wet else None,
            "adjusted_min_per_degree_day": adjusted,
            "month": month, "days": int(len(group)), "hours": round(float(run.sum()) / 60, 1),
            "min_per_degree_day": round(float(run.sum()) / degree_days, 1) if degree_days >= MIN_DEGREE_DAYS else None,
            "above_setting_f": None if indoor is None or setpoint is None else round(indoor - setpoint, 1),
            "humidity": mean(ran, "indoor_rh_mean"),
            "hottest_f": None if hottest is None else float(hottest["out_max"]),
            "hottest_day_hours": None if hottest is None else round(float(hottest["runtime_cool_min"]) / 60, 1),
        })
    return rows
