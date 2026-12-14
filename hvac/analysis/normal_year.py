"""Normal-year rating (spec 6.4): how many hours the heat pump runs in a typical year.

The fitted change-point models (``cp_heat`` / ``cp_cool``) are evaluated on the stored typical
meteorological year (``load_typical_year``, 8760 UTC rows stamped 2001). The year is cut into *local*
days (`tz` setting) with the same daily columns ``build_days`` makes (``out_mean``, ``wind_mean``,
``sun_kwh``, ``snow_depth_mean``); the first partial local day (the hours of 1 January UTC that still
belong to 31 December local) is joined to the last one, so the year has exactly 365 days of 24 hours
(23/25-hour DST days keep their real length). The setpoint is held at the median of the window the
model was fitted on (``details["setpoint_ref"]``).

Season rule: the heating model is applied on days whose mean outdoor temperature is below its balance
point, the cooling model on days above its own; days in between need no equipment and contribute
nothing. Each day's prediction is clipped to 0..1440 minutes (a negative intercept never subtracts, and no
day runs more than 24 hours).

Extrapolation. A change-point model is a straight line fitted over the temperatures its window saw; the
typical year can be much colder (a November-December fit applied to January). Heat-pump runtime grows
faster than linearly in the cold, so the line then underestimates. ``details["heating"]["extrapolated_share"]``
is the share of the typical year's heating degree-days (relative to the balance point) on days more than
``EXTRAPOLATION_MARGIN_F`` colder than the coldest fitted day; above ``GRADE_DOWN_SHARE`` the grade drops one
step, above ``REFUSE_SHARE`` the rating is refused. Cooling is treated the same way on hot days (above the
refusal share the cooling hours are left out with the reason). Results stored before the fitted range was
kept carry no share.
``heating_hours`` / ``cooling_hours`` are the sums over the year in hours, ``full_capacity_share`` is
``heating_hours / 8760``: the share of the year the equipment would run if it ran flat out.

Intervals come from the bootstrap draws the change-point fits keep (``details["bootstrap_params"]``:
every draw's coefficients including the balance point, season rule applied per draw).
``heating_hours_rc`` is the independent physical estimate: the stored thermal model (``rc_heat``)
simulated through the typical year under a thermostat at the window's median heating setpoint for
each hour of the day; it has no interval.

Early change-point estimates (5-20 days, ``details["early"]``) are not rated: a whole year extrapolated from a few days of
a provisional fit would be a number nobody should act on. An early heating baseline is a refusal that says so; an early
cooling baseline leaves the cooling hours out with ``details["cooling_note"]``.

Refusals are human-readable and never raise: no typical year (run ``python -m hvac weather normals``),
no usable heating model, or a typical year without the weather inputs the model needs.
"""
from __future__ import annotations

import json
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hvac.analysis import changepoint, rc_model as rc
from hvac.analysis.stats import AnalysisResult, interval
from hvac.weather.typical_year import load_typical_year

if TYPE_CHECKING:  # pragma: no cover
    from hvac.analysis.engine import EngineInput

log = logging.getLogger(__name__)

KIND = "normal_year"
HOURS_PER_YEAR = 8760.0
MINUTES_PER_DAY = 1440.0
MAX_FILLED_SHARE = 0.10   # share of in-season days that may lack a weather input (filled with the season mean)
EXTRAPOLATION_MARGIN_F = 5.0
GRADE_DOWN_SHARE = 0.10   # share of degree-days outside the fitted range that costs one grade step
REFUSE_SHARE = 0.30       # ... and that refuses the rating
MIN_DRAW_SHARE = 0.8      # an interval needs at least this share of the change-point fit's bootstrap draws
_GRADE_STEPS = ("A", "B", "C", "insufficient")
_HOURLY_STEPS = 12        # 5-minute steps per hour


# ---------------------------------------------------------------------------------- the typical year as days
def typical_days(typical: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Daily frame of the typical year with the weather columns of ``build_days`` (naive local dates in 2001,
    365 rows). Hours that fall on the previous local year's last day are counted with 31 December."""
    local = typical.index.tz_convert(tz)
    dates = local.tz_localize(None).normalize()
    dates = dates.where(dates.year >= 2001, pd.Timestamp("2001-12-31"))
    g = lambda col: typical[col].groupby(dates) if col in typical.columns else None  # noqa: E731

    def agg(col: str, how: str, scale: float = 1.0) -> pd.Series:
        grouped = g(col)
        if grouped is None:
            return pd.Series(np.nan, index=sorted(set(dates)), dtype="float64")
        return (grouped.sum(min_count=1) if how == "sum" else grouped.mean()) * scale

    out = pd.DataFrame({
        "out_mean": agg("temp", "mean"), "wind_mean": agg("wind", "mean"),
        "sun_kwh": agg("ghi", "sum", 1 / 1000), "snow_depth_mean": agg("snow_depth", "mean"),
    })
    out.index.name = "date"
    return out


# ---------------------------------------------------------------------------------- change-point evaluation
def _usable_model(result: AnalysisResult | None) -> bool:
    return result is not None and result.ok and "balance_point" in result.values and not _is_early(result)


def _is_early(result: AnalysisResult | None) -> bool:
    return result is not None and result.ok and bool((result.details or {}).get("early"))


def _early_note(result: AnalysisResult, what: str) -> str:
    return (f"the {what} baseline is only an early estimate from {result.n} usable days; a normal-year rating is given once "
            f"the full model has its {changepoint.MIN_DAYS} days")


def _season_minutes(days: pd.DataFrame, values: dict, details: dict, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(predicted minutes per day clipped at 0, in-season mask) for one coefficient set."""
    model = AnalysisResult(kind=kind, ok=True, values=values, details=details)
    frame = days.assign(setpoint_mean=float(details.get("setpoint_ref") or 0.0))
    pred = changepoint.predict(model, frame).to_numpy(dtype="float64")
    out = days["out_mean"].to_numpy(dtype="float64")
    tb = float(values["balance_point"])
    season = out < tb if kind == "cp_heat" else out > tb
    return pred, season


def _total_hours(days: pd.DataFrame, values: dict, details: dict, kind: str) -> tuple[float, int, int]:
    """(hours per year, in-season days, in-season days with a missing input filled with the season mean)."""
    pred, season = _season_minutes(days, values, details, kind)
    good = season & np.isfinite(pred)
    missing = int((season & ~np.isfinite(pred)).sum())
    if not good.any():
        return 0.0, int(season.sum()), missing
    clipped = np.clip(pred[good], 0.0, MINUTES_PER_DAY)
    minutes = clipped.sum() + missing * clipped.mean()
    return float(minutes / 60.0), int(season.sum()), missing


def _draws(result: AnalysisResult) -> list[dict[str, float]]:
    rows, names = result.details.get("bootstrap_params"), result.details.get("bootstrap_param_names")
    if not rows or not names:
        return []
    return [dict(zip(names, map(float, r))) for r in rows if len(r) == len(names) and all(math.isfinite(x) for x in r)]


def _extrapolated_share(days: pd.DataFrame, result: AnalysisResult, kind: str) -> float | None:
    """Share of the typical year's degree-days (relative to the balance point) on days more than
    ``EXTRAPOLATION_MARGIN_F`` beyond the fitted temperature range; None when the fit did not keep its range."""
    edge = result.details.get("out_min" if kind == "cp_heat" else "out_max")
    if edge is None or not math.isfinite(float(edge)):
        return None
    out = days["out_mean"].to_numpy(dtype="float64")
    tb = float(result.values["balance_point"])
    if kind == "cp_heat":
        dd, beyond = np.maximum(0.0, tb - out), out < float(edge) - EXTRAPOLATION_MARGIN_F
    else:
        dd, beyond = np.maximum(0.0, out - tb), out > float(edge) + EXTRAPOLATION_MARGIN_F
    dd = np.nan_to_num(dd)
    total = float(dd.sum())
    return float(dd[beyond].sum() / total) if total > 0 else 0.0


def _model_hours(days: pd.DataFrame, result: AnalysisResult, kind: str) -> tuple[float, tuple[float, float] | None, dict]:
    hours, season_days, filled = _total_hours(days, result.values, result.details, kind)
    info = {"season_days": season_days, "filled_days": filled, "extrapolated_share": _extrapolated_share(days, result, kind),
            "fitted_out_min": result.details.get("out_min"), "fitted_out_max": result.details.get("out_max")}
    draws = _draws(result)
    band = None
    expected = int(result.details.get("bootstrap_n") or changepoint.BOOT_N)
    info["bootstrap_draws"] = len(draws)
    info["bootstrap_n"] = expected
    if draws and len(draws) >= MIN_DRAW_SHARE * expected:
        hs = [_total_hours(days, d, result.details, kind)[0] for d in draws]
        try:
            band = interval(hs, changepoint.CI_LEVEL)
        except ValueError:
            band = None
    elif draws:
        info["interval_note"] = f"only {len(draws)} of {expected} bootstrap draws of the baseline were usable, so no interval is given"
    return hours, band, info


# ---------------------------------------------------------------------------------- physical (RC) estimate
def _stored_rc_heat(inp: EngineInput) -> AnalysisResult | None:
    """The newest stored ``rc_heat`` result whose window ended no later than this window."""
    from hvac.analysis import engine  # local: engine imports this module's registration lazily

    for _start, end, result in reversed(engine.history(inp.conn, "rc_heat")):
        if not pd.isna(end) and end <= pd.Timestamp(inp.end).tz_convert("UTC") and result.ok:
            return result
    return None


def _hourly_setpoints(hours: pd.DataFrame, tz: str) -> np.ndarray | None:
    """Median heating setpoint of each local hour of the day over the window (gaps filled with the overall median)."""
    if hours is None or len(hours) == 0 or "heat_sp" not in hours.columns:
        return None
    sp = pd.to_numeric(hours["heat_sp"], errors="coerce")
    sp = sp[sp.notna()]
    if sp.empty:
        return None
    by_hour = sp.groupby(sp.index.tz_convert(tz).hour).median().reindex(range(24))
    return by_hour.fillna(float(sp.median())).to_numpy(dtype="float64")


def _five_minute(typical: pd.DataFrame) -> dict[str, np.ndarray] | None:
    """Typical-year inputs on the 5-minute grid, as ``rc_model.build_inputs`` makes them: temperature and wind
    are the mean over the interval (linear between the hourly rows), radiation is the value of the hourly row that
    ends after the interval, unknown radiation/wind count as none. None when the temperature is unusable."""
    n = len(typical)
    temp = typical["temp"].to_numpy(dtype="float64") if "temp" in typical.columns else np.full(n, np.nan)
    if np.isfinite(temp).sum() < n * 0.9:
        return None
    hour = np.arange(n, dtype="float64")
    steps = (np.arange(n * _HOURLY_STEPS) + 0.5) / _HOURLY_STEPS  # interval midpoints in hours
    ok = np.isfinite(temp)
    to = np.interp(steps, hour[ok], temp[ok])
    wind_h = np.nan_to_num(typical["wind"].to_numpy(dtype="float64") if "wind" in typical.columns else np.zeros(n))
    wind = np.interp(steps, hour, wind_h)
    ahead = np.minimum(-(-(np.arange(n * _HOURLY_STEPS) + 1) // _HOURLY_STEPS), n - 1)
    cols = [f"wall_{w}" for w in rc.WALLS] + ["ghi"]
    sun = np.column_stack([
        np.nan_to_num(typical[c].to_numpy(dtype="float64") if c in typical.columns else np.zeros(n))[ahead] for c in cols
    ])
    return {"to": to, "wind": wind, "sun": sun}


def _rc_hours(inp: EngineInput, typical: pd.DataFrame, tz: str) -> tuple[float | None, str | None]:
    """(hours, None) from the thermal model, or (None, why not)."""
    stored = _stored_rc_heat(inp)
    if stored is None:
        return None, "the heating thermal model (rc_heat) has not been fitted yet"
    fit = rc.fit_from_result(stored, "heat")
    if fit is None:
        return None, "the stored thermal model has no usable parameters"
    by_hour = _hourly_setpoints(inp.hours, tz)
    if by_hour is None:
        return None, "no heating setpoint is known in this window"
    x = _five_minute(typical)
    if x is None:
        return None, "the typical year has no usable temperatures"
    index = pd.date_range(typical.index[0], periods=len(typical) * _HOURLY_STEPS, freq="5min")
    setpoint = by_hour[index.tz_convert(tz).hour.to_numpy()]
    period = rc._period_of(index, tz)
    sim = rc.simulate(fit, x["to"], x["wind"], x["sun"], period, setpoint, (float(setpoint[0]), float(setpoint[0])), "heat", index=index)
    return float(sim.runtime_min_per_hour.sum() / 60.0), None


# ---------------------------------------------------------------------------------- the rating
def rate(
    heat: AnalysisResult,
    cool: AnalysisResult | None,
    typical: pd.DataFrame,
    tz: str,
    heating_hours_rc: float | None = None,
    rc_note: str | None = None,
) -> AnalysisResult:
    """Normal-year rating from fitted ``cp_heat`` (and optionally ``cp_cool``) results; see the module note."""
    if _is_early(heat):
        return AnalysisResult.refuse(KIND, f"the normal-year rating needs a full heating baseline: {_early_note(heat, 'heating')}", n=heat.n)
    if not _usable_model(heat):
        why = (heat.refusal if heat is not None and not heat.ok else None) or "the heating baseline has not been fitted"
        return AnalysisResult.refuse(KIND, f"the normal-year rating needs a fitted heating baseline first: {why}", n=getattr(heat, "n", 0))
    if len(typical) == 0:
        return AnalysisResult.refuse(KIND, "there is no typical weather year yet; run `python -m hvac weather normals` to build it")
    days = typical_days(typical, tz)
    if days["out_mean"].notna().sum() < 0.9 * len(days):
        return AnalysisResult.refuse(KIND, "the stored typical year has too few temperatures; run `python -m hvac weather normals` again")

    hours, band, info = _model_hours(days, heat, "cp_heat")
    if info["season_days"] and info["filled_days"] > MAX_FILLED_SHARE * info["season_days"]:
        return AnalysisResult.refuse(
            KIND, f"the typical year lacks wind, sun or snow values on {info['filled_days']} of its {info['season_days']} heating days, which the heating model needs",
            n=heat.n)
    share = info["extrapolated_share"]
    if share is not None and share > REFUSE_SHARE:
        return AnalysisResult.refuse(
            KIND, f"{100 * share:.0f}% of a typical year's heating degree-days fall on days more than {EXTRAPOLATION_MARGIN_F:.0f} F colder than "
                  f"the coldest day the heating baseline was fitted on ({float(heat.details['out_min']):.0f} F daily mean); the rating would be "
                  "mostly an extrapolation. It will be given once the baseline window includes colder weather", n=heat.n)
    grade = heat.grade
    if share is not None and share > GRADE_DOWN_SHARE and grade in _GRADE_STEPS:
        grade = _GRADE_STEPS[min(_GRADE_STEPS.index(grade) + 1, len(_GRADE_STEPS) - 1)]
    values: dict[str, float | None] = {
        "heating_hours": hours, "cooling_hours": None, "full_capacity_share": hours / HOURS_PER_YEAR, "heating_hours_rc": heating_hours_rc,
        "heating_extrapolated_share": share,
    }
    intervals: dict[str, tuple[float, float]] = {}
    if band is not None:
        intervals["heating_hours"] = band
        intervals["full_capacity_share"] = (band[0] / HOURS_PER_YEAR, band[1] / HOURS_PER_YEAR)
    details: dict = {
        "typical_days": int(len(days)), "heating": info, "heating_balance_point": heat.values["balance_point"],
        "setpoint_basis": "median setpoint of the window the baseline was fitted on",
        "season_rule": "heating model on days below its balance point, cooling model on days above its own; each day's prediction clipped at 0",
        "heating_first_day": heat.details.get("first_day"), "heating_last_day": heat.details.get("last_day"),
        "days_over_24h": int((_season_minutes(days, heat.values, heat.details, "cp_heat")[0] > MINUTES_PER_DAY).sum()),
    }
    if rc_note:
        details["rc_note"] = rc_note
    if share is not None and share > GRADE_DOWN_SHARE:
        details["extrapolation_note"] = (f"{100 * share:.0f}% of the typical year's heating degree-days are on days colder than the baseline window saw; "
                                         "the straight-line baseline likely underestimates those days, so the grade is one step lower")
    if _usable_model(cool):
        c_hours, c_band, c_info = _model_hours(days, cool, "cp_cool")
        details["cooling"] = c_info
        c_share = c_info["extrapolated_share"]
        if c_share is not None and c_share > REFUSE_SHARE:
            details["cooling_note"] = (f"{100 * c_share:.0f}% of the typical year's cooling degree-days fall on days hotter than the cooling "
                                       "baseline was fitted on, so no cooling hours are given")
        else:
            values["cooling_hours"] = c_hours
            if c_band is not None:
                intervals["cooling_hours"] = c_band
    else:
        details["cooling_note"] = (_early_note(cool, "cooling") if _is_early(cool) else None) or \
            (cool.refusal if cool is not None and not cool.ok else None) or "the cooling baseline has not been fitted"
    return AnalysisResult(
        kind=KIND, ok=True, n=heat.n, grade=grade, values=values, intervals=intervals,
        metrics={}, details=json.loads(json.dumps(details)),
    )


def normal_year(inp: EngineInput) -> AnalysisResult:
    """Engine analysis (kind ``normal_year``): fit the heating and cooling baselines on the window, rate them on
    the stored typical year and, when a thermal model exists, simulate it through the same year."""
    tz = inp.settings.get("tz") or "America/New_York"
    typical = load_typical_year(inp.conn)
    if len(typical) == 0:
        return AnalysisResult.refuse(KIND, "there is no typical weather year yet; run `python -m hvac weather normals` to build it")
    heat = changepoint.fit_heating(inp.days)
    if not heat.ok:
        return AnalysisResult.refuse(KIND, f"the normal-year rating needs a fitted heating baseline first: {heat.refusal}", n=heat.n)
    cool = changepoint.fit_cooling(inp.days)
    try:
        rc_hours, note = _rc_hours(inp, typical, tz)
    except Exception:  # the physical estimate is a bonus: never lose the rating over it
        log.exception("normal-year thermal-model simulation failed")
        rc_hours, note = None, "the thermal-model simulation failed unexpectedly; see the log"
    return rate(heat, cool, typical, tz, rc_hours, note)
