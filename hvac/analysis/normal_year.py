"""Normal-year rating (spec 6.4): how many hours the heat pump runs in a typical year.

The fitted change-point models (``cp_heat`` / ``cp_cool``) are evaluated on the stored typical
meteorological year (``load_typical_year``, 8760 UTC rows stamped 2001). The year is cut into *local*
days (`tz` setting) with the same daily columns ``build_days`` makes (``out_mean``, ``wind_mean``,
``sun_kwh``, ``snow_depth_mean``, ``out_w``); the first partial local day (the hours of 1 January UTC that still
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
``heating_hours`` / ``cooling_hours`` are the sums over the year in hours, ``runtime_share`` (also stored as
``full_capacity_share`` for backwards compatibility) is ``heating_hours / 8760``: the share of the year the
equipment runs (for a variable-speed inverter, this is runtime share, not full-load hours).

Intervals come from the bootstrap draws the change-point fits keep (``details["bootstrap_params"]``:
every draw's coefficients including the balance point, season rule applied per draw).
``heating_hours_rc`` and ``cooling_hours_rc`` are the independent physical estimates: the stored thermal model (``rc_heat``
/ ``rc_cool``) simulated through the typical year under a thermostat at the window's median setpoint of that mode for
each hour of the day (cooling with the typical year's outdoor moisture); they have no interval.

Early change-point estimates (5-20 days, ``details["early"]``) are not rated: a whole year extrapolated from a few days of
a provisional fit would be a number nobody should act on. An early heating baseline is a refusal that says so; an early
cooling baseline leaves the cooling hours out with ``details["cooling_note"]``.

Each half stands on its own: when the heating hours cannot be given (no usable heating baseline, as in a home with
only summer data so far) but the cooling hours can, the rating is ``ok`` with the heating values ``None`` and the
reason in ``details["heating_note"]``; ``n`` and the grade are then the cooling baseline's.

Refusals are human-readable and never raise: no typical year (run ``python -m hvac weather normals``),
neither baseline usable, or a typical year without the weather inputs the models need. When nothing can be rated the
reason given is the heating one.
"""
from __future__ import annotations

import json
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hvac.analysis import changepoint, rc_model as rc
from hvac.analysis.humidity import moisture_gkg
from hvac.analysis.stats import AnalysisResult, bootstrap_interval, interval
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
def _outdoor_moisture(typical: pd.DataFrame) -> np.ndarray:
    """g/kg for each row of the typical year; NaN without temperature or humidity."""
    def col(name: str) -> np.ndarray:
        return typical[name].to_numpy(dtype="float64") if name in typical.columns else np.full(len(typical), np.nan)

    return moisture_gkg(col("temp"), col("rh"), col("pressure"))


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
    for w in "nesw":
        out[f"wall_{w}_kwh"] = agg(f"wall_{w}", "sum", 1 / 1000)
    out["out_w"] = pd.Series(_outdoor_moisture(typical), index=typical.index).groupby(dates).mean()
    out.index.name = "date"
    if "temp" in typical.columns and len(typical):
        t_series = pd.to_numeric(typical["temp"], errors="coerce")
        by_day = {d: s.dropna().to_numpy(dtype="float64") for d, s in t_series.groupby(dates)}
        out.attrs["hourly_temps"] = [by_day.get(d, np.empty(0, dtype="float64")) for d in out.index]
    return out


# ---------------------------------------------------------------------------------- change-point evaluation
def _usable_model(result: AnalysisResult | None) -> bool:
    if result is None or not result.ok or _is_early(result):
        return False
    return "balance_point" in result.values or (result.details or {}).get("model_form") == "2P"


def _effective_tb(values: dict, details: dict, kind: str) -> float:
    tb = values.get("balance_point")
    if tb is not None and math.isfinite(float(tb)):
        return float(tb)
    prior = (details or {}).get("balance_point_prior")
    if prior is not None and math.isfinite(float(prior)):
        return float(prior)
    return float(changepoint.EARLY_PRIOR_TB.get(kind, 60.0 if kind == "cp_heat" else 65.0))


def _cap_covariates(days: pd.DataFrame, details: dict) -> pd.DataFrame:
    """Cap all fitted covariates (sun, wind, humidity, etc.) to their fitted ``[min, max]`` range (H2/M2)."""
    cov_ranges = (details or {}).get("cov_ranges") or {}
    if not cov_ranges:
        return days
    capped = days.copy()
    for col, bounds in cov_ranges.items():
        if col in capped.columns and isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo, hi = float(bounds[0]), float(bounds[1])
            capped[col] = pd.to_numeric(capped[col], errors="coerce").clip(lower=lo, upper=hi)
    return capped


def _covariate_extrapolation(days: pd.DataFrame, result: AnalysisResult, kind: str) -> dict[str, float]:
    """Per-covariate share of in-season days whose typical-year value falls outside the fitted ``[min, max]``."""
    cov_ranges = (result.details or {}).get("cov_ranges") or {}
    if not cov_ranges:
        return {}
    out = days["out_mean"].to_numpy(dtype="float64")
    tb = _effective_tb(result.values, result.details or {}, kind)
    season = (out < tb) if kind == "cp_heat" else (out > tb)
    n_season = int(season.sum())
    if n_season == 0:
        return {}
    shares: dict[str, float] = {}
    for col, bounds in cov_ranges.items():
        if col not in days.columns or not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        vals = pd.to_numeric(days[col], errors="coerce").to_numpy(dtype="float64")[season]
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        outside = finite & ((vals < lo) | (vals > hi))
        shares[col] = float(outside.sum() / finite.sum())
    return shares


def _is_early(result: AnalysisResult | None) -> bool:
    return result is not None and result.ok and bool((result.details or {}).get("early"))


def _early_note(result: AnalysisResult, what: str) -> str:
    return (f"the {what} baseline is only an early estimate from {result.n} usable days; a normal-year rating is given once "
            f"the full model has its {changepoint.MIN_DAYS} days")


def _season_minutes(days: pd.DataFrame, values: dict, details: dict, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(predicted minutes per day clipped at 0, in-season mask) for one coefficient set.
    Uses hourly degree-hours from ``days.attrs['hourly_temps']`` when available for Jensen-safe parity."""
    model = AnalysisResult(kind=kind, ok=True, values=values, details=details)
    frame = _cap_covariates(days.assign(setpoint_mean=float(details.get("setpoint_ref") or 0.0)), details)
    pred = changepoint.predict(model, frame).to_numpy(dtype="float64")
    out = days["out_mean"].to_numpy(dtype="float64")
    tb = _effective_tb(values, details, kind)
    is_2p = (details or {}).get("model_form") == "2P" or values.get("balance_point") is None
    hourly_temps = days.attrs.get("hourly_temps")
    dd_hr: np.ndarray | None = None
    if not is_2p and hourly_temps is not None and len(hourly_temps) == len(days):
        sign = 1.0 if kind == "cp_heat" else -1.0
        dd_daily = np.maximum(0.0, sign * (tb - out))
        dd_hr = np.array(
            [float(np.mean(np.maximum(0.0, sign * (tb - th)))) if len(th) else dd_daily[i]
             for i, th in enumerate(hourly_temps)],
            dtype="float64",
        )
        delta_dd = dd_hr - dd_daily
        slope_key = changepoint._SLOPE_KEY[kind]
        slope = float(values.get(slope_key) or 0.0)
        adj = slope * delta_dd
        terms = list((details or {}).get("terms") or ())
        if "wind" in terms and values.get("wind_coef") is not None:
            wind_ref = float((details or {}).get("wind_ref") or 0.0)
            w_arr = pd.to_numeric(frame["wind_mean"], errors="coerce").to_numpy(dtype="float64") - wind_ref
            adj = adj + float(values["wind_coef"]) * w_arr * delta_dd / 24.0
        pred = pred + adj
    season = out < tb if kind == "cp_heat" else out > tb
    if dd_hr is not None:
        near_shoulder = (out < tb + 9.0) if kind == "cp_heat" else (out > tb - 9.0)
        season = season | ((dd_hr > 0) & near_shoulder)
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
    tb = _effective_tb(result.values, result.details or {}, kind)
    if kind == "cp_heat":
        dd, beyond = np.maximum(0.0, tb - out), out < float(edge) - EXTRAPOLATION_MARGIN_F
    else:
        dd, beyond = np.maximum(0.0, out - tb), out > float(edge) + EXTRAPOLATION_MARGIN_F
    dd = np.nan_to_num(dd)
    total = float(dd.sum())
    return float(dd[beyond].sum() / total) if total > 0 else 0.0


def _model_hours(days: pd.DataFrame, result: AnalysisResult, kind: str) -> tuple[float, tuple[float, float] | None, dict]:
    hours, season_days, filled = _total_hours(days, result.values, result.details, kind)
    info = {
        "season_days": season_days,
        "filled_days": filled,
        "extrapolated_share": _extrapolated_share(days, result, kind),
        "covariate_extrapolation": _covariate_extrapolation(days, result, kind),
        "fitted_out_min": result.details.get("out_min"),
        "fitted_out_max": result.details.get("out_max"),
        "balance_point_observed": result.details.get("balance_point_observed"),
    }
    draws = _draws(result)
    band = None
    expected = int(result.details.get("bootstrap_n") or changepoint.BOOT_N)
    info["bootstrap_draws"] = len(draws)
    info["bootstrap_n"] = expected
    if draws and len(draws) >= MIN_DRAW_SHARE * expected:
        hs = [_total_hours(days, d, result.details, kind)[0] for d in draws]
        blocks = int((result.details or {}).get("bootstrap_blocks") or 0)
        try:
            band = bootstrap_interval(hs, hours, blocks, changepoint.CI_LEVEL) if blocks >= 2 else interval(hs, changepoint.CI_LEVEL)
        except ValueError:
            band = None
    elif draws:
        info["interval_note"] = f"only {len(draws)} of {expected} bootstrap draws of the baseline were usable, so no interval is given"
    return hours, band, info


# ---------------------------------------------------------------------------------- physical (RC) estimate
def _stored_rc(inp: EngineInput, mode: str) -> AnalysisResult | None:
    """The newest stored ``rc_heat`` / ``rc_cool`` result whose window ended no later than this window."""
    from hvac.analysis import engine  # local: engine imports this module's registration lazily

    for _start, end, result in reversed(engine.history(inp.conn, f"rc_{mode}")):
        if (
            not pd.isna(end)
            and end <= pd.Timestamp(inp.end).tz_convert("UTC")
            and result.ok
            and result.grade != "insufficient"
            and not (result.details or {}).get("physics_warning")
        ):
            return result
    return None


def _hourly_setpoints(hours: pd.DataFrame, tz: str, column: str = "heat_sp") -> np.ndarray | None:
    """Median setpoint (``column``) of each local hour of the day over the window (gaps filled with the overall median)."""
    if hours is None or len(hours) == 0 or column not in hours.columns:
        return None
    sp = pd.to_numeric(hours[column], errors="coerce")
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
    moisture = _outdoor_moisture(typical)
    wet = np.isfinite(moisture)
    out_w = np.interp(steps, hour[wet], moisture[wet]) if wet.sum() >= n * 0.9 else None
    return {"to": to, "wind": wind, "sun": sun, "out_w": out_w}


def _rc_hours(inp: EngineInput, typical: pd.DataFrame, tz: str, mode: str = "heat") -> tuple[float | None, str | None]:
    """(hours, None) from the thermal model of ``mode`` ("heat" or "cool"), or (None, why not)."""
    word = "heating" if mode == "heat" else "cooling"
    stored = _stored_rc(inp, mode)
    if stored is None:
        return None, f"the {word} thermal model (rc_{mode}) has not been fitted yet"
    fit = rc.fit_from_result(stored, mode)
    if fit is None:
        return None, "the stored thermal model has no usable parameters"
    by_hour = _hourly_setpoints(inp.hours, tz, f"{mode}_sp")
    if by_hour is None:
        return None, f"no {word} setpoint is known in this window"
    x = _five_minute(typical)
    if x is None:
        return None, "the typical year has no usable temperatures"
    index = pd.date_range(typical.index[0], periods=len(typical) * _HOURLY_STEPS, freq="5min")
    setpoint = by_hour[index.tz_convert(tz).hour.to_numpy()]
    period = rc._period_of(index, tz)
    t0 = float(setpoint[0]) - float(fit.params.get("c_off", 0.0))
    sim = rc.simulate(fit, x["to"], x["wind"], x["sun"], period, setpoint, (t0, t0), mode, index=index,
                      out_w=x["out_w"])
    return float(sim.runtime_min_per_hour.sum() / 60.0), None


# ---------------------------------------------------------------------------------- the rating
def rate(
    heat: AnalysisResult | None,
    cool: AnalysisResult | None,
    typical: pd.DataFrame,
    tz: str,
    heating_hours_rc: float | None = None,
    rc_note: str | None = None,
    cooling_hours_rc: float | None = None,
    cooling_rc_note: str | None = None,
) -> AnalysisResult:
    """Normal-year rating from fitted ``cp_heat`` and/or ``cp_cool`` results; see the module note."""
    heat_why: str | None = None   # why there are no heating hours; the whole refusal when there are no cooling ones
    if _is_early(heat):
        heat_why = f"the normal-year rating needs a full heating baseline: {_early_note(heat, 'heating')}"
    elif not _usable_model(heat):
        why = (heat.refusal if heat is not None and not heat.ok else None) or "the heating baseline has not been fitted"
        heat_why = f"the normal-year rating needs a fitted heating baseline first: {why}"

    def refuse(reason: str) -> AnalysisResult:
        return AnalysisResult.refuse(KIND, reason, n=getattr(heat, "n", 0))

    if heat_why and not _usable_model(cool):
        return refuse(heat_why)
    if len(typical) == 0:
        return refuse("there is no typical weather year yet; run `python -m hvac weather normals` to build it")
    days = typical_days(typical, tz)
    if days["out_mean"].notna().sum() < 0.9 * len(days):
        return refuse("the stored typical year has too few temperatures; run `python -m hvac weather normals` again")

    hours = band = share = None
    info: dict = {}
    if not heat_why:
        hours, band, info = _model_hours(days, heat, "cp_heat")
        share = info["extrapolated_share"]
        if info["season_days"] and info["filled_days"] > MAX_FILLED_SHARE * info["season_days"]:
            heat_why = (f"the typical year lacks wind, sun or snow values on {info['filled_days']} of its {info['season_days']} "
                        "heating days, which the heating model needs")
        elif share is not None and share > REFUSE_SHARE:
            heat_why = (f"{100 * share:.0f}% of a typical year's heating degree-days fall on days more than "
                        f"{EXTRAPOLATION_MARGIN_F:.0f} F colder than the coldest day the heating baseline was fitted on "
                        f"({float(heat.details['out_min']):.0f} F daily mean); the rating would be mostly an extrapolation. It will "
                        "be given once the baseline window includes colder weather")
        if heat_why:
            hours = band = share = None

    share_val = None if hours is None else hours / HOURS_PER_YEAR
    values: dict[str, float | None] = {
        "heating_hours": hours, "cooling_hours": None,
        "runtime_share": share_val,
        "full_capacity_share": share_val,
        "heating_hours_rc": heating_hours_rc, "cooling_hours_rc": cooling_hours_rc, "heating_extrapolated_share": share,
    }
    intervals: dict[str, tuple[float, float]] = {}
    if band is not None:
        intervals["heating_hours"] = band
        intervals["runtime_share"] = (band[0] / HOURS_PER_YEAR, band[1] / HOURS_PER_YEAR)
        intervals["full_capacity_share"] = (band[0] / HOURS_PER_YEAR, band[1] / HOURS_PER_YEAR)
    details: dict = {
        "typical_days": int(len(days)),
        "season_rule": "heating model on days below its balance point, cooling model on days above its own; each day's prediction clipped at 0",
    }
    if not heat_why:
        details.update({
            "heating": info, "heating_balance_point": heat.values["balance_point"],
            "setpoint_basis": "median setpoint of the window the baseline was fitted on",
            "heating_first_day": heat.details.get("first_day"), "heating_last_day": heat.details.get("last_day"),
            "days_over_24h": int((_season_minutes(days, heat.values, heat.details, "cp_heat")[0] > MINUTES_PER_DAY).sum()),
        })
    if rc_note:
        details["rc_note"] = rc_note
    if cooling_rc_note:
        details["cooling_rc_note"] = cooling_rc_note
    if share is not None and share > GRADE_DOWN_SHARE:
        details["extrapolation_note"] = (f"{100 * share:.0f}% of the typical year's heating degree-days are on days colder than the baseline window saw; "
                                         "the straight-line baseline likely underestimates those days, so the grade is one step lower")
    c_share = None
    if _usable_model(cool):
        c_hours, c_band, c_info = _model_hours(days, cool, "cp_cool")
        details["cooling"] = c_info
        c_share = c_info["extrapolated_share"]
        if c_info["season_days"] and c_info["filled_days"] > MAX_FILLED_SHARE * c_info["season_days"]:
            details["cooling_note"] = (f"the typical year lacks wind, sun or humidity values on {c_info['filled_days']} of its "
                                       f"{c_info['season_days']} cooling days, which the cooling model needs")
        elif c_share is not None and c_share > REFUSE_SHARE:
            details["cooling_note"] = (f"{100 * c_share:.0f}% of the typical year's cooling degree-days fall on days hotter than the cooling "
                                       "baseline was fitted on, so no cooling hours are given")
        else:
            values["cooling_hours"] = c_hours
            if c_band is not None:
                intervals["cooling_hours"] = c_band
    else:
        details["cooling_note"] = (_early_note(cool, "cooling") if _is_early(cool) else None) or \
            (cool.refusal if cool is not None and not cool.ok else None) or "the cooling baseline has not been fitted"
    if heat_why:
        if values["cooling_hours"] is None:
            return refuse(heat_why)
        details["heating_note"] = heat_why
        source, stepped, n = cool, c_share, cool.n
    else:
        source, stepped, n = heat, share, heat.n
    grade = source.grade
    # C2 / M2: downgrade to at most C when the balance point was not observed in the baseline window
    if (source.details or {}).get("balance_point_observed") is False:
        details["balance_point_note"] = (
            "the balance point was not observed in the baseline window (no flat-side days), "
            "so the normal-year rating grade is capped at C"
        )
        if grade in ("A", "B"):
            grade = "C"
    if stepped is not None and stepped > GRADE_DOWN_SHARE and grade in _GRADE_STEPS:
        grade = _GRADE_STEPS[min(_GRADE_STEPS.index(grade) + 1, len(_GRADE_STEPS) - 1)]
    return AnalysisResult(
        kind=KIND, ok=True, n=n, grade=grade, values=values, intervals=intervals,
        metrics={}, details=json.loads(json.dumps(details)),
    )


def _fallback_stored_cp(inp: EngineInput, kind: str) -> AnalysisResult | None:
    """Most recent stored full ``cp_heat`` / ``cp_cool`` whose window started at or after ``inp.baseline_start``."""
    from hvac.analysis import engine
    from hvac.analysis.frames import as_utc_ts

    if engine.unseen_refusal(inp.conn, kind) is not None:
        return None
    base_ts = as_utc_ts(inp.baseline_start)
    end_ts = as_utc_ts(inp.end)
    for ws, we, res in reversed(engine.history(inp.conn, kind)):
        if pd.isna(ws) or pd.isna(we):
            continue
        if ws >= base_ts and we <= end_ts and _usable_model(res):
            return res
    latest_w = engine.latest_window(inp.conn, kind)
    if latest_w is not None:
        ws, we, res = latest_w
        if (pd.isna(ws) or ws >= base_ts) and (pd.isna(we) or we <= end_ts) and _usable_model(res):
            return res
    return None


def normal_year(inp: EngineInput) -> AnalysisResult:
    """Engine analysis (kind ``normal_year``): fit the heating and cooling baselines on the window (falling back to
    stored full seasonal baselines after the latest config change when out of season), rate them on the stored typical
    year and, when a thermal model exists, simulate it through the same year."""
    tz = inp.settings.get("tz") or "America/New_York"
    typical = load_typical_year(inp.conn)
    if len(typical) == 0:
        return AnalysisResult.refuse(KIND, "there is no typical weather year yet; run `python -m hvac weather normals` to build it")
    heat = changepoint.fit_heating(inp.days, hours=inp.hours, tz=tz)
    if not _usable_model(heat):
        stored_heat = _fallback_stored_cp(inp, "cp_heat")
        if stored_heat is not None:
            heat = stored_heat
    cool = changepoint.fit_cooling(inp.days, hours=inp.hours, tz=tz)
    if not _usable_model(cool):
        stored_cool = _fallback_stored_cp(inp, "cp_cool")
        if stored_cool is not None:
            cool = stored_cool
    if not heat.ok and not _usable_model(cool):
        return rate(heat, cool, typical, tz)   # refused: nothing to simulate
    simulated: dict[str, tuple[float | None, str | None]] = {}
    for mode in ("heat", "cool"):
        try:
            simulated[mode] = _rc_hours(inp, typical, tz, mode)
        except Exception:  # the physical estimate is a bonus: never lose the rating over it
            log.exception("normal-year thermal-model simulation failed (%s)", mode)
            simulated[mode] = None, "the thermal-model simulation failed unexpectedly; see the log"
    return rate(heat, cool, typical, tz, *simulated["heat"], *simulated["cool"])
