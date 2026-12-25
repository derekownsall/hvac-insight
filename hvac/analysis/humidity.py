"""Humidity analyses (spec 6.9): winter air-exchange index, summer moisture, comfort hours.

Air-exchange index (kind ``air_exchange``). In steady state indoor moisture generation G is carried
out by air exchange, so ``W_in - W_out = G / exchange``. Using the Sherman-Grimsrud infiltration form
(wind and stack combined in quadrature), the model ``dW = 1 / sqrt(a + b*wind_mph^2 + c*dT)`` is fitted
directly on ``dW`` by bounded nonlinear least squares (avoiding the ``1/dW`` error-amplification bias of
±3% RH sensor noise). Daily series are smoothed with 3-day rolling means to account for indoor moisture
buffering (gypsum, wood, furnishings). The index is the predicted ``1/dW = sqrt(a + b*U^2 + c*dT)`` at
5 mph and 35 F indoor-outdoor difference, scaled so that the reference window (the first one graded A
or B, stored in the ``air_exchange_ref`` setting as JSON ``{"raw", "se"}``) reads 100: a tighter house
shows an index below 100. It is relative: it assumes moisture generation is similar across windows
(people, cooking and showers vary), so only a clear change counts. The index interval carries both
windows' uncertainty (delta method on 100 * raw / ref, the two windows taken as independent). A reference
saved before its standard error was kept gives no index interval (``details["interval_note"]`` says why).

Indoor and outdoor W are computed with the same site pressure (using barometric pressure from the
optional ``elevation_m`` setting when hourly ``pressure`` is missing). Outdoor W is the local-day mean
of hourly outdoor W (days with fewer than 18 valid hours are skipped); indoor W uses daily mean indoor
temperature and RH from ``days``.

Summer moisture (kind ``moisture_summer``) is descriptive: indoor vs outdoor W on cooling days and the
share of cooling runtime hours with indoor RH above 60 percent. Its grade only reflects how many days
back it (A: 60 or more, B: 30 or more, else C).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import optimize as spo
from scipy import stats as sps

from hvac import config
from hvac.analysis.frames import as_utc_ts, load_gaps, state_on_grid
from hvac.analysis.stats import AnalysisResult, cv_rmse, grade, nmbe
from hvac.weather.psychro import (
    _A,
    _B,
    _C,
    _D,
    _EPS,
    STANDARD_PRESSURE_HPA,
    dew_point_f,
    humidity_ratio,
    pressure_for_elevation,
)

AIR_EXCHANGE = "air_exchange"
MOISTURE_SUMMER = "moisture_summer"
REF_SETTING = "air_exchange_ref"

MIN_DAYS = 21
MIN_SUMMER_DAYS = 14
OUT_MEAN_MAX_F = 45.0
MIN_DELTA_W = 0.0005
REF_WIND_MPH = 5.0
REF_DT_F = 35.0
MIN_HOURS_PER_DAY = 18
MOULD_RH, DRY_RH = 60.0, 25.0
CI_LEVEL = 0.90
DEFAULT_TZ = "America/New_York"


def _site_pressure_hpa(settings: dict | None = None, conn=None) -> float:
    """Barometric fallback pressure (hPa) from the optional ``elevation_m`` setting."""
    raw = None
    if settings and settings.get("elevation_m") not in (None, ""):
        raw = settings.get("elevation_m")
    elif conn is not None:
        raw = config.get_float(conn, "elevation_m")
    return pressure_for_elevation(raw)


def moisture_gkg(temp_f, rh_pct, pressure_hpa=None, fallback_pressure_hpa: float = STANDARD_PRESSURE_HPA) -> np.ndarray:
    """Outdoor moisture as grams of water per kg of dry air, from weather arrays; an unknown pressure uses
    ``fallback_pressure_hpa`` (barometric site pressure when elevation is known, else standard)."""
    p = fallback_pressure_hpa if pressure_hpa is None else np.asarray(pressure_hpa, dtype="float64")
    p = np.where(np.isfinite(p), p, fallback_pressure_hpa)
    return 1000.0 * np.asarray(humidity_ratio(np.asarray(temp_f, dtype="float64"), np.asarray(rh_pct, dtype="float64"), p), dtype="float64")


def dew_point_of_moisture(w_gkg: float, pressure_hpa: float = STANDARD_PRESSURE_HPA) -> float:
    """Dew point (F) of air holding ``w_gkg`` g/kg at ``pressure_hpa``: exact Buck (1981) quadratic inverse.
    Returns NaN when ``w_gkg <= 0`` or non-finite."""
    try:
        w = float(w_gkg) / 1000.0
    except (TypeError, ValueError):
        return float("nan")
    if not (math.isfinite(w) and w > 0.0):
        return float("nan")
    p = float(pressure_hpa) if pressure_hpa is not None and np.isfinite(pressure_hpa) and float(pressure_hpa) > 0.0 else STANDARD_PRESSURE_HPA
    e_hpa = p * w / (_EPS + w)
    if not (math.isfinite(e_hpa) and e_hpa > 0.0):
        return float("nan")
    lnr = math.log(e_hpa / _A)
    disc = (_B - lnr) ** 2 - 4.0 * lnr * _C / _D
    if not (math.isfinite(disc) and disc >= 0.0):
        return float("nan")
    denom = (_B - lnr) + math.sqrt(disc)
    if not (math.isfinite(denom) and denom > 0.0):
        return float("nan")
    td_c = 2.0 * lnr * _C / denom
    return float(td_c * 1.8 + 32.0)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _day_index(index) -> pd.DatetimeIndex:
    """Naive local-date index (``days`` is already indexed that way; a tz-aware index loses its zone)."""
    return pd.DatetimeIndex(index).tz_localize(None).normalize() if pd.DatetimeIndex(index).tz is not None else pd.DatetimeIndex(index).normalize()


def _outdoor_daily(
    weather_1h: pd.DataFrame | None, tz: str, fallback_pressure_hpa: float = STANDARD_PRESSURE_HPA
) -> pd.DataFrame:
    """Per naive local date: outdoor humidity ratio ``w_out`` and mean pressure ``pressure``."""
    empty = pd.DataFrame({"w_out": pd.Series(dtype="float64"), "pressure": pd.Series(dtype="float64")},
                         index=pd.DatetimeIndex([], name="date"))
    if weather_1h is None or len(weather_1h) == 0 or not {"temp", "rh"} <= set(weather_1h.columns):
        return empty
    p = _col(weather_1h, "pressure").fillna(fallback_pressure_hpa)
    w = pd.Series(np.asarray(humidity_ratio(_col(weather_1h, "temp").to_numpy(), _col(weather_1h, "rh").to_numpy(), p.to_numpy())),
                  index=weather_1h.index)
    # rows are stamped at the end of their hour: a row at local midnight closes the previous day
    local = (pd.DatetimeIndex(weather_1h.index) - pd.Timedelta(seconds=1)).tz_convert(tz).tz_localize(None).normalize()
    g = pd.DataFrame({"w_out": w.to_numpy(), "pressure": p.to_numpy()}, index=local).groupby(level=0)
    out = g.mean()
    out.loc[g["w_out"].count() < MIN_HOURS_PER_DAY, "w_out"] = np.nan
    out.index.name = "date"
    return out


def _daily_w(
    days: pd.DataFrame, outdoor: pd.DataFrame, fallback_pressure_hpa: float = STANDARD_PRESSURE_HPA
) -> pd.DataFrame:
    """Indoor and outdoor W per day of ``days`` (aligned on its index) at consistent site pressure."""
    idx = _day_index(days.index)
    pressure = outdoor["pressure"].reindex(idx).fillna(fallback_pressure_hpa).to_numpy()
    w_in = humidity_ratio(_col(days, "indoor_mean").to_numpy(), _col(days, "indoor_rh_mean").to_numpy(), pressure)
    w_out = outdoor["w_out"].reindex(idx).to_numpy()
    return pd.DataFrame({"w_in": np.asarray(w_in, dtype="float64"), "w_out": w_out}, index=days.index)


def _iso(index) -> tuple[str | None, str | None]:
    if len(index) == 0:
        return None, None
    return pd.Timestamp(index[0]).date().isoformat(), pd.Timestamp(index[-1]).date().isoformat()


def _hac_cov(
    J: np.ndarray,
    resid: np.ndarray,
    dof: int,
    maxlags: int = 3,
    *,
    dates=None,
    active: np.ndarray | None = None,
) -> np.ndarray:
    """Newey-West HAC sandwich covariance ``(J'J)^-1 (J' Omega J) (J'J)^-1`` with Bartlett weights.
    Respects calendar date gaps when ``dates`` is given, and excludes bound-active parameters
    (``active[j] == False``) from ``(J'J)^-1`` so active bounds do not distort free-parameter SEs."""
    n, p = J.shape
    act = np.ones(p, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if not act.any():
        return np.zeros((p, p), dtype="float64")
    Ja = J[:, act]
    pa = int(Ja.shape[1])
    bread = np.linalg.pinv(Ja.T @ Ja)
    s2 = float(np.sum(resid ** 2)) / max(dof, 1)
    if n <= pa:
        cov_a = s2 * bread
    else:
        scores = Ja * resid[:, None]
        meat = scores.T @ scores
        L_max = min(int(maxlags), n - 1)
        if dates is not None:
            day_num = pd.DatetimeIndex(pd.to_datetime(dates)).normalize().asi8 // (86400 * 10**9)
            for k in range(1, min(L_max, n - 1) + 1):
                gaps = day_num[k:] - day_num[:-k]
                ok = (gaps >= 1) & (gaps <= L_max)
                if ok.any():
                    w = 1.0 - gaps[ok] / (L_max + 1.0)
                    gamma = (scores[k:][ok] * w[:, None]).T @ scores[:-k][ok]
                    meat = meat + (gamma + gamma.T)
        else:
            for lag in range(1, L_max + 1):
                w = 1.0 - lag / (L_max + 1.0)
                gamma = scores[lag:].T @ scores[:-lag]
                meat = meat + w * (gamma + gamma.T)
        cov_a = (float(n) / max(dof, 1)) * (bread @ meat @ bread)
        cov_a = 0.5 * (cov_a + cov_a.T)
        if not np.isfinite(cov_a).all() or float(np.min(np.diag(cov_a))) < 0.0:
            cov_a = s2 * bread
    cov = np.zeros((p, p), dtype="float64")
    idx = np.nonzero(act)[0]
    cov[np.ix_(idx, idx)] = cov_a
    return cov


# ---------------------------------------------------------------------------------- air exchange
def air_exchange_index(
    days: pd.DataFrame,
    weather_1h: pd.DataFrame | None,
    ref: float | None = None,
    tz: str = DEFAULT_TZ,
    ref_se: float | None = None,
    fallback_pressure_hpa: float = STANDARD_PRESSURE_HPA,
) -> AnalysisResult:
    """Relative winter air-exchange index (kind ``air_exchange``); see the module note.

    Fits the Sherman-Grimsrud quadrature model ``dW = 1 / sqrt(a + b*wind_mph^2 + c*dT)`` directly on
    ``dW`` after 3-day rolling smoothing to dampen indoor moisture buffering. ``ref`` is the raw ``1/dW``
    of the reference window and ``ref_se`` its standard error; without ``ref`` this window is the reference
    and reads 100. Values: ``index`` (100 = reference), ``raw`` (predicted 1/dW at 5 mph / 35 F),
    ``raw_se``, ``a``, ``b``, ``c``. Refuses with fewer than 21 usable days."""
    kind = AIR_EXCHANGE
    need = f"the air-exchange index needs at least {MIN_DAYS} heating days colder than {OUT_MEAN_MAX_F:.0f} F with a clear indoor-outdoor moisture difference"
    if len(days) == 0 or "season" not in days.columns:
        return AnalysisResult.refuse(kind, f"no daily summaries yet; {need}")
    # Compute 3-day rolling driving regressors (wind^2, dT) BEFORE filtering out >= 45 F days so
    # warm days preceding a cold snap still inform hygroscopic moisture buffering.
    all_sorted = days.sort_index()
    all_dt_idx = pd.DatetimeIndex(pd.to_datetime(all_sorted.index))
    all_wind = _col(all_sorted, "wind_mean").to_numpy(dtype="float64")
    all_dt_raw = _col(all_sorted, "dT").to_numpy(dtype="float64")
    all_dt_pos = np.where(np.isfinite(all_dt_raw), np.maximum(all_dt_raw, 0.0), np.nan)
    all_roll = pd.DataFrame({"u2": all_wind ** 2, "dt": all_dt_pos}, index=all_dt_idx).rolling("3D", min_periods=1).mean()
    all_roll = all_roll[~all_roll.index.duplicated(keep="last")]

    keep = (days["season"] == "heating") & (days["excluded_reason"].isna() if "excluded_reason" in days.columns else True)
    df = days[keep & (_col(days, "out_mean") < OUT_MEAN_MAX_F)].sort_index()
    n_cold = len(df)
    if n_cold == 0:
        return AnalysisResult.refuse(kind, f"no usable heating day below {OUT_MEAN_MAX_F:.0f} F yet; {need}")
    w = _daily_w(df, _outdoor_daily(weather_1h, tz, fallback_pressure_hpa), fallback_pressure_hpa)
    dw = w["w_in"] - w["w_out"]
    wind, dt = _col(df, "wind_mean"), _col(df, "dT")
    df_all, dw_all, wind_all, dt_all = df, dw, wind, dt
    ok = (dw > MIN_DELTA_W) & wind.notna() & (dt > 0)
    df, dw, wind, dt = df[ok], dw[ok], wind[ok], dt[ok]
    n = len(df)
    if n < MIN_DAYS:
        no_in_rh = int((_col(df_all, "indoor_rh_mean").isna() | _col(df_all, "indoor_mean").isna()).sum())
        no_out = int((w["w_out"].isna() | wind_all.isna()).sum())
        low_dw = int((dw_all.notna() & (dw_all <= MIN_DELTA_W)).sum())
        nonpos_dt = int((dt_all.notna() & (dt_all <= 0)).sum())
        reasons = []
        if no_in_rh:
            reasons.append(f"{no_in_rh} missing indoor temperature/humidity")
        if no_out:
            reasons.append(f"{no_out} missing outdoor humidity/wind")
        if low_dw:
            reasons.append(f"{low_dw} with moisture difference ≤ {MIN_DELTA_W} kg/kg")
        if nonpos_dt:
            reasons.append(f"{nonpos_dt} with indoor not warmer than outdoor")
        detail = f" ({', '.join(reasons)})" if reasons else ""
        return AnalysisResult.refuse(
            kind,
            f"only {n} of {n_cold} cold heating days have the humidity and wind readings the index needs{detail}; {need}",
            n=n,
        )
    # Use pre-filtered 3-day rolling driving regressors for hygroscopic moisture buffering,
    # while fitting unsmoothed daily dW with gap-aware Newey-West HAC (lags=3) covariance.
    dt_idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    roll_df = all_roll.reindex(dt_idx)
    y_dw = dw.to_numpy(dtype="float64")
    u2 = roll_df["u2"].to_numpy(dtype="float64")
    dt_arr = roll_df["dt"].to_numpy(dtype="float64")
    if not (np.std(u2) > 0 and np.std(dt_arr) > 0):
        return AnalysisResult.refuse(kind, f"wind or the indoor-outdoor temperature difference did not vary over these {n} days, so their effects cannot be separated", n=n)

    # Fit on dW directly (scaled to g/kg for numerical conditioning):
    #   dW_gkg = 1000 / sqrt(a + b * wind^2 + c * dT)
    y_gkg = 1000.0 * y_dw
    names = ["a", "b", "c"]

    def _resid(theta):
        q2 = np.maximum(theta[0] + theta[1] * u2 + theta[2] * dt_arr, 1e-6)
        return 1000.0 / np.sqrt(q2) - y_gkg

    # Initial guess from linear least squares on (1/dW)^2, clipped non-negative.
    inv_sq = (1.0 / y_dw) ** 2
    X0 = np.column_stack([np.ones(n), u2, dt_arr])
    p_init, *_ = np.linalg.lstsq(X0, inv_sq, rcond=None)
    p_init = np.maximum(p_init, 0.0)
    if p_init[0] + p_init[1] * REF_WIND_MPH**2 + p_init[2] * REF_DT_F <= 0:
        p_init = np.array([float(np.median(inv_sq)), 1.0, 1.0], dtype="float64")

    lsq = spo.least_squares(_resid, p_init, bounds=(0.0, np.inf), method="trf")
    params = np.asarray(lsq.x, dtype="float64")
    x0 = np.array([1.0, REF_WIND_MPH**2, REF_DT_F], dtype="float64")
    raw_sq = float(x0 @ params)
    if not raw_sq > 0:
        return AnalysisResult.refuse(kind, f"the fit predicts no net moisture build-up at 5 mph and 35 F over these {n} days, so no index can be given", n=n)
    raw = math.sqrt(raw_sq)
    is_ref = not (ref and ref > 0)
    scale = 100.0 / (raw if is_ref else ref)
    index = raw * scale

    yhat_gkg = 1000.0 / np.sqrt(np.maximum(X0 @ params, 1e-6))
    y_kg = y_dw
    yhat_kg = yhat_gkg / 1000.0
    cv, bias = cv_rmse(y_kg, yhat_kg, 3), nmbe(y_kg, yhat_kg, 3)

    active = params > 1e-12
    dof = max(n - max(int(active.sum()), 1), 1)
    resid_gkg = yhat_gkg - y_gkg
    cov = _hac_cov(lsq.jac, resid_gkg, dof, maxlags=3, dates=df.index, active=active)
    param_se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t = float(sps.t.ppf(0.5 + CI_LEVEL / 2, dof))
    intervals = {
        nm: (max(0.0, float(params[i] - t * param_se[i])), float(params[i] + t * param_se[i]))
        for i, nm in enumerate(names)
    }
    grad_raw = x0 / (2.0 * raw)
    raw_se = float(math.sqrt(max(float(grad_raw @ cov @ grad_raw), 0.0)))

    interval_note = None
    if is_ref:
        rel = raw_se / raw  # the reference window itself: only its own uncertainty
    elif ref_se is not None and math.isfinite(ref_se) and ref_se >= 0:
        rel = math.sqrt((raw_se / raw) ** 2 + (ref_se / ref) ** 2)
    else:
        rel = None
        interval_note = "the reference window's uncertainty was not saved with it, so no interval can be given for the index"
    if rel is not None and math.isfinite(rel):
        intervals["index"] = (max(0.0, index * (1 - t * rel)), index * (1 + t * rel))
    first, last = _iso(df.index)
    sst = float(np.sum((y_kg - y_kg.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y_kg - yhat_kg) ** 2)) / sst if sst > 0 else float("nan")
    return AnalysisResult(
        kind=kind, ok=True, n=n, grade=grade(cv, bias, "daily"),
        values={"index": index, "raw": raw, "raw_se": raw_se, **dict(zip(names, map(float, params)))},
        intervals=intervals, metrics={"cv_rmse": cv, "nmbe": bias, "r2": r2},
        details={"model": "dW = 1 / sqrt(a + b*wind_mph^2 + c*dT)", "smoothing": "3D rolling mean",
                 "cov_type": "Newey-West HAC (lags=3)",
                 "reference_wind_mph": REF_WIND_MPH, "reference_dT_f": REF_DT_F,
                 "is_reference": is_ref, "ref_raw": raw if is_ref else ref, "ref_se": raw_se if is_ref else ref_se,
                 **({"interval_note": interval_note} if interval_note else {}),
                 "first_day": first, "last_day": last, "days_cold_heating": n_cold,
                 "dw": {"dates": [d.date().isoformat() for d in df.index], "dW": [float(v) for v in dw], "dT": [float(v) for v in dt]}},
    )


# ---------------------------------------------------------------------------------- summer
def _cooling_hours(samples: pd.DataFrame, dates: pd.DatetimeIndex, tz: str, gaps: pd.DataFrame | None = None) -> tuple[float, float]:
    """(cooling runtime hours, those with indoor RH above 60 percent) on the local ``dates`` only."""
    if len(samples) == 0:
        return 0.0, 0.0
    known = samples.attrs.get("known_until")
    end = max(samples.index[-1], as_utc_ts(known)) if known is not None else samples.index[-1]
    grid = state_on_grid(samples, "1h", samples.index[0], end + pd.Timedelta(hours=1), gaps=gaps, known_until=known)
    local = grid.index.tz_convert(tz).tz_localize(None).normalize()
    run = grid["run_frac"].where(grid["mode_name"] == "cool", 0.0).fillna(0.0)[local.isin(dates)]
    rh = pd.to_numeric(grid["indoor_rh"], errors="coerce")[local.isin(dates)]
    known_rh = rh.notna()
    return float(run[known_rh].sum()), float(run[known_rh & (rh > MOULD_RH)].sum())


def summer_moisture(
    days: pd.DataFrame,
    samples: pd.DataFrame,
    weather_1h: pd.DataFrame | None = None,
    tz: str = DEFAULT_TZ,
    fallback_pressure_hpa: float = STANDARD_PRESSURE_HPA,
    gaps: pd.DataFrame | None = None,
) -> AnalysisResult:
    """Summer moisture picture (kind ``moisture_summer``): indoor vs outdoor humidity ratio on cooling
    days and the fraction of cooling runtime hours with indoor RH above 60 percent. ``weather_1h``
    supplies the outdoor humidity (without it only the indoor numbers are given). Refuses with fewer
    than 14 usable cooling days."""
    kind = MOISTURE_SUMMER
    need = f"the summer moisture picture needs at least {MIN_SUMMER_DAYS} cooling days with indoor humidity readings"
    if len(days) == 0 or "season" not in days.columns:
        return AnalysisResult.refuse(kind, f"no daily summaries yet; {need}")
    keep = (days["season"] == "cooling") & (days["excluded_reason"].isna() if "excluded_reason" in days.columns else True)
    df = days[keep & _col(days, "indoor_rh_mean").notna() & _col(days, "indoor_mean").notna()].sort_index()
    n = len(df)
    if n < MIN_SUMMER_DAYS:
        return AnalysisResult.refuse(kind, f"only {n} usable cooling days so far; {need}", n=n)
    w = _daily_w(df, _outdoor_daily(weather_1h, tz, fallback_pressure_hpa), fallback_pressure_hpa)
    w_in, w_out = w["w_in"], w["w_out"]
    both = w_in.notna() & w_out.notna()
    run_h, wet_h = _cooling_hours(samples, _day_index(df.index), tz, gaps=gaps)
    values: dict[str, float | None] = {
        "indoor_w": float(w_in.mean()) if w_in.notna().any() else None,
        "outdoor_w": float(w_out[both].mean()) if both.any() else None,
        "w_difference": float((w_in[both] - w_out[both]).mean()) if both.any() else None,
        "indoor_rh_mean": float(_col(df, "indoor_rh_mean").mean()),
        "high_rh_fraction": wet_h / run_h if run_h > 0 else None,
        "cooling_run_hours": run_h,
    }
    first, last = _iso(df.index)
    return AnalysisResult(
        kind=kind, ok=True, n=n, grade="A" if n >= 60 else "B" if n >= 30 else "C", values=values,
        details={"first_day": first, "last_day": last, "rh_limit": MOULD_RH, "days_with_outdoor_w": int(both.sum()),
                 "high_rh_run_hours": wet_h},
    )


# ---------------------------------------------------------------------------------- comfort
def comfort_hours(samples: pd.DataFrame, start, end, gaps: pd.DataFrame | None = None) -> dict:
    """Indoor humidity comfort over [start, end): ``mould_risk_h`` (hours with RH above 60),
    ``dry_h`` (hours below 25) and ``indoor_dew_point_mean`` (F). Only time the thermostat's state is
    known counts (gaps, time before the first sample and after the last report are left out); the dew
    point is None when no humidity reading exists."""
    out = {"mould_risk_h": 0.0, "dry_h": 0.0, "indoor_dew_point_mean": None, "known_h": 0.0}
    if len(samples) == 0:
        return out
    known = samples.attrs.get("known_until")
    grid = state_on_grid(samples, "1h", start, end, gaps=gaps, known_until=known)
    cov = grid["coverage"].fillna(0.0)
    rh = pd.to_numeric(grid["indoor_rh"], errors="coerce")
    temp = pd.to_numeric(grid["indoor_temp"], errors="coerce")
    seen = rh.notna() & (cov > 0)
    out["known_h"] = float(cov[seen].sum())
    out["mould_risk_h"] = float(cov[seen & (rh > MOULD_RH)].sum())
    out["dry_h"] = float(cov[seen & (rh < DRY_RH)].sum())
    dew = pd.Series(np.asarray(dew_point_f(temp.to_numpy(), rh.to_numpy())), index=grid.index)
    use = seen & dew.notna()
    out["indoor_dew_point_mean"] = float(np.average(dew[use], weights=cov[use])) if use.any() else None
    return out


# ---------------------------------------------------------------------------------- engine hooks
def load_reference_meta(conn) -> dict | None:
    """Return ``{"raw", "se", "grade", "n"}`` of the saved reference window, or None without a usable reference."""
    text = config.get_setting(conn, REF_SETTING)
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        val = float(data)
        return {"raw": val, "se": None, "grade": None, "n": None} if math.isfinite(val) and val > 0 else None
    if not isinstance(data, dict):
        return None
    try:
        raw = float(data.get("raw"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(raw) and raw > 0):
        return None
    try:
        se = float(data["se"]) if data.get("se") is not None else None
    except (TypeError, ValueError):
        se = None
    gr = data.get("grade") if isinstance(data.get("grade"), str) else None
    try:
        n_val = int(data["n"]) if data.get("n") is not None else None
    except (TypeError, ValueError):
        n_val = None
    return {"raw": raw, "se": se, "grade": gr, "n": n_val}


def load_reference(conn) -> tuple[float | None, float | None]:
    """(raw, standard error) of the saved reference window; the standard error is None for a reference saved
    as a bare number (before it was kept), both None without a usable reference."""
    meta = load_reference_meta(conn)
    return (None, None) if meta is None else (meta["raw"], meta["se"])


def _save_reference(conn, result: AnalysisResult) -> None:
    config.set_setting(
        conn,
        REF_SETTING,
        json.dumps({"raw": result.values["raw"], "se": result.values["raw_se"], "grade": result.grade, "n": int(result.n)}),
    )


def run_air_exchange(inp) -> AnalysisResult:
    """Engine wrapper: scales to the saved reference. The first window that grades A or B becomes the reference
    (with its standard error), and a provisional non-A reference upgrades once a Grade-A (n >= 40) window arrives."""
    tz = inp.settings.get("tz") or DEFAULT_TZ
    p0 = _site_pressure_hpa(inp.settings, inp.conn)
    meta = load_reference_meta(inp.conn)
    ref, ref_se = (None, None) if meta is None else (meta["raw"], meta["se"])
    result = air_exchange_index(inp.days, inp.weather_1h, ref=ref, tz=tz, ref_se=ref_se, fallback_pressure_hpa=p0)
    if result.ok and ref is None:
        if result.grade in ("A", "B"):
            _save_reference(inp.conn, result)
        else:
            result.details["reference_note"] = (f"this window graded {result.grade}, so it is not saved as the reference; "
                                                "the first window graded A or B will be")
    elif result.ok and meta is not None and meta.get("grade") != "A" and result.grade == "A" and result.n >= 40:
        # Upgrade an earlier Grade-B (or legacy un-graded) reference when a high-confidence Grade-A (n >= 40) fit arrives
        result = air_exchange_index(inp.days, inp.weather_1h, ref=None, tz=tz, ref_se=None, fallback_pressure_hpa=p0)
        if result.ok:
            _save_reference(inp.conn, result)
            result.details["reference_upgraded"] = True
    return result


def run_moisture_summer(inp) -> AnalysisResult:
    p0 = _site_pressure_hpa(inp.settings, inp.conn)
    gaps = (
        load_gaps(inp.conn, inp.start, inp.end)
        if getattr(inp, "conn", None) is not None and getattr(inp, "start", None) is not None and getattr(inp, "end", None) is not None
        else None
    )
    return summer_moisture(
        inp.days, inp.samples, inp.weather_1h,
        tz=inp.settings.get("tz") or DEFAULT_TZ, fallback_pressure_hpa=p0, gaps=gaps,
    )
