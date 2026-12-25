"""Expected vs actual runtime (spec 6.7): a time-of-week-and-temperature (TOWT) regression, daily bands,
drift detection and the forecast the cold-limit analysis uses.

Model (one per mode, ``heat`` or ``cool``), fitted by OLS on the hourly frame::

    runtime_min(hour) = bin(local hour x weekday/weekend)          48 levels, one coefficient each
                        + piecewise-linear outdoor temperature      6 equal-count segments
                        + a * ghi + b * wind * max(0, 65 - T_out)

The 48 bins (not 168) are this app's choice to limit the number of parameters. The model is trained on
the trailing 60 non-excluded days; days whose own daily total sits more than 3.5 robust standard
deviations from the fit are left out of a second pass, so one odd day (windows open, a party) does not
bend the model it is judged by.

Bands. A day's expected runtime is the sum of the hourly predictions over the hours that were known;
its 95 percent band is the empirical 2.5 / 97.5 percent of the daily residuals of the training days
(actual - expected). Those residuals are out-of-fold (7-day blocks held out, the model refitted on the
rest), so the band reflects errors on days the model has not seen. A day is *flagged* when it is outside
its band by at least ``FLAG_MIN_MIN`` minutes (a few minutes outside a tight band is not news).

Drift. Each day is also predicted by a model fitted only on the up-to-60 usable days before it (rolling
origin); a day whose mean outdoor temperature lies more than ``DRIFT_TEMP_MARGIN_F`` outside the daily means
that model was trained on is skipped (it would be an extrapolation, and as winter deepens those residuals trend
on their own). The residuals are standardised against the first ``DRIFT_REFERENCE_DAYS`` of them (median, and
the MAD widened by sqrt((1 + rho)/(1 - rho)) for their lag-1 autocorrelation rho, so a CUSUM of correlated
days behaves like one of independent ones) and fed to ``stats.cusum`` with k = ``CUSUM_K``, h = ``CUSUM_H``.
No alarm is raised before ``MIN_DRIFT_REFERENCE`` residuals exist (about 70 usable days into a season). The first
version (28-day reference, no autocorrelation term, k 0.5, h 5) raised at least one false alarm in 60-95% of
150-day seasons with no change; these settings give 1.8% (independent days) and 4.6% (lag-1 autocorrelation 0.5),
and still find a step of 1.5 residual standard deviations within 30 days 94% (independent) / 49%
(autocorrelated) of the time. A house that
slowly needs more or less runtime for the same weather (UA creeping up, a failing heat pump) shows up as an
alarm. Alarm dates are in ``details.cusum_alarms``.

Both modes. Heating and cooling are modelled, banded, flagged and drift-tested apart, each on its own days, and a mode
without ``MIN_DAYS`` usable days is left out with its reason. The result's ``n``, grade, values, intervals and metrics
belong to ``details.mode`` (the one that ran more among those that could be judged); ``details.modes`` has each mode's
own. ``details.days`` holds both (each entry says its ``mode``; a day has 22 hours in one mode at most, so dates do not
repeat) and ``details.cusum_alarms`` the alarm dates of both.

Quality. The hourly CV(RMSE) and NMBE (ASHRAE Guideline 14) come from a 14-day hold-out: a model fitted
on the days before them predicts them.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hvac.analysis import tags as tagging
from hvac.analysis.frames import load_gaps
from hvac.analysis.stats import AnalysisResult, cusum, cv_rmse, grade, lag1_autocorr, nmbe, standardise

log = logging.getLogger(__name__)

KIND = "expected"
DEFAULT_TZ = "America/New_York"
N_BINS = 48
N_SEGMENTS = 6
TRAIN_DAYS = 60
HOLDOUT_DAYS = 14
MIN_DAYS = 28
MIN_HOURS_PER_DAY = 22          # known, weather-complete hours a (23-25 h) local day needs to be judged
MIN_FIT_HOURS = 24 * 7
MIN_PRIOR_DAYS = 21             # drift: shortest history a day is predicted from
DRIFT_REFERENCE_DAYS = 49     # residuals the drift CUSUM is standardised against
MIN_DRIFT_REFERENCE = 49      # no drift alarm before the whole reference exists
CUSUM_K = 0.75
CUSUM_H = 9.0
DRIFT_TEMP_MARGIN_F = 3.0
OUTLIER_Z = 3.5
BLOCK_DAYS = 7
FLAG_MIN_MIN = 30.0
SHOWN_DAYS = 60
SUGGEST_LOOKBACK_DAYS = 14
_FEATURES = ("temp", "ghi", "wind")
EWM_TAU_H = 8.0                 # thermal-mass lag time constant (hours) for exponentially weighted outdoor temp
_EWM_ALPHA = 1.0 - math.exp(-1.0 / EWM_TAU_H)
RIDGE_BIN_LAMBDA = 0.5          # mild L2 shrinkage on hour-of-week dummy deviations from their mean
AUX_MAX_FRAC = 0.05             # exclude auxiliary-heat hours above this fraction from training


@dataclass
class TowtModel:
    mode: str
    tz: str
    knots: np.ndarray
    coef: np.ndarray
    rank: int
    n_hours: int
    n_days: int
    dropped_days: list = field(default_factory=list)
    sp_ref: float = 0.0
    sp_source: str | None = None
    ewm_tau_h: float = EWM_TAU_H
    feature_ranges: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------- features
def _local_dates(index, tz: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).tz_convert(tz).tz_localize(None).normalize()


def _arrays(hours: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def col(name: str) -> np.ndarray:
        if name not in hours.columns:
            return np.full(len(hours), np.nan)
        return pd.to_numeric(hours[name], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)

    return col("temp"), col("ghi"), col("wind")


def _sp_series(hours: pd.DataFrame, mode: str) -> tuple[np.ndarray | None, str | None]:
    """Indoor temperature if available, else mode setpoint (heat_sp / cool_sp)."""
    sp_col = "heat_sp" if mode == "heat" else "cool_sp"
    for name in ("indoor_temp", sp_col):
        if name in hours.columns:
            s = pd.to_numeric(hours[name], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            if np.isfinite(s).mean() >= 0.8 and np.isfinite(s).any():
                return s, name
    return None, None


def _effective_temp(hours: pd.DataFrame, mode: str, sp_ref: float | None = None, sp_source: str | None = None) -> tuple[np.ndarray, float, str | None]:
    """Effective outdoor temperature ``T_eff = T_out - (T_in - T_ref)`` (M9)."""
    temp, _, _ = _arrays(hours)
    if sp_source is not None and sp_source in hours.columns:
        s = pd.to_numeric(hours[sp_source], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        ref = float(np.nanmedian(s)) if sp_ref is None else float(sp_ref)
        t_in = np.where(np.isfinite(s), s, ref)
        return temp - (t_in - ref), ref, sp_source
    if sp_source is None:
        s, src = _sp_series(hours, mode)
        if s is not None and src is not None:
            ref = float(np.nanmedian(s))
            t_in = np.where(np.isfinite(s), s, ref)
            return temp - (t_in - ref), ref, src
    return temp, 0.0, None


def _ewm_temp(temp: np.ndarray, index=None, tau_h: float = EWM_TAU_H) -> np.ndarray:
    """Time-aware exponentially weighted outdoor temperature (tau ~ 8 h) representing thermal mass lag (M9).
    Decays across real timestamp elapsed hours so held-out folds or gaps never carry stale pre-gap temperatures."""
    arr = np.asarray(temp, dtype="float64")
    n = len(arr)
    if n <= 1 or index is None:
        s = pd.Series(arr, index=index)
        return s.ewm(alpha=_EWM_ALPHA, adjust=False, ignore_na=True).mean().to_numpy(dtype="float64")
    idx = pd.DatetimeIndex(index)
    # Use Timedelta division so ns/us/s index units all convert identically to hours
    dt_h_from_0 = np.asarray((idx - idx[0]) / pd.Timedelta(hours=1), dtype="float64")
    out = np.full(n, np.nan, dtype="float64")
    state = float("nan")
    last_t = 0.0
    for i in range(n):
        v = arr[i]
        if math.isfinite(v):
            if not math.isfinite(state):
                state = v
            else:
                elapsed = dt_h_from_0[i] - last_t
                alpha = 1.0 if elapsed <= 0.0 else (1.0 - math.exp(-elapsed / tau_h))
                state = (1.0 - alpha) * state + alpha * v
            last_t = dt_h_from_0[i]
        out[i] = state
    return out


def _clip_to_ranges(arr: np.ndarray, ranges: dict, key: str) -> np.ndarray:
    bounds = ranges.get(key)
    if bounds and len(bounds) == 2:
        return np.clip(arr, float(bounds[0]), float(bounds[1]))
    return arr


def _design(
    index,
    temp: np.ndarray,
    ghi: np.ndarray,
    wind: np.ndarray,
    knots: np.ndarray,
    tz: str,
    temp_ewm: np.ndarray | None = None,
    mode: str = "heat",
) -> np.ndarray:
    local = pd.DatetimeIndex(index).tz_convert(tz)
    bins = local.hour.to_numpy() + 24 * (local.day_of_week.to_numpy() >= 5).astype(int)
    n = len(local)
    # 48 time-of-week bins + linear T + hinge knots + ghi + wind*(HDD65 or CDD65) + EWMA thermal-lag T
    X = np.zeros((n, N_BINS + 1 + len(knots) + 3))
    X[np.arange(n), bins] = 1.0
    t = np.nan_to_num(temp)
    X[:, N_BINS] = t
    for k, knot in enumerate(knots):
        X[:, N_BINS + 1 + k] = np.maximum(0.0, t - knot)
    X[:, -3] = np.nan_to_num(ghi)
    if mode == "cool":
        X[:, -2] = np.nan_to_num(wind) * np.maximum(0.0, t - 65.0)
    else:
        X[:, -2] = np.nan_to_num(wind) * np.maximum(0.0, 65.0 - t)
    ewm = _ewm_temp(t, index=index) if temp_ewm is None else np.nan_to_num(temp_ewm, nan=t)
    X[:, -1] = ewm - t  # thermal-mass lag delta (orthogonalized against instantaneous T)
    return X


def _features_ok(hours: pd.DataFrame) -> np.ndarray:
    t, g, w = _arrays(hours)
    return np.isfinite(t) & np.isfinite(g) & np.isfinite(w)


def _valid_mask(hours: pd.DataFrame, mode: str, tz: str = DEFAULT_TZ) -> np.ndarray:
    """Hours the model may learn from or be judged on: in this mode, runtime known, weather complete.
    Idle hours (run_frac == 0) with ``auto`` / ``unknown`` mode are accepted on local days that have no
    opposite-season running hours (never ``off``, which would bias heating/cooling demand downward)."""
    ok = _features_ok(hours)
    if "run_frac" not in hours.columns:
        return np.zeros(len(hours), dtype=bool)
    rf = hours["run_frac"].to_numpy(dtype="float64")
    ok &= np.isfinite(rf)
    if "mode_name" in hours.columns:
        mn = hours["mode_name"].to_numpy()
        same = mn == mode
        idle_ambig = (rf == 0.0) & np.isin(mn, ("auto", "unknown"))
        if idle_ambig.any():
            opp = "cool" if mode == "heat" else "heat"
            has_opp = pd.Series((mn == opp) & np.isfinite(rf) & (rf > 0.0), index=hours.index)
            local_d = _local_dates(hours.index, tz)
            opp_by_day = has_opp.groupby(local_d).transform("any").to_numpy()
            idle_ambig &= ~opp_by_day
        ok &= (same | idle_ambig)
    return ok


# ---------------------------------------------------------------------------------- fit and predict
def _causal_ewm(hours: pd.DataFrame, mode: str, sp_ref: float, sp_source: str | None, tau_h: float = EWM_TAU_H) -> pd.Series:
    """Causal thermal-mass EWM series on ``hours`` using a training-only ``(sp_ref, sp_source)``."""
    if len(hours) == 0:
        return pd.Series(dtype="float64")
    teff, _, _ = _effective_temp(hours, mode, sp_ref=sp_ref, sp_source=sp_source)
    return pd.Series(_ewm_temp(teff, index=hours.index, tau_h=tau_h), index=hours.index)


def _solve(
    hours: pd.DataFrame,
    tz: str,
    knots: np.ndarray | None,
    mode: str = "heat",
    precomputed_ewm: pd.Series | None = None,
    sp_ref: float | None = None,
    sp_source: str | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, float, str | None, dict]:
    temp_raw, ghi, wind = _arrays(hours)
    temp_eff, sp_ref_out, sp_source_out = _effective_temp(hours, mode, sp_ref=sp_ref, sp_source=sp_source)
    if precomputed_ewm is not None:
        temp_ewm = precomputed_ewm.reindex(hours.index).to_numpy(dtype="float64")
    else:
        temp_ewm = _ewm_temp(temp_eff, index=hours.index)
    if knots is None:
        knots = np.quantile(temp_eff, np.arange(1, N_SEGMENTS) / N_SEGMENTS)
    X = _design(hours.index, temp_eff, ghi, wind, knots, tz, temp_ewm=temp_ewm, mode=mode)
    y = hours["run_frac"].to_numpy(dtype="float64") * 60.0
    rank = int(np.linalg.matrix_rank(X))
    if RIDGE_BIN_LAMBDA > 0.0:
        # Shrink hour-of-week dummy deviations toward their mean without penalizing overall intercept
        p_bins = np.eye(N_BINS) - np.full((N_BINS, N_BINS), 1.0 / N_BINS)
        pen = np.zeros((N_BINS, X.shape[1]), dtype="float64")
        pen[:, :N_BINS] = math.sqrt(RIDGE_BIN_LAMBDA) * p_bins
        X_aug = np.vstack([X, pen])
        y_aug = np.concatenate([y, np.zeros(N_BINS, dtype="float64")])
        coef, *_ = np.linalg.lstsq(X_aug, y_aug, rcond=None)
    else:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    ranges = {
        "temp": [float(np.nanmin(temp_eff)), float(np.nanmax(temp_eff))],
        "ghi": [float(np.nanmin(ghi)), float(np.nanmax(ghi))],
        "wind": [float(np.nanmin(wind)), float(np.nanmax(wind))],
        "temp_ewm": [float(np.nanmin(temp_ewm)), float(np.nanmax(temp_ewm))],
    }
    return coef, knots, rank, y - X @ coef, sp_ref_out, sp_source_out, ranges


def fit(hours: pd.DataFrame, mode: str, tz: str = DEFAULT_TZ, only_days=None, robust: bool = True) -> TowtModel:
    """Fit the TOWT model of ``mode`` ("heat" or "cool") on the hourly frame ``hours``.

    ``only_days`` (naive local dates) restricts the training days; ``robust`` repeats the fit without
    days whose total is a clear outlier. Raises ValueError with fewer than a week of usable hours."""
    use = _valid_mask(hours, mode, tz)
    if "aux_frac" in hours.columns:
        aux = pd.to_numeric(hours["aux_frac"], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
        use &= aux <= AUX_MAX_FRAC
    if only_days is not None:
        use &= _local_dates(hours.index, tz).isin(list(only_days))
    train = hours[use]
    if len(train) < MIN_FIT_HOURS:
        raise ValueError(f"only {len(train)} usable hours; need at least {MIN_FIT_HOURS}")
    # Compute sp_ref strictly on training rows (no future leak), then causal EWM on the full hourly grid
    _, sp_ref_tr, sp_source_tr = _effective_temp(train, mode)
    pre_ewm = _causal_ewm(hours, mode, sp_ref_tr, sp_source_tr) if len(hours) else None
    coef, knots, rank, resid, sp_ref, sp_source, ranges = _solve(
        train, tz, None, mode=mode, precomputed_ewm=pre_ewm, sp_ref=sp_ref_tr, sp_source=sp_source_tr,
    )
    dropped: list = []
    if robust:
        dates = _local_dates(train.index, tz)
        daily = pd.Series(resid, index=dates).groupby(level=0).sum()
        z = standardise(daily.to_numpy())
        bad = daily.index[np.abs(z) > OUTLIER_Z]
        keep = ~dates.isin(bad)
        if len(bad) and keep.sum() >= max(MIN_FIT_HOURS, 0.75 * len(train)):
            train = train[keep]
            _, sp_ref_tr2, sp_source_tr2 = _effective_temp(train, mode)
            pre_ewm2 = _causal_ewm(hours, mode, sp_ref_tr2, sp_source_tr2) if len(hours) else None
            coef, knots, rank, _, sp_ref, sp_source, ranges = _solve(
                train, tz, None, mode=mode, precomputed_ewm=pre_ewm2, sp_ref=sp_ref_tr2, sp_source=sp_source_tr2,
            )
            dropped = [d.date().isoformat() for d in bad]
    n_days = int(_local_dates(train.index, tz).nunique())
    return TowtModel(
        mode=mode, tz=tz, knots=knots, coef=coef, rank=rank, n_hours=len(train), n_days=n_days,
        dropped_days=dropped, sp_ref=sp_ref, sp_source=sp_source, ewm_tau_h=EWM_TAU_H, feature_ranges=ranges,
    )


def _outer_slopes(model: TowtModel) -> tuple[float, float]:
    """Monotone-clamped outer spline slopes (<= 0 for heating, >= 0 for cooling) beyond training [t_min, t_max]."""
    k_len = len(model.knots)
    raw_lo = float(model.coef[N_BINS])
    raw_hi = float(model.coef[N_BINS] + np.sum(model.coef[N_BINS + 1 : N_BINS + 1 + k_len]))
    if model.mode == "cool":
        return max(raw_lo, 0.0), max(raw_hi, 0.0)
    return min(raw_lo, 0.0), min(raw_hi, 0.0)


def predict_hours(model: TowtModel, hours: pd.DataFrame, *, precomputed_ewm: pd.Series | None = None) -> pd.Series:
    """Expected runtime in minutes for every hour of ``hours`` (needs ``temp``, ``ghi``, ``wind``);
    NaN where an input is missing. Linearly extrapolates beyond training ``[t_min, t_max]`` using
    monotone-clamped outer knot slopes; output clipped to 0..60 minutes."""
    _, ghi, wind = _arrays(hours)
    temp_eff, _, _ = _effective_temp(hours, model.mode, sp_ref=model.sp_ref, sp_source=model.sp_source)
    if precomputed_ewm is not None:
        ewm_raw = precomputed_ewm.reindex(hours.index).to_numpy(dtype="float64")
    elif "_pre_ewm" in hours.columns:
        ewm_raw = pd.to_numeric(hours["_pre_ewm"], errors="coerce").to_numpy(dtype="float64")
    else:
        ewm_raw = _ewm_temp(temp_eff, index=hours.index, tau_h=model.ewm_tau_h)
    ewm_lag = np.nan_to_num(ewm_raw - temp_eff, nan=0.0)
    ranges = model.feature_ranges or {}
    extrap = np.zeros(len(hours), dtype="float64")
    if ranges:
        ghi_c = _clip_to_ranges(ghi, ranges, "ghi")
        wind_c = _clip_to_ranges(wind, ranges, "wind")
        t_bounds = ranges.get("temp")
        if t_bounds and len(t_bounds) == 2:
            t_min, t_max = float(t_bounds[0]), float(t_bounds[1])
            temp_c = np.clip(temp_eff, t_min, t_max)
            s_lo, s_hi = _outer_slopes(model)
            t_clean = np.nan_to_num(temp_eff, nan=t_min)
            extrap = s_lo * np.minimum(0.0, t_clean - t_min) + s_hi * np.maximum(0.0, t_clean - t_max)
        else:
            temp_c = temp_eff
        temp_ewm_c = temp_c + ewm_lag
    else:
        temp_c, ghi_c, wind_c = temp_eff, ghi, wind
        temp_ewm_c = temp_c + ewm_lag
    X = _design(hours.index, temp_c, ghi_c, wind_c, model.knots, model.tz, temp_ewm=temp_ewm_c, mode=model.mode)
    pred = np.clip(X @ model.coef + extrap, 0.0, 60.0)
    pred[~_features_ok(hours)] = np.nan
    return pd.Series(pred, index=hours.index, name="expected_min")


def _band(resid) -> tuple[float, float]:
    """Empirical 2.5 / 97.5 percent of daily residuals, after dropping clear outliers (an odd day in the
    training window must not widen the band). (0, 0) with no residuals."""
    r = np.asarray(resid, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0, 0.0
    if r.size >= 8:
        r = r[np.abs(standardise(r)) <= OUTLIER_Z]
    lo, hi = np.quantile(r, [0.025, 0.975])
    return float(lo), float(hi)


def expected_days(
    model: TowtModel,
    hours: pd.DataFrame,
    resid_daily: np.ndarray,
    *,
    precomputed_ewm: pd.Series | None = None,
) -> pd.DataFrame:
    """Per local day (naive date index): ``expected_min``, ``actual_min``, ``hours`` (judged hours),
    ``lo95``, ``hi95``. Only hours in the model's mode with known runtime and weather count, on both
    sides; days with fewer than 22 of them are left out. The band is the empirical 2.5 / 97.5 percent
    of ``resid_daily`` (training-day actual - expected) added to the expectation."""
    pred = predict_hours(model, hours, precomputed_ewm=precomputed_ewm)
    ok = _valid_mask(hours, model.mode, model.tz) & pred.notna().to_numpy()
    sel = hours[ok]
    dates = _local_dates(sel.index, model.tz)
    work = pd.DataFrame(
        {"expected_min": pred[ok].to_numpy(), "actual_min": sel["run_frac"].to_numpy(dtype="float64") * 60.0, "hours": 1},
        index=dates,
    )
    out = work.groupby(level=0).sum()
    out = out[out["hours"] >= MIN_HOURS_PER_DAY].copy()
    lo, hi = _band(resid_daily)
    out["lo95"] = np.maximum(out["expected_min"] + lo, 0.0)
    out["hi95"] = out["expected_min"] + hi
    out.index.name = "date"
    return out[["expected_min", "actual_min", "hours", "lo95", "hi95"]]


def forecast_runtime(model: TowtModel, forecast_hours: pd.DataFrame) -> pd.DataFrame:
    """Hourly expected runtime for forecast weather (UTC hour-start index; ``temp``, ``ghi``, ``wind``).
    Column ``expected_min``; NaN where the forecast lacks an input. Used by the cold-limit analysis."""
    return predict_hours(model, forecast_hours).to_frame()


# ---------------------------------------------------------------------------------- analysis
def _oof_residuals(hours: pd.DataFrame, valid: pd.DataFrame, mode: str, tz: str, days: list) -> pd.Series:
    """Daily residuals (actual - expected) of ``days`` with each 7-day block predicted by a model fitted
    on the other days."""
    dates = _local_dates(valid.index, tz)
    out: list[pd.Series] = []
    for i in range(0, len(days), BLOCK_DAYS):
        block = days[i:i + BLOCK_DAYS]
        rest = [d for d in days if d not in block]
        if len(rest) < MIN_PRIOR_DAYS:
            continue
        try:
            model = fit(hours, mode, tz, only_days=rest)
        except ValueError:
            continue
        ewm = _causal_ewm(hours, mode, model.sp_ref, model.sp_source, model.ewm_tau_h)
        table = expected_days(model, valid[dates.isin(block)], np.zeros(0), precomputed_ewm=ewm)
        out.append(table["actual_min"] - table["expected_min"])
    return pd.concat(out) if out else pd.Series(dtype="float64")


def drift_alarms(resid, expect, *, dates=None) -> list[int]:
    """Indices of CUSUM drift alarms on daily residuals ``resid`` (actual - expected minutes, in time order) with
    the expected minutes ``expect`` (see the module note); none before ``MIN_DRIFT_REFERENCE`` residuals.
    CUSUM runs strictly after the calibration reference window ``[:DRIFT_REFERENCE_DAYS]``."""
    r = np.asarray(resid, dtype="float64")
    if len(r) < MIN_DRIFT_REFERENCE:
        return []
    ref = r[:DRIFT_REFERENCE_DAYS]
    exp_ref = np.asarray(expect, dtype="float64")[:DRIFT_REFERENCE_DAYS]
    centre = float(np.median(ref))
    sigma = 1.4826 * float(np.median(np.abs(ref - centre)))
    sigma = max(sigma, 5.0, 0.04 * float(np.median(exp_ref)))
    ref_dates = None if dates is None else dates[:DRIFT_REFERENCE_DAYS]
    rho = min(max(lag1_autocorr(ref - centre, dates=ref_dates), 0.0), 0.9)
    sigma *= float(np.sqrt((1 + rho) / (1 - rho)))
    z = (r - centre) / sigma
    if len(z) <= DRIFT_REFERENCE_DAYS:
        return []
    return [DRIFT_REFERENCE_DAYS + i for i in cusum(z[DRIFT_REFERENCE_DAYS:], k=CUSUM_K, h=CUSUM_H)]


def _drift(hours: pd.DataFrame, valid: pd.DataFrame, mode: str, tz: str, days: list) -> list[str]:
    """Dates of CUSUM alarms on rolling-origin daily residuals (see the module note)."""
    if len(days) < MIN_PRIOR_DAYS + MIN_DRIFT_REFERENCE:
        return []
    dates = _local_dates(valid.index, tz)
    day_temp = pd.Series(_arrays(valid)[0], index=dates).groupby(level=0).mean()
    resid, expect, when = [], [], []
    for i in range(MIN_PRIOR_DAYS, len(days)):
        train = days[max(0, i - TRAIN_DAYS):i]
        seen = day_temp.reindex(train)
        t = day_temp.get(days[i], np.nan)
        if not (seen.min() - DRIFT_TEMP_MARGIN_F <= t <= seen.max() + DRIFT_TEMP_MARGIN_F):
            continue  # outside the weather the model was trained on: an extrapolation, not evidence of drift
        try:
            model = fit(hours, mode, tz, only_days=train)
        except ValueError:
            continue
        ewm = _causal_ewm(hours, mode, model.sp_ref, model.sp_source, model.ewm_tau_h)
        table = expected_days(model, valid[dates == days[i]], np.zeros(0), precomputed_ewm=ewm)
        if len(table) == 0:
            continue
        resid.append(float(table["actual_min"].iloc[0] - table["expected_min"].iloc[0]))
        expect.append(float(table["expected_min"].iloc[0]))
        when.append(days[i])
    return [when[i].date().isoformat() for i in drift_alarms(resid, expect, dates=when)]


def _modes_run(hours: pd.DataFrame) -> list[str]:
    """The modes with any runtime, the one that ran more first."""
    if "run_frac" not in hours.columns or "mode_name" not in hours.columns:
        return []
    minutes = {m: float(hours.loc[hours["mode_name"] == m, "run_frac"].sum()) for m in ("heat", "cool")}
    return [m for m in sorted(minutes, key=minutes.get, reverse=True) if minutes[m] > 0]


def _reason(days: pd.DataFrame, date: pd.Timestamp):
    if "excluded_reason" not in days.columns or date not in days.index:
        return None
    value = days.loc[date, "excluded_reason"]
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    return None if value is None or pd.isna(value) else str(value)


def _evaluate_mode(hours: pd.DataFrame, days: pd.DataFrame, tz: str, mode: str) -> AnalysisResult:
    """``evaluate`` for one mode."""
    valid = hours[_valid_mask(hours, mode, tz)]
    dates = _local_dates(valid.index, tz)
    per_day = pd.Series(1, index=dates).groupby(level=0).sum()
    usable = list(per_day.index[per_day >= MIN_HOURS_PER_DAY])
    train = [d for d in usable if _reason(days, d) is None]
    word = "heating" if mode == "heat" else "cooling"
    if len(train) < MIN_DAYS:
        return AnalysisResult.refuse(
            KIND, f"the expected-runtime model needs at least {MIN_DAYS} usable {word} days with weather since the last thermostat setting change; there are {len(train)} so far",
            n=len(train),
        )

    final_days = train[-TRAIN_DAYS:]
    holdout = train[-HOLDOUT_DAYS:]
    before = train[:-HOLDOUT_DAYS][-TRAIN_DAYS:]
    held = fit(hours, mode, tz, only_days=before)
    held_ewm = _causal_ewm(hours, mode, held.sp_ref, held.sp_source, held.ewm_tau_h)
    hold_rows = valid[dates.isin(holdout)]
    pred = predict_hours(held, hold_rows, precomputed_ewm=held_ewm)
    y = hold_rows["run_frac"].to_numpy(dtype="float64") * 60.0
    cv, bias = cv_rmse(y, pred.to_numpy(), 0), nmbe(y, pred.to_numpy(), 0)
    quality = grade(cv, bias, "hourly")

    model = fit(hours, mode, tz, only_days=final_days)
    model_ewm = _causal_ewm(hours, mode, model.sp_ref, model.sp_source, model.ewm_tau_h)
    oof = _oof_residuals(hours, valid, mode, tz, final_days)
    q_lo, q_hi = _band(oof)
    shown_days = usable[-SHOWN_DAYS:]
    table = expected_days(model, valid[dates.isin(shown_days)], oof.to_numpy(), precomputed_ewm=model_ewm)
    entries = []
    for date, row in table.iterrows():
        reason = _reason(days, date)
        actual, expected = float(row["actual_min"]), float(row["expected_min"])
        flag = None
        if reason is None or reason.startswith("tag:"):
            if actual > row["hi95"] and actual - expected >= FLAG_MIN_MIN:
                flag = "high"
            elif actual < row["lo95"] and expected - actual >= FLAG_MIN_MIN:
                flag = "low"
        entries.append({
            "date": date.date().isoformat(), "mode": mode, "actual": round(actual, 1), "expected": round(expected, 1),
            "lo": round(float(row["lo95"]), 1), "hi": round(float(row["hi95"]), 1), "flag": flag, "excluded": reason,
        })
    alarms = _drift(hours, valid, mode, tz, train)
    return AnalysisResult(
        kind=KIND, ok=True, n=len(final_days), grade=quality,
        values={"train_days": float(len(final_days)), "band_lo_min": q_lo, "band_hi_min": q_hi},
        intervals={"daily_band_min": (q_lo, q_hi)},
        metrics={"cv_rmse_hourly": cv, "nmbe_hourly": bias},
        details={"days": entries, "cusum_alarms": alarms, "holdout_days": len(holdout), "dropped_days": model.dropped_days},
    )


def _summary(r: AnalysisResult) -> dict:
    """One mode's line in ``details.modes``."""
    if not r.ok:
        return {"ok": False, "n": r.n, "message": r.refusal}
    return {"ok": True, "n": r.n, "grade": r.grade, **r.values, **r.metrics,
            "cusum_alarms": r.details["cusum_alarms"], "holdout_days": r.details["holdout_days"]}


def evaluate(hours: pd.DataFrame, days: pd.DataFrame, tz: str = DEFAULT_TZ) -> AnalysisResult:
    """Expected vs actual (kind ``expected``), heating and cooling; see the module note. Refuses when neither mode has 28
    usable days."""
    if len(hours) == 0 or not set(_FEATURES) <= set(hours.columns):
        return AnalysisResult.refuse(KIND, "no hourly thermostat and weather data yet; the expected-runtime model needs at least 28 days")
    modes = _modes_run(hours)
    if not modes:
        return AnalysisResult.refuse(KIND, "no heating or cooling runtime recorded yet; the expected-runtime model needs at least 28 days of it")
    results = {m: _evaluate_mode(hours, days, tz, m) for m in modes}
    judged = [m for m in modes if results[m].ok]
    if not judged:
        return results[modes[0]]
    main = results[judged[0]]
    entries = sorted((e for m in judged for e in results[m].details["days"]), key=lambda e: e["date"])
    return AnalysisResult(
        kind=KIND, ok=True, n=main.n, grade=main.grade,
        values={**main.values, "flagged_days": float(sum(e["flag"] is not None for e in entries))},
        intervals=main.intervals, metrics=main.metrics,
        details={
            "mode": judged[0], "days": entries,
            "cusum_alarms": sorted({a for m in judged for a in results[m].details["cusum_alarms"]}),
            "holdout_days": main.details["holdout_days"],
            "dropped_days": sorted({d for m in judged for d in results[m].details["dropped_days"]}),
            "modes": {m: _summary(r) for m, r in results.items()},
        },
    )


def expected_vs_actual(inp) -> AnalysisResult:
    """Engine entry point: ``evaluate`` on the window's hourly frame and day rows."""
    return evaluate(inp.hours, inp.days, inp.settings.get("tz") or DEFAULT_TZ)


def run_expected(inp) -> AnalysisResult:
    """Registered analysis: the expected-vs-actual result, and tag suggestions for the last two weeks
    stored as a side effect (a failure there never costs the result)."""
    result = expected_vs_actual(inp)
    try:
        from hvac.analysis import engine

        tz = inp.settings.get("tz") or DEFAULT_TZ
        today = pd.Timestamp(inp.end).tz_convert(tz).tz_localize(None).normalize() if pd.Timestamp(inp.end).tzinfo else pd.Timestamp(inp.end).normalize()
        days = inp.days[(inp.days.index < today) & (inp.days.index >= today - pd.Timedelta(days=SUGGEST_LOOKBACK_DAYS))]
        gaps = load_gaps(inp.conn, inp.start, inp.end)
        cold_limit_f = None
        for lim_kind in ("cold_limit_phys", "cold_limit_emp"):
            lim_res = engine.latest(inp.conn, lim_kind)
            if lim_res is not None and lim_res.ok and lim_res.values.get("limit_f") is not None:
                val = float(lim_res.values["limit_f"])
                if math.isfinite(val):
                    cold_limit_f = val
                    break
        found = tagging.suggest(
            days, inp.samples, inp.cycles, gaps, result,
            weather_1h=inp.weather_1h, tz=tz, cold_limit_f=cold_limit_f,
        )
        tagging.store_suggestions(inp.conn, found)
    except Exception:
        log.exception("tag suggestions failed")
    return result
