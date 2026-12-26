"""Cold limit, hold time and the 7-day "will it keep up" forecast (spec 6.8).

Two independent estimates of the outdoor temperature below which the heat pump can no longer hold the
setpoint (cold limit):

* ``empirical``: the hours the house actually lived through. Sun-free hours (``sun_elevation < 0``, so no solar
  gain) in heating with the outdoor temperature below the heating balance point, the setpoint held at the comfort
  setpoint (within ``HELD_SP_F``, at the start of the hour and the next) and not within ``RECOVERY_GRACE_H`` hours
  of a setpoint rise: a setback hour needs less heat and a recovery hour runs flat out at mild temperatures, and
  either bends the line (with a 23:00-06:00 setback the limit came out 3-7 F too warm). A linear 0.9-quantile
  regression of the fraction of the hour the equipment ran on the outdoor temperature; the limit is where that
  line reaches 1.0 (the equipment would run flat out for 90 percent of such hours). The interval is a bootstrap
  that resamples blocks of ``BOOT_BLOCK_DAYS`` local days (cold spells last days). It needs real cold: below 100
  qualifying hours, or 12 hours under 30 F, it refuses and says how many more are needed.
* ``physical``: the fitted thermal model (``rc_heat``). In steady state with no sun and no wind the heat the
  house loses, ``k_ua (setpoint - To) - g_night``, equals what the heat pump delivers, ``q0 + q1 (To - 32)``
  (all per unit of air capacitance, degF/h); the limit is the To where they cross. A second value adds 10 mph of
  wind. The interval samples the parameters from their (stored) covariance. Delivered heat is learned from
  normal cycling, so the true full-speed limit may be colder: the estimate is conservative.

``hold_time`` runs the model with the equipment off, and ``forecast`` runs the next 7 days of the forecast
through both the expected-runtime model (TOWT) and the thermal model under the setpoints of the same hours one
week earlier. The thermostat's own recoveries from a setback are normal, so an hour counts as a real shortfall only
once ``RECOVERY_GRACE_H`` hours have passed since the setpoint was raised.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import threading
import time
import warnings
from collections import OrderedDict
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import optimize, special
from statsmodels.regression.quantile_regression import QuantReg

from hvac import config
from hvac.analysis import rc_model, towt
from hvac.analysis.frames import as_utc_ts, hourly_frame, load_gaps, load_samples
from hvac.analysis.stats import AnalysisResult, bootstrap_interval
from hvac.analysis.direction import effective_mode_name
from hvac.weather.store import LINEAR_COLUMNS, load_weather

log = logging.getLogger(__name__)

EMPIRICAL = "cold_limit_emp"
PHYSICAL = "cold_limit_phys"
DEFAULT_TZ = "America/New_York"

MIN_HOURS = 100                 # sun-free heating hours below the balance point
MIN_COLD_HOURS = 12             # of which this many below COLD_F
COLD_F = 30.0
MIN_CANNOT_HOLD_HOURS = 5       # flagged & unflagged hours needed for logistic cannot-hold fit
CANNOT_HOLD_RUN_FRAC = 0.98
CANNOT_HOLD_DEFICIT_F = 1.0
CANNOT_HOLD_STABLE_H = 3
QUANTILE_MIN_DUTY = 0.3         # legacy constant retained for callers
QUANTILE_COLD_OFFSET_F = 15.0   # legacy constant retained for callers
QUANTILE_TEMP_MARGIN_F = 3.0    # predictor-only margin past balance point (avoids outcome-truncation bias)
QUANTILE = 0.9
N_BOOT = 200
N_DRAWS = 500
DEFAULT_BALANCE_F = 60.0        # when the heating change-point model has not run (or is only an early estimate)
WIND_MPH = 10.0
HOLD_DROP_F = 10.0
HOLD_MAX_H = 72
FORECAST_DAYS = 7
MIN_FORECAST_H = 24             # the forecast must reach at least this far ahead to be judged
TRAIN_DAYS = 60                 # hours used to fit the expected-runtime model for the forecast
DEFICIT_ALERT_F = 2.0
ALERT_HORIZON_H = 24
RECOVERY_GRACE_H = 3
RAISE_F = 1.0                   # a setpoint rise of at least this starts a recovery
HELD_SP_F = 1.0                 # empirical: an hour counts when its setpoint is this close to the comfort setpoint
BOOT_BLOCK_DAYS = 3
INTERVAL = (2.5, 97.5)
_NOTE_PHYS = (
    "delivered heat is learned from normal cycling, so the true full-speed limit may be colder (this estimate is conservative)"
)
_FEATURES = ("temp", "wind", "ghi", "wall_n", "wall_e", "wall_s", "wall_w")


def _grade_by_width(lo: float, hi: float) -> str:
    """No hold-out here, so the grade follows how well the data pins the limit down (never "A": it is an extrapolation)."""
    width = hi - lo
    if not math.isfinite(width):
        return "insufficient"
    return "B" if width <= 8.0 else "C" if width <= 16.0 else "insufficient"


# ---------------------------------------------------------------------------------- empirical
def _held_at_comfort(hours: pd.DataFrame) -> pd.Series:
    """True for hours whose heating setpoint is at the comfort setpoint (within ``HELD_SP_F``) at the start of the
    hour and of the next one, and that are not within ``RECOVERY_GRACE_H`` hours of a setpoint rise of at least
    ``RAISE_F``. All True when no setpoint is recorded (nothing to tell a setback by)."""
    idx = pd.DatetimeIndex(hours.index)
    if "heat_sp" not in hours.columns:
        return pd.Series(True, index=idx)
    sp = pd.Series(pd.to_numeric(hours["heat_sp"], errors="coerce").to_numpy(dtype="float64"), index=idx)
    comfort = comfort_setpoint(hours)
    if comfort is None:
        return pd.Series(True, index=idx)
    one = pd.Timedelta(hours=1)
    nxt = sp.reindex(idx + one).to_numpy()
    nxt = np.where(np.isfinite(nxt), nxt, sp.to_numpy())  # the last hour (or one before a gap): its own value
    held = (np.abs(sp.to_numpy() - comfort) <= HELD_SP_F) & (np.abs(nxt - comfort) <= HELD_SP_F)
    # a rise seen at the start of hour H happened during H-1; H-1 .. H-1+GRACE are catching up (label-based: gaps are fine)
    rise = (sp - sp.reindex(idx - one).to_numpy()) >= RAISE_F
    recovering = np.zeros(len(idx), dtype=bool)
    for k in range(-1, RECOVERY_GRACE_H):
        recovering |= rise.reindex(idx - k * one, fill_value=False).to_numpy(dtype=bool)
    return pd.Series(held & ~recovering, index=idx)


def _qualifying(hours: pd.DataFrame, balance_point: float) -> pd.DataFrame:
    """Sun-free hours in heating, known runtime, below the balance point, setpoint held at comfort and not
    recovering (``_held_at_comfort``): columns ``run_frac`` and ``temp``."""
    need = {"run_frac", "temp", "sun_elevation", "mode_name"}
    if len(hours) == 0 or not need <= set(hours.columns):
        return pd.DataFrame({"run_frac": [], "temp": []}, dtype="float64")
    temp = pd.to_numeric(hours["temp"], errors="coerce")
    ok = (
        (hours["mode_name"] == "heat") & hours["run_frac"].notna() & temp.notna()
        & (pd.to_numeric(hours["sun_elevation"], errors="coerce") < 0) & (temp < balance_point)
        & _held_at_comfort(hours).to_numpy()
    )
    return pd.DataFrame({"run_frac": hours.loc[ok, "run_frac"].astype("float64"), "temp": temp[ok].astype("float64")})


def _quantile_limit(temp: np.ndarray, run: np.ndarray) -> tuple[float, float, float] | None:
    """(limit, intercept, slope) of the 0.9-quantile line, or None when runtime does not rise as it gets colder."""
    X = np.column_stack([np.ones(len(temp)), temp])
    with warnings.catch_warnings():  # the IRLS solver warns when it stops at its iteration cap; the line is still usable
        warnings.simplefilter("ignore")
        a, b = QuantReg(run, X).fit(q=QUANTILE, max_iter=500).params
    if not (math.isfinite(a) and math.isfinite(b)) or b > -1e-4:
        return None
    return float((1.0 - a) / b), float(a), float(b)


def _detect_indoor_step(ti: np.ndarray) -> float:
    """Auto-detect indoor sensor resolution (1.0 F for integer thermostats, else 0.1 F) from finite nonzero steps."""
    yf = ti[np.isfinite(ti)]
    if len(yf) == 0:
        return 1.0
    is_int = float(np.mean(np.abs(yf - np.round(yf)) < 1e-2)) > 0.95
    diffs = np.abs(np.diff(yf))
    nz = diffs[diffs > 1e-4]
    if len(nz) == 0:
        return 1.0 if is_int else 0.1
    return 1.0 if (float(np.median(nz)) >= 0.8 or float(np.min(nz)) >= 0.8) else 0.1


def _cannot_hold_flags(hours: pd.DataFrame, mode: str = "heat") -> pd.Series:
    """1.0 for hours where the compressor could not hold setpoint, 0.0 where it held, and NaN where indoor_temp,
    setpoint or run_frac is missing (or strip-assisted recovery obscures compressor capacity).

    Requires ``run_frac >= 0.98``, setpoint unchanged for the previous 3 hours, indoor temperature not recovering over
    the hour (``ti_end <= ti_start`` for heat, ``ti_end >= ti_start`` for cool), and either ``deficit >= max(2*delta_t, 1.0)``
    or (in heating) sustained auxiliary heat ``aux_frac >= 0.25`` at ``run_frac >= 0.98`` with non-rising ``Ti``."""
    idx = pd.DatetimeIndex(hours.index)
    sp_col = "heat_sp" if mode == "heat" else "cool_sp"
    need = {"run_frac", "indoor_temp", sp_col}
    if len(hours) == 0 or not need <= set(hours.columns):
        return pd.Series(np.nan, index=idx, dtype="float64")
    run = pd.to_numeric(hours["run_frac"], errors="coerce").to_numpy(dtype="float64")
    ti_s = pd.Series(pd.to_numeric(hours["indoor_temp"], errors="coerce").to_numpy(dtype="float64"), index=idx)
    ti = ti_s.to_numpy(dtype="float64")
    sp = pd.Series(pd.to_numeric(hours[sp_col], errors="coerce").to_numpy(dtype="float64"), index=idx)
    sp_v = sp.to_numpy(dtype="float64")

    known_obs = np.isfinite(run) & np.isfinite(ti) & np.isfinite(sp_v)
    delta_t = _detect_indoor_step(ti)
    deficit_req = max(2.0 * delta_t, CANNOT_HOLD_DEFICIT_F)

    one = pd.Timedelta(hours=1)
    stable = np.isfinite(sp_v)
    for k in range(1, CANNOT_HOLD_STABLE_H + 1):
        prev = sp.reindex(idx - k * one).to_numpy(dtype="float64")
        stable &= np.isfinite(prev) & (np.abs(prev - sp_v) < 1e-6)

    ti_next = ti_s.reindex(idx + one).to_numpy(dtype="float64")
    if "temp_steps" in hours.columns:
        ti_end = ti_next.copy()
        missing_next = ~np.isfinite(ti_end)
        if np.any(missing_next):
            steps_col = hours["temp_steps"].to_list()
            for i in np.nonzero(missing_next)[0]:
                lst = steps_col[i]
                if lst:
                    ti_end[i] = float(lst[-1][2])
        ti_end = np.where(np.isfinite(ti_end), ti_end, ti)
    else:
        ti_end = np.where(np.isfinite(ti_next), ti_next, ti)

    if mode == "heat":
        ti_low = np.minimum(ti, ti_end)
        missed = known_obs & (ti_low <= sp_v - deficit_req + 1e-9)
        not_recovering = ti_end <= ti + 1e-6
        if "aux_frac" in hours.columns:
            aux = pd.to_numeric(hours["aux_frac"], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
        elif "aux_power" in hours.columns:
            aux = pd.to_numeric(hours["aux_power"].astype("object"), errors="coerce").fillna(0.0).to_numpy(dtype="float64")
        else:
            aux = np.zeros(len(idx), dtype="float64")
        aux_exhausted = known_obs & (run >= CANNOT_HOLD_RUN_FRAC) & (aux >= 0.25) & not_recovering & stable
        flagged = (known_obs & (run >= CANNOT_HOLD_RUN_FRAC) & missed & not_recovering & stable) | aux_exhausted
        # On 1 F integer sensors, 1*delta_t deficit at >= 98% duty is inside the rounding deadband (ambiguous).
        quant_ambig = (
            (delta_t >= 0.5) & known_obs & ~flagged & (run >= CANNOT_HOLD_RUN_FRAC)
            & not_recovering & stable & (ti_low <= sp_v - delta_t + 1e-9)
        )
        # Strip-assisted recovery or strip-assisted holding does not count as compressor holding (0.0).
        strip_obscured = (aux >= 0.05) & ~flagged
        out = np.where(~known_obs | strip_obscured | quant_ambig, np.nan, np.where(flagged, 1.0, 0.0))
    else:
        ti_high = np.maximum(ti, ti_end)
        missed = known_obs & (ti_high >= sp_v + deficit_req - 1e-9)
        not_recovering = ti_end >= ti - 1e-6
        flagged = known_obs & (run >= CANNOT_HOLD_RUN_FRAC) & missed & not_recovering & stable
        quant_ambig = (
            (delta_t >= 0.5) & known_obs & ~flagged & (run >= CANNOT_HOLD_RUN_FRAC)
            & not_recovering & stable & (ti_high >= sp_v + delta_t - 1e-9)
        )
        out = np.where(~known_obs | quant_ambig, np.nan, np.where(flagged, 1.0, 0.0))
    return pd.Series(out, index=idx, dtype="float64")


def _logistic_limit(temp: np.ndarray, flagged: np.ndarray, direction: str = "cold") -> tuple[float, float, float] | tuple[None, str]:
    """Fit logistic P(flag | temp) = sigmoid(a + b * temp) and return ``(limit_f, a, b)`` at P = 0.5.

    ``direction``: ``"cold"`` expects ``b < 0``; ``"hot"`` expects ``b > 0``.
    Returns ``(None, reason)`` when there are too few flagged/unflagged hours or the slope has the wrong sign."""
    ok = np.isfinite(temp) & np.isfinite(flagged)
    t = np.asarray(temp[ok], dtype="float64")
    y = np.asarray(flagged[ok], dtype="float64")
    n_flag = int((y >= 0.5).sum())
    n_unflag = int((y < 0.5).sum())
    if n_flag < MIN_CANNOT_HOLD_HOURS or n_unflag < MIN_CANNOT_HOLD_HOURS:
        return None, (
            f"only {n_flag} cannot-hold hour(s) and {n_unflag} holding hour(s); "
            f"at least {MIN_CANNOT_HOLD_HOURS} of each are needed"
        )
    mu = float(t.mean())
    scale = float(t.std())
    if scale < 1e-6:
        return None, "outdoor temperature has no spread across the hours"
    tc = (t - mu) / scale

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = params[0] + params[1] * tc
        p = special.expit(z)
        nll = float(
            np.sum(np.maximum(z, 0.0) - y * z + np.log1p(np.exp(-np.abs(z))))
            + 0.01 * (params[0] ** 2 + params[1] ** 2)
        )
        diff = p - y
        grad = np.array([float(np.sum(diff) + 0.02 * params[0]), float(np.sum(diff * tc) + 0.02 * params[1])], dtype="float64")
        return nll, grad

    init_b = -1.0 if direction == "cold" else 1.0
    res = optimize.minimize(nll_and_grad, np.array([0.0, init_b]), jac=True, method="BFGS")
    if not res.success:
        return None, "logistic fit did not converge"
    a_c, b_c = float(res.x[0]), float(res.x[1])
    b = b_c / scale
    a = a_c - b * mu
    if not (math.isfinite(a) and math.isfinite(b)):
        return None, "logistic fit did not converge"
    if direction == "cold" and b >= -1e-4:
        return None, "cannot-hold frequency does not rise as it gets colder"
    if direction == "hot" and b <= 1e-4:
        return None, "cannot-hold frequency does not rise as it gets hotter"
    limit = -a / b
    return float(limit), float(a), float(b)


def empirical(hours: pd.DataFrame, balance_point: float | None = None, tz: str = DEFAULT_TZ, n_boot: int = N_BOOT, seed: int = 0) -> AnalysisResult:
    """Cold limit from the hours themselves (kind ``cold_limit_emp``); see the module note.

    For inverter heat pumps, duty = 1.0 means continuous running, not necessarily inability to hold setpoint.
    Computes both:
    * ``continuous_run_f``: where the q90 duty line (fitted on hours with duty > 0.3 or To < BP - 15 F) reaches 1.0.
    * ``cannot_hold_f``: where logistic P(run_frac >= 0.98 and indoor <= sp - 1 F, setpoint unchanged 3h | To) = 0.5.
    ``limit_f`` is ``cannot_hold_f`` when available, otherwise ``continuous_run_f``, tagged by ``details["limit_kind"]``."""
    bp = DEFAULT_BALANCE_F if balance_point is None or not math.isfinite(balance_point) else float(balance_point)
    q = _qualifying(hours, bp)
    n, cold = len(q), int((q["temp"] < COLD_F).sum())
    if n < MIN_HOURS or cold < MIN_COLD_HOURS:
        needs = []
        if n < MIN_HOURS:
            needs.append(f"{MIN_HOURS - n} more sun-free heating hours")
        if cold < MIN_COLD_HOURS:
            needs.append(f"{MIN_COLD_HOURS - cold} more hours below {COLD_F:.0f} °F")
        return AnalysisResult.refuse(
            EMPIRICAL, f"{n} sun-free heating hours below {bp:.0f} °F at the usual setpoint so far (setback and recovery hours do not count), "
                       f"{cold} of them below {COLD_F:.0f} °F; need " + " and ".join(needs), n=n)
    # Filter strictly on predictor temperature below balance point (no dependent-variable run_frac truncation bias)
    q_fit = q[q["temp"] < bp - QUANTILE_TEMP_MARGIN_F]
    if len(q_fit) < 20:
        q_fit = q
    temp, run = q_fit["temp"].to_numpy(), q_fit["run_frac"].to_numpy()
    fitted = _quantile_limit(temp, run)
    if fitted is None:
        return AnalysisResult.refuse(EMPIRICAL, "the heat pump does not run more as it gets colder in this data, so no limit can be read from it", n=n)
    cont_limit, a, b = fitted
    days = pd.DatetimeIndex(q_fit.index).tz_convert(tz).tz_localize(None).normalize()
    _, uniques = pd.factorize(days)
    day_no = ((days - days.min()) // pd.Timedelta(days=1)).to_numpy() // BOOT_BLOCK_DAYS  # calendar blocks of local days
    block_codes, block_uniques = pd.factorize(day_no)
    rows_by_day = [np.nonzero(block_codes == k)[0] for k in range(len(block_uniques))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(rows_by_day), len(rows_by_day))
        idx = np.concatenate([rows_by_day[i] for i in pick])
        got = _quantile_limit(temp[idx], run[idx])
        if got is not None:
            draws.append(got[0])
    intervals: dict[str, tuple[float, float]] = {}
    if len(draws) >= 0.8 * n_boot:
        if len(rows_by_day) >= 2:
            lo, hi = bootstrap_interval(draws, cont_limit, len(rows_by_day), level=0.95, robust=True)
        else:
            lo, hi = np.percentile(draws, INTERVAL)
        intervals["continuous_run_f"] = (float(lo), float(hi))

    # Cannot-hold logistic limit on qualifying heating hours with finite indoor/setpoint flags
    ch_flags_all = _cannot_hold_flags(hours, mode="heat")
    ch_in_q = ch_flags_all.reindex(q.index).to_numpy(dtype="float64")
    ch_n = int(np.sum(np.isfinite(ch_in_q) & (ch_in_q >= 0.5)))
    ch_temp_all = q["temp"].to_numpy()
    ch_res = _logistic_limit(ch_temp_all, ch_in_q, direction="cold")
    ch_limit: float | None = None
    ch_reason: str | None = None
    if ch_res[0] is not None:
        ch_limit = ch_res[0]
        limit = ch_limit
        limit_kind = "cannot_hold"
        ch_ok = np.isfinite(ch_temp_all) & np.isfinite(ch_in_q)
        ch_t_fin, ch_y_fin = ch_temp_all[ch_ok], ch_in_q[ch_ok]
        ch_days = pd.DatetimeIndex(q.index[ch_ok]).tz_convert(tz).tz_localize(None).normalize()
        ch_day_no = ((ch_days - ch_days.min()) // pd.Timedelta(days=1)).to_numpy() // BOOT_BLOCK_DAYS
        ch_bc, ch_bu = pd.factorize(ch_day_no)
        ch_rows = [np.nonzero(ch_bc == k)[0] for k in range(len(ch_bu))]
        ch_draws = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(ch_rows), len(ch_rows))
            idx = np.concatenate([ch_rows[i] for i in pick])
            got = _logistic_limit(ch_t_fin[idx], ch_y_fin[idx], direction="cold")
            if got[0] is not None:
                ch_draws.append(got[0])
        if len(ch_draws) >= 0.5 * n_boot:
            if len(ch_rows) >= 2:
                lo, hi = bootstrap_interval(ch_draws, ch_limit, len(ch_rows), level=0.95, robust=True)
            else:
                lo, hi = np.percentile(ch_draws, INTERVAL)
            intervals["cannot_hold_f"] = (float(lo), float(hi))
            intervals["limit_f"] = (float(lo), float(hi))
    else:
        ch_reason = ch_res[1]
        limit = cont_limit
        limit_kind = "continuous_run"
        if "continuous_run_f" in intervals:
            intervals["limit_f"] = intervals["continuous_run_f"]

    coldest = float(q["temp"].min())
    values: dict[str, float | None] = {
        "limit_f": limit,
        "continuous_run_f": cont_limit,
        "cannot_hold_f": ch_limit,
        "intercept": a,
        "slope_per_f": b,
        "n_hours": float(n),
        "n_cold_hours": float(cold),
        "n_cannot_hold_hours": float(ch_n),
        "coldest_f": coldest,
    }
    details: dict = {
        "limit_kind": limit_kind,
        "continuous_run_f": cont_limit,
        "cannot_hold_f": ch_limit,
        "cannot_hold_hours": ch_n,
        "cannot_hold_reason": ch_reason,
        "q_fit_hours": int(len(q_fit)),
        "balance_point_f": bp,
        "extrapolated": bool(limit < coldest),
        "boot_draws": len(draws),
        "boot_block_days": BOOT_BLOCK_DAYS,
        "comfort_setpoint_f": comfort_setpoint(hours),
        "note": (
            f"limit_kind={limit_kind}: "
            + ("cannot-hold setpoint limit (logistic P=0.5 where run_frac >= 0.98 and indoor <= sp - 1 F outside recovery)"
               if limit_kind == "cannot_hold"
               else "continuous-run temperature (q90 duty reaches 100%; for an inverter this means running continuously, not necessarily falling behind)")
            + ("; colder than any hour seen so far, so it is an extrapolation" if limit < coldest else "; within the temperatures seen so far")
        ),
    }
    return AnalysisResult(
        kind=EMPIRICAL, ok=True, n=int(len(uniques)),
        grade=_grade_by_width(*intervals["limit_f"]) if "limit_f" in intervals else "insufficient",
        values=values,
        intervals=intervals,
        details=details,
    )


# ---------------------------------------------------------------------------------- physical
def _limit_from(theta: np.ndarray, setpoint: float, wind: float) -> np.ndarray:
    """Outdoor temperature where heat loss equals heat delivered, for one parameter vector or a matrix of them
    (rows); NaN where the heat output does not fall faster than the loss rises."""
    th = np.atleast_2d(theta)
    P = rc_model.P
    k = th[:, P["k_ua"]] + th[:, P["k_inf"]] * wind
    denom = k + th[:, P["q1"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (k * setpoint - th[:, P["g_night"]] - th[:, P["q0"]] + 32.0 * th[:, P["q1"]]) / denom
    return np.where(denom > 1e-9, out, np.nan)


def _sample_theta(fit: rc_model.RCFit, n: int, seed: int) -> np.ndarray:
    """``n`` parameter vectors from N(theta, cov), clipped to physical parameter bounds. Rows of unknown variance
    are held fixed; a covariance that is not positive semi-definite is repaired by clipping negative eigenvalues."""
    theta = fit.theta()
    cov = np.nan_to_num(np.asarray(fit.cov, dtype="float64"))
    cov = (cov + cov.T) / 2
    w, v = np.linalg.eigh(cov)
    root = v * np.sqrt(np.clip(w, 0.0, None))
    z = np.random.default_rng(seed).standard_normal((n, len(theta)))
    sample = theta + z @ root.T
    sp = rc_model._space(fit.mode)
    fixed = np.diag(cov) <= 0.0
    sample = np.clip(sample, sp.lo[None, :], sp.hi[None, :])
    sample[:, fixed] = theta[fixed]
    return sample


def physical(fit: rc_model.RCFit, setpoint: float, n_draws: int = N_DRAWS, seed: int = 0) -> AnalysisResult:
    """Cold limit from the fitted thermal model at ``setpoint`` (kind ``cold_limit_phys``); see the module note."""
    theta = fit.theta()
    base = float(_limit_from(theta, setpoint, 0.0)[0])
    windy = float(_limit_from(theta, setpoint, WIND_MPH)[0])
    if not math.isfinite(base):
        return AnalysisResult.refuse(PHYSICAL, "the fitted heat output rises with the cold at least as fast as the heat loss does, so the model never reaches a temperature where the heat pump falls behind")
    sample = _sample_theta(fit, n_draws, seed)
    intervals: dict[str, tuple[float, float]] = {}
    for key, wind, centre in (("limit_f", 0.0, base), ("limit_wind10_f", WIND_MPH, windy)):
        d = _limit_from(sample, setpoint, wind)
        d = d[np.isfinite(d)]
        if len(d) >= 0.8 * n_draws and math.isfinite(centre):
            lo, hi = np.percentile(d, INTERVAL)
            intervals[key] = (float(lo), float(hi))
    return AnalysisResult(
        kind=PHYSICAL, ok=True, n=int(fit.n_obs),
        grade=_grade_by_width(*intervals["limit_f"]) if "limit_f" in intervals else "insufficient",
        values={"limit_f": base, "limit_wind10_f": windy if math.isfinite(windy) else None, "setpoint_f": float(setpoint)},
        intervals=intervals,
        details={"structure": fit.structure, "draws": n_draws, "note": _NOTE_PHYS},
    )


# ---------------------------------------------------------------------------------- hold time
def hold_time(fit: rc_model.RCFit, ti0: float, to: float, drop_f: float = HOLD_DROP_F, wind: float = 0.0) -> float | None:
    """Hours for the house to fall ``drop_f`` degrees from a reading of ``ti0`` with the equipment off, at a
    constant outdoor temperature ``to``, wind ``wind`` mph, no sun and night-time internal gains; None if it never does in 72 h."""
    n = int(HOLD_MAX_H * 12)
    c_off = fit.params["c_off"]
    start = float(ti0) - c_off  # the model's air temperature behind that reading
    sim = rc_model.simulate(
        fit, np.full(n, float(to)), np.full(n, float(wind)), np.zeros((n, 5)), np.zeros(n, dtype=int), np.full(n, float(ti0)),
        (start, start), "heat", heat_on=False, substeps=1,
    )
    below = np.nonzero(sim.ti <= start - drop_f)[0]
    if len(below) == 0:
        return None
    k = int(below[0])
    if k == 0:
        return 0.0
    hi, lo = sim.ti[k - 1], sim.ti[k]
    frac = (hi - (start - drop_f)) / (hi - lo) if hi > lo else 1.0
    return float((k - 1 + frac) * rc_model.DT_H)


# ---------------------------------------------------------------------------------- forecast
def _hourly_to_5min(frame: pd.DataFrame, columns, start: pd.Timestamp) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """The hourly frame (row H = [H, H+1h)) held constant on a 5-minute grid from ``start`` to its end."""
    end = frame.index[-1] + pd.Timedelta(hours=1)
    idx = pd.date_range(start, end, freq="5min", inclusive="left")
    held = frame.reindex(idx.floor("1h"))
    return idx, {c: held[c].to_numpy(dtype="float64") for c in columns}


def forecast(
    fit: rc_model.RCFit, model_towt: towt.TowtModel | None, forecast_hours: pd.DataFrame, x0: tuple[float, float],
    setpoint_schedule: pd.Series, start: datetime | None = None, tz: str = DEFAULT_TZ,
) -> pd.DataFrame:
    """The next days hour by hour. ``forecast_hours``: UTC hour-start index (row H = [H, H+1h)) with ``temp``,
    ``wind``, ``ghi`` and ``wall_n/e/s/w``, complete. ``x0``: the model's (air, mass) temperatures at ``start``
    (default: the first hour). ``tz`` sets the clock the internal-gain periods follow. ``setpoint_schedule``: heating setpoint by time (held until the next entry).

    Columns: the weather (``temp``, ``wind``, ``ghi``), ``expected_min`` (TOWT; NaN without a model),
    ``sim_min`` (runtime the thermal model needs under the schedule), ``setpoint_f``, ``sim_indoor_f`` (mean
    simulated reading), ``deficit_f = max(0, setpoint - sim_indoor)`` and ``recovering`` (within
    ``RECOVERY_GRACE_H`` hours after the setpoint was raised: catching up after a setback is normal)."""
    if len(forecast_hours) == 0:
        raise ValueError("the forecast has no hours")
    fh = forecast_hours.copy()
    fh.index = pd.DatetimeIndex(fh.index).as_unit("ns")
    if not np.isfinite(fh[list(_FEATURES)].to_numpy(dtype="float64")).all():
        raise ValueError("the forecast weather is incomplete")
    t0 = fh.index[0] if start is None else as_utc_ts(start).floor("5min").as_unit("ns")
    idx, arr = _hourly_to_5min(fh, _FEATURES, t0)
    n = len(idx)
    sched = setpoint_schedule.astype("float64").sort_index()
    sched.index = pd.DatetimeIndex(sched.index).as_unit("ns")
    sp = sched.reindex(sched.index.union(idx)).ffill().bfill().reindex(idx).to_numpy()
    if not np.isfinite(sp).all():
        raise ValueError("the setpoint schedule is empty")
    sun = np.column_stack([arr["wall_n"], arr["wall_e"], arr["wall_s"], arr["wall_w"], arr["ghi"]])
    period = rc_model._period_of(idx, tz)
    sim = rc_model.simulate(fit, arr["temp"], arr["wind"], sun, period, sp, x0, "heat", index=idx)
    reading = pd.Series(sim.ti + fit.params["c_off"], index=idx)
    hours = fh.index[fh.index >= idx[0].floor("1h")]
    out = pd.DataFrame(index=hours)
    out["temp"], out["wind"], out["ghi"] = fh.loc[hours, "temp"], fh.loc[hours, "wind"], fh.loc[hours, "ghi"]
    out["expected_min"] = towt.forecast_runtime(model_towt, fh.loc[hours]).to_numpy()[:, 0] if model_towt is not None else np.nan
    out["sim_min"] = sim.runtime_min_per_hour.reindex(hours).to_numpy()
    out["setpoint_f"] = pd.Series(sp, index=idx).groupby(idx.floor("1h")).first().reindex(hours).to_numpy()
    out["sim_indoor_f"] = reading.groupby(idx.floor("1h")).mean().reindex(hours).to_numpy()
    out["deficit_f"] = np.maximum(0.0, out["setpoint_f"].to_numpy() - out["sim_indoor_f"].to_numpy())
    rise = np.diff(out["setpoint_f"].to_numpy(), prepend=out["setpoint_f"].iloc[0]) >= RAISE_F
    recovering = np.zeros(len(out), dtype=bool)
    for i in np.nonzero(rise)[0]:
        recovering[i:i + RECOVERY_GRACE_H] = True
    out["recovering"] = recovering
    out.index.name = "ts"
    return out


def setpoint_from_history(hours: pd.DataFrame, index: pd.DatetimeIndex, current: float | None = None, days: int = 7) -> pd.Series:
    """The heating setpoint at each hour of ``index`` taken from the same hour ``days`` days earlier
    (``hours``: the hourly frame). Hours with no record take the nearest known value, else ``current``."""
    sp = pd.to_numeric(hours["heat_sp"], errors="coerce") if "heat_sp" in hours.columns else pd.Series(dtype="float64")
    src = sp.reindex(pd.DatetimeIndex(index) - pd.Timedelta(days=days))
    out = pd.Series(src.to_numpy(), index=index, dtype="float64").ffill().bfill()
    if current is not None:
        out = out.fillna(float(current))
    return out


def load_forecast_hours(conn, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Weather for the hours [start, end) as ``hourly_frame`` aligns it: row H describes [H, H+1h)."""
    first = as_utc_ts(start).floor("1h").as_unit("ns")
    last = as_utc_ts(end).ceil("1h").as_unit("ns")
    wx = load_weather(conn, first - pd.Timedelta(hours=1), last + pd.Timedelta(hours=2), "1h")
    wx.index = pd.DatetimeIndex(wx.index).as_unit("ns")
    idx = pd.date_range(first, last, freq="1h", inclusive="left").as_unit("ns")
    here = wx.reindex(idx)
    ahead = wx.reindex(idx + pd.Timedelta(hours=1))
    ahead.index = idx
    out = ahead.copy()
    for col in LINEAR_COLUMNS:
        if col in wx.columns:
            out[col] = (here[col] + ahead[col]) / 2
    out.index.name = "ts"
    return out


def _complete_prefix(frame: pd.DataFrame) -> pd.DataFrame:
    """The leading hours of ``frame`` for which every forecast input is known."""
    ok = np.isfinite(frame[list(_FEATURES)].to_numpy(dtype="float64")).all(axis=1)
    bad = np.nonzero(~ok)[0]
    return frame.iloc[: int(bad[0]) if len(bad) else len(frame)]


def _recent_hours(conn, now: pd.Timestamp, days: int = TRAIN_DAYS) -> pd.DataFrame:
    from hvac.analysis import engine

    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    first_ts = None if first is None else pd.Timestamp(int(first), unit="s", tz="UTC")
    start = max(now - pd.Timedelta(days=days), engine._baseline(conn, now, first_ts))
    samples = load_samples(conn, start, now)
    weather = load_weather(conn, start, now, "1h")
    return hourly_frame(samples, weather, start, now, gaps=load_gaps(conn, start, now), known_until=samples.attrs.get("known_until"))


def _initial_rc_state(
    conn, fit: rc_model.RCFit, now: pd.Timestamp, tz: str, mode: str, ti_fallback: float
) -> tuple[float, float]:
    """Filtered (Ti, Tm) from the last 3 days of 5-minute data when recent samples and weather reach near ``now``;
    falls back to ``(ti_fallback, ti_fallback)`` when unavailable."""
    from hvac.analysis import engine

    try:
        first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
        first_ts = None if first is None else pd.Timestamp(int(first), unit="s", tz="UTC")
        start_rc = max(now - pd.Timedelta(days=3), engine._baseline(conn, now, first_ts))
        if start_rc >= now:
            return (ti_fallback, ti_fallback)
        samples = load_samples(conn, start_rc, now)
        if len(samples) == 0:
            return (ti_fallback, ti_fallback)
        gaps = load_gaps(conn, start_rc, now)
        w5 = load_weather(conn, start_rc - pd.Timedelta(hours=1), now + pd.Timedelta(hours=1), "5min")
        if len(w5) == 0:
            return (ti_fallback, ti_fallback)
        x = rc_model.build_inputs(samples, w5, start_rc, now, tz, mode, gaps=gaps, known_until=samples.attrs.get("known_until"))
        prep = rc_model._prepare(x)
        if prep.n == 0 or (len(x) - 1 - int(prep.gidx[-1])) > 12:
            return (ti_fallback, ti_fallback)
        ti_f, tm_f = rc_model.last_state(fit, x)
        if math.isfinite(ti_f) and math.isfinite(tm_f):
            return (ti_f, tm_f)
    except Exception:
        log.debug("Failed to filter initial RC state; falling back to steady-state (Ti, Ti)", exc_info=True)
    return (ti_fallback, ti_fallback)


def build_forecast(conn, now, tz: str = DEFAULT_TZ, hours: pd.DataFrame | None = None) -> tuple[pd.DataFrame | None, str | None]:
    """(forecast table, None) for the next 7 days from the stored thermal model, the weather forecast and the
    thermostat's current state; (None, reason) when any of them is missing. ``hours``: the recent hourly frame
    (default: loaded)."""
    from hvac.analysis import engine

    now = as_utc_ts(now)
    stored = engine.latest(conn, "rc_heat")
    if stored is not None and stored.ok and (
        stored.grade == "insufficient" or (stored.details or {}).get("physics_warning")
    ):
        why = (stored.details or {}).get("physics_warning") or "model confidence is still insufficient"
        return None, f"the heating thermal model is not reliable enough yet ({why})"
    fit = rc_model.fit_from_result(stored)
    if fit is None:
        why = "it has not run yet" if stored is None else (stored.refusal or "its result is unusable")
        return None, f"the heating thermal model is not available yet ({why})"
    row = conn.execute(
        "SELECT ts, indoor_temp, mode, action_source, heat_sp FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (int(now.timestamp()),)
    ).fetchone()
    if row is None or row["indoor_temp"] is None or row["heat_sp"] is None:
        return None, "no thermostat reading is recorded yet"
    if effective_mode_name(row["mode"], row["action_source"]) != "heat":
        return None, "the thermostat is not in heat mode"
    fh = load_forecast_hours(conn, now, now + pd.Timedelta(days=FORECAST_DAYS))
    fh = _complete_prefix(fh)
    if len(fh) < MIN_FORECAST_H:
        return None, f"the weather forecast reaches only {len(fh)} hour(s) ahead; at least {MIN_FORECAST_H} are needed"
    if hours is None:
        hours = _recent_hours(conn, now)
    try:
        model = towt.fit(hours, "heat", tz)
    except ValueError:
        model = None  # the expected-runtime column stays empty; the thermal model alone drives the rest
    schedule = setpoint_from_history(hours, fh.index, current=float(row["heat_sp"]))
    ti = float(row["indoor_temp"]) - fit.params["c_off"]
    x0 = _initial_rc_state(conn, fit, now, tz, "heat", ti)
    frame = forecast(fit, model, fh, x0, schedule, start=now, tz=tz)
    sim_ti = frame["sim_indoor_f"] - fit.params["c_off"]
    floor_t = min(ti, float(fh["temp"].min())) - 1.5
    if not np.isfinite(sim_ti).all() or (sim_ti < floor_t).any():
        return None, "the heating thermal model forecast failed a physical sanity check"
    return frame, None


# ---------------------------------------------------------------------------------- the keep-up outlook (alert)
def keep_up_outlook(conn, now, tz: str = DEFAULT_TZ) -> dict | None:
    """Worst real shortfall in the next 24 hours of the forecast, or None when it cannot be judged (model, forecast
    or thermostat state missing). Keys: ``max_deficit_f``, ``when`` (ISO UTC), ``to_f``, ``indoor_f``, ``setpoint_f``."""
    now = as_utc_ts(now)
    frame, _why = build_forecast(conn, now, tz)
    if frame is None:
        return None
    ahead = frame[frame.index < now.floor("1h") + pd.Timedelta(hours=ALERT_HORIZON_H + 1)]
    if len(ahead) < MIN_FORECAST_H - 2:
        return None
    real = ahead[~ahead["recovering"]]
    if len(real) == 0:
        return {"max_deficit_f": 0.0}
    worst = real["deficit_f"].idxmax()
    r = real.loc[worst]
    return {
        "max_deficit_f": float(r["deficit_f"]), "when": worst.isoformat(), "to_f": float(r["temp"]),
        "indoor_f": float(r["sim_indoor_f"]), "setpoint_f": float(r["setpoint_f"]),
    }


def _outlook_signature(conn, now: pd.Timestamp, sp_col: str) -> list:
    """Invalidate outlook cache when clock hour, current thermostat setpoint/mode, or 24h forecast changes."""
    now_s = int(now.timestamp())
    hour = now_s // 3600
    row = conn.execute(
        f"SELECT mode, action_source, {sp_col} FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s,),
    ).fetchone()
    state = [row[0], row[1], row[2]] if row is not None else None
    w = conn.execute(
        "SELECT COUNT(*), MAX(fetched_at), ROUND(SUM(COALESCE(temp, 0)), 2) "
        "FROM weather WHERE resolution = '1h' AND ts BETWEEN ? AND ?",
        (hour * 3600, (hour + 25) * 3600),
    ).fetchone()
    wx_sig = [w[0], w[1], w[2]] if w is not None else None
    return [hour, state, wx_sig]


def outlook_cached(conn, now, tz: str = DEFAULT_TZ) -> dict | None:
    """``keep_up_outlook``, cached per clock hour and invalidated immediately if setpoint/mode or forecast changes."""
    now = as_utc_ts(now)
    key, hour = "cold_outlook", int(now.timestamp()) // 3600
    sig = _outlook_signature(conn, now, "heat_sp")
    try:
        cached = json.loads(config.get_setting(conn, key) or "null")
    except ValueError:
        cached = None
    if isinstance(cached, dict) and cached.get("hour") == hour and cached.get("sig") == sig:
        return cached.get("outlook")
    outlook = keep_up_outlook(conn, now, tz)
    config.set_setting(conn, key, json.dumps({"hour": hour, "sig": sig, "outlook": outlook}))
    return outlook


# ---------------------------------------------------------------------------------- engine hooks
def comfort_setpoint(hours: pd.DataFrame) -> float | None:
    """The heating setpoint the house is normally held at: the 90th percentile of the recorded heating setpoints
    (so a night setback does not lower it), rounded to half a degree."""
    if len(hours) == 0 or not {"heat_sp", "mode_name"} <= set(hours.columns):
        return None
    sp = pd.to_numeric(hours.loc[hours["mode_name"] == "heat", "heat_sp"], errors="coerce").dropna()
    if len(sp) == 0:
        return None
    return round(float(np.percentile(sp, 90)) * 2) / 2


def stored_balance_point(conn) -> float | None:
    """The balance point of the newest stored heating change-point result (``cp_heat``), or None when there is none,
    it refused, or it is only an early estimate (5-20 days, ``details["early"]``): a provisional balance point does not
    choose which hours the cold limit is fitted on; ``DEFAULT_BALANCE_F`` is used until the full model exists."""
    from hvac.analysis import engine

    stored = engine.latest(conn, "cp_heat")
    if stored is None or not stored.ok or (stored.details or {}).get("early"):
        return None
    return stored.values.get("balance_point")


def run_empirical(inp) -> AnalysisResult:
    from hvac.analysis import engine

    unseen = engine.unseen_refusal(inp.conn, "cp_heat")
    if unseen is not None:
        return AnalysisResult.refuse(EMPIRICAL, unseen)
    bp = stored_balance_point(inp.conn)
    result = empirical(inp.hours, bp, inp.settings.get("tz") or DEFAULT_TZ)
    if bp is None:
        stored = engine.latest(inp.conn, "cp_heat")
        if stored is not None and stored.ok and (stored.details or {}).get("early"):
            result.details["balance_point_note"] = (
                f"the heating baseline is only an early estimate ({stored.n} usable days), so the default {DEFAULT_BALANCE_F:.0f} F "
                "balance point chooses the hours")
    return result


def run_physical(inp) -> AnalysisResult:
    from hvac.analysis import engine

    stored = engine.latest(inp.conn, "rc_heat")
    fit = rc_model.usable_fit(stored, "heat")
    if fit is None:
        why = "it has not run yet" if stored is None else (
            (stored.details or {}).get("physics_warning") or stored.refusal or "model confidence is still insufficient"
        )
        return AnalysisResult.refuse(PHYSICAL, f"the heating thermal model is not available yet ({why})")
    sp = comfort_setpoint(inp.hours)
    if sp is None:
        return AnalysisResult.refuse(PHYSICAL, "no heating setpoint has been recorded in the window")
    return physical(fit, sp)


# ---------------------------------------------------------------------------------- tonight, for the Now page and the Cold page
def tonight_window(now: pd.Timestamp, tz: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The coming (or current) night: until 09:00 local if it is before that, else 18:00 (or now) to 09:00 tomorrow."""
    local = as_utc_ts(now).tz_convert(tz)
    day = local.normalize().tz_localize(None)
    to_local = lambda ts: ts.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")  # noqa: E731
    if local.hour < 9:
        a, b = local, to_local(day + pd.Timedelta(hours=9))
    else:
        a, b = max(local, to_local(day + pd.Timedelta(hours=18))), to_local(day + pd.Timedelta(days=1, hours=9))
    return a.tz_convert("UTC"), b.tz_convert("UTC")


def tonight(conn, now, tz: str, fit: rc_model.RCFit | None, frame: pd.DataFrame | None = None) -> dict:
    """Tonight's forecast low and how long the house would take to fall 10 degrees from the current setpoint
    with the heat off at that temperature. ``frame``: the forecast table, else the weather forecast is read."""
    now = as_utc_ts(now)
    a, b = tonight_window(now, tz)
    if frame is not None:
        temps = frame["temp"]
    else:
        temps = load_forecast_hours(conn, now, b)["temp"]
    temps = temps[(temps.index >= a.floor("1h")) & (temps.index < b)].dropna()
    if len(temps) == 0:
        return {"ok": False, "message": "the weather forecast does not cover tonight yet"}
    low = float(temps.min())
    row = conn.execute("SELECT heat_sp FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (int(now.timestamp()),)).fetchone()
    out = {"ok": True, "low_f": low, "at": temps.idxmin().isoformat(), "hold_h": None, "setpoint_f": None, "message": None}
    if row is None or row["heat_sp"] is None:
        out["message"] = "no heating setpoint is recorded yet"
        return out
    out["setpoint_f"] = float(row["heat_sp"])
    if fit is None:
        out["message"] = "the heating thermal model is not available yet"
        return out
    out["hold_h"] = hold_time(fit, float(row["heat_sp"]), low)
    return out


_NOW_SUMMARY_LOCK = threading.Lock()
_NOW_SUMMARY_CACHE: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
_NOW_SUMMARY_TTL_S = 30.0
_MAX_NOW_SUMMARY_CACHE = 32


def _now_summary_cache_key(conn, now_ts: pd.Timestamp, tz: str) -> tuple | None:
    try:
        db_row = conn.execute("PRAGMA database_list").fetchone()
        db_path = str(db_row[2]) if db_row and db_row[2] else ""
    except Exception:
        return None
    if not db_path:
        return None  # never cache in-memory SQLite databases
    now_s = int(now_ts.timestamp())
    bucket = now_s // int(_NOW_SUMMARY_TTL_S)
    _a, b = tonight_window(now_ts, tz)
    sp_row = conn.execute(
        "SELECT heat_sp FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s,),
    ).fetchone()
    mf_row = conn.execute(
        "SELECT COUNT(*), MAX(id), MAX(created_at) FROM model_fit WHERE kind IN ('rc_heat', ?, ?)",
        (PHYSICAL, EMPIRICAL),
    ).fetchone()
    w_start = int(now_ts.floor("1h").timestamp()) - 3600
    w_end = int(b.ceil("1h").timestamp()) + 7200
    wx_row = conn.execute(
        "SELECT COUNT(*), MAX(fetched_at), ROUND(SUM(COALESCE(temp, 0)), 2) "
        "FROM weather WHERE resolution = '1h' AND ts BETWEEN ? AND ?",
        (w_start, w_end),
    ).fetchone()
    return (
        db_path,
        bucket,
        tz,
        sp_row[0] if sp_row else None,
        (mf_row[0], mf_row[1], mf_row[2]) if mf_row else None,
        (wx_row[0], wx_row[1], wx_row[2]) if wx_row else None,
    )


def now_summary(conn, now, tz: str = DEFAULT_TZ) -> dict:
    """The line on the Now page: tonight's low, the cold limit (physical, else empirical) and the hold time."""
    from hvac.analysis import engine

    now_ts = as_utc_ts(now)
    ck = _now_summary_cache_key(conn, now_ts, tz)
    if ck is not None:
        now_m = time.monotonic()
        with _NOW_SUMMARY_LOCK:
            hit = _NOW_SUMMARY_CACHE.get(ck)
            if hit is not None and (now_m - hit[0]) < _NOW_SUMMARY_TTL_S:
                _NOW_SUMMARY_CACHE.move_to_end(ck)
                return copy.deepcopy(hit[1])

    fit = rc_model.usable_fit(engine.latest(conn, "rc_heat"), "heat")
    night = tonight(conn, now_ts, tz, fit)
    limit = None
    for kind in (PHYSICAL, EMPIRICAL):
        r = engine.latest(conn, kind)
        if r is not None and r.ok and r.values.get("limit_f") is not None:
            iv = r.intervals.get("limit_f")
            limit = {
                "kind": kind,
                "limit_f": r.values["limit_f"],
                "interval": list(iv) if iv else None,
                "grade": r.grade,
                "limit_kind": (r.details or {}).get("limit_kind"),
            }
            break
    out = {"tonight": night, "limit": limit}
    if ck is not None:
        with _NOW_SUMMARY_LOCK:
            _NOW_SUMMARY_CACHE[ck] = (time.monotonic(), copy.deepcopy(out))
            _NOW_SUMMARY_CACHE.move_to_end(ck)
            while len(_NOW_SUMMARY_CACHE) > _MAX_NOW_SUMMARY_CACHE:
                _NOW_SUMMARY_CACHE.popitem(last=False)
    return out


def _scatter(hours: pd.DataFrame, balance_point: float, max_points: int = 1500) -> list[list[float]]:
    q = _qualifying(hours, balance_point)
    if len(q) > max_points:
        q = q.iloc[np.linspace(0, len(q) - 1, max_points).astype(int)]
    return [[round(float(t), 1), round(float(r), 3)] for t, r in zip(q["temp"], q["run_frac"])]


def _daily(frame: pd.DataFrame, tz: str) -> list[dict]:
    local = pd.DatetimeIndex(frame.index).tz_convert(tz).tz_localize(None).normalize()
    rows = []
    for day, g in frame.groupby(local):
        real = g[~g["recovering"]]
        rows.append({
            "date": day.date().isoformat(), "low_f": float(g["temp"].min()), "high_f": float(g["temp"].max()),
            "expected_min": None if g["expected_min"].isna().all() else float(g["expected_min"].sum()),
            "sim_min": float(g["sim_min"].sum()), "hours": int(len(g)),
            "max_deficit_f": float(real["deficit_f"].max()) if len(real) else 0.0,
        })
    return rows


def cold_page(inp) -> dict:
    """Everything the Cold weather page shows, for an ``EngineInput`` (``inp.hours`` the recent hourly frame; the
    stored limits and thermal model are read from the database). ``empirical`` and ``physical`` are
    ``AnalysisResult`` objects (None if that analysis has not run)."""
    from hvac.analysis import engine

    conn, now = inp.conn, as_utc_ts(inp.end)
    tz = inp.settings.get("tz") or DEFAULT_TZ
    emp, phys = engine.latest(conn, EMPIRICAL), engine.latest(conn, PHYSICAL)
    bp = stored_balance_point(conn)
    recent = inp.hours[inp.hours.index >= now - pd.Timedelta(days=TRAIN_DAYS)]
    frame, why = build_forecast(conn, now, tz, hours=recent)
    fit = rc_model.usable_fit(engine.latest(conn, "rc_heat"), "heat")
    normals = None
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "null")
    except ValueError:
        pass
    design = normals.get("design_temp_99") if isinstance(normals, dict) else None
    line = None
    if emp is not None and emp.ok:
        v = emp.values
        line = {"intercept": v["intercept"], "slope": v["slope_per_f"], "limit_f": v["limit_f"]}
    return {
        "tz": tz, "now": now.isoformat(), "empirical": emp, "physical": phys,
        "design_temp_f": design, "design_note": None if design is not None else "the typical-year normals have not been built yet",
        "scatter": {"points": _scatter(inp.hours, bp if bp is not None else DEFAULT_BALANCE_F), "line": line, "balance_point_f": bp},
        "tonight": tonight(conn, now, tz, fit, frame),
        "forecast": {
            "ok": frame is not None, "message": why,
            "rows": [] if frame is None else [
                {"ts": int(ts.timestamp() * 1000), "temp": r.temp, "wind": r.wind, "expected_min": r.expected_min, "sim_min": r.sim_min,
                 "setpoint_f": r.setpoint_f, "sim_indoor_f": r.sim_indoor_f, "deficit_f": r.deficit_f, "recovering": bool(r.recovering)}
                for ts, r in frame.iterrows()],
            "days": [] if frame is None else _daily(frame, tz),
        },
    }
