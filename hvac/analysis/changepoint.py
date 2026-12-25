"""ASHRAE-style change-point baselines for daily heating and cooling runtime (spec 6.4).

Heating model (``fit_heating``, kind ``cp_heat``), per usable heating day::

    runtime_heat_min = b0 + b1*HDD_b + b_wind*wind_mean*HDD_b/24 + b_sun*sun_kwh
                       + b_snow*[snow_depth_mean > 0.01] + b_sp*(setpoint_mean - median setpoint)
    HDD_b = max(0, Tb - out_mean)

``Tb`` (the balance point) is found on a grid (40-70 F, 0.5 F steps) by least squares and the
coefficients by OLS at the chosen ``Tb``. Intervals come from a weekly-block bootstrap that repeats the
grid search on every resample (``stats.bootstrap_interval``, corrected for the few blocks), so they carry
the balance point's uncertainty: the slope and ``Tb`` trade off strongly, and the Newey-West (HAC)
interval at a fixed ``Tb`` covered the true heat-loss index only 62-66% of the time at a nominal 90% on
synthetic 60-day windows (the bootstrap intervals: 89%). HAC intervals (Student t) are the fallback
when the bootstrap cannot run (fewer than 4 weeks, or fewer than 80% of the draws usable);
``details["interval_method"]`` says which was used. ``fit_cooling`` is the mirror image on cooling days (CDD, Tc grid 55-80 F, no snow term,
plus ``b_hum*(out_w - median out_w)``: outdoor moisture in g of water per kg of dry air, because an air conditioner also
has to dry the air, so without it a muggy spell looks like a worse house).
``fit_5p`` fits the 5-parameter model (flat base load, a heating slope below ``Th``, a cooling slope
above ``Tc``) to total runtime over both seasons.

Terms that cannot be estimated from the data at hand are dropped and listed in
``details["dropped_terms"]`` instead of failing the fit: a column that is mostly missing, or that
never varies (a setpoint that never changed, no snow). Days with a missing value in a kept term are
left out. Anything that cannot be fitted at all is a refusal with a human-readable reason; this
module never raises for "not enough data".

Early estimates. The hinge fits (``fit_heating``, ``fit_cooling``, ``fit_heating_night``) need ``MIN_DAYS`` (21) usable
days for a full result; from ``EARLY_MIN_DAYS`` (5) to 20 they return a provisional one instead of a refusal, marked
``details["early"] = True`` with ``days_have`` / ``days_needed``, a ``note`` and the grade capped at C. Consumers that make
decisions (alerts, comparisons, ratings) ignore or refuse early results; see each consumer. An early fit:

* fits only ``b0 + slope*DD_tb`` (the wind, sun, snow and setpoint terms are listed in ``dropped_terms``: 5-20 days cannot
  carry six coefficients);
* gets Student-t intervals with the real small-sample degrees of freedom (n - 3: two coefficients and the balance point),
  not the bootstrap (it needs 4 weekly blocks, i.e. 28 days) nor HAC (its lag-7 kernel is meaningless on 5-20 points).
  The balance point's set is every grid point that a profile F test (F(1, n-3), 95%) does not reject; the coefficient
  intervals are the envelope of the 95% t intervals over that set, so the slope's trade-off with the balance point is
  carried (Bonferroni: at least 90% jointly); t is scaled by sqrt((1+r)/(1-r)) for the residuals' lag-1
  autocorrelation r (clipped to 0..0.5: a few days give a noisy r, and weather residuals are positively correlated). The balance-point interval is that set widened by ``EARLY_TB_SMOOTH_F``
  (2 F) on each side: the daily temperature swing rounds the kink of daily runtime, so a short window locates the
  long-run balance point less sharply than the hinge's own F test says;
* needs ``EARLY_MIN_TEMP_RANGE_F`` (6 F) of spread in the daily mean outdoor temperature (the full result keeps 15 F):
  below that even the slope is not measurable and the fit refuses. Between 6 and 15 F the balance point cannot be
  located: its point value is held at ``EARLY_PRIOR_TB`` (60 F heating, 65 F cooling) when the data allow it (else the
  allowed value nearest to it), ``details["balance_point_held"]`` is True, the note says so, and its interval is widened
  by ``EARLY_TB_HELD_PAD_F`` (5 F) instead. The slope interval is still the envelope over every balance point the data
  allow, so holding the point value does not narrow it;
* refuses, saying how many days there are and that an early estimate appears at 5 and a full result at 21, below 5
  days or when the slope is not identifiable.

Coverage on the synthetic house (tests/synth.py, 40 seeds per n, the first n usable days of each run; truth = the
same basic model fitted to 880 pooled days, slope taken over the window's temperature range). Constant heat-pump
capacity (two houses): the 90% slope interval covered the truth in 92-100% of windows at n = 5, 10, 15, 20 and the
balance-point interval in 97-100%, median slope width 29 -> 7.7 -> 4.8 -> 4.4 min/F-day. With the default capacity
curve (runtime convex in the cold) coverage is 81% at n = 5 and 92-100% from n = 10; over a wide cold range (10-50 F)
it is 77-79% at n = 5-10 and 92-100% from n = 15: the straight line itself is the error there, not the noise. See the
early-estimates report; ``test_early_intervals_cover_the_truth_and_narrow`` is a fast version.

Units: runtime in minutes per day, temperatures in F; ``heat_loss_index`` is minutes per F-day,
``sun_coef`` minutes per kWh/m2 (negative in heating: sun replaces runtime).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats as sps

from hvac.analysis.stats import (
    MIN_BLOCKS,
    AnalysisResult,
    block_bootstrap,
    bootstrap_interval,
    cv_rmse,
    grade,
    lag1_autocorr,
    n_blocks,
    nmbe,
    ols_hac,
)

log = logging.getLogger(__name__)

MIN_DAYS = 21
MIN_TEMP_RANGE_F = 15.0
BOOT_N = 200
CI_LEVEL = 0.90
MIN_BOOT_SHARE = 0.8    # bootstrap intervals need at least this share of the draws to be usable
MIN_PRESENT = 0.8       # a term is kept only if at least this share of days has a value for it
MIN_HINGE_DAYS = 5      # candidate balance points need this many days on the load side
MIN_FLAT_DAYS = 3       # ... and this many on the far side for the kink to count as observed
SNOW_DEPTH_M = 0.01
MAX_HUMIDITY_CORR = 0.95   # above this correlation with outdoor temperature, outdoor moisture is left out

# Early estimates: between EARLY_MIN_DAYS and MIN_DAYS usable days the hinge fits return a provisional result
# (details["early"] = True) instead of a refusal; see "Early estimates" in the module note.
EARLY_MIN_DAYS = 5
EARLY_MIN_TEMP_RANGE_F = 6.0    # below this spread even the early slope is not identifiable: refuse
EARLY_PRIOR_TB = {"cp_heat": 60.0, "cp_cool": 65.0, "cp_heat_night": 60.0, "cp_cool_night": 65.0}   # held balance point when it cannot be located
EARLY_MAX_GRADE = "C"
EARLY_TB_SMOOTH_F = 2.0         # the balance-point interval is widened by this on each side (see the module note)
EARLY_TB_HELD_PAD_F = 5.0       # ... and by this when the spread is too small to locate it (the balance point is held)
EARLY_MIN_HINGE_DAYS = 3        # an early balance-point candidate needs this many days on the load side (the slope needs 3)
EARLY_PART_LEVEL = 1 - (1 - CI_LEVEL) / 2   # 0.95: the balance-point set and the slope at each balance point (Bonferroni)

GRID = {"cp_heat": (40.0, 70.0, 0.5), "cp_cool": (55.0, 80.0, 0.5)}
_SEASON = {"cp_heat": "heating", "cp_cool": "cooling"}
_Y_COL = {"cp_heat": "runtime_heat_min", "cp_cool": "runtime_cool_min"}
_SLOPE_KEY = {"cp_heat": "heat_loss_index", "cp_cool": "heat_gain_index"}
_TERM_KEY = {"wind": "wind_coef", "sun": "sun_coef", "snow": "snow_coef", "setpoint": "setpoint_coef", "humidity": "humidity_coef"}
_TERM_COL = {"wind": "wind_mean", "sun": "sun_kwh", "snow": "snow_depth_mean", "setpoint": "setpoint_mean", "humidity": "out_w"}
_TERM_ORDER = ("wind", "sun", "snow", "setpoint", "humidity")
_NOT_A_TERM = {"cp_heat": ("humidity",), "cp_cool": ("snow",)}   # terms a season's model never has


# ---------------------------------------------------------------------------------- helpers
def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _out(df: pd.DataFrame) -> pd.Series:
    """The outdoor temperature the fits use: ``out_eff`` when thermometers adjust a day, else ``out_mean``."""
    real = _col(df, "out_mean")
    return _col(df, "out_eff").fillna(real) if "out_eff" in df.columns else real


def _has_house_temp_eff(df: pd.DataFrame) -> bool:
    """True when ``house_temp.apply`` already incorporated an indoor room sensor (``house_mean``) into ``out_eff``."""
    return (
        "out_eff" in df.columns
        and bool(_col(df, "out_eff").notna().any())
        and "house_mean" in df.columns
        and bool(_col(df, "house_mean").notna().any())
    )


def _effective_out(df: pd.DataFrame) -> tuple[np.ndarray, float, str | None, bool, np.ndarray]:
    """Compute effective outdoor temperature ``T_eff = T_out - (T_in - T_ref)`` (H1).

    Never double-counts ``house_temp.out_eff`` when an indoor sensor (``house_mean``) already shifted ``out_eff``.
    When only an outdoor sensor populated ``out_eff`` (``house_mean`` absent/NaN), ``out_eff`` is used as the outdoor
    base AND still shifted by ``indoor_mean`` / ``setpoint_mean``.

    Returns ``(out_eff, t_ref, source, constrained, shift_per_day)`` where ``shift_per_day = out_mean - out_eff``
    so hourly temperatures ``th - shift_per_day`` reflect both ``house_temp.out_eff`` and setpoint shifts."""
    raw = _col(df, "out_mean").to_numpy()
    base = _out(df).to_numpy()

    def _total_shift(eff: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(raw) & np.isfinite(eff), raw - eff, 0.0)

    if _has_house_temp_eff(df):
        return base, 0.0, "out_eff", False, _total_shift(base)
    for src in ("indoor_mean", "setpoint_mean"):
        if src in df.columns:
            s = _col(df, src)
            if s.notna().mean() >= MIN_PRESENT and s.notna().any():
                t_ref = float(np.nanmedian(s.to_numpy()))
                t_in = s.fillna(t_ref).to_numpy()
                eff = base - (t_in - t_ref)
                return eff, t_ref, src, True, _total_shift(eff)
    if "out_eff" in df.columns and bool(_col(df, "out_eff").notna().any()):
        return base, 0.0, "out_eff", False, _total_shift(base)
    return base, 0.0, None, False, np.zeros_like(base)


def _usable(days: pd.DataFrame, y_col: str | None, season: str | None) -> pd.DataFrame:
    """Non-excluded days of ``season`` with a known mean outdoor temperature and runtime, by date."""
    if len(days) == 0 or "out_mean" not in days.columns:
        return days.iloc[0:0]
    keep = days["excluded_reason"].isna() if "excluded_reason" in days.columns else pd.Series(True, index=days.index)
    if season is not None:
        keep &= (days["season"] == season) if "season" in days.columns else False
    keep &= _col(days, "out_mean").notna()
    if y_col is not None:
        keep &= _col(days, y_col).notna()
    return days[keep].sort_index()


def _iso(index) -> tuple[str | None, str | None]:
    if len(index) == 0:
        return None, None
    return pd.Timestamp(index[0]).date().isoformat(), pd.Timestamp(index[-1]).date().isoformat()


def _term_arrays(
    df: pd.DataFrame,
    terms: list[str],
    ref: float,
    humidity_ref: float = 0.0,
    wind_ref: float = 0.0,
    sun_ref: float = 0.0,
    sun_col: str = "sun_kwh",
) -> dict[str, np.ndarray]:
    """The Tb-independent regressors (centered sun, snow, legacy setpoint, centered humidity) and centered wind, as float arrays."""
    out: dict[str, np.ndarray] = {}
    for t in terms:
        col_name = sun_col if t == "sun" else _TERM_COL[t]
        v = _col(df, col_name).to_numpy()
        if t == "snow":
            v = np.where(np.isnan(v), np.nan, (v > SNOW_DEPTH_M).astype("float64"))
        elif t == "setpoint":
            v = v - ref
        elif t == "humidity":
            v = v - humidity_ref
        elif t == "wind":
            v = v - wind_ref
        elif t == "sun":
            v = v - sun_ref
        out[t] = v
    return out


def _hourly_temps_by_day(hours: pd.DataFrame | None, index: pd.Index, tz: str = "America/New_York",
                         min_hours: int = 20) -> list[np.ndarray | None]:
    """Per day in ``index``, an array of hourly outdoor temperatures if ``hours`` has >= ``min_hours`` readings."""
    if hours is None or len(hours) == 0 or "temp" not in hours.columns:
        return [None] * len(index)
    h_idx = pd.DatetimeIndex(hours.index)
    if h_idx.tz is not None:
        h_dates = h_idx.tz_convert(tz).tz_localize(None).normalize()
    else:
        h_dates = h_idx.normalize()
    temps = pd.to_numeric(hours["temp"], errors="coerce")
    grouped = temps.groupby(h_dates)
    lookup: dict[pd.Timestamp, np.ndarray] = {}
    for d, s in grouped:
        vals = s.dropna().to_numpy(dtype="float64")
        if len(vals) >= min_hours:
            lookup[pd.Timestamp(d).normalize()] = vals
    return [lookup.get(pd.Timestamp(d).normalize()) for d in index]


def _degree_days(
    sign: float,
    tb: float,
    out: np.ndarray,
    *,
    hourly: list[np.ndarray | None] | None = None,
    shift: np.ndarray | None = None,
    clip: bool = True,
) -> np.ndarray:
    """Degree-days per day for balance point ``tb``. Uses hourly degree-hours when available (M1, Jensen-safe),
    falling back to daily mean ``out``."""
    if not clip:
        return sign * (tb - out)
    if hourly is None:
        return np.maximum(0.0, sign * (tb - out))
    dd = np.maximum(0.0, sign * (tb - out)).astype("float64", copy=True)
    for i, th in enumerate(hourly):
        if th is not None:
            th_eff = th - shift[i] if shift is not None else th
            dd[i] = float(np.mean(np.maximum(0.0, sign * (tb - th_eff))))
    return dd


def _design(
    sign: float,
    tb: float,
    out: np.ndarray,
    extra: dict[str, np.ndarray],
    terms: list[str],
    *,
    hourly: list[np.ndarray | None] | None = None,
    shift: np.ndarray | None = None,
    clip: bool = True,
) -> np.ndarray:
    """Columns: const, degree-days, then the terms in ``terms`` order. ``sign`` +1 heating, -1 cooling."""
    dd = _degree_days(sign, tb, out, hourly=hourly, shift=shift, clip=clip)
    cols = [np.ones_like(out), dd]
    for t in terms:
        cols.append(extra[t] * dd / 24.0 if t == "wind" else extra[t])
    return np.column_stack(cols)


UNOBSERVED_B0_MAX = 20.0


def _fit_at_tb(
    X: np.ndarray,
    y: np.ndarray,
    constrain_b0: bool,
    b0_max: float = UNOBSERVED_B0_MAX,
) -> tuple[np.ndarray, float]:
    """Least-squares coefficients and objective at a fixed balance point.
    When ``constrain_b0`` is True (< MIN_FLAT_DAYS flat days observed), constrains ``0 <= b0 <= b0_max``."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    if constrain_b0:
        if beta[0] < 0.0 or beta[0] > b0_max:
            b0 = float(np.clip(beta[0], 0.0, b0_max))
            if X.shape[1] > 1:
                rest = np.linalg.lstsq(X[:, 1:], y - b0, rcond=None)[0]
                beta = np.concatenate([[b0], rest])
            else:
                beta = np.array([b0])
        sse = float(np.sum((y - X @ beta) ** 2)) + 1e-4 * float(beta[0] ** 2)
        return beta, sse
    return beta, float(np.sum((y - X @ beta) ** 2))


def _grid_search(
    y: np.ndarray,
    out: np.ndarray,
    extra: dict[str, np.ndarray],
    terms: list[str],
    sign: float,
    grid: tuple[float, float, float],
    *,
    hourly: list[np.ndarray | None] | None = None,
    shift: np.ndarray | None = None,
    b0_max: float = UNOBSERVED_B0_MAX,
) -> tuple[float, float] | None:
    """(tb, sse) of the best candidate balance point, or None if fewer than MIN_FLAT_DAYS even reach the mild
    edge of ``grid`` (deep-winter 2P fallback). Candidates with < MIN_FLAT_DAYS flat days constrain ``0 <= b0 <= b0_max``."""
    best: tuple[float, float] | None = None
    lo, hi, step = grid
    mild_edge = lo if sign > 0 else hi
    if np.count_nonzero(sign * (mild_edge - out) <= 0) < MIN_FLAT_DAYS:
        return None
    for tb in np.arange(lo, hi + step / 2, step):
        if np.count_nonzero(sign * (tb - out) > 0) < MIN_HINGE_DAYS:
            continue
        n_flat = int(np.count_nonzero(sign * (tb - out) <= 0))
        X = _design(sign, float(tb), out, extra, terms, hourly=hourly, shift=shift)
        _, sse = _fit_at_tb(X, y, constrain_b0=(n_flat < MIN_FLAT_DAYS), b0_max=b0_max)
        if best is None or sse < best[1] - 1e-12:
            best = (float(tb), sse)
    return best


def _vif_screen(X: np.ndarray, terms: list[str], max_vif: float = 10.0) -> tuple[list[str], dict[str, str]]:
    """Iteratively drop optional terms whose VIF in the full design matrix exceeds ``max_vif`` (M11)."""
    kept = list(terms)
    dropped: dict[str, str] = {}
    cols = [X[:, i] for i in range(X.shape[1])]  # 0: const, 1: dd, 2..: terms
    while kept:
        # Regressors without intercept: [dd, *kept]
        R = np.column_stack(cols[1:])
        if R.shape[1] < 2:
            break
        vifs: list[tuple[float, int]] = []
        for idx in range(len(kept)):
            j = idx + 1  # column inside R
            y_j = R[:, j]
            denom = float(np.sum((y_j - y_j.mean()) ** 2))
            if denom <= 1e-12:
                vifs.append((float("inf"), idx))
                continue
            others = np.column_stack([np.ones(R.shape[0]), np.delete(R, j, axis=1)])
            beta = np.linalg.lstsq(others, y_j, rcond=None)[0]
            sse = float(np.sum((y_j - others @ beta) ** 2))
            r2 = 1.0 - sse / denom
            vif = float("inf") if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)
            vifs.append((vif, idx))
        worst_vif, worst_idx = max(vifs, key=lambda pair: pair[0])
        if worst_vif <= max_vif:
            break
        bad = kept.pop(worst_idx)
        cols.pop(2 + worst_idx)
        dropped[bad] = f"collinear with other predictors (VIF={worst_vif:.1f})"
    return kept, dropped


def _metrics(y: np.ndarray, yhat: np.ndarray, p: int, dates=None) -> tuple[dict[str, float], str]:
    cv, bias = cv_rmse(y, yhat, p), nmbe(y, yhat, p)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / sst if sst > 0 else float("nan")
    metrics = {"cv_rmse": cv, "nmbe": bias, "r2": r2, "rho": lag1_autocorr(y - yhat, dates=dates)}
    return metrics, grade(cv, bias, "daily")


def _conf(fit, names: list[str]) -> dict[str, tuple[float, float]]:
    ci = np.asarray(fit.conf_int(alpha=1 - CI_LEVEL), dtype=float)
    return {n: (float(ci[i, 0]), float(ci[i, 1])) for i, n in enumerate(names)}


def _boot_conf(
    draws: dict[str, np.ndarray],
    estimates: dict[str, float],
    blocks: int,
    *,
    bp_bounds: tuple[float, float] | None = None,
) -> dict[str, tuple[float, float]]:
    """``stats.bootstrap_interval`` for every name in ``estimates``; empty when fewer than ``MIN_BOOT_SHARE`` of the
    draws are usable (a draw whose grid search found no balance point is NaN in every column)."""
    if not draws:
        return {}
    first = next(iter(draws.values()))
    usable = int(np.isfinite(np.column_stack([np.asarray(draws[k], dtype=float) for k in estimates])).all(axis=1).sum())
    if usable < MIN_BOOT_SHARE * len(first):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for name, est in estimates.items():
        if est is None or not np.isfinite(est):
            continue
        try:
            bounds = bp_bounds if name == "balance_point" else None
            out[name] = bootstrap_interval(draws[name], est, blocks, CI_LEVEL, robust=True, bounds=bounds)
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------------- early estimates
def _cap_grade(g: str) -> str:
    """An early estimate is never graded better than ``EARLY_MAX_GRADE``."""
    return EARLY_MAX_GRADE if g in ("A", "B") else g


def _early_profile(y: np.ndarray, candidates: list[tuple[float, np.ndarray]], names: list[str], slope_col: int,
                   prior: float, locate: bool, bounds: tuple[float, float], *, dates=None) -> dict | None:
    """Small-sample fit of a hinge model whose design depends on the balance point ``tb``.

    ``candidates`` are (tb, X) for every usable grid point. The balance point's 95% set is every tb whose SSE passes
    the profile F test against the best one (F(1, n-p) at ``EARLY_PART_LEVEL``, p = columns + 1 for tb). At each tb in
    the set the coefficients get classical OLS Student-t intervals (n-p dof, at ``EARLY_PART_LEVEL``, residual
    variance of that tb); the reported interval is their envelope over the set. Both parts at 95% make the joint
    statement at least 90% (Bonferroni), which is what the coverage study checks. The point estimate is the best tb
    when ``locate``; otherwise the tb of the set closest to ``prior`` (the prior itself when the data allow it). The
    balance-point interval is the set widened by ``EARLY_TB_SMOOTH_F`` (``EARLY_TB_HELD_PAD_F`` when it is held), within
    ``bounds`` (the grid).
    None when no candidate is usable or fewer than 2 degrees of freedom remain."""
    n = len(y)
    usable = []
    for tb, X in candidates:
        if X.shape[0] - X.shape[1] - 1 < 2 or np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        if len(np.unique(np.round(X[:, slope_col], 9))) < 3:   # the slope needs at least three distinct degree-day values
            continue
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        usable.append((float(tb), X, beta, float(np.sum((y - X @ beta) ** 2))))
    if not usable:
        return None
    p = usable[0][1].shape[1] + 1
    dof = n - p
    sse_min = min(u[3] for u in usable)
    s2 = max(sse_min / dof, 1e-12 * float(np.mean(y * y)) + 1e-12)
    fcrit = float(sps.f.ppf(EARLY_PART_LEVEL, 1, dof))
    in_set = [u for u in usable if (u[3] - sse_min) / s2 <= fcrit]
    best = min(usable, key=lambda u: u[3])
    chosen = best if locate else min(in_set, key=lambda u: (abs(u[0] - prior), u[3]))
    t = float(sps.t.ppf(0.5 + EARLY_PART_LEVEL / 2, dof))
    r = min(max(lag1_autocorr(y - best[1] @ best[2], dates=dates), 0.0), 0.5)
    t *= float(np.sqrt((1 + r) / (1 - r)))
    lo = np.full(len(names), np.inf)
    hi = np.full(len(names), -np.inf)
    for _tb, X, beta, sse in in_set:
        cov = np.linalg.pinv(X.T @ X) * max(sse / dof, s2)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        lo, hi = np.minimum(lo, beta - t * se), np.maximum(hi, beta + t * se)
    tbs = [u[0] for u in in_set]
    intervals = {nm: (float(a), float(b)) for nm, a, b in zip(names, lo, hi)}
    pad = EARLY_TB_SMOOTH_F if locate else EARLY_TB_HELD_PAD_F
    intervals["balance_point"] = (max(float(min(tbs)) - pad, bounds[0]), min(float(max(tbs)) + pad, bounds[1]))
    return {"tb": chosen[0], "X": chosen[1], "beta": chosen[2], "best_tb": best[0], "intervals": intervals, "dof": dof,
            "tb_set": [float(min(tbs)), float(max(tbs))], "p": p, "tb_pad": pad}


def _early_note(n: int, unit: str, held: dict | None) -> str:
    note = (f"early estimate from {n} of the {MIN_DAYS} {unit} the full model needs: the intervals are wide, the grade is at "
            f"most {EARLY_MAX_GRADE}, and it firms up as {unit} accumulate")
    if held:
        at = (f"held at {held['tb']:.0f} F" if held["tb"] == held["prior"] else
              f"held at {held['tb']:.0f} F, the value nearest the assumed {held['prior']:.0f} F that the data allow")
        note += (f". The balance point is {at} (an assumption, not a measurement): the outdoor temperature "
                 f"has spanned only {held['spread']:.0f} F, too little to locate it (that takes {MIN_TEMP_RANGE_F:.0f} F); the "
                 f"intervals allow for every balance point the data do not rule out ({held['lo']:.0f}-{held['hi']:.0f} F)")
    return note


def _early_hinge(kind: str, df: pd.DataFrame, extended: bool, *, adjust_indoor: bool = True) -> AnalysisResult:
    """Early estimate of the heating/cooling hinge from ``EARLY_MIN_DAYS`` to ``MIN_DAYS - 1`` usable days: only
    ``b0 + slope*DD_tb`` (the optional terms need more days than this), Student-t intervals with the real degrees of
    freedom (``_early_profile``), the balance point held at ``EARLY_PRIOR_TB`` when the spread cannot locate it."""
    season, y_col, sign = _SEASON[kind], _Y_COL[kind], (1.0 if kind == "cp_heat" else -1.0)
    low = "heating" if kind == "cp_heat" else "cooling"
    n = len(df)
    out = _out(df).to_numpy() if adjust_indoor else _col(df, "out_mean").to_numpy()
    y = _col(df, y_col).to_numpy()
    spread = float(out.max() - out.min())
    soon = f"the full model needs {MIN_DAYS} days and more temperature range"
    if spread < EARLY_MIN_TEMP_RANGE_F:
        return AnalysisResult.refuse(
            kind,
            f"the daily mean outdoor temperature spans only {spread:.0f} F over these {n} {low} days; even an early estimate needs "
            f"{EARLY_MIN_TEMP_RANGE_F:.0f} F of spread to measure the slope ({soon})",
            n=n,
        )
    if y.sum() <= 0:
        return AnalysisResult.refuse(kind, f"no {low} runtime was recorded on any of these {n} days, so there is nothing to model", n=n)
    grid = GRID[kind]
    cands = [(float(tb), _design(sign, float(tb), out, {}, [])) for tb in np.arange(grid[0], grid[1] + grid[2] / 2, grid[2])
             if np.count_nonzero(sign * (tb - out) > 0) >= EARLY_MIN_HINGE_DAYS]
    names = ["b0", _SLOPE_KEY[kind]]
    prior = EARLY_PRIOR_TB[kind]
    locate = spread >= MIN_TEMP_RANGE_F
    fit = _early_profile(y, cands, names, 1, prior, locate, (grid[0], grid[1]), dates=df.index)
    if fit is None:
        return AnalysisResult.refuse(
            kind,
            f"an early estimate cannot be made from these {n} {low} days: the slope is not identifiable (too few days with distinct "
            f"temperatures on the {low} side of any balance point between {grid[0]:.0f} and {grid[1]:.0f} F); {soon}",
            n=n,
        )
    tb, X, beta = fit["tb"], fit["X"], fit["beta"]
    yhat = X @ beta
    metrics, g = _metrics(y, yhat, fit["p"], dates=df.index)
    values: dict[str, float | None] = {"b0": float(beta[0]), _SLOPE_KEY[kind]: float(beta[1]), "balance_point": tb}
    values.update({k: None for t, k in _TERM_KEY.items() if t not in _NOT_A_TERM[kind]})
    tb_iv = fit["intervals"]["balance_point"]
    held = None if locate else {"tb": tb, "prior": prior, "spread": spread, "lo": tb_iv[0], "hi": tb_iv[1]}
    dropped = {t: f"early estimate: only the degree-day slope is fitted before {MIN_DAYS} days"
               for t in _TERM_ORDER if extended and t not in _NOT_A_TERM[kind]}
    far = int(np.count_nonzero(sign * (tb - out) <= 0))
    first, last = _iso(df.index)
    details = {
        "model": kind, "season": season, "y": y_col, "terms": [], "dropped_terms": dropped, "extended": extended,
        "setpoint_ref": 0.0, "humidity_ref": 0.0, "n_params": fit["p"], "grid": list(grid), "first_day": first, "last_day": last,
        "balance_point_at_grid_edge": bool(tb <= grid[0] or tb >= grid[1]),
        "balance_point_observed": far >= MIN_FLAT_DAYS and not held,
        "out_min": float(out.min()), "out_max": float(out.max()),
        "interval_method": "profile-t", "dof": fit["dof"], "interval_level_parts": EARLY_PART_LEVEL,
        "early": True, "days_have": n, "days_needed": MIN_DAYS, "early_min_days": EARLY_MIN_DAYS,
        "balance_point_held": bool(held), "balance_point_prior": prior, "balance_point_set": fit["tb_set"], "balance_point_pad_f": fit["tb_pad"],
        "early_min_temp_range_f": EARLY_MIN_TEMP_RANGE_F, "note": _early_note(n, "days", held),
        **({"adjust_indoor": False} if not adjust_indoor else {}),
    }
    return AnalysisResult(kind=kind, ok=True, n=n, grade=_cap_grade(g), values=values, intervals=fit["intervals"],
                          metrics=metrics, details=details)


# ---------------------------------------------------------------------------------- hinge models
def _fit_hinge(
    kind: str,
    days: pd.DataFrame,
    extended: bool,
    hours: pd.DataFrame | None = None,
    tz: str = "America/New_York",
    *,
    adjust_indoor: bool = True,
    b0_max: float = UNOBSERVED_B0_MAX,
) -> AnalysisResult:
    season, y_col, sign = _SEASON[kind], _Y_COL[kind], (1.0 if kind == "cp_heat" else -1.0)
    low = "heating" if kind == "cp_heat" else "cooling"
    df = _usable(days, y_col, season)
    n0 = len(df)
    if n0 < EARLY_MIN_DAYS:
        return AnalysisResult.refuse(
            kind,
            f"only {n0} usable {low} days so far; an early estimate of the {low} model appears at {EARLY_MIN_DAYS} days and the "
            f"full model at {MIN_DAYS} days (days with data gaps, a configuration change or an accepted tag do not count)",
            n=n0,
        )
    if n0 < MIN_DAYS:
        return _early_hinge(kind, df, extended, adjust_indoor=adjust_indoor)

    # N-7 / H2: prefer south-wall vertical irradiance for winter heating; keep horizontal GHI for summer cooling
    sun_col = "sun_kwh"
    if kind == "cp_heat" and "wall_s_kwh" in df.columns and _col(df, "wall_s_kwh").notna().mean() >= MIN_PRESENT:
        sun_col = "wall_s_kwh"

    # which optional terms the data can support
    # H1: setpoint is handled via effective outdoor temperature (constrained coef = HLI), not a free additive term
    dropped: dict[str, str] = {}
    terms: list[str] = []
    if extended:
        for t in _TERM_ORDER:
            if t in _NOT_A_TERM[kind] or t == "setpoint":
                continue
            col_name = sun_col if t == "sun" else _TERM_COL[t]
            v = _col(df, col_name)
            if v.notna().mean() < MIN_PRESENT:
                dropped[t] = "missing data"
            else:
                terms.append(t)
        if terms:
            df = df[np.logical_and.reduce([_col(df, sun_col if t == "sun" else _TERM_COL[t]).notna().to_numpy() for t in terms])]
        out_check = _effective_out(df)[0] if adjust_indoor else _col(df, "out_mean").to_numpy()
        for t in list(terms):
            col_name = sun_col if t == "sun" else _TERM_COL[t]
            v = _col(df, col_name)
            if t == "snow":
                snowy = int((v > SNOW_DEPTH_M).sum())
                if min(snowy, len(v) - snowy) < MIN_FLAT_DAYS:
                    dropped[t] = "no variation"
                    terms.remove(t)
            elif not v.std() > 0:
                dropped[t] = "no variation"
                terms.remove(t)
            elif t == "humidity" and abs(float(np.corrcoef(v, out_check)[0, 1])) > MAX_HUMIDITY_CORR:
                # warm air holds more water: when the two moved as one, neither effect can be told from the other
                dropped[t] = "moves with the temperature too closely to tell them apart"
                terms.remove(t)
            elif t in ("wind", "sun") and abs(float(np.corrcoef(v, out_check)[0, 1])) > MAX_HUMIDITY_CORR:
                dropped[t] = "moves with the temperature too closely to tell them apart"
                terms.remove(t)
    n = len(df)
    if n < MIN_DAYS:
        return AnalysisResult.refuse(
            kind, f"only {n} {low} days have all the weather and setpoint values the model needs; it needs at least {MIN_DAYS} days", n=n
        )

    if adjust_indoor:
        out, sp_ref, sp_source, sp_constrained, sp_shift = _effective_out(df)
    else:
        out = _col(df, "out_mean").to_numpy()
        sp_ref, sp_source, sp_constrained, sp_shift = 0.0, None, False, np.zeros_like(out)
    y = _col(df, y_col).to_numpy()
    spread = float(out.max() - out.min())
    if spread < MIN_TEMP_RANGE_F:
        return AnalysisResult.refuse(
            kind,
            f"the daily mean outdoor temperature spans only {spread:.0f} F over these {n} {low} days; "
            f"a change-point fit needs at least {MIN_TEMP_RANGE_F:.0f} F of spread",
            n=n,
        )
    if y.sum() <= 0:
        return AnalysisResult.refuse(kind, f"no {low} runtime was recorded on any of these {n} days, so there is nothing to model", n=n)

    # M1: hourly degree-hours when available (Jensen-safe), else daily mean
    hourly_by_day = _hourly_temps_by_day(hours, df.index, tz=tz)
    use_hourly = sum(1 for a in hourly_by_day if a is not None) >= MIN_PRESENT * n
    dd_hourly = hourly_by_day if use_hourly else None

    humidity_ref = float(np.median(_col(df, "out_w"))) if "humidity" in terms else 0.0
    wind_ref = float(np.mean(_col(df, "wind_mean"))) if "wind" in terms else 0.0
    sun_ref = float(np.mean(_col(df, sun_col))) if "sun" in terms else 0.0
    extra = _term_arrays(df, terms, sp_ref, humidity_ref, wind_ref, sun_ref=sun_ref, sun_col=sun_col)
    grid = GRID[kind]
    found = _grid_search(y, out, extra, terms, sign, grid, hourly=dd_hourly, shift=sp_shift, b0_max=b0_max)

    # C2: if no candidate balance point has >= MIN_FLAT_DAYS on the flat side, fall back to a 2P linear model
    is_2p = found is None
    prior_tb = EARLY_PRIOR_TB[kind]
    if is_2p:
        tb_fit = prior_tb
        tb_val: float | None = None
        model_form = "2P"
        n_extra_p = 0
    else:
        tb_fit = found[0]
        tb_val = tb_fit
        model_form = "3P"
        n_extra_p = 1

    # M11: VIF screening on the full design matrix at the chosen Tb
    if terms:
        X_full = _design(sign, tb_fit, out, extra, terms, hourly=dd_hourly if not is_2p else None, shift=sp_shift, clip=not is_2p)
        kept_terms, vif_dropped = _vif_screen(X_full, terms)
        if vif_dropped:
            dropped.update(vif_dropped)
            terms = kept_terms

    names = ["b0", _SLOPE_KEY[kind]] + [_TERM_KEY[t] for t in terms]
    X = _design(sign, tb_fit, out, extra, terms, hourly=dd_hourly if not is_2p else None, shift=sp_shift, clip=not is_2p)
    far = 0 if is_2p else int(np.count_nonzero(sign * (tb_fit - out) <= 0))
    constrain_b0_final = (not is_2p) and (far < MIN_FLAT_DAYS)
    fit = ols_hac(y, pd.DataFrame(X, columns=names), maxlags=None, use_t=True)
    params_arr = np.asarray(fit.params, dtype=float)
    if constrain_b0_final and (params_arr[0] < 0.0 or params_arr[0] > b0_max):
        b0_fixed = float(np.clip(params_arr[0], 0.0, b0_max))
        fit_rest = ols_hac(y - b0_fixed, pd.DataFrame(X[:, 1:], columns=names[1:]), maxlags=None, use_t=True)
        params_arr = np.concatenate([[b0_fixed], np.asarray(fit_rest.params, dtype=float)])
        yhat = b0_fixed + np.asarray(fit_rest.fittedvalues, dtype=float)
        hac = {"b0": (0.0, b0_max), **_conf(fit_rest, names[1:])}
    else:
        yhat = np.asarray(fit.fittedvalues, dtype=float)
        hac = _conf(fit, names)
    n_params = X.shape[1] + n_extra_p
    metrics, g = _metrics(y, yhat, n_params, dates=df.index)

    values: dict[str, float | None] = {"b0": None, _SLOPE_KEY[kind]: None, "balance_point": tb_val}
    values.update({k: None for t, k in _TERM_KEY.items() if t not in _NOT_A_TERM[kind]})
    values.update({nm: float(b) for nm, b in zip(names, params_arr)})
    # H1: keep setpoint_coef key in params for API compatibility (+HLI for heating, -HGI for cooling)
    if sp_constrained:
        values["setpoint_coef"] = float(sign * values[_SLOPE_KEY[kind]])

    # block bootstrap: repeating grid search for 3P; fixed Tb linear fit for 2P
    cols = {"out": out, "y": y, "_idx": np.arange(n, dtype=int), **{f"x_{t}": extra[t] for t in terms}}
    frame = pd.DataFrame(cols, index=df.index)
    draw_names = names if is_2p else names + ["balance_point"]

    def stat(d: pd.DataFrame) -> dict:
        ex = {t: d[f"x_{t}"].to_numpy() for t in terms}
        yd, od = d["y"].to_numpy(), d["out"].to_numpy()
        ridx = d["_idx"].to_numpy(dtype=int)
        hd = [dd_hourly[i] for i in ridx] if dd_hourly is not None else None
        sd = sp_shift[ridx] if sp_shift is not None else None
        active_t = [t for t in terms if np.nanstd(ex[t]) > 1e-12]
        if is_2p:
            tb_d = prior_tb
            X_d = _design(sign, tb_d, od, ex, active_t, shift=sd, clip=False)
            beta = np.linalg.lstsq(X_d, yd, rcond=None)[0]
        else:
            r = _grid_search(yd, od, ex, active_t, sign, grid, hourly=hd, shift=sd, b0_max=b0_max)
            if r is None:
                return dict.fromkeys(draw_names, float("nan"))
            tb_d = r[0]
            X_d = _design(sign, tb_d, od, ex, active_t, hourly=hd, shift=sd)
            n_flat_d = int(np.count_nonzero(sign * (tb_d - od) <= 0))
            beta, _ = _fit_at_tb(X_d, yd, constrain_b0=(n_flat_d < MIN_FLAT_DAYS), b0_max=b0_max)
        res_map = dict.fromkeys(draw_names, float("nan"))
        res_map["b0"] = float(beta[0])
        res_map[_SLOPE_KEY[kind]] = float(beta[1])
        for i, t in enumerate(active_t):
            res_map[_TERM_KEY[t]] = float(beta[2 + i])
        if not is_2p:
            res_map["balance_point"] = tb_d
        return res_map

    bootstrap_params = None
    blocks = n_blocks(frame, "7D")
    draws = block_bootstrap(frame, stat, block="7D", n=BOOT_N, min_blocks=MIN_BLOCKS)
    rows = np.column_stack([draws[nm] for nm in draw_names])
    usable = int(np.isfinite(rows).all(axis=1).sum())
    bp_grid_edge_share = 0.0
    if not is_2p and usable > 0:
        bp_draws = draws["balance_point"][np.isfinite(draws["balance_point"])]
        if len(bp_draws):
            bp_grid_edge_share = float(np.mean((bp_draws <= grid[0]) | (bp_draws >= grid[1])))
    intervals = _boot_conf(draws, {nm: values[nm] for nm in draw_names}, blocks, bp_bounds=(grid[0], grid[1]))
    method = "bootstrap"
    if not all(nm in intervals for nm in names):
        log.info("%s: bootstrap intervals unavailable (%d blocks, %d of %d draws usable); HAC at the fitted balance point", kind, blocks, usable, BOOT_N)
        method = "hac"
        intervals = {**hac, **({"balance_point": intervals["balance_point"]} if "balance_point" in intervals else {})}
    if usable:
        bootstrap_params = rows[np.isfinite(rows).all(axis=1)].tolist()

    # M2 / H2: record fitted ranges for every kept covariate
    cov_ranges: dict[str, list[float]] = {}
    for t in terms:
        col_name = sun_col if t == "sun" else _TERM_COL[t]
        vals = _col(df, col_name).dropna()
        if len(vals):
            cov_ranges[col_name] = [float(vals.min()), float(vals.max())]

    far = 0 if is_2p else int(np.count_nonzero(sign * (tb_fit - out) <= 0))
    flat_obs = (not is_2p) and (far >= MIN_FLAT_DAYS)
    first, last = _iso(df.index)
    details = {
        "model": kind, "model_form": model_form, "season": season, "y": y_col, "terms": terms, "dropped_terms": dropped,
        "extended": extended, "setpoint_ref": sp_ref, "setpoint_source": sp_source, "setpoint_constrained": sp_constrained,
        "humidity_ref": humidity_ref, "wind_ref": wind_ref, "sun_ref": sun_ref, "sun_col": sun_col,
        "cov_ranges": cov_ranges, "degree_day_method": "hourly" if use_hourly else "daily_mean",
        "n_params": n_params, "grid": list(grid), "first_day": first, "last_day": last,
        "balance_point_at_grid_edge": False if is_2p else bool(tb_fit <= grid[0] or tb_fit >= grid[1]),
        "balance_point_observed": flat_obs,
        "flat_region_observed": flat_obs,
        **({"b0_constrained": True} if constrain_b0_final else {}),
        **({"balance_point_held": True, "balance_point_prior": prior_tb} if is_2p else {}),
        "out_min": float(out.min()), "out_max": float(out.max()),
        "interval_method": method, "bootstrap_blocks": blocks, "bootstrap_draws": usable, "bootstrap_n": BOOT_N,
        "bootstrap_grid_edge_share": bp_grid_edge_share,
        **({"adjust_indoor": False} if not adjust_indoor else {}),
    }
    if bootstrap_params:
        details["bootstrap_param_names"] = draw_names
        details["bootstrap_params"] = bootstrap_params
    return AnalysisResult(kind=kind, ok=True, n=n, grade=g, values=values, intervals=intervals, metrics=metrics, details=details)


def fit_heating(days: pd.DataFrame, extended: bool = True, hours: pd.DataFrame | None = None,
                tz: str = "America/New_York", *, adjust_indoor: bool = True,
                b0_max: float = UNOBSERVED_B0_MAX) -> AnalysisResult:
    """Heating change-point model (kind ``cp_heat``); see the module note. From 21 usable heating days a full result
    (refused under 15 F of outdoor-temperature spread); from 5 to 20 an early estimate (``details["early"]``, needs 6 F
    of spread); below 5 a refusal. ``extended=False`` fits only ``b0 + b1*HDD_b``."""
    return _fit_hinge("cp_heat", days, extended, hours=hours, tz=tz, adjust_indoor=adjust_indoor, b0_max=b0_max)


def fit_cooling(days: pd.DataFrame, extended: bool = True, hours: pd.DataFrame | None = None,
                tz: str = "America/New_York", *, adjust_indoor: bool = True,
                b0_max: float = UNOBSERVED_B0_MAX) -> AnalysisResult:
    """Cooling change-point model (kind ``cp_cool``): CDD with a 55-80 F grid; same terms as heating
    except snow, plus outdoor moisture. Values are ``heat_gain_index`` (minutes per F-day), ``balance_point``,
    ``humidity_coef`` (minutes per g/kg of outdoor moisture above ``details["humidity_ref"]``) and the rest."""
    return _fit_hinge("cp_cool", days, extended, hours=hours, tz=tz, adjust_indoor=adjust_indoor, b0_max=b0_max)


# ---------------------------------------------------------------------------------- 5-parameter
def fit_5p(days: pd.DataFrame) -> AnalysisResult:
    """5-parameter model on total (heat + cool) daily runtime over both seasons (kind ``cp_5p``):
    ``b0 + heat_slope*max(0, Th - T) + cool_slope*max(0, T - Tc)`` with Th <= Tc on a 1 F grid.
    Needs at least 21 usable days in each season. Coefficients carry HAC intervals; the two change
    points have none."""
    kind = "cp_5p"
    if len(days) == 0 or "season" not in days.columns:
        return AnalysisResult.refuse(kind, f"no usable days yet; the 5-parameter model needs at least {MIN_DAYS} days in each season")
    heat = _col(days, "runtime_heat_min")
    cool = _col(days, "runtime_cool_min")
    df = _usable(days.assign(_y=heat + cool), "_y", None)
    counts = {s: int((df["season"] == s).sum()) for s in ("heating", "cooling")}
    short = [f"{c} usable {s} days" for s, c in counts.items() if c < MIN_DAYS]
    if short:
        return AnalysisResult.refuse(
            kind,
            f"only {' and '.join(short)}; the 5-parameter model needs at least {MIN_DAYS} days in each season",
            n=len(df),
        )
    out, y = _out(df).to_numpy(), _col(df, "_y").to_numpy()
    spread = float(out.max() - out.min())
    if spread < MIN_TEMP_RANGE_F:
        return AnalysisResult.refuse(kind, f"the daily mean outdoor temperature spans only {spread:.0f} F; the fit needs at least {MIN_TEMP_RANGE_F:.0f} F", n=len(df))
    if y.sum() <= 0:
        return AnalysisResult.refuse(kind, "no runtime was recorded on any usable day, so there is nothing to model", n=len(df))

    best = None
    for th in np.arange(40.0, 70.0 + 0.5, 1.0):
        for tc in np.arange(max(th, 55.0), 80.0 + 0.5, 1.0):
            if np.count_nonzero(out < th) < MIN_HINGE_DAYS or np.count_nonzero(out > tc) < MIN_HINGE_DAYS:
                continue
            X = np.column_stack([np.ones_like(out), np.maximum(0, th - out), np.maximum(0, out - tc)])
            sse = float(np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))
            if best is None or sse < best[0] - 1e-12:
                best = (sse, float(th), float(tc))
    if best is None:
        return AnalysisResult.refuse(kind, "no usable pair of balance points: too few days at both temperature extremes", n=len(df))
    _, th, tc = best
    names = ["b0", "heat_slope", "cool_slope"]
    X = np.column_stack([np.ones_like(out), np.maximum(0, th - out), np.maximum(0, out - tc)])
    fit = ols_hac(y, pd.DataFrame(X, columns=names), use_t=True)
    yhat = np.asarray(fit.fittedvalues, dtype=float)
    metrics, g = _metrics(y, yhat, 5, dates=df.index)
    values = {"heating_balance_point": th, "cooling_balance_point": tc,
              **{nm: float(b) for nm, b in zip(names, np.asarray(fit.params, dtype=float))}}
    first, last = _iso(df.index)
    details = {"model": kind, "y": "runtime_heat_min + runtime_cool_min", "n_params": 5, "first_day": first, "last_day": last,
               "days_heating": counts["heating"], "days_cooling": counts["cooling"], "terms": [], "dropped_terms": {}}
    return AnalysisResult(kind=kind, ok=True, n=len(df), grade=g, values=values, intervals=_conf(fit, names), metrics=metrics, details=details)


# ---------------------------------------------------------------------------------- night-only heating and cooling
NIGHT_SETTLE_H = 2      # hours after sunset before the walls and mass have stopped re-radiating the day's sun
MIN_NIGHT_HOURS = 4     # a night (or the part of one inside the window) shorter than this is left out
_NIGHT_COLUMNS = ("run_frac", "temp", "sun_elevation")


def _night_search(y: np.ndarray, hours_n: np.ndarray, X: np.ndarray) -> tuple[int, float] | None:
    """(column of ``X``, sse) of the best balance point; ``X[:, j]`` is the night's degree-days at grid point j.
    Requires >= MIN_HINGE_DAYS on the load side and >= MIN_FLAT_DAYS on the flat side (C2)."""
    best: tuple[int, float] | None = None
    for j in range(X.shape[1]):
        if np.count_nonzero(X[:, j] > 0) < MIN_HINGE_DAYS:
            continue
        if np.count_nonzero(X[:, j] <= 0) < MIN_FLAT_DAYS:
            continue
        D = np.column_stack([hours_n, X[:, j]])
        beta = np.linalg.lstsq(D, y, rcond=None)[0]
        sse = float(np.sum((y - D @ beta) ** 2))
        if best is None or sse < best[1] - 1e-12:
            best = (j, sse)
    return best


# kind -> (season model, +1 heating / -1 cooling, thermostat mode, word for the messages, slope key)
_NIGHT = {
    "cp_heat_night": ("cp_heat", 1.0, "heat", "heating", "heat_loss_index"),
    "cp_cool_night": ("cp_cool", -1.0, "cool", "cooling", "heat_gain_index"),
}


def fit_heating_night(hours: pd.DataFrame, *, days: pd.DataFrame | None = None,
                      tz: str = "America/New_York") -> AnalysisResult:
    """Heating change-point model on the hours of the night only (kind ``cp_heat_night``).

    Sun heats the walls and the structure by day, so the all-day ``heat_loss_index`` mixes the
    house's heat loss with how sunny the days were. After dark, and at least ``NIGHT_SETTLE_H`` hours
    after sunset, nothing of that is left, so the night alone is a cleaner read of the house.

    ``hours`` is the hourly frame (``frames.hourly_frame``: ``run_frac``, ``temp``, ``sun_elevation``,
    ``mode_name``). A night is a run of consecutive hours with ``sun_elevation < 0`` that started at
    least two such hours earlier; it counts only if every one of its hours has a known runtime and
    outdoor temperature and the thermostat was in heat mode. Per night::

        runtime_min = b0_per_hour * hours + heat_loss_index * DD,    DD = sum(max(0, Tb - T_hour)) / 24

    DD is in degF-days, so ``heat_loss_index`` is in minutes per degF-day, the same unit as ``cp_heat``.
    Tb is found on the heating grid by least squares as in ``fit_heating``; the coefficients carry HAC
    intervals and Tb a weekly-block bootstrap interval. Refuses with fewer than 21 usable nights or
    under 15 F of spread between the nights' mean outdoor temperatures, except that 5 to 20 nights (with at least 6 F of
    spread) give an early estimate, ``details["early"] = True``, as the module note describes."""
    return _fit_night("cp_heat_night", hours, days=days, tz=tz)


def fit_cooling_night(hours: pd.DataFrame, *, days: pd.DataFrame | None = None,
                      tz: str = "America/New_York") -> AnalysisResult:
    """The cooling counterpart of ``fit_heating_night`` (kind ``cp_cool_night``): nights in cool mode,
    ``DD = sum(max(0, T_hour - Tb)) / 24`` on the cooling grid, and the slope is ``heat_gain_index``. The same
    refusals, intervals and early estimates."""
    return _fit_night("cp_cool_night", hours, days=days, tz=tz)


def _fit_night(kind: str, hours: pd.DataFrame, *, days: pd.DataFrame | None = None,
               tz: str = "America/New_York") -> AnalysisResult:
    base, sign, mode, low, slope = _NIGHT[kind]
    missing = [c for c in _NIGHT_COLUMNS if c not in hours.columns] if len(hours) else list(_NIGHT_COLUMNS)
    if len(hours) == 0 or missing:
        return AnalysisResult.refuse(kind, "no hourly data with weather and sun position yet; the night-time model needs at least "
                                           f"{MIN_DAYS} usable nights")
    idx = pd.DatetimeIndex(hours.index)
    one = pd.Timedelta(hours=1)
    dark = pd.Series(_col(hours, "sun_elevation").to_numpy() < 0, index=idx)
    back = lambda s, k: s.reindex(idx - k * one, fill_value=False).to_numpy(dtype=bool)  # noqa: E731  (label-based: tolerates gaps)
    settled = dark.to_numpy() & back(dark, 1) & back(dark, 2)
    settled_s = pd.Series(settled, index=idx)
    night_no = np.cumsum(settled & ~back(settled_s, 1))
    temp, run = _col(hours, "temp").to_numpy(), _col(hours, "run_frac").to_numpy()
    heat = (hours["mode_name"].to_numpy() == mode) if "mode_name" in hours.columns else np.ones(len(hours), dtype=bool)
    not_excluded = np.ones(len(hours), dtype=bool)
    if days is not None and len(days) and "excluded_reason" in days.columns:
        bad_mask = days["excluded_reason"].notna() & (days["excluded_reason"] != "coverage")
        bad_dates = {pd.Timestamp(d).date() for d in days.index[bad_mask]}
        if bad_dates:
            local_dates = idx.tz_convert(tz).date if idx.tz is not None else idx.date
            not_excluded = np.array([d not in bad_dates for d in local_dates], dtype=bool)
    valid = settled & ~np.isnan(temp) & ~np.isnan(run) & heat & not_excluded

    frame = pd.DataFrame({"night": night_no[settled], "valid": valid[settled], "temp": temp[settled], "run": run[settled]},
                         index=idx[settled])
    g = frame.groupby("night")
    n_hours, n_valid = g.size(), g["valid"].sum()
    complete = n_hours.index[(n_valid == n_hours) & (n_hours >= MIN_NIGHT_HOURS)]
    n_all = int(len(n_hours))
    frame = frame[frame["night"].isin(complete)]
    nights = len(complete)
    if nights < EARLY_MIN_DAYS:
        return AnalysisResult.refuse(
            kind,
            f"only {nights} usable nights so far (of {n_all} seen); an early estimate of the night-time {low} model appears at "
            f"{EARLY_MIN_DAYS} nights and the full model at {MIN_DAYS} nights (a night counts when its hours after sunset all have a "
            f"known runtime and outdoor temperature, in {mode} mode)",
            n=nights,
        )
    early = nights < MIN_DAYS
    g = frame.groupby("night")
    first_hour = frame.index.to_series().groupby(frame["night"]).first()
    y = g["run"].sum().to_numpy() * 60.0
    hours_n = g.size().to_numpy().astype("float64")
    out_mean = g["temp"].mean().to_numpy()
    spread = float(out_mean.max() - out_mean.min())
    if early and spread < EARLY_MIN_TEMP_RANGE_F:
        return AnalysisResult.refuse(
            kind, f"the nights' mean outdoor temperature spans only {spread:.0f} F over these {nights} nights; even an early estimate "
                  f"needs {EARLY_MIN_TEMP_RANGE_F:.0f} F of spread to measure the slope (the full model needs {MIN_DAYS} nights and "
                  "more temperature range)", n=nights)
    if not early and spread < MIN_TEMP_RANGE_F:
        return AnalysisResult.refuse(
            kind, f"the nights' mean outdoor temperature spans only {spread:.0f} F over these {nights} nights; "
                  f"a change-point fit needs at least {MIN_TEMP_RANGE_F:.0f} F of spread", n=nights)
    if y.sum() <= 0:
        return AnalysisResult.refuse(kind, f"no {low} runtime was recorded on any of these {nights} nights, so there is nothing to model", n=nights)

    lo, hi, step = GRID[base]
    grid = np.arange(lo, hi + step / 2, step)
    pos = np.searchsorted(complete.to_numpy(), frame["night"].to_numpy())  # row of each hour among the nights
    t_h = frame["temp"].to_numpy()
    X = np.column_stack([np.bincount(pos, weights=np.maximum(0.0, sign * (tb - t_h)), minlength=nights) / 24.0 for tb in grid])
    if early:
        return _early_night(kind, y, hours_n, X, grid, out_mean, spread, nights, n_all, first_hour)
    found = _night_search(y, hours_n, X)
    is_2p = found is None
    prior_tb = EARLY_PRIOR_TB[kind]
    if is_2p:
        dd_2p = np.bincount(pos, weights=sign * (prior_tb - t_h), minlength=nights) / 24.0
        D = pd.DataFrame({"b0_per_hour": hours_n, slope: dd_2p})
        tb_val: float | None = None
        model_form = "2P"
        n_params = 2
        j = None
    else:
        j = found[0]
        tb_val = float(grid[j])
        D = pd.DataFrame({"b0_per_hour": hours_n, slope: X[:, j]})
        model_form = "3P"
        n_params = 3
    fit = ols_hac(y, D, maxlags=None, use_t=True)
    yhat = np.asarray(fit.fittedvalues, dtype=float)
    metrics, gr = _metrics(y, yhat, n_params, dates=pd.DatetimeIndex(first_hour.to_numpy()))
    params = dict(zip(D.columns, np.asarray(fit.params, dtype=float)))
    values: dict[str, float | None] = {slope: float(params[slope]), "balance_point": tb_val,
                                       "b0_per_hour": float(params["b0_per_hour"])}
    hac = _conf(fit, list(D.columns))
    boot = pd.DataFrame(X, index=pd.DatetimeIndex(first_hour.to_numpy()).as_unit("ns"), columns=[f"x{k}" for k in range(len(grid))])
    boot["y"], boot["h"] = y, hours_n
    xcols = [f"x{k}" for k in range(len(grid))]
    if is_2p:
        boot["dd2p"] = dd_2p

    def stat(d: pd.DataFrame) -> dict:
        yd, hd = d["y"].to_numpy(), d["h"].to_numpy()
        if is_2p:
            beta = np.linalg.lstsq(np.column_stack([hd, d["dd2p"].to_numpy()]), yd, rcond=None)[0]
            return {"b0_per_hour": float(beta[0]), slope: float(beta[1])}
        Xd = d[xcols].to_numpy()
        r = _night_search(yd, hd, Xd)
        if r is None:
            return {"b0_per_hour": float("nan"), slope: float("nan"), "balance_point": float("nan")}
        beta = np.linalg.lstsq(np.column_stack([hd, Xd[:, r[0]]]), yd, rcond=None)[0]
        return {"b0_per_hour": float(beta[0]), slope: float(beta[1]), "balance_point": float(grid[r[0]])}

    blocks = n_blocks(boot, "7D")
    est_keys = ("b0_per_hour", slope) if is_2p else ("b0_per_hour", slope, "balance_point")
    intervals = _boot_conf(block_bootstrap(boot, stat, block="7D", n=BOOT_N, min_blocks=MIN_BLOCKS),
                           {k: values[k] for k in est_keys}, blocks, bp_bounds=(lo, hi))
    method = "bootstrap"
    if not all(k in intervals for k in D.columns):
        log.info("%s: bootstrap intervals unavailable (%d blocks); HAC at the fitted balance point", kind, blocks)
        method = "hac"
        intervals = {**hac, **({"balance_point": intervals["balance_point"]} if "balance_point" in intervals else {})}

    first, last = _iso(boot.index)
    details = {
        "model": kind, "model_form": model_form, "season": low, "y": "night runtime_min", "nights": nights, "nights_seen": n_all,
        "mean_hours_per_night": float(hours_n.mean()), "settle_hours": NIGHT_SETTLE_H, "n_params": n_params, "grid": list(GRID[base]),
        "first_night": first, "last_night": last, "terms": [], "dropped_terms": {},
        "balance_point_at_grid_edge": False if is_2p else bool(tb_val <= lo or tb_val >= hi),
        "balance_point_observed": (not is_2p) and int(np.count_nonzero(X[:, j] <= 0)) >= MIN_FLAT_DAYS,
        "balance_point_held": is_2p,
        "balance_point_prior": prior_tb if is_2p else None,
        "interval_method": method, "bootstrap_blocks": blocks,
    }
    return AnalysisResult(kind=kind, ok=True, n=nights, grade=gr, values=values, intervals=intervals, metrics=metrics, details=details)


def _early_night(kind: str, y: np.ndarray, hours_n: np.ndarray, X: np.ndarray, grid: np.ndarray, out_mean: np.ndarray, spread: float,
                 nights: int, n_all: int, first_hour: pd.Series) -> AnalysisResult:
    """Early estimate of the night-time heating or cooling model (``EARLY_MIN_DAYS`` to ``MIN_DAYS - 1`` nights): the same model, the
    small-sample intervals of ``_early_profile`` and the balance point held at ``EARLY_PRIOR_TB`` when the nights' spread
    cannot locate it."""
    base, _sign, _mode, low, slope = _NIGHT[kind]
    lo, hi = float(grid[0]), float(grid[-1])
    cands = [(float(grid[j]), np.column_stack([hours_n, X[:, j]])) for j in range(X.shape[1])
             if np.count_nonzero(X[:, j] > 0) >= EARLY_MIN_HINGE_DAYS]
    locate = spread >= MIN_TEMP_RANGE_F
    prior = EARLY_PRIOR_TB[kind]
    night_dates = pd.DatetimeIndex(first_hour.to_numpy())
    fit = _early_profile(y, cands, ["b0_per_hour", slope], 1, prior, locate, (lo, hi), dates=night_dates)
    if fit is None:
        return AnalysisResult.refuse(
            kind, f"an early estimate cannot be made from these {nights} nights: the slope is not identifiable (too few nights with "
                  f"distinct temperatures {'below' if low == 'heating' else 'above'} any balance point between {lo:.0f} and {hi:.0f} F); the full model needs {MIN_DAYS} nights",
            n=nights)
    tb, D, beta = fit["tb"], fit["X"], fit["beta"]
    metrics, gr = _metrics(y, D @ beta, fit["p"], dates=night_dates)
    values: dict[str, float | None] = {slope: float(beta[1]), "balance_point": tb, "b0_per_hour": float(beta[0])}
    tb_iv = fit["intervals"]["balance_point"]
    held = None if locate else {"tb": tb, "prior": prior, "spread": spread, "lo": tb_iv[0], "hi": tb_iv[1]}
    j = int(np.argmin(np.abs(grid - tb)))
    first, last = _iso(pd.DatetimeIndex(first_hour.to_numpy()))
    details = {
        "model": kind, "season": low, "y": "night runtime_min", "nights": nights, "nights_seen": n_all,
        "mean_hours_per_night": float(hours_n.mean()), "settle_hours": NIGHT_SETTLE_H, "n_params": fit["p"], "grid": list(GRID[base]),
        "first_night": first, "last_night": last, "terms": [], "dropped_terms": {},
        "balance_point_at_grid_edge": bool(tb <= lo or tb >= hi),
        "balance_point_observed": int(np.count_nonzero(X[:, j] <= 0)) >= MIN_FLAT_DAYS and not held,
        "out_min": float(out_mean.min()), "out_max": float(out_mean.max()),
        "interval_method": "profile-t", "dof": fit["dof"], "interval_level_parts": EARLY_PART_LEVEL,
        "early": True, "days_have": nights, "days_needed": MIN_DAYS, "early_min_days": EARLY_MIN_DAYS,
        "balance_point_held": bool(held), "balance_point_prior": prior, "balance_point_set": fit["tb_set"], "balance_point_pad_f": fit["tb_pad"],
        "early_min_temp_range_f": EARLY_MIN_TEMP_RANGE_F, "note": _early_note(nights, "nights", held),
    }
    return AnalysisResult(kind=kind, ok=True, n=nights, grade=_cap_grade(gr), values=values, intervals=fit["intervals"],
                          metrics=metrics, details=details)


# ---------------------------------------------------------------------------------- prediction
def predict(result: AnalysisResult, days: pd.DataFrame) -> pd.Series:
    """Expected runtime (minutes per day) for each row of ``days`` under a fitted model, indexed like
    ``days``. A day with a missing input the model needs gets NaN rather than a guess. Predictions are
    not clipped: they are exactly what the fit would give. Raises ValueError for a refused result.

    Backward compatible with old stored fits: missing ``sun_col`` defaults to ``sun_kwh``, missing
    ``sun_ref`` defaults to ``0.0``, and fits with ``"setpoint"`` in ``details["terms"]`` keep the
    legacy additive term instead of the constrained ``T_eff`` shift."""
    if not result.ok:
        raise ValueError(f"cannot predict from a refused fit ({result.kind}: {result.refusal})")
    v, d = result.values, result.details
    adjust_in = d.get("adjust_indoor", True) is not False
    out = _out(days).to_numpy() if adjust_in else _col(days, "out_mean").to_numpy()
    if result.kind == "cp_5p":
        yhat = v["b0"] + v["heat_slope"] * np.maximum(0, v["heating_balance_point"] - out) \
            + v["cool_slope"] * np.maximum(0, out - v["cooling_balance_point"])
        return pd.Series(yhat, index=days.index, name="expected_runtime_min")
    sign = 1.0 if result.kind == "cp_heat" else -1.0
    terms = list(d.get("terms") or ())
    # H1: apply constrained setpoint shift only when the fit used it AND house_temp.out_eff has no indoor sensor
    if adjust_in and d.get("setpoint_constrained") and "setpoint" not in terms and not _has_house_temp_eff(days):
        sp_src = d.get("setpoint_source") or "setpoint_mean"
        sp_ref = float(d.get("setpoint_ref") or 0.0)
        if sp_src in days.columns:
            t_in = _col(days, sp_src).fillna(sp_ref).to_numpy()
            out = out - (t_in - sp_ref)
        elif "setpoint_mean" in days.columns:
            t_in = _col(days, "setpoint_mean").fillna(sp_ref).to_numpy()
            out = out - (t_in - sp_ref)
    is_2p = d.get("model_form") == "2P" or v.get("balance_point") is None
    if is_2p:
        tb_eff = float(d.get("balance_point_prior") or EARLY_PRIOR_TB.get(result.kind, 60.0))
        dd = sign * (tb_eff - out)
    else:
        dd = np.maximum(0.0, sign * (float(v["balance_point"]) - out))
    yhat = v["b0"] + v[_SLOPE_KEY[result.kind]] * dd
    sun_col = d.get("sun_col") or "sun_kwh"
    sun_ref = float(d.get("sun_ref") or 0.0)
    extra = _term_arrays(
        days, terms, float(d.get("setpoint_ref", 0.0)), float(d.get("humidity_ref", 0.0)),
        float(d.get("wind_ref", 0.0)), sun_ref=sun_ref, sun_col=sun_col,
    )
    unobs_flat = (not is_2p) and ((d.get("flat_region_observed") is False) or (d.get("balance_point_observed") is False))
    active_load = (dd > 0).astype("float64")
    if not is_2p and not unobs_flat:
        tb_val_f = float(v["balance_point"])
        out_bound = d.get("out_max") if sign > 0 else d.get("out_min")
        outside_fit = (
            (out > float(out_bound)) if (sign > 0 and out_bound is not None)
            else ((out < float(out_bound)) if (sign < 0 and out_bound is not None) else np.zeros(len(out), dtype=bool))
        )
        far_past = (sign * (tb_val_f - out)) <= -8.0
        beyond_flat = (dd <= 0) & (outside_fit | far_past)
        cov_gate = np.where(np.isnan(out), np.nan, (~beyond_flat).astype("float64"))
    else:
        cov_gate = active_load
    for t in terms:
        if t == "wind":
            term_x = extra[t] * dd / 24.0
        elif t in ("sun", "snow", "humidity"):
            term_x = extra[t] * (active_load if unobs_flat else cov_gate)
        else:
            term_x = extra[t]
        yhat = yhat + v[_TERM_KEY[t]] * term_x
    if unobs_flat:
        yhat = np.where(np.isnan(yhat), np.nan, np.where(dd <= 0, 0.0, yhat))
    return pd.Series(yhat, index=days.index, name="expected_runtime_min")
