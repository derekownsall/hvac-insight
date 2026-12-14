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


def _term_arrays(df: pd.DataFrame, terms: list[str], ref: float, humidity_ref: float = 0.0) -> dict[str, np.ndarray]:
    """The Tb-independent regressors (sun, snow, setpoint, humidity) and raw wind, as float arrays."""
    out: dict[str, np.ndarray] = {}
    for t in terms:
        v = _col(df, _TERM_COL[t]).to_numpy()
        if t == "snow":
            v = np.where(np.isnan(v), np.nan, (v > SNOW_DEPTH_M).astype("float64"))
        elif t == "setpoint":
            v = v - ref
        elif t == "humidity":
            v = v - humidity_ref
        out[t] = v
    return out


def _design(sign: float, tb: float, out: np.ndarray, extra: dict[str, np.ndarray], terms: list[str]) -> np.ndarray:
    """Columns: const, degree-days, then the terms in ``terms`` order. ``sign`` +1 heating, -1 cooling."""
    dd = np.maximum(0.0, sign * (tb - out))
    cols = [np.ones_like(out), dd]
    for t in terms:
        cols.append(extra[t] * dd / 24.0 if t == "wind" else extra[t])
    return np.column_stack(cols)


def _grid_search(y: np.ndarray, out: np.ndarray, extra: dict[str, np.ndarray], terms: list[str], sign: float,
                 grid: tuple[float, float, float]) -> tuple[float, float] | None:
    """(tb, sse) of the best candidate balance point, or None if no candidate is usable."""
    best: tuple[float, float] | None = None
    lo, hi, step = grid
    for tb in np.arange(lo, hi + step / 2, step):
        if np.count_nonzero(sign * (tb - out) > 0) < MIN_HINGE_DAYS:
            continue
        X = _design(sign, float(tb), out, extra, terms)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        sse = float(np.sum((y - X @ beta) ** 2))
        if best is None or sse < best[1] - 1e-12:
            best = (float(tb), sse)
    return best


def _metrics(y: np.ndarray, yhat: np.ndarray, p: int) -> tuple[dict[str, float], str]:
    cv, bias = cv_rmse(y, yhat, p), nmbe(y, yhat, p)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / sst if sst > 0 else float("nan")
    metrics = {"cv_rmse": cv, "nmbe": bias, "r2": r2, "rho": lag1_autocorr(y - yhat)}
    return metrics, grade(cv, bias, "daily")


def _conf(fit, names: list[str]) -> dict[str, tuple[float, float]]:
    ci = np.asarray(fit.conf_int(alpha=1 - CI_LEVEL), dtype=float)
    return {n: (float(ci[i, 0]), float(ci[i, 1])) for i, n in enumerate(names)}


def _boot_conf(draws: dict[str, np.ndarray], estimates: dict[str, float], blocks: int) -> dict[str, tuple[float, float]]:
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
        try:
            out[name] = bootstrap_interval(draws[name], est, blocks, CI_LEVEL)
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------------- early estimates
def _cap_grade(g: str) -> str:
    """An early estimate is never graded better than ``EARLY_MAX_GRADE``."""
    return EARLY_MAX_GRADE if g in ("A", "B") else g


def _early_profile(y: np.ndarray, candidates: list[tuple[float, np.ndarray]], names: list[str], slope_col: int,
                   prior: float, locate: bool, bounds: tuple[float, float]) -> dict | None:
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
    r = min(max(lag1_autocorr(y - best[1] @ best[2]), 0.0), 0.5)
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


def _early_hinge(kind: str, df: pd.DataFrame, extended: bool) -> AnalysisResult:
    """Early estimate of the heating/cooling hinge from ``EARLY_MIN_DAYS`` to ``MIN_DAYS - 1`` usable days: only
    ``b0 + slope*DD_tb`` (the optional terms need more days than this), Student-t intervals with the real degrees of
    freedom (``_early_profile``), the balance point held at ``EARLY_PRIOR_TB`` when the spread cannot locate it."""
    season, y_col, sign = _SEASON[kind], _Y_COL[kind], (1.0 if kind == "cp_heat" else -1.0)
    low = "heating" if kind == "cp_heat" else "cooling"
    n = len(df)
    out = _out(df).to_numpy()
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
    fit = _early_profile(y, cands, names, 1, prior, locate, (grid[0], grid[1]))
    if fit is None:
        return AnalysisResult.refuse(
            kind,
            f"an early estimate cannot be made from these {n} {low} days: the slope is not identifiable (too few days with distinct "
            f"temperatures on the {low} side of any balance point between {grid[0]:.0f} and {grid[1]:.0f} F); {soon}",
            n=n,
        )
    tb, X, beta = fit["tb"], fit["X"], fit["beta"]
    yhat = X @ beta
    metrics, g = _metrics(y, yhat, fit["p"])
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
    }
    return AnalysisResult(kind=kind, ok=True, n=n, grade=_cap_grade(g), values=values, intervals=fit["intervals"],
                          metrics=metrics, details=details)


# ---------------------------------------------------------------------------------- hinge models
def _fit_hinge(kind: str, days: pd.DataFrame, extended: bool) -> AnalysisResult:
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
        return _early_hinge(kind, df, extended)

    # which optional terms the data can support
    dropped: dict[str, str] = {}
    terms: list[str] = []
    if extended:
        for t in _TERM_ORDER:
            if t in _NOT_A_TERM[kind]:
                continue
            v = _col(df, _TERM_COL[t])
            if v.notna().mean() < MIN_PRESENT:
                dropped[t] = "missing data"
            else:
                terms.append(t)
        if terms:
            df = df[np.logical_and.reduce([_col(df, _TERM_COL[t]).notna().to_numpy() for t in terms])]
        for t in list(terms):
            v = _col(df, _TERM_COL[t])
            if t == "snow":
                snowy = int((v > SNOW_DEPTH_M).sum())
                if min(snowy, len(v) - snowy) < MIN_FLAT_DAYS:
                    dropped[t] = "no variation"
                    terms.remove(t)
            elif not v.std() > 0:
                dropped[t] = "no variation"
                terms.remove(t)
            elif t == "humidity" and abs(float(np.corrcoef(v, _out(df))[0, 1])) > MAX_HUMIDITY_CORR:
                # warm air holds more water: when the two moved as one, neither effect can be told from the other
                dropped[t] = "moves with the temperature too closely to tell them apart"
                terms.remove(t)
    n = len(df)
    if n < MIN_DAYS:
        return AnalysisResult.refuse(
            kind, f"only {n} {low} days have all the weather and setpoint values the model needs; it needs at least {MIN_DAYS} days", n=n
        )

    out = _out(df).to_numpy()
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

    ref = float(np.median(_col(df, "setpoint_mean"))) if "setpoint" in terms else 0.0
    humidity_ref = float(np.median(_col(df, "out_w"))) if "humidity" in terms else 0.0
    extra = _term_arrays(df, terms, ref, humidity_ref)
    grid = GRID[kind]
    found = _grid_search(y, out, extra, terms, sign, grid)
    if found is None:
        return AnalysisResult.refuse(
            kind, f"no usable balance point: fewer than {MIN_HINGE_DAYS} days fall on the {low} side of any temperature between "
                  f"{grid[0]:.0f} and {grid[1]:.0f} F", n=n,
        )
    tb = found[0]

    names = ["b0", _SLOPE_KEY[kind]] + [_TERM_KEY[t] for t in terms]
    X = _design(sign, tb, out, extra, terms)
    fit = ols_hac(y, pd.DataFrame(X, columns=names), use_t=True)
    yhat = np.asarray(fit.fittedvalues, dtype=float)
    metrics, g = _metrics(y, yhat, X.shape[1] + 1)  # +1: the balance point is a fitted parameter

    values: dict[str, float | None] = {"b0": None, _SLOPE_KEY[kind]: None, "balance_point": tb}
    values.update({k: None for t, k in _TERM_KEY.items() if t not in _NOT_A_TERM[kind]})
    values.update({nm: float(b) for nm, b in zip(names, np.asarray(fit.params, dtype=float))})
    hac = _conf(fit, names)

    # block bootstrap repeating the grid search: intervals for every coefficient and the balance point
    cols = {"out": out, "y": y, **{f"x_{t}": extra[t] for t in terms}}
    frame = pd.DataFrame(cols, index=df.index)

    draw_names = names + ["balance_point"]

    def stat(d: pd.DataFrame) -> dict:
        ex = {t: d[f"x_{t}"].to_numpy() for t in terms}
        yd, od = d["y"].to_numpy(), d["out"].to_numpy()
        r = _grid_search(yd, od, ex, terms, sign, grid)
        if r is None:
            return dict.fromkeys(draw_names, float("nan"))
        beta = np.linalg.lstsq(_design(sign, r[0], od, ex, terms), yd, rcond=None)[0]
        return dict(zip(draw_names, [*map(float, beta), r[0]]))

    bootstrap_params = None
    blocks = n_blocks(frame, "7D")
    draws = block_bootstrap(frame, stat, block="7D", n=BOOT_N, min_blocks=MIN_BLOCKS)
    rows = np.column_stack([draws[nm] for nm in draw_names])
    usable = int(np.isfinite(rows).all(axis=1).sum())
    intervals = _boot_conf(draws, {nm: values[nm] for nm in draw_names}, blocks)
    method = "bootstrap"
    if not all(nm in intervals for nm in names):
        log.info("%s: bootstrap intervals unavailable (%d blocks, %d of %d draws usable); HAC at the fitted balance point", kind, blocks, usable, BOOT_N)
        method = "hac"
        intervals = {**hac, **({"balance_point": intervals["balance_point"]} if "balance_point" in intervals else {})}
    if usable:
        # every usable draw's coefficient vector (incl. the balance point), kept for the normal-year rating's intervals
        bootstrap_params = rows[np.isfinite(rows).all(axis=1)].tolist()

    far = int(np.count_nonzero(sign * (tb - out) <= 0))
    first, last = _iso(df.index)
    details = {
        "model": kind, "season": season, "y": y_col, "terms": terms, "dropped_terms": dropped, "extended": extended,
        "setpoint_ref": ref, "humidity_ref": humidity_ref, "n_params": X.shape[1] + 1, "grid": list(grid), "first_day": first, "last_day": last,
        "balance_point_at_grid_edge": bool(tb <= grid[0] or tb >= grid[1]),
        # False when almost no day lies on the no-load side: the kink was never seen, so the balance point is a lower/upper bound
        "balance_point_observed": far >= MIN_FLAT_DAYS,
        "out_min": float(out.min()), "out_max": float(out.max()),
        "interval_method": method, "bootstrap_blocks": blocks, "bootstrap_draws": usable, "bootstrap_n": BOOT_N,
    }
    if bootstrap_params:
        details["bootstrap_param_names"] = draw_names
        details["bootstrap_params"] = bootstrap_params
    return AnalysisResult(kind=kind, ok=True, n=n, grade=g, values=values, intervals=intervals, metrics=metrics, details=details)


def fit_heating(days: pd.DataFrame, extended: bool = True) -> AnalysisResult:
    """Heating change-point model (kind ``cp_heat``); see the module note. From 21 usable heating days a full result
    (refused under 15 F of outdoor-temperature spread); from 5 to 20 an early estimate (``details["early"]``, needs 6 F
    of spread); below 5 a refusal. ``extended=False`` fits only ``b0 + b1*HDD_b``."""
    return _fit_hinge("cp_heat", days, extended)


def fit_cooling(days: pd.DataFrame, extended: bool = True) -> AnalysisResult:
    """Cooling change-point model (kind ``cp_cool``): CDD with a 55-80 F grid; same terms as heating
    except snow, plus outdoor moisture. Values are ``heat_gain_index`` (minutes per F-day), ``balance_point``,
    ``humidity_coef`` (minutes per g/kg of outdoor moisture above ``details["humidity_ref"]``) and the rest."""
    return _fit_hinge("cp_cool", days, extended)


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
    metrics, g = _metrics(y, yhat, 5)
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
    """(column of ``X``, sse) of the best balance point; ``X[:, j]`` is the night's degree-days at grid point j."""
    best: tuple[int, float] | None = None
    for j in range(X.shape[1]):
        if np.count_nonzero(X[:, j] > 0) < MIN_HINGE_DAYS:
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


def fit_heating_night(hours: pd.DataFrame) -> AnalysisResult:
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
    return _fit_night("cp_heat_night", hours)


def fit_cooling_night(hours: pd.DataFrame) -> AnalysisResult:
    """The cooling counterpart of ``fit_heating_night`` (kind ``cp_cool_night``): nights in cool mode,
    ``DD = sum(max(0, T_hour - Tb)) / 24`` on the cooling grid, and the slope is ``heat_gain_index``. The same
    refusals, intervals and early estimates."""
    return _fit_night("cp_cool_night", hours)


def _fit_night(kind: str, hours: pd.DataFrame) -> AnalysisResult:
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
    valid = settled & ~np.isnan(temp) & ~np.isnan(run) & heat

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
    if found is None:
        return AnalysisResult.refuse(
            kind, f"no usable balance point: fewer than {MIN_HINGE_DAYS} nights fall on the {low} side of any temperature between "
                  f"{lo:.0f} and {hi:.0f} F", n=nights)
    j = found[0]
    tb = float(grid[j])
    D = pd.DataFrame({"b0_per_hour": hours_n, slope: X[:, j]})
    fit = ols_hac(y, D, use_t=True)
    yhat = np.asarray(fit.fittedvalues, dtype=float)
    metrics, gr = _metrics(y, yhat, 3)  # two coefficients plus the balance point
    params = dict(zip(D.columns, np.asarray(fit.params, dtype=float)))
    values: dict[str, float | None] = {slope: float(params[slope]), "balance_point": tb,
                                       "b0_per_hour": float(params["b0_per_hour"])}
    hac = _conf(fit, list(D.columns))
    boot = pd.DataFrame(X, index=pd.DatetimeIndex(first_hour.to_numpy()).as_unit("ns"), columns=[f"x{k}" for k in range(len(grid))])
    boot["y"], boot["h"] = y, hours_n
    xcols = [f"x{k}" for k in range(len(grid))]

    def stat(d: pd.DataFrame) -> dict:
        yd, hd, Xd = d["y"].to_numpy(), d["h"].to_numpy(), d[xcols].to_numpy()
        r = _night_search(yd, hd, Xd)
        if r is None:
            return {"b0_per_hour": float("nan"), slope: float("nan"), "balance_point": float("nan")}
        beta = np.linalg.lstsq(np.column_stack([hd, Xd[:, r[0]]]), yd, rcond=None)[0]
        return {"b0_per_hour": float(beta[0]), slope: float(beta[1]), "balance_point": float(grid[r[0]])}

    blocks = n_blocks(boot, "7D")
    intervals = _boot_conf(block_bootstrap(boot, stat, block="7D", n=BOOT_N, min_blocks=MIN_BLOCKS),
                           {k: values[k] for k in ("b0_per_hour", slope, "balance_point")}, blocks)
    method = "bootstrap"
    if not all(k in intervals for k in D.columns):
        log.info("%s: bootstrap intervals unavailable (%d blocks); HAC at the fitted balance point", kind, blocks)
        method = "hac"
        intervals = {**hac, **({"balance_point": intervals["balance_point"]} if "balance_point" in intervals else {})}

    first, last = _iso(boot.index)
    details = {
        "model": kind, "season": low, "y": "night runtime_min", "nights": nights, "nights_seen": n_all,
        "mean_hours_per_night": float(hours_n.mean()), "settle_hours": NIGHT_SETTLE_H, "n_params": 3, "grid": list(GRID[base]),
        "first_night": first, "last_night": last, "terms": [], "dropped_terms": {},
        "balance_point_at_grid_edge": bool(tb <= lo or tb >= hi),
        "balance_point_observed": int(np.count_nonzero(X[:, j] <= 0)) >= MIN_FLAT_DAYS,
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
    fit = _early_profile(y, cands, ["b0_per_hour", slope], 1, prior, locate, (lo, hi))
    if fit is None:
        return AnalysisResult.refuse(
            kind, f"an early estimate cannot be made from these {nights} nights: the slope is not identifiable (too few nights with "
                  f"distinct temperatures {'below' if low == 'heating' else 'above'} any balance point between {lo:.0f} and {hi:.0f} F); the full model needs {MIN_DAYS} nights",
            n=nights)
    tb, D, beta = fit["tb"], fit["X"], fit["beta"]
    metrics, gr = _metrics(y, D @ beta, fit["p"])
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
    not clipped: they are exactly what the fit would give. Raises ValueError for a refused result."""
    if not result.ok:
        raise ValueError(f"cannot predict from a refused fit ({result.kind}: {result.refusal})")
    v, d = result.values, result.details
    out = _out(days).to_numpy()
    if result.kind == "cp_5p":
        yhat = v["b0"] + v["heat_slope"] * np.maximum(0, v["heating_balance_point"] - out) \
            + v["cool_slope"] * np.maximum(0, out - v["cooling_balance_point"])
        return pd.Series(yhat, index=days.index, name="expected_runtime_min")
    sign = 1.0 if result.kind == "cp_heat" else -1.0
    dd = np.maximum(0.0, sign * (v["balance_point"] - out))
    yhat = v["b0"] + v[_SLOPE_KEY[result.kind]] * dd
    extra = _term_arrays(days, list(d["terms"]), float(d.get("setpoint_ref", 0.0)), float(d.get("humidity_ref", 0.0)))
    for t in d["terms"]:
        yhat = yhat + v[_TERM_KEY[t]] * (extra[t] * dd / 24.0 if t == "wind" else extra[t])
    return pd.Series(yhat, index=days.index, name="expected_runtime_min")
