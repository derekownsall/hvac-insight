"""Statistics toolkit: AnalysisResult, ASHRAE Guideline 14 metrics, HAC regression,
block bootstrap, fractional savings uncertainty, CUSUM and Bayesian online change-point
detection.

Conventions: CV(RMSE) and NMBE are percentages. Numeric helpers return NaN for degenerate
input (they never raise for "not enough data"); callers turn that into a refusal. NaN/inf
never leave this module through ``AnalysisResult.to_json``.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import special
from scipy import stats as sps


# --------------------------------------------------------------------------- result type
def _clean(v):
    """Make a value strict-JSON safe and never raise: non-finite floats, NaT and NA become None,
    timestamps/datetimes/dates become ISO strings, sets become sorted lists, numpy scalars become
    Python ones, containers recurse and any other object becomes its ``str``."""
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return v.isoformat()
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        items = [_clean(x) for x in v]
        try:
            return sorted(items)
        except TypeError:
            return sorted(items, key=str)
    if isinstance(v, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        return [_clean(x) for x in v]
    return str(v)


@dataclass
class AnalysisResult:
    """Uniform return type of every analysis. ``ok=False`` is a refusal: ``refusal`` holds a
    human-readable reason and ``grade`` is "insufficient"."""

    kind: str
    ok: bool
    refusal: str | None = None
    n: int = 0
    grade: str = "insufficient"
    values: dict[str, float | None] = field(default_factory=dict)
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    @classmethod
    def refuse(cls, kind: str, reason: str, n: int = 0) -> AnalysisResult:
        return cls(kind=kind, ok=False, refusal=reason, n=n)

    def to_json(self) -> str:
        data = {
            "kind": self.kind,
            "ok": self.ok,
            "refusal": self.refusal,
            "n": int(self.n),
            "grade": self.grade,
            "values": _clean(self.values),
            # an interval with a non-finite end is meaningless: drop it
            "intervals": {
                str(k): pair
                for k, (lo, hi) in self.intervals.items()
                if None not in (pair := [_clean(lo), _clean(hi)]) and all(isinstance(x, (int, float)) for x in pair)
            },
            "metrics": {
                str(k): c for k, v in self.metrics.items()
                if isinstance(c := _clean(v), (int, float)) and not isinstance(c, bool)
            },
            "details": _clean(self.details),
        }
        return json.dumps(data, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> AnalysisResult:
        d = json.loads(text)
        return cls(
            kind=d["kind"],
            ok=d["ok"],
            refusal=d.get("refusal"),
            n=d.get("n", 0),
            grade=d.get("grade", "insufficient"),
            values=d.get("values", {}),
            intervals={k: (v[0], v[1]) for k, v in d.get("intervals", {}).items()},
            metrics=d.get("metrics", {}),
            details=d.get("details", {}),
        )


# --------------------------------------------------------------------------- regression
def newey_west_lag(n: int) -> int:
    """Automatic Newey-West (HAC) lag bandwidth: ``floor(4 * (n / 100)^(2/9))`` (clamped to >= 0)."""
    if n < 3:
        return 0
    return max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def ols_hac(y, X: pd.DataFrame, maxlags: int | None = None, use_t: bool = False):
    """OLS fit with Newey-West (HAC) covariance, so standard errors, t and p values and
    confidence intervals are corrected for autocorrelated residuals. ``maxlags=None`` uses the
    standard bandwidth ``floor(4 * (n / 100)^(2/9))`` (e.g. 2 for n=26, 3 for n=60). ``use_t``
    takes the intervals from Student t (n - k dof) instead of the normal, which is wider and
    more honest for the 21-60 day samples of this app."""
    arr = np.asarray(y, dtype=float)
    lags = newey_west_lag(len(arr)) if maxlags is None else int(maxlags)
    return sm.OLS(arr, X).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}, use_t=use_t
    )


# --------------------------------------------------------------------------- GL14 metrics
def _pair(y, yhat) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float).ravel(), np.asarray(yhat, dtype=float).ravel()


def cv_rmse(y, yhat, p: int) -> float:
    """ASHRAE Guideline 14 CV(RMSE) in percent: 100 * sqrt(sum(e^2)/(n-p)) / mean(y).
    NaN when n <= p or mean(y) <= 0 (a ratio to a non-positive mean is meaningless; grade then
    says "insufficient")."""
    y, yhat = _pair(y, yhat)
    n = len(y)
    if n <= p or not y.mean() > 0:
        return float("nan")
    return float(100.0 * math.sqrt(np.sum((y - yhat) ** 2) / (n - p)) / y.mean())


def nmbe(y, yhat, p: int) -> float:
    """ASHRAE Guideline 14 NMBE in percent: 100 * sum(y - yhat) / ((n-p) * mean(y)).
    NaN when n <= p or mean(y) == 0."""
    y, yhat = _pair(y, yhat)
    n = len(y)
    if n <= p or y.mean() == 0:
        return float("nan")
    return float(100.0 * np.sum(y - yhat) / ((n - p) * y.mean()))


# (CV(RMSE) %, |NMBE| %) upper limits for grades A, B, C. These are this app's own
# choices (Guideline 14 itself only gives pass/fail limits of 15/5 monthly-daily and 30/10
# hourly); they are documented here and shown next to every number.
_GRADE_LIMITS = {
    "daily": (("A", 15.0, 5.0), ("B", 25.0, 10.0), ("C", 35.0, 15.0)),
    "hourly": (("A", 30.0, 10.0), ("B", 40.0, 10.0), ("C", 50.0, 15.0)),
}


def grade(cv: float, nmbe_: float, resolution: str) -> str:
    """Model quality grade "A"/"B"/"C"/"insufficient" from CV(RMSE) and |NMBE| (percent).
    daily: A <= 15/5, B <= 25/10, C <= 35/15. hourly: A <= 30/10, B <= 40/10, C <= 50/15.
    Non-finite inputs are "insufficient"."""
    if resolution not in _GRADE_LIMITS:
        raise ValueError(f"resolution must be 'daily' or 'hourly', got {resolution!r}")
    if not (math.isfinite(cv) and math.isfinite(nmbe_)):
        return "insufficient"
    for letter, cv_max, nmbe_max in _GRADE_LIMITS[resolution]:
        if cv <= cv_max and abs(nmbe_) <= nmbe_max:
            return letter
    return "insufficient"


# --------------------------------------------------------------------------- bootstrap
MIN_BLOCKS = 4  # fewer blocks allow too few distinct resamples (3 blocks: 10) for a percentile interval


def _calendar_blocks(df: pd.DataFrame, block: str = "7D") -> list[pd.DataFrame]:
    """Cut ``df`` into non-empty calendar blocks of length ``block``, merging a tiny trailing partial block
    (< 3 calendar days when the previous block spans >= 3 days, ``block`` >= 3 days, and there are at least
    ``MIN_BLOCKS`` blocks) into the previous block so e.g. 22 days does not masquerade as 4 full weeks."""
    if len(df) == 0:
        return []
    blocks = [g for _, g in df.groupby(pd.Grouper(freq=block)) if len(g)]
    if len(blocks) >= MIN_BLOCKS:
        try:
            span_s = pd.Timedelta(block).total_seconds()
        except ValueError:
            span_s = 0.0
        if span_s >= 3 * 86400:
            prev_days = blocks[-2].index.normalize().nunique()
            tail_days = blocks[-1].index.normalize().nunique()
            if tail_days < 3 and prev_days >= 3:
                blocks[-2] = pd.concat([blocks[-2], blocks[-1]])
                blocks.pop()
    return blocks


def n_blocks(df: pd.DataFrame, block: str = "7D") -> int:
    """Number of calendar blocks ``block_bootstrap`` cuts ``df`` into."""
    return len(_calendar_blocks(df, block))


def block_bootstrap(
    df: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float | dict],
    block: str = "7D",
    n: int = 400,
    seed: int = 0,
    min_blocks: int = 1,
):
    """Moving-block-free (non-overlapping) block bootstrap: the frame is cut into calendar
    blocks of length ``block`` (default one week), blocks are resampled with replacement
    to the original block count, and ``stat`` is evaluated on each resample. Returns an
    array of n values, or a dict of arrays when ``stat`` returns a dict. Raises ValueError
    for an empty frame (callers check sufficiency first). With fewer than ``min_blocks``
    blocks every value is NaN, so ``interval`` refuses: a percentile interval from so few
    distinct resamples would be meaningless. Pass ``min_blocks=MIN_BLOCKS`` (4) for that guard;
    the default (1) keeps the old behaviour for callers that have not opted in."""
    if len(df) == 0:
        raise ValueError("block_bootstrap needs a non-empty DataFrame")
    blocks = _calendar_blocks(df, block)
    k = len(blocks)
    if k < min_blocks:
        probe = stat(df)
        if isinstance(probe, dict):
            return {key: np.full(n, np.nan) for key in probe}
        return np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    out: list = []
    for _ in range(n):
        pick = rng.integers(0, k, size=k)
        out.append(stat(pd.concat([blocks[i] for i in pick])))
    if out and isinstance(out[0], dict):
        return {key: np.array([o[key] for o in out], dtype=float) for key in out[0]}
    return np.array(out, dtype=float)


def interval(samples, level: float = 0.90) -> tuple[float, float]:
    """Central percentile interval of bootstrap samples (non-finite samples ignored)."""
    a = np.asarray(samples, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("no finite samples")
    lo, hi = np.quantile(a, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_interval(
    samples,
    estimate: float,
    blocks: int,
    level: float = 0.90,
    *,
    robust: bool = True,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Interval for a statistic from block-bootstrap ``samples`` drawn over ``blocks`` blocks, corrected for the
    small number of blocks. A plain percentile interval from k blocks is too narrow (the resampled spread is
    about (k-1)/k of the real one, and the normal tail is too thin for k-1 degrees of freedom): on synthetic
    60-day change-point fits it covered the truth 71-76% of the time at a nominal 90%. Both intervals below are
    widened by sqrt(k/(k-1)) * t(k-1)/z, and their union is returned (it covered 89-93%):

    * the percentile interval, its two halves stretched about the bootstrap median;
    * ``estimate`` +- t(k-1) * sqrt(k/(k-1)) * sd(samples).

    With ``robust=True`` (default), ``sd`` uses ``1.4826 * MAD`` (falling back to ``std(ddof=1)`` when MAD is 0)
    so a handful of degenerate bootstrap draws cannot explode the interval. When ``bounds=(lo, hi)`` is given
    the returned interval is clipped to those bounds.

    Non-finite samples are ignored; raises ValueError without at least 2 finite samples or 2 blocks."""
    a = np.asarray(samples, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2 or blocks < 2 or not math.isfinite(estimate):
        raise ValueError("not enough bootstrap samples or blocks")
    tail = 0.5 + level / 2
    t = float(sps.t.ppf(tail, blocks - 1))
    widen = math.sqrt(blocks / (blocks - 1))
    stretch = widen * t / float(sps.norm.ppf(tail))
    lo, hi = np.quantile(a, [1 - tail, tail])
    mid = float(np.median(a))
    if robust:
        mad = float(np.median(np.abs(a - mid))) * _MAD_TO_SIGMA
        std = float(a.std(ddof=1))
        base_sd = mad if (mad > 0 and std > 2.5 * mad) else std
    else:
        base_sd = float(a.std(ddof=1))
    sd = base_sd * widen
    out_lo = float(min(mid - (mid - lo) * stretch, estimate - t * sd))
    out_hi = float(max(mid + (hi - mid) * stretch, estimate + t * sd))
    if bounds is not None:
        out_lo = max(out_lo, float(bounds[0]))
        out_hi = min(out_hi, float(bounds[1]))
    return (out_lo, out_hi)


# --------------------------------------------------------------------------- savings
def lag1_autocorr(resid, dates=None) -> float:
    """Lag-1 autocorrelation of mean-removed residuals (0.0 if undefined).

    When ``dates`` is given (a date/timestamp sequence aligned with ``resid``), only consecutive
    calendar days (gap == 1 day) contribute, normalized by Cauchy-Schwarz over those consecutive
    pairs so the estimate is guaranteed to lie in ``[-1.0, 1.0]`` even with date gaps."""
    e = np.asarray(resid, dtype=float).ravel()
    if len(e) < 3:
        return 0.0
    e = e - e.mean()
    if dates is None:
        denom = float(np.sum(e * e))
        if denom <= 0:
            return 0.0
        return float(np.clip(np.sum(e[1:] * e[:-1]) / denom, -1.0, 1.0))
    idx = pd.DatetimeIndex(dates).normalize()
    if len(idx) != len(e):
        raise ValueError("dates must have the same length as resid")
    consecutive = np.asarray((idx[1:] - idx[:-1]) == pd.Timedelta(days=1), dtype=bool)
    if not consecutive.any():
        return 0.0
    e1 = e[1:][consecutive]
    e0 = e[:-1][consecutive]
    denom = math.sqrt(float(np.sum(e1 * e1) * np.sum(e0 * e0)))
    if denom <= 0:
        return 0.0
    return float(np.clip(np.sum(e1 * e0) / denom, -1.0, 1.0))


def fractional_savings_uncertainty(
    cv: float, n_base: int, m_post: int, rho: float, savings_frac: float, level: float = 0.90,
    n_params: int = 2,
) -> float:
    """ASHRAE Guideline 14 fractional savings uncertainty: the half-width of the interval,
    relative to the savings, i.e. savings are savings * (1 +- result).

        t * 1.26 * CV * sqrt((n/n') * (1 + 2/n') * (1/m)) / F,   n' = n (1 - rho)/(1 + rho)

    ``cv`` is the baseline model's CV(RMSE) in percent (as returned by cv_rmse; converted to
    a fraction here), n = ``n_base``, m = ``m_post``, F = ``savings_frac`` (fractional
    savings, e.g. 0.2). t is Student-t at the two-sided ``level`` with ``max(1, n' - n_params)`` dof.
    rho (residual lag-1 autocorrelation) is clamped to [0, 0.99]. Returns NaN when the
    inputs cannot support it (F == 0, n' <= 2, m < 1)."""
    if not all(math.isfinite(v) for v in (cv, rho, savings_frac)):
        return float("nan")
    if savings_frac == 0 or n_base < 1 or m_post < 1:
        return float("nan")
    rho = min(max(rho, 0.0), 0.99)
    n_eff = n_base * (1 - rho) / (1 + rho)
    if n_eff <= 2.0:
        return float("nan")
    dof = max(1.0, n_eff - max(int(n_params), 1))
    t = float(sps.t.ppf(0.5 + level / 2, dof))
    root = math.sqrt((n_base / n_eff) * (1 + 2 / n_eff) * (1 / m_post))  # Guideline 14 uses n' in (1 + 2/n')
    return float(abs(t * 1.26 * (cv / 100.0) * root / savings_frac))


# --------------------------------------------------------------------------- change detection
def cusum(z, k: float = 0.5, h: float = 5.0) -> list[int]:
    """Two-sided tabular CUSUM on standardized values ``z``. Returns the indices where the
    upper or lower sum exceeds h; both sums reset to 0 after an alarm."""
    s_hi = s_lo = 0.0
    alarms: list[int] = []
    for i, v in enumerate(np.asarray(z, dtype=float).ravel()):
        s_hi = max(0.0, s_hi + v - k)
        s_lo = max(0.0, s_lo - v - k)
        if s_hi > h or s_lo > h:
            alarms.append(i)
            s_hi = s_lo = 0.0
    return alarms


def bocpd(
    x,
    hazard: float = 1 / 90,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
    lag: int = 10,
    tol: int = 3,
) -> np.ndarray:
    """Adams & MacKay (2007) Bayesian online change-point detection, constant hazard,
    Normal-Gamma prior (Student-t predictive).

    Returns P(change at t) per index: the posterior probability that a new regime began
    within ``tol`` observations of t (the exact start is never sharply identified), judged
    with ``lag`` further observations of evidence (fewer for the last ``lag`` indices, which
    are therefore less certain). Index 0 is always 0. Raises ValueError on non-finite
    input."""
    x = np.asarray(x, dtype=float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError("bocpd input must be finite")
    T = len(x)
    if T < 2:
        return np.zeros(T)
    # R[r, s] = P(run length r | x[0..s-1]); r = observations since the last change
    R = np.zeros((T + 1, T + 1))
    R[0, 0] = 1.0
    mu = np.array([mu0], dtype=float)
    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    beta = np.array([beta0], dtype=float)
    for t in range(T):
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        # Student-t predictive: 2*alpha dof, location mu, squared scale beta(k+1)/(alpha k)
        logpred = (
            special.gammaln(alpha + 0.5) - special.gammaln(alpha)
            - 0.5 * np.log(2 * alpha * np.pi * scale2)
            - (alpha + 0.5) * np.log1p((x[t] - mu) ** 2 / (2 * alpha * scale2))
        )
        pred = np.exp(logpred - logpred.max())
        prior = R[: t + 1, t]
        growth = prior * pred * (1 - hazard)
        change = np.sum(prior * pred * hazard)
        R[1 : t + 2, t + 1] = growth
        R[0, t + 1] = change
        R[: t + 2, t + 1] /= R[: t + 2, t + 1].sum()
        mu_new = np.concatenate([[mu0], (kappa * mu + x[t]) / (kappa + 1)])
        beta_new = np.concatenate([[beta0], beta + kappa * (x[t] - mu) ** 2 / (2 * (kappa + 1))])
        kappa = np.concatenate([[kappa0], kappa + 1])
        alpha = np.concatenate([[alpha0], alpha + 0.5])
        mu, beta = mu_new, beta_new
    prob = np.zeros(T)
    for c in range(1, T):
        s = min(c + lag, T - 1)  # last observation used as evidence
        # run lengths whose run began within `tol` observations of c
        r_lo = max(s - (c + tol) + 1, 1)
        r_hi = s - max(c - tol, 1) + 1
        prob[c] = R[r_lo : r_hi + 1, s + 1].sum()
    return prob


_MAD_TO_SIGMA = 1.4826
_MAD_REL_FLOOR = 1e-6


def standardise(x) -> np.ndarray:
    """Robust z-scores: (x - median) / (1.4826 * MAD). The MAD is floored at a tiny fraction of
    max(1, |median|) so a constant series maps to zeros instead of dividing by zero."""
    a = np.asarray(x, dtype=float).ravel()
    if a.size == 0:
        return a
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * _MAD_TO_SIGMA
    return (a - med) / max(mad, _MAD_REL_FLOOR * max(1.0, abs(med)))


def changepoints(
    x,
    threshold: float = 0.5,
    hazard: float = 1 / 90,
    lag: int = 10,
    *,
    standardise_input: bool = True,
) -> list[int]:
    """Indices where bocpd's P(change) exceeds ``threshold``, keeping only the strongest
    index within each run of consecutive exceedances.

    When ``standardise_input=True`` (default), ``x`` is standardised internally (``standardise``:
    median and MAD x 1.4826, floored) because bocpd's Normal-Gamma prior assumes z-scale data; pass
    ``standardise_input=False`` when ``x`` has already been converted to autocorrelation-widened z-scores.
    Raises ValueError on non-finite input. On pure noise at the default threshold roughly 8% of
    100-point series produce a false change point (about 1% at threshold 0.8); a real shift of two
    standard deviations is found within 5 points about 99% of the time at 0.5 (89% at 0.8).

    Callers that ACT on a change point (alerts) must require ``c <= T - 1 - lag`` for a series of
    length T: the last ``lag`` indices are judged with less than ``lag`` observations of evidence
    and are therefore less certain."""
    a = np.asarray(x, dtype=float).ravel()
    if not np.all(np.isfinite(a)):
        raise ValueError("changepoints input must be finite")
    z = standardise(a) if standardise_input else a
    p = bocpd(z, hazard=hazard, lag=lag)
    out: list[int] = []
    i = 0
    while i < len(p):
        if p[i] > threshold:
            j = i
            while j + 1 < len(p) and p[j + 1] > threshold:
                j += 1
            out.append(i + int(np.argmax(p[i : j + 1])))
            i = j + 1
        else:
            i += 1
    return out
