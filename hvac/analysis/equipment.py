"""Equipment health: is the heat pump delivering as much as it used to? (spec: equipment, advice only).

Four views of the same question, none needing a technician's gauges:

* ``capacity_index``: the heat-pump delivery rate ``q0 + q1 (To - 32)`` from every stored rolling ``rc_heat`` window,
  evaluated at 17 and 47 degF with intervals. The thermal model works in degF per hour of air heat capacity, so the
  index is a *relative* quantity; where the model could be anchored to the rated capacities the absolute BTU/h are carried
  along (they are tied to the rating in each window, so they cannot show a loss: only the relative index can).
* ``recovery_index``: how fast the house regains the restored setpoint after a setback (``setbacks.detect_events``), per
  local week, adjusted to To = 30 degF and no sun by an OLS ``rate ~ To + sun_kwh`` fitted on the first 60 days of data.
* ``trend_alarms``: BOCPD (hazard 1/26) and CUSUM on those weekly series, against a spread widened for autocorrelation. A
  change must also be a practical one (3% of the baseline level for capacity, 10% for the noisier recovery index) and
  must hold for 4 weeks, so a quiet or slowly wandering series cannot alarm on its own noise. Only a drop is an alert
  (``alerts.equipment_trend``); a rise is shown on the page as information.
* ``defrost_flags`` and ``cycle_health``: cycle-level clues (frosting, short cycling, long mild-weather runs).

``equipment`` bundles them into one ``AnalysisResult`` (kind ``equipment``) for the page and the ``equipment_trend`` alert.
Everything here is analysis: nothing is ever sent to the thermostat.

Documented simplifications:

* Interval propagation for the capacity index treats the stored ``q0`` and ``q1`` intervals as independent (the stored result
  keeps intervals, not the covariance). At 17 and 47 degF, near the centre of the data, that is slightly conservative.
* The recovery index ignores the size of the setback and the indoor mass: it assumes the heat pump runs flat out during
  recovery. It is a trend indicator, not a capacity in BTU/h. Weeks with fewer than 2 recoveries are left out, so the
  series may have holes; the change-point detectors see consecutive available weeks.
* Short-cycle and long-run counts are for heating cycles only. ``compressorMinimumOnTime`` comes from the last stored
  configuration snapshot and is assumed to be in minutes; a value above 30 is not plausible as minutes and is ignored.
* Capacity windows arrive roughly every 30 days (the rolling step of ``rc_heat``), so that series needs about a year before
  it can alarm; the weekly recovery index is the quicker signal.
"""
from __future__ import annotations

import json
import math
import sqlite3
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hvac.analysis import setbacks, stats
from hvac.analysis.frames import secs
from hvac.analysis.stats import AnalysisResult

if TYPE_CHECKING:  # pragma: no cover
    from hvac.analysis.engine import EngineInput

KIND = "equipment"
WINDOW_DAYS = 365
DEFAULT_TZ = "America/New_York"

CI_Z = 1.645                   # 90% two-sided, the same as the thermal model's intervals
FIT_DAYS = 60                  # the recovery regression is fitted on this much of the first data
EXTRAPOLATE_TO_F = 10.0        # recoveries this far beyond the outdoor temperatures of the fit period are not adjusted
RECOVERY_MIN_T = 2.0           # a weather term stays in the recovery fit only if its t statistic is at least this
MIN_FIT_EVENTS = 15
MIN_EVENTS_PER_WEEK = 2
MIN_CYCLE_DAYS = 14             # days with heating cycles before cycling statistics are shown
BASELINE_WEEKS = 8
MIN_POINTS = BASELINE_WEEKS + 4
HAZARD = 1 / 26
BOCPD_THRESHOLD = 0.8
BOCPD_LAG = 4                  # weeks of evidence before a change point may be acted on
CUSUM_K, CUSUM_H = 0.5, 5.0
CUSUM_MERGE = 2                # consecutive CUSUM alarms this close are one episode
MIN_REL_CHANGE = 0.03          # a change under 3% of the baseline level is not worth an alarm (capacity series)
RECOVERY_MIN_REL_CHANGE = 0.10  # the weekly recovery index is noisier and seasonal: it needs a 10% change
PERSIST_WEEKS = 4              # a CUSUM shift must hold this many points before it is reported (BOCPD has BOCPD_LAG)
PERSIST_SD = 2.0               # ... with their mean at least this many effective sd from the baseline, same direction
MAX_AR = 0.8                   # the lag-1 autocorrelation used to widen the spread is clipped to [0, MAX_AR]
MIN_SD_CHANGE = 3.0            # ... and a CUSUM alarm needs the last 3 points 3 baseline sd away
SD_FLOOR_REL = 0.01            # baseline spread is never taken below 1% of the level
RECENT_ALARM_DAYS = 14

DEFROST_MIN_RUN_MIN = 20.0
DEFROST_TO_F = (20.0, 45.0)
DEFROST_MIN_RH = 70.0
DEFROST_MIN_DROP_F = 1.0

SHORT_MIN = 5.0
LONG_MIN = 120.0
MILD_F = 45.0
MAX_PLAUSIBLE_MIN_ON = 30.0
MAX_LONG_MILD_LISTED = 20
LOG_MARKER_CATEGORIES = ("filter_change", "maintenance")

CAPACITY_COLUMNS = [
    "window_start", "q_at_17", "q_at_17_lo", "q_at_17_hi", "q_at_47", "q_at_47_lo", "q_at_47_hi",
    "anchored", "btuh_at_17", "btuh_at_17_lo", "btuh_at_17_hi", "btuh_at_47", "btuh_at_47_lo", "btuh_at_47_hi",
]
RECOVERY_COLUMNS = ["n", "index", "raw", "lo", "hi"]


# ---------------------------------------------------------------------------------- helpers
def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float, np.floating)) and math.isfinite(v)


def _window_mean(weather: pd.DataFrame, col: str, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Mean of ``weather[col]`` over each [start, end] (epoch seconds): the linear interpolation of the stored values,
    integrated per minute. NaN where the weather does not cover the whole span."""
    out = np.full(len(starts), np.nan)
    if col not in weather.columns or len(starts) == 0:
        return out
    series = weather[col].dropna()
    if len(series) < 2:
        return out
    x, y = secs(series.index), series.to_numpy(dtype="float64")
    for k, (a, b) in enumerate(zip(starts, ends)):
        if not (np.isfinite(a) and np.isfinite(b)) or b < a or a < x[0] or b > x[-1]:
            continue
        n = max(2, int((b - a) // 60) + 1)
        out[k] = np.interp(np.linspace(a, b, n), x, y).mean()
    return out


def _epoch(values) -> np.ndarray:
    """Epoch seconds of a datetime column, NaT -> NaN."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(values), utc=True))
    out = np.full(len(idx), np.nan)
    ok = ~idx.isna()
    if ok.any():
        out[ok] = secs(idx[ok])
    return out


def _local_date(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Local calendar dates (naive midnight) of UTC instants."""
    return pd.DatetimeIndex(index).tz_convert(tz).normalize().tz_localize(None)


# ---------------------------------------------------------------------------------- capacity index
def _propagate(q0: float, q1: float, i0, i1, to: float) -> tuple[float, float, float]:
    """Value and 90% interval of q0 + q1 (to - 32), the stored q0 and q1 intervals taken as independent."""
    v = q0 + q1 * (to - 32.0)
    if i0 is None or i1 is None:
        return v, math.nan, math.nan
    sd0, sd1 = (i0[1] - i0[0]) / (2 * CI_Z), (i1[1] - i1[0]) / (2 * CI_Z)
    sd = math.sqrt(sd0 ** 2 + ((to - 32.0) * sd1) ** 2)
    return v, v - CI_Z * sd, v + CI_Z * sd


def capacity_index(history: list[tuple[pd.Timestamp, pd.Timestamp, AnalysisResult]]) -> pd.DataFrame:
    """Heat-pump delivery at 17 and 47 degF from the stored ``rc_heat`` windows (``engine.history``), one row per window,
    indexed by the window end (UTC). Refused windows are skipped.

    ``q_at_17``/``q_at_47`` are ``q0 + q1 (To - 32)`` in degF/h of air heat capacity, with 90% intervals ``_lo``/``_hi``.
    ``anchored`` is true when the window was tied to the rated capacities; ``btuh_at_*`` then hold the absolute BTU/h
    (``NaN`` otherwise), their intervals scaled from the relative ones."""
    rows: dict[pd.Timestamp, dict] = {}
    for start, end, res in history:
        if res is None or not res.ok:
            continue
        q0, q1 = res.values.get("q0"), res.values.get("q1")
        if not (_finite(q0) and _finite(q1)):
            continue
        row: dict = {"window_start": start}
        for to in (17, 47):
            v, lo, hi = _propagate(q0, q1, res.intervals.get("q0"), res.intervals.get("q1"), float(to))
            row[f"q_at_{to}"], row[f"q_at_{to}_lo"], row[f"q_at_{to}_hi"] = v, lo, hi
            ab = res.values.get(f"q_hp_btuh_{to}")
            if _finite(ab) and v > 0:
                scale = ab / v
                row[f"btuh_at_{to}"], row[f"btuh_at_{to}_lo"], row[f"btuh_at_{to}_hi"] = ab, lo * scale, hi * scale
            else:
                row[f"btuh_at_{to}"] = row[f"btuh_at_{to}_lo"] = row[f"btuh_at_{to}_hi"] = math.nan
        row["anchored"] = _finite(res.values.get("q_hp_btuh_17")) or _finite(res.values.get("q_hp_btuh_47"))
        rows[pd.Timestamp(end)] = row  # the later of two windows with the same end wins
    if not rows:
        df = pd.DataFrame({c: pd.Series(dtype="float64") for c in CAPACITY_COLUMNS})
        df["window_start"] = pd.Series(dtype="datetime64[ns, UTC]")
        df["anchored"] = pd.Series(dtype=bool)
        df.index = pd.DatetimeIndex([], tz="UTC", name="window_end")
        return df
    df = pd.DataFrame.from_dict(rows, orient="index")[CAPACITY_COLUMNS].sort_index()
    df.index = pd.DatetimeIndex(df.index, name="window_end")
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    df["anchored"] = df["anchored"].astype(bool)
    return df


# ---------------------------------------------------------------------------------- recovery index
def _empty_recovery(reason: str) -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in RECOVERY_COLUMNS}, index=pd.DatetimeIndex([], name="week"))
    df.attrs["refusal"] = reason
    return df


def _fit_recovery(regressors: dict[str, np.ndarray], rate: np.ndarray, in_fit: np.ndarray) -> dict:
    """OLS of ``rate`` on an intercept and the regressors that earn their place (|t| >= 2, dropped one at a time, weakest
    first), on the rows ``in_fit``. Returns the coefficients (0.0 for dropped terms) and ``n_fit``."""
    names = [n for n, x in regressors.items() if np.std(x[in_fit]) > 1e-9]
    while True:
        X = np.column_stack([np.ones(int(in_fit.sum())), *[regressors[n][in_fit] for n in names]])
        y = rate[in_fit]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        if not names:
            break
        dof = len(y) - X.shape[1]
        resid = y - X @ coef
        rank_ok = np.linalg.matrix_rank(X) == X.shape[1]
        if dof <= 0 or not rank_ok:
            coef, names = coef[:1], []  # cannot judge the terms: fall back to the mean
            continue
        cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.abs(coef[1:]) / np.sqrt(np.diag(cov)[1:])
        t = np.where(np.isnan(t), np.inf, t)  # a perfect fit has no error: keep the terms
        if t.min() >= RECOVERY_MIN_T:
            break
        names.pop(int(np.argmin(t)))
    fit = {"intercept": float(coef[0]), "b_to": 0.0, "b_sun": 0.0, "n_fit": int(in_fit.sum())}
    for n, c in zip(names, coef[1:]):
        fit[n] = float(c)
    return fit


def recovery_index(events: pd.DataFrame, weather: pd.DataFrame, *, tz: str = DEFAULT_TZ, fit_days: int = FIT_DAYS) -> pd.DataFrame:
    """Weekly mean recovery rate after setbacks, adjusted to To = 30 degF and no sun.

    ``events`` come from ``setbacks.detect_events`` (``end`` is the rise of the setpoint, ``recovery_end`` when the reading
    reached it again, ``recovery_rate_f_per_h`` the gain per hour in between); ``weather`` is the hourly frame (``temp``, ``ghi``).
    Each recovery gets its mean outdoor temperature ``To`` and the sun it received (``sun_kwh`` = kWh/m2 of ``ghi`` over the
    recovery). ``rate ~ 1 + To + sun_kwh`` is fitted by OLS on the recoveries in the first ``fit_days`` days of data; every
    recovery is then adjusted by ``- b_to (To - 30) - b_sun sun_kwh``.

    Recoveries in weather far outside what the fit period saw (outdoor temperature more than 10 degF beyond its range, or
    clearly more sun) are left out rather than extrapolated; ``fit["n_out_of_range"]`` counts them.

    Returns one row per local week (index ``week`` = the Monday, naive local date) with ``n`` recoveries, ``index`` (mean adjusted
    rate, degF/h), ``raw`` (mean unadjusted rate) and a 90% interval ``lo``/``hi`` (NaN below 3 recoveries). The fit is in
    ``df.attrs["fit"]``; when nothing can be computed the frame is empty and ``df.attrs["refusal"]`` says why."""
    if len(events) == 0:
        return _empty_recovery("no setback events (a heating setpoint drop of 2 F or more lasting an hour) were found in the window")
    if len(weather) == 0 or "temp" not in weather.columns:
        return _empty_recovery("no outdoor weather is stored for the window, so recovery speeds cannot be adjusted for it")
    ev = events[events["recovery_end"].notna() & events["recovery_rate_f_per_h"].notna()]
    if len(ev) == 0:
        return _empty_recovery("none of the setback events was followed by a recovery that reached its setpoint within 12 hours")
    a, b = _epoch(ev["end"]), _epoch(ev["recovery_end"])
    to = _window_mean(weather, "temp", a, b)
    sun = _window_mean(weather, "ghi", a, b) * (b - a) / 3600.0 / 1000.0
    rate = ev["recovery_rate_f_per_h"].to_numpy(dtype="float64")
    ok = np.isfinite(to) & np.isfinite(sun) & np.isfinite(rate)
    if ok.sum() == 0:
        return _empty_recovery("the weather does not cover the setback recoveries (outdoor temperature or sun missing)")
    end, to, sun, rate = pd.DatetimeIndex(pd.to_datetime(ev["end"], utc=True))[ok], to[ok], sun[ok], rate[ok]

    t0_candidates = [pd.Timestamp(events["start"].min())]
    if len(weather):
        t0_candidates.append(pd.Timestamp(weather.index.min()))
    t0 = min(t0_candidates)
    in_fit = np.asarray(end < t0 + pd.Timedelta(days=fit_days))
    if in_fit.sum() < MIN_FIT_EVENTS:
        return _empty_recovery(
            f"only {int(in_fit.sum())} setback recovery(ies) with weather in the first {fit_days} days of data; "
            f"at least {MIN_FIT_EVENTS} are needed to separate the weather from the equipment")
    fit = _fit_recovery({"b_to": to, "b_sun": sun}, rate, in_fit)
    # a line fitted on the first weeks must not be extrapolated far: recoveries in much warmer (or sunnier) weather than the fit saw
    # cannot be adjusted reliably and are left out
    to_lo, to_hi = to[in_fit].min() - EXTRAPOLATE_TO_F, to[in_fit].max() + EXTRAPOLATE_TO_F
    sun_hi = sun[in_fit].max() + 0.5 * (sun[in_fit].max() - sun[in_fit].min())
    inside = np.ones(len(to), dtype=bool)
    if fit["b_to"] != 0.0:
        inside &= (to >= to_lo) & (to <= to_hi)
    if fit["b_sun"] != 0.0:
        inside &= sun <= sun_hi
    fit["n_out_of_range"] = int((~inside).sum())
    end, to, sun, rate = end[inside], to[inside], sun[inside], rate[inside]
    adjusted = rate - fit["b_to"] * (to - 30.0) - fit["b_sun"] * sun

    local = _local_date(end, tz)
    week = local - pd.to_timedelta(local.day_of_week, unit="D")
    frame = pd.DataFrame({"week": week, "adj": adjusted, "raw": rate})
    g = frame.groupby("week")
    out = pd.DataFrame({"n": g.size().astype("float64"), "index": g["adj"].mean(), "raw": g["raw"].mean(), "sd": g["adj"].std(ddof=1)})
    out = out[out["n"] >= MIN_EVENTS_PER_WEEK].copy()
    half = CI_Z * out["sd"] / np.sqrt(out["n"])
    half[out["n"] < 3] = np.nan
    out["lo"], out["hi"] = out["index"] - half, out["index"] + half
    out = out[RECOVERY_COLUMNS].sort_index()
    out.index = pd.DatetimeIndex(out.index, name="week")
    out.attrs["fit"] = fit
    if len(out) == 0:
        out.attrs["refusal"] = f"no week has {MIN_EVENTS_PER_WEEK} or more setback recoveries yet"
    return out


# ---------------------------------------------------------------------------------- trend alarms
def _merge_close(idx: list[int], gap: int) -> list[int]:
    """The first index of every run of indices at most ``gap`` apart."""
    out: list[int] = []
    last: int | None = None
    for i in idx:
        if last is None or i - last > gap:
            out.append(i)
        last = i
    return out


def lag1_ar(x: np.ndarray) -> float:
    """The lag-1 autocorrelation of a series, estimated from its first differences (``r = 1 + 2 rho_diff`` for an AR(1)),
    with the differences clipped at 3 robust sd so that a step change in the level hardly inflates it; clipped to
    [0, ``MAX_AR``]."""
    d = np.diff(np.asarray(x, dtype="float64"))
    if len(d) < 4:
        return 0.0
    d = d - np.median(d)
    mad = 1.4826 * float(np.median(np.abs(d)))
    if mad > 0:
        d = np.clip(d, -3 * mad, 3 * mad)   # the jump of a real step is one outlying difference: keep it from posing as correlation
    den = float(d @ d)
    if den <= 0:
        return 0.0
    rho = float(d[1:] @ d[:-1]) / den
    return float(min(max(1.0 + 2.0 * rho, 0.0), MAX_AR))


def _holds(z: np.ndarray, direction: float) -> bool:
    """A shift that lasts: ``PERSIST_WEEKS`` points, every one at least 1 effective sd to the ``direction`` side and their
    mean at least ``PERSIST_SD`` (a short blip, however deep, is not a lasting change)."""
    if len(z) < PERSIST_WEEKS:
        return False
    side = np.sign(direction) * np.asarray(z[:PERSIST_WEEKS], dtype="float64")
    return bool(side.min() >= 1.0 and side.mean() >= PERSIST_SD)


def trend_alarms(series: pd.Series, *, baseline: int = BASELINE_WEEKS, hazard: float = HAZARD, threshold: float = BOCPD_THRESHOLD,
                 lag: int = BOCPD_LAG, min_rel_change: float = MIN_REL_CHANGE) -> dict:
    """Change alarms on a (weekly) series: ``{"bocpd": [dates], "cusum": [dates], ...}``.

    The series is turned into z-scores against its first ``baseline`` points. The spread is widened for autocorrelation:
    weekly values are not independent (the weather adjustment misses part of the season, recoveries cluster), so the
    baseline sd is multiplied by ``sqrt((1 + r) / (1 - r))`` with ``r`` the series' lag-1 autocorrelation (``lag1_ar``),
    and is never below 1% of the level. ``bocpd``: change points of ``stats.changepoints`` (hazard 1/26 for weekly data,
    threshold 0.8) with at least ``lag`` later points of evidence (``c <= T - 1 - lag``), as the date the new level began,
    kept only when the shift is at least ``min_rel_change`` of the level and ``PERSIST_SD`` effective sd. ``cusum``:
    ``stats.cusum`` on the z-scores after the baseline, the first alarm of each episode, as the date it was raised, kept
    only when the last 3 points are 3 effective sd away and the change is at least ``min_rel_change`` of the level. Both
    detectors also need the shift to hold for ``PERSIST_WEEKS`` points (``_holds``: every point 1 effective sd to the
    same side, their mean ``PERSIST_SD``).
    Measured on 300 flat 40-point AR(1) series (coefficient 0.5): fewer than 2 in 100 alarm at 5% or 10% weekly noise
    (``min_rel_change`` 0.03 or 0.10); the version without the widening and the persistence rule alarmed on 19-36 in 100.
    A 15% drop at week 20 is found in 90% of series at 2% noise but only a third at 5%: a noisy series needs a bigger or
    longer change, which is the price of not crying wolf.

    Extra keys: ``bocpd_detected`` / ``cusum_detected`` (the date each alarm had its evidence), ``bocpd_direction`` and
    ``cusum_direction`` (``"up"``/``"down"`` against the baseline), ``ar1`` (the autocorrelation used) and ``refusal``
    (None, or why a short series was not examined)."""
    out: dict = {"bocpd": [], "cusum": [], "bocpd_detected": [], "cusum_detected": [], "bocpd_direction": [], "cusum_direction": [],
                 "ar1": None, "refusal": None}
    s = series.dropna()
    s = s[np.isfinite(s.to_numpy(dtype="float64"))]
    if len(s) < baseline + 4:
        out["refusal"] = f"at least {baseline + 4} points are needed (8 for the baseline); this series has {len(s)}"
        return out
    x = s.to_numpy(dtype="float64")
    base = x[:baseline]
    m = float(base.mean())
    r = lag1_ar(x)
    out["ar1"] = r
    sd = max(float(base.std(ddof=1)) * math.sqrt((1 + r) / (1 - r)), SD_FLOOR_REL * abs(m), 1e-9)
    z = (x - m) / sd
    big = min_rel_change * max(abs(m), 1e-9)
    T = len(x)
    for c in stats.changepoints(z, threshold=threshold, hazard=hazard, lag=lag):
        if c > T - 1 - lag:
            continue  # too little evidence yet
        if c == 0:
            continue
        before = float(x[max(0, c - baseline):c].mean())
        shift = float(x[c:c + 2 * lag].mean() - before)
        if abs(shift) < big or abs(shift) < PERSIST_SD * sd or not _holds((x[c:c + PERSIST_WEEKS] - before) / sd, shift):
            continue
        out["bocpd"].append(s.index[c])
        out["bocpd_detected"].append(s.index[min(c + lag, T - 1)])
        out["bocpd_direction"].append("up" if shift > 0 else "down")
    for i in _merge_close([baseline + a for a in stats.cusum(z[baseline:], k=CUSUM_K, h=CUSUM_H)], CUSUM_MERGE):
        recent = z[max(0, i - 2):i + 1].mean()
        if abs(recent) < MIN_SD_CHANGE or abs(recent) * sd < big:
            continue
        if not _holds(z[i:i + PERSIST_WEEKS], recent):
            continue  # not (yet) a lasting shift
        out["cusum"].append(s.index[i])
        out["cusum_detected"].append(s.index[i + PERSIST_WEEKS - 1])
        out["cusum_direction"].append("up" if recent > 0 else "down")
    return out


# ---------------------------------------------------------------------------------- defrost
def defrost_flags(cycles: pd.DataFrame, samples: pd.DataFrame, weather: pd.DataFrame) -> pd.Series:
    """True for cycles that look like a frosted outdoor coil.

    A complete heating cycle of at least 20 minutes, mean outdoor temperature 20 to 45 degF, mean outdoor humidity at least
    70%, and an indoor reading that fell by at least 1 degF between its start and its end (the house loses heat while the
    unit defrosts, instead of gaining). Unknown outdoor humidity or temperature means not flagged. Same index as ``cycles``."""
    flags = pd.Series(False, index=cycles.index, dtype=bool, name="defrost_suspected")
    if len(cycles) == 0 or len(samples) == 0:
        return flags
    a, b = _epoch(cycles["start"]), _epoch(cycles["end"])
    minutes = (b - a) / 60.0
    eligible = ((cycles["mode"] == "heat") & cycles["complete"].astype(bool)).to_numpy() & np.isfinite(minutes) & (minutes >= DEFROST_MIN_RUN_MIN)
    if not eligible.any():
        return flags
    to = _window_mean(weather, "temp", a, b)
    if "out_temp" in cycles.columns:
        recorded = cycles["out_temp"].to_numpy(dtype="float64")
        to = np.where(np.isfinite(to), to, recorded)
    rh = _window_mean(weather, "rh", a, b)
    indoor = samples["indoor_temp"].astype("float64").dropna()
    if len(indoor) == 0:
        return flags
    t = secs(indoor.index)
    v = indoor.to_numpy()
    i0 = np.searchsorted(t, a[eligible], side="right") - 1  # the reading standing at the start / end
    i1 = np.searchsorted(t, b[eligible], side="right") - 1
    have = (i0 >= 0) & (i1 >= 0)
    drop = np.full(eligible.sum(), np.nan)
    drop[have] = v[i0[have]] - v[i1[have]]
    hit = (
        (to[eligible] >= DEFROST_TO_F[0]) & (to[eligible] <= DEFROST_TO_F[1]) & (rh[eligible] >= DEFROST_MIN_RH)
        & (drop >= DEFROST_MIN_DROP_F)
    )
    flags.iloc[np.flatnonzero(eligible)[hit]] = True
    return flags


# ---------------------------------------------------------------------------------- cycle health
def compressor_min_on_minutes(conn: sqlite3.Connection) -> float | None:
    """``compressorMinimumOnTime`` from the last stored configuration snapshot, in minutes, or None (unknown or implausible)."""
    row = conn.execute("SELECT value FROM setting WHERE key = 'last_config_json'").fetchone()
    if row is None or not row[0]:
        return None

    def find(node):
        if isinstance(node, str):
            try:
                node = json.loads(node)
            except ValueError:
                return None
        if isinstance(node, dict):
            if "compressorMinimumOnTime" in node:
                return node["compressorMinimumOnTime"]
            for child in node.values():
                hit = find(child)
                if hit is not None:
                    return hit
        elif isinstance(node, list):
            for child in node:
                hit = find(child)
                if hit is not None:
                    return hit
        return None

    try:
        value = float(find(json.loads(row[0])))
    except (TypeError, ValueError):
        return None
    return value if 0 < value <= MAX_PLAUSIBLE_MIN_ON else None


def cycle_health(cycles: pd.DataFrame, weather: pd.DataFrame, thresholds: dict) -> dict:
    """Short cycling and over-long runs among the complete heating cycles.

    ``thresholds``: ``tz`` (days), ``compressor_min_on_min`` (None if unknown), optionally ``short_min`` (5), ``long_min`` (120)
    and ``mild_f`` (45). A cycle is short when it ran under ``short_min`` or under ``compressor_min_on_min + 1`` minutes; a long
    mild run lasted over ``long_min`` minutes with the mean outdoor temperature above ``mild_f``. ``weather`` fills in the outdoor
    temperature of cycles that have none stored.

    Returns ``cycles``, ``days`` (local days with a complete heating cycle), ``short_cycles``, ``short_per_day`` (None without
    cycles), ``short_by_day`` (ISO date -> count), ``short_threshold_min``, ``long_mild_runs`` with ``long_mild`` (the most recent
    ones: start, minutes, outdoor temperature) and ``length_by_band`` (run-length statistics by outdoor-temperature band)."""
    tz = thresholds.get("tz") or DEFAULT_TZ
    short_min = float(thresholds.get("short_min", SHORT_MIN))
    long_min = float(thresholds.get("long_min", LONG_MIN))
    mild_f = float(thresholds.get("mild_f", MILD_F))
    min_on = thresholds.get("compressor_min_on_min")
    threshold = max(short_min, float(min_on) + 1.0) if min_on else short_min
    empty = {
        "cycles": 0, "days": 0, "short_cycles": 0, "short_per_day": None, "short_by_day": {}, "short_threshold_min": threshold,
        "long_mild_runs": 0, "long_mild": [],
        "length_by_band": [{"band": b, "n": 0, "mean_min": None, "median_min": None, "p10_min": None, "p90_min": None} for b in setbacks.BAND_LABELS],
    }
    if len(cycles) == 0:
        return empty
    done = cycles[(cycles["mode"] == "heat") & cycles["complete"].astype(bool) & cycles["end"].notna()]
    if len(done) == 0:
        return empty
    a, b = _epoch(done["start"]), _epoch(done["end"])
    minutes = (b - a) / 60.0
    to = done["out_temp"].to_numpy(dtype="float64") if "out_temp" in done.columns else np.full(len(done), np.nan)
    to = np.where(np.isfinite(to), to, _window_mean(weather, "temp", a, b))
    day = _local_date(pd.DatetimeIndex(pd.to_datetime(done["start"], utc=True)), tz)
    is_short = minutes < threshold
    by_day = pd.Series(is_short.astype(int), index=day).groupby(level=0).sum()
    long_mild = (minutes > long_min) & np.isfinite(to) & (to > mild_f)
    listed = [
        {"start": pd.Timestamp(done["start"].iloc[i]).isoformat(), "minutes": float(minutes[i]), "out_temp": float(to[i])}
        for i in np.flatnonzero(long_mild)[-MAX_LONG_MILD_LISTED:]
    ]
    bands = []
    labels = np.array([setbacks.band_of(v) or "" for v in to], dtype=object)
    for label in setbacks.BAND_LABELS:
        m = minutes[labels == label]
        bands.append({
            "band": label, "n": int(len(m)),
            "mean_min": float(m.mean()) if len(m) else None, "median_min": float(np.median(m)) if len(m) else None,
            "p10_min": float(np.percentile(m, 10)) if len(m) else None, "p90_min": float(np.percentile(m, 90)) if len(m) else None,
        })
    return {
        "cycles": int(len(done)), "days": int(len(by_day)), "short_cycles": int(is_short.sum()),
        "short_per_day": float(is_short.sum() / len(by_day)), "short_by_day": {d.date().isoformat(): int(n) for d, n in by_day.items()},
        "short_threshold_min": threshold, "long_mild_runs": int(long_mild.sum()), "long_mild": listed, "length_by_band": bands,
    }


# ---------------------------------------------------------------------------------- the analysis
SERIES_LABEL = {"recovery": "Recovery speed after setbacks", "capacity": "Heat-pump capacity"}


def _alarm_rows(series: str, alarms: dict, detect_shift: pd.Timedelta, as_date) -> list[dict]:
    """Flatten ``trend_alarms`` output into rows: ``series``, ``method``, ``date`` (the change), ``detected`` (when the
    evidence was in), ``direction``."""
    rows = []
    for d, det, direction in zip(alarms["bocpd"], alarms["bocpd_detected"], alarms["bocpd_direction"]):
        rows.append({"series": series, "method": "bocpd", "date": as_date(d), "detected": as_date(det + detect_shift), "direction": direction})
    for d, det, direction in zip(alarms["cusum"], alarms["cusum_detected"], alarms["cusum_direction"]):
        rows.append({"series": series, "method": "cusum", "date": as_date(d), "detected": as_date(det + detect_shift), "direction": direction})
    return sorted(rows, key=lambda r: (r["detected"], r["method"]))


def _iso(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def _markers(conn: sqlite3.Connection, start: pd.Timestamp, end: pd.Timestamp, tz: str) -> list[dict]:
    d0, d1 = start.tz_convert(tz).date().isoformat(), end.tz_convert(tz).date().isoformat()
    marks = ",".join("?" * len(LOG_MARKER_CATEGORIES))
    rows = conn.execute(
        f"SELECT date, category, title FROM log_entry WHERE category IN ({marks}) AND date BETWEEN ? AND ? ORDER BY date, id",
        (*LOG_MARKER_CATEGORIES, d0, d1),
    ).fetchall()
    return [{"date": r[0], "category": r[1], "title": r[2]} for r in rows]


def _not_early(rows: list) -> list:
    """Drop early change-point estimates (5-20 days, ``details["early"]``): a trend or an alarm compares windows of the full
    model, and a provisional fit (fewer terms, much wider intervals) is not a point of that series."""
    return [row for row in rows if not (row[2].details or {}).get("early")]


def trend_history(conn: sqlite3.Connection, kind: str) -> list:
    """The windows a monthly trend chart shows: the rolling windows plus the newest trailing one (this month so far), so a
    short history still has a point. The overlapping nightly trailing windows in between are left out, and so are early
    estimates (``_not_early``). (Alarms use ``rolling_history`` alone.)"""
    from hvac.analysis import engine

    rolling = rolling_history(conn, kind)
    every = _not_early(engine.history(conn, kind))
    if every and (not rolling or pd.Timestamp(every[-1][1]) > pd.Timestamp(rolling[-1][1])):
        rolling = [*rolling, every[-1]]
    return rolling


def rolling_history(conn: sqlite3.Connection, kind: str) -> list:
    """``engine.history(conn, kind, rolling_only=True)``: only the rolling windows (one per ``rolling_step_days``), not the
    nightly trailing ones, and no early change-point estimates (``_not_early``). Until the engine knows that keyword, the rolling windows are picked out here: their end is
    the local midnight of the first sample's day plus a whole number of steps after the first full window (an hour of
    slack for daylight-saving time)."""
    import inspect

    from hvac.analysis import engine

    if "rolling_only" in inspect.signature(engine.history).parameters:   # the engine marks rolling rows (final review B I2)
        return _not_early(engine.history(conn, kind, rolling_only=True))
    hist = engine.history(conn, kind)
    spec = engine._SPECS.get(kind)
    step = getattr(spec, "rolling_step_days", None)
    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
    if not step or first is None:
        return _not_early(hist)
    tz = engine._tz(engine._settings(conn))
    from hvac.analysis.frames import local_day_bounds
    anchor = local_day_bounds(pd.Timestamp(int(first), unit="s", tz="UTC").tz_convert(tz).date(), str(tz))[0]
    keep = []
    for ws, we, result in hist:
        if pd.isna(we):
            continue
        days = (pd.Timestamp(we) - anchor) / pd.Timedelta(days=1)
        k = round(days)
        if abs(days - k) <= 1 / 24 + 1e-9 and k >= spec.window_days and (k - spec.window_days) % step == 0:
            keep.append((ws, we, result))
    return _not_early(keep)


def _latest_row(df: pd.DataFrame, col: str):
    v = df[col].dropna()
    return None if len(v) == 0 else float(v.iloc[-1])


def equipment(inp: EngineInput) -> AnalysisResult:
    """Everything the equipment page shows, in one result (kind ``equipment``).

    ``values``: ``q17_latest``/``q47_latest`` (relative heat-pump delivery of the newest thermal-model window, with intervals),
    ``q17_change_pct`` (against the first window), ``recovery_latest`` and ``recovery_change_pct`` (last 4 weeks against the
    first 8), ``short_cycles_per_day``, ``long_mild_runs``, ``defrost_cycles``, ``defrost_share_pct``, ``alarms_recent``.
    ``details``: ``capacity`` and ``recovery`` rows, ``alarms``, ``cycle_health``, ``defrost``, ``markers`` (filter-change and
    maintenance log entries in the window), ``refusals`` (why a piece is missing) and notes. A refusal only when no piece has
    anything to show."""
    from hvac.analysis import engine

    tz = inp.settings.get("tz") or DEFAULT_TZ
    start, end = pd.Timestamp(inp.start), pd.Timestamp(inp.end)
    refusals: dict[str, str] = {}
    values: dict[str, float | None] = {}
    intervals: dict[str, tuple[float, float]] = {}

    # capacity: every stored rolling thermal-model window that ended by now (not the nightly trailing ones, which
    # overlap by all but a day and would make the trend series strongly autocorrelated)
    hist = [h for h in rolling_history(inp.conn, "rc_heat") if pd.Timestamp(h[1]) <= end]
    cap = capacity_index(hist)
    alarms: list[dict] = []
    cap_rows: list[dict] = []
    if len(cap) == 0:
        refusals["capacity"] = "the heating thermal model has no fitted window yet"
    else:
        for col in ("q_at_17", "q_at_47"):
            v = _latest_row(cap, col)
            if v is not None:
                key = "q17_latest" if col.endswith("17") else "q47_latest"
                values[key] = v
                lo, hi = cap[f"{col}_lo"].iloc[-1], cap[f"{col}_hi"].iloc[-1]
                if np.isfinite(lo) and np.isfinite(hi):
                    intervals[key] = (float(lo), float(hi))
        first = cap["q_at_17"].iloc[0]
        if np.isfinite(first) and first > 0 and np.isfinite(cap["q_at_17"].iloc[-1]) and len(cap) > 1:
            values["q17_change_pct"] = float(100.0 * (cap["q_at_17"].iloc[-1] - first) / first)
        numeric = [c for c in CAPACITY_COLUMNS if c not in ("window_start", "anchored")]
        cap_rows = [
            {"t": pd.Timestamp(i).isoformat(), "window_start": pd.Timestamp(r["window_start"]).isoformat(), "anchored": bool(r["anchored"]),
             **{c: (None if pd.isna(r[c]) else float(r[c])) for c in numeric}}
            for i, r in cap.iterrows()
        ]
        ca = trend_alarms(cap["q_at_17"])
        if ca["refusal"]:
            refusals["capacity_trend"] = ca["refusal"] + " (the thermal model produces about one window a month)"
        alarms += _alarm_rows("capacity", ca, pd.Timedelta(0), _iso)

    # recovery after setbacks
    events = setbacks.detect_events(inp.samples)
    rec = recovery_index(events, inp.weather_1h, tz=tz)
    # a week still running is incomplete: only whole weeks count
    local_now = end.tz_convert(tz).tz_localize(None).normalize()
    rec = rec[rec.index + pd.Timedelta(days=7) <= local_now + pd.Timedelta(days=1)]
    rec_rows: list[dict] = []
    if len(rec) == 0:
        refusals["recovery"] = rec.attrs.get("refusal") or "no complete week has enough setback recoveries yet"
    else:
        values["recovery_latest"] = float(rec["index"].iloc[-1])
        if len(rec) >= BASELINE_WEEKS + 4:
            base, now4 = rec["index"].iloc[:BASELINE_WEEKS].mean(), rec["index"].iloc[-4:].mean()
            if base != 0:
                values["recovery_change_pct"] = float(100.0 * (now4 - base) / abs(base))
        rec_rows = [{"week": i.date().isoformat(), "n": int(r["n"]), "index": float(r["index"]), "raw": float(r["raw"]),
                     "lo": None if pd.isna(r["lo"]) else float(r["lo"]), "hi": None if pd.isna(r["hi"]) else float(r["hi"])}
                    for i, r in rec.iterrows()]
        ra = trend_alarms(rec["index"], min_rel_change=RECOVERY_MIN_REL_CHANGE)
        if ra["refusal"]:
            refusals["recovery_trend"] = ra["refusal"]
        alarms += _alarm_rows("recovery", ra, pd.Timedelta(days=7), lambda t: pd.Timestamp(t).date().isoformat())

    # cycles
    cyc = inp.cycles
    thresholds = {"tz": tz, "compressor_min_on_min": compressor_min_on_minutes(inp.conn)}
    health = cycle_health(cyc, inp.weather_1h, thresholds)
    defrost: dict = {"cycles": 0, "heating_cycles": 0, "share_pct": None, "recent": []}
    if health["cycles"] == 0:
        refusals["cycles"] = "no complete heating cycles in the window yet"
    elif health["days"] < MIN_CYCLE_DAYS:
        refusals["cycles"] = (f"only {health['days']} day(s) with complete heating cycles in the window; "
                              f"at least {MIN_CYCLE_DAYS} are needed before cycling can be judged")
        health = cycle_health(cyc.iloc[0:0], inp.weather_1h, thresholds)
    else:
        flags = defrost_flags(cyc, inp.samples, inp.weather_1h)
        heat = (cyc["mode"] == "heat") & cyc["complete"].astype(bool)
        n_flag = int(flags.sum())
        defrost = {
            "cycles": n_flag, "heating_cycles": int(heat.sum()), "share_pct": float(100.0 * n_flag / max(int(heat.sum()), 1)),
            "recent": [pd.Timestamp(t).isoformat() for t in cyc.loc[flags, "start"].tail(10)],
        }
        values.update(short_cycles_per_day=health["short_per_day"], long_mild_runs=float(health["long_mild_runs"]),
                      defrost_cycles=float(n_flag), defrost_share_pct=defrost["share_pct"])

    now_date = end.tz_convert(tz).date()
    recent = [a for a in alarms if 0 <= (now_date - pd.Timestamp(a["detected"]).date()).days <= RECENT_ALARM_DAYS]
    values["alarms_recent"] = float(len(recent))
    markers = _markers(inp.conn, start, end, tz)

    if len(cap) == 0 and len(rec) == 0 and health["cycles"] == 0:
        why = "; ".join(f"{k}: {v}" for k, v in refusals.items() if k in ("capacity", "recovery", "cycles"))
        return AnalysisResult.refuse(KIND, why or "no equipment data yet")
    weeks = len(rec)
    details = {
        "capacity": cap_rows, "recovery": rec_rows, "recovery_fit": rec.attrs.get("fit") if len(rec) else None, "alarms": alarms,
        "cycle_health": health, "defrost": defrost, "markers": markers, "refusals": refusals,
        "note": "capacity values are relative (degF/h of air heat capacity) unless anchored; the recovery index is weather-adjusted "
                "to 30 F without sun; alarms are advice to look at the filter, coils or outdoor unit, not a diagnosis",
    }
    return AnalysisResult(
        kind=KIND, ok=True, n=max(weeks, len(cap), health["cycles"]), grade="A" if weeks >= 26 else "B" if weeks >= 12 else "C",
        values=values, intervals=intervals, details=details,
    )


def run_equipment(inp: EngineInput) -> AnalysisResult:
    return equipment(inp)
