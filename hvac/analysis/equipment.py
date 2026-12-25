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

**Cooling** gets the same views from the summer data (keys ``cool_*``, ``details["cooling"]``):

* ``capacity_index(..., mode="cool")``: heat *removed*, ``-(q0 + q1 (To - 32))`` of every ``rc_cool`` window, at 82 and 95 degF.
* ``recovery_index(..., mode="cool")``: how fast the house is pulled back down after the cool setpoint was *raised* and
  restored (``setbacks.detect_events(..., mode="cool")``), adjusted to 85 degF outdoors and no sun.
* the same ``trend_alarms`` (series ``cool_capacity`` and ``cool_recovery``), and ``cycle_health(..., mode="cool")`` for
  short cycling and long runs in mild weather. There is no cooling counterpart of the defrost clue.

``equipment`` bundles them into one ``AnalysisResult`` (kind ``equipment``) for the page and the ``equipment_trend`` alert.
Everything here is analysis: nothing is ever sent to the thermostat.

Documented simplifications:

* Interval propagation for the capacity index treats the stored ``q0`` and ``q1`` intervals as independent (the stored result
  keeps intervals, not the covariance). At 17 and 47 degF, near the centre of the data, that is slightly conservative.
* The recovery index ignores the size of the setback and the indoor mass: it assumes the heat pump runs flat out during
  recovery. It is a trend indicator, not a capacity in BTU/h. Weeks with fewer than 2 recoveries are left out, so the
  series may have holes; the change-point detectors see consecutive available weeks.
* Short-cycle and long-run counts are kept apart for heating and cooling. ``compressorMinimumOnTime`` comes from the last stored
  configuration snapshot and is assumed to be in minutes; a value above 30 is not plausible as minutes and is ignored.
* Capacity windows arrive roughly every 30 days (the rolling step of ``rc_heat``), so that series needs about a year before
  it can alarm; the weekly recovery index is the quicker signal.
* The cooling figures see temperature only. Part of a cooling unit's output goes into drying the air, so a humid spell looks
  like a little less capacity and a slower recovery. The cooling capacity index is never anchored to the rated BTU/h.
  Cooling windows exist only in summer, so the capacity series needs more than one summer before it can alarm.
"""
from __future__ import annotations

import json
import math
import sqlite3
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hvac.analysis import setbacks, stats
from hvac.analysis.frames import load_gaps, secs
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
DEFROST_TO_F = (17.0, 42.0)
DEFROST_COIL_DELTA_F = 12.0    # rough outdoor-to-coil temperature drop during heating
DEFROST_MIN_RH = 70.0          # kept for backward compat; coil-based gate uses dew_point
DEFROST_MIN_DROP_F = 1.0
DEFROST_MAX_REBOUND_MIN = 25.0 # max time from dip trough to +1 F rebound (prevents long door-open false positives)
DEFROST_SAMPLE_TOL_S = 10.0    # tolerance around status_changed_ts for in-run indexing

SHORT_MIN = 10.0               # heat-pump efficiency / oil-return threshold (when compressorMinimumOnTime unknown)
VERY_SHORT_MIN = 5.0
SHORT_OFF_S = 300.0            # anti-short-cycle off-time threshold (5 min)
LONG_MIN = 120.0
MILD_F = 45.0
MAX_PLAUSIBLE_MIN_ON = 30.0
MAX_LONG_MILD_LISTED = 20
LOG_MARKER_CATEGORIES = ("filter_change", "maintenance")

# cooling
CAPACITY_TEMPS = {"heat": (17, 47), "cool": (82, 95)}
RECOVERY_REF_F = {"heat": 30.0, "cool": 85.0}
COOL_MILD_F = 80.0             # a long cooling run below this outdoor temperature is a "long mild run"
COOL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("<75", -math.inf, 75.0), ("75–85", 75.0, 85.0), ("85–95", 85.0, 95.0), ("≥95", 95.0, math.inf),
)

CAPACITY_COLUMNS = [
    "window_start", "q_at_17", "q_at_17_lo", "q_at_17_hi", "q_at_47", "q_at_47_lo", "q_at_47_hi",
    "anchored", "btuh_at_17", "btuh_at_17_lo", "btuh_at_17_hi", "btuh_at_47", "btuh_at_47_lo", "btuh_at_47_hi",
]
RECOVERY_COLUMNS = ["n", "index", "raw", "lo", "hi"]


def capacity_columns(mode: str = "heat") -> list[str]:
    """``CAPACITY_COLUMNS`` for the outdoor temperatures of ``mode``."""
    temps = CAPACITY_TEMPS[mode]
    return ["window_start", *[f"q_at_{t}{s}" for t in temps for s in ("", "_lo", "_hi")],
            "anchored", *[f"btuh_at_{t}{s}" for t in temps for s in ("", "_lo", "_hi")]]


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


def _delivery(res: AnalysisResult, to: float) -> tuple[float, float, float]:
    """Heating delivered at ``to``, ``q0 + q1 (to - 32)``, with its 90% interval from the stored ``(q0, q1)``
    covariance when present, falling back to independent intervals."""
    d = to - 32.0
    v = float(res.values["q0"] + res.values["q1"] * d)
    details = res.details or {}
    try:
        names = list(details["param_names"])
        idx = [names.index("q0"), names.index("q1")]
        c = np.asarray(details["param_cov"], dtype="float64")[np.ix_(idx, idx)]
        var = float(c[0, 0] + d * d * c[1, 1] + d * (c[0, 1] + c[1, 0]))
    except (KeyError, ValueError, IndexError, TypeError):
        var = math.nan
    if math.isfinite(var) and var > 0:
        half = CI_Z * math.sqrt(var)
        return v, v - half, v + half
    return _propagate(res.values["q0"], res.values["q1"], res.intervals.get("q0"), res.intervals.get("q1"), to)


def _removal(res: AnalysisResult, to: float) -> tuple[float, float, float]:
    """Cooling delivered at ``to``, ``-(q0 + q1 (to - 32))``, with its 90% interval; NaN where the fit gives nothing
    positive. Summer temperatures are far from 32 degF, where the errors of q0 and q1 nearly cancel, so the stored
    covariance is used; only results without one fall back to independent intervals."""
    d = to - 32.0
    v = -(res.values["q0"] + res.values["q1"] * d)
    if not v > 0:
        return math.nan, math.nan, math.nan
    details = res.details or {}
    try:
        names = list(details["param_names"])
        idx = [names.index("q0"), names.index("q1")]
        c = np.asarray(details["param_cov"], dtype="float64")[np.ix_(idx, idx)]
        var = float(c[0, 0] + d * d * c[1, 1] + d * (c[0, 1] + c[1, 0]))
    except (KeyError, ValueError, IndexError, TypeError):
        var = math.nan
    if math.isfinite(var) and var > 0:
        half = CI_Z * math.sqrt(var)
        return v, v - half, v + half
    _, lo, hi = _propagate(res.values["q0"], res.values["q1"], res.intervals.get("q0"), res.intervals.get("q1"), to)
    return v, -hi, -lo


def capacity_index(history: list[tuple[pd.Timestamp, pd.Timestamp, AnalysisResult]], *, mode: str = "heat") -> pd.DataFrame:
    """Heat-pump delivery from the stored thermal-model windows (``engine.history``), one row per window, indexed by the
    window end (UTC). Refused windows are skipped.

    Heating (``rc_heat``): ``q_at_17``/``q_at_47`` are ``q0 + q1 (To - 32)`` in degF/h of air heat capacity, with 90%
    intervals ``_lo``/``_hi``. ``anchored`` is true when the window was tied to the rated capacities; ``btuh_at_*`` then
    hold the absolute BTU/h (``NaN`` otherwise), their intervals scaled from the relative ones.
    Cooling (``mode="cool"``, ``rc_cool``): ``q_at_82``/``q_at_95`` are the heat removed (positive); never anchored."""
    columns = capacity_columns(mode)
    rows: dict[pd.Timestamp, dict] = {}
    for start, end, res in history:
        if res is None or not res.ok:
            continue
        q0, q1 = res.values.get("q0"), res.values.get("q1")
        if not (_finite(q0) and _finite(q1)):
            continue
        row: dict = {"window_start": start}
        anchored = False
        for to in CAPACITY_TEMPS[mode]:
            if mode == "heat":
                v, lo, hi = _delivery(res, float(to))
                ab = res.values.get(f"q_hp_btuh_{to}")
                anchored = anchored or _finite(ab)
            else:
                v, lo, hi = _removal(res, float(to))
                ab = None
            row[f"q_at_{to}"], row[f"q_at_{to}_lo"], row[f"q_at_{to}_hi"] = v, lo, hi
            if _finite(ab) and v > 0:
                scale = ab / v
                row[f"btuh_at_{to}"], row[f"btuh_at_{to}_lo"], row[f"btuh_at_{to}_hi"] = ab, lo * scale, hi * scale
            else:
                row[f"btuh_at_{to}"] = row[f"btuh_at_{to}_lo"] = row[f"btuh_at_{to}_hi"] = math.nan
        row["anchored"] = anchored
        if mode == "cool" and not any(_finite(row[f"q_at_{to}"]) for to in CAPACITY_TEMPS[mode]):
            continue  # the fit says the unit removed no heat at all: not a measurement
        rows[pd.Timestamp(end)] = row  # the later of two windows with the same end wins
    if not rows:
        df = pd.DataFrame({c: pd.Series(dtype="float64") for c in columns})
        df["window_start"] = pd.Series(dtype="datetime64[ns, UTC]")
        df["anchored"] = pd.Series(dtype=bool)
        df.index = pd.DatetimeIndex([], tz="UTC", name="window_end")
        return df
    df = pd.DataFrame.from_dict(rows, orient="index")[columns].sort_index()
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


def recovery_index(events: pd.DataFrame, weather: pd.DataFrame, *, tz: str = DEFAULT_TZ, fit_days: int = FIT_DAYS,
                   mode: str = "heat") -> pd.DataFrame:
    """Weekly mean recovery rate after setbacks, adjusted to To = 30 degF and no sun.

    ``events`` come from ``setbacks.detect_events`` (``end`` is the rise of the setpoint, ``recovery_end`` when the reading
    reached it again, ``recovery_rate_f_per_h`` the gain per hour in between); ``weather`` is the hourly frame (``temp``, ``ghi``).
    Each recovery gets its mean outdoor temperature ``To`` and the sun it received (``sun_kwh`` = kWh/m2 of ``ghi`` over the
    recovery). ``rate ~ 1 + To + sun_kwh`` is fitted by OLS on the recoveries in the first ``fit_days`` days of data; every
    recovery is then adjusted by ``- b_to (To - 30) - b_sun sun_kwh``.

    Recoveries in weather far outside what the fit period saw (outdoor temperature more than 10 degF beyond its range, or
    clearly more sun) are left out rather than extrapolated; ``fit["n_out_of_range"]`` counts them.

    ``mode="cool"``: ``events`` are the cooling ones (``detect_events(..., mode="cool")``), the reference is 85 degF outdoors and no sun, and the fit
    period is the first ``fit_days`` days from the first cooling event (the weather may start months earlier, in winter).

    Returns one row per local week (index ``week`` = the Monday, naive local date) with ``n`` recoveries, ``index`` (mean adjusted
    rate, degF/h), ``raw`` (mean unadjusted rate) and a 90% interval ``lo``/``hi`` (NaN below 3 recoveries). The fit is in
    ``df.attrs["fit"]``; when nothing can be computed the frame is empty and ``df.attrs["refusal"]`` says why."""
    cool = mode == "cool"
    ref = RECOVERY_REF_F[mode]
    if len(events) == 0:
        return _empty_recovery(
            "no raised-setpoint events (a cooling setpoint rise of 2 F or more lasting an hour, then lowered again) were found in the window"
            if cool else "no setback events (a heating setpoint drop of 2 F or more lasting an hour) were found in the window")
    if len(weather) == 0 or "temp" not in weather.columns:
        return _empty_recovery("no outdoor weather is stored for the window, so recovery speeds cannot be adjusted for it")
    ev = events[events["recovery_end"].notna() & events["recovery_rate_f_per_h"].notna()]
    if len(ev) == 0:
        return _empty_recovery(("none of the raised-setpoint events" if cool else "none of the setback events")
                               + " was followed by a recovery that reached its setpoint within 12 hours")
    a, b = _epoch(ev["end"]), _epoch(ev["recovery_end"])
    to = _window_mean(weather, "temp", a, b)
    # Hourly GHI at timestamp H is the backward average over [H - interval, H], so centre it at H - interval/2 (M8).
    wx_ghi = weather
    if "ghi" in weather.columns:
        ghi_s = weather["ghi"].dropna()
        if len(ghi_s) >= 2:
            diffs = np.diff(secs(ghi_s.index))
            pos = diffs[diffs > 0]
            interval_s = float(np.median(pos)) if len(pos) else 3600.0
        else:
            interval_s = 3600.0
        wx_ghi = weather[["ghi"]].copy()
        wx_ghi.index = pd.DatetimeIndex(wx_ghi.index) - pd.Timedelta(seconds=interval_s / 2.0)
    # Regress recovery rate (degF/h) against mean irradiance (kW/m^2), NOT duration-integrated kWh/m^2
    # (integrating by per-event duration b - a creates a spurious 1/rate tautology). Scale by the single
    # median fit-period duration so units remain comparable across constant-duration series without leaking duration.
    irr = _window_mean(wx_ghi, "ghi", a, b) / 1000.0
    dur_h = (b - a) / 3600.0
    rate = ev["recovery_rate_f_per_h"].to_numpy(dtype="float64")
    ok = np.isfinite(to) & np.isfinite(irr) & np.isfinite(rate)
    if ok.sum() == 0:
        return _empty_recovery("the weather does not cover the " + ("cooling" if cool else "setback")
                               + " recoveries (outdoor temperature or sun missing)")
    end, to, irr, dur_h, rate = (
        pd.DatetimeIndex(pd.to_datetime(ev["end"], utc=True))[ok],
        to[ok],
        irr[ok],
        dur_h[ok],
        rate[ok],
    )

    t0_candidates = [pd.Timestamp(events["start"].min())]
    if len(weather) and not cool:
        t0_candidates.append(pd.Timestamp(weather.index.min()))
    t0 = min(t0_candidates)
    in_fit = np.asarray(end < t0 + pd.Timedelta(days=fit_days))
    if in_fit.sum() < MIN_FIT_EVENTS:
        return _empty_recovery(
            f"only {int(in_fit.sum())} {'cooling' if cool else 'setback'} recovery(ies) with weather in the first {fit_days} days "
            f"of {'cooling data' if cool else 'data'}; "
            f"at least {MIN_FIT_EVENTS} are needed to separate the weather from the equipment")
    fit_durs = dur_h[in_fit]
    fit_durs = fit_durs[np.isfinite(fit_durs) & (fit_durs > 0)]
    ref_h = float(np.median(fit_durs)) if len(fit_durs) else 1.0
    sun = irr * ref_h
    fit = _fit_recovery({"b_to": to, "b_sun": sun}, rate, in_fit)
    fit["b_sun_per_kwm2"] = float(fit["b_sun"] * ref_h)
    fit["sun_ref_hours"] = ref_h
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
    adjusted = rate - fit["b_to"] * (to - ref) - fit["b_sun"] * sun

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
        out.attrs["refusal"] = f"no week has {MIN_EVENTS_PER_WEEK} or more {'cooling' if cool else 'setback'} recoveries yet"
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
    seen_c: list[int] = []
    for c_raw in stats.changepoints(z, threshold=threshold, hazard=hazard, lag=lag, standardise_input=False):
        if c_raw > T - 1 - lag:
            continue  # too little evidence yet
        # bocpd aggregates run lengths starting within +-3 steps of c_raw, so a sharp step can peak up to 3 points early
        for c in range(max(1, c_raw), min(c_raw + 3, T - 1 - lag) + 1):
            if any(abs(c - prev) <= lag for prev in seen_c):
                break
            before = float(x[max(0, c - baseline):c].mean())
            shift = float(x[c:c + 2 * lag].mean() - before)
            if abs(shift) < big or abs(shift) < PERSIST_SD * sd or not _holds((x[c:c + PERSIST_WEEKS] - before) / sd, shift):
                continue
            seen_c.append(c)
            out["bocpd"].append(s.index[c])
            out["bocpd_detected"].append(s.index[min(c + lag, T - 1)])
            out["bocpd_direction"].append("up" if shift > 0 else "down")
            break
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
def _outdoor_dew_point(weather: pd.DataFrame, a: np.ndarray, b: np.ndarray, to: np.ndarray) -> np.ndarray:
    """Mean outdoor dew point (degF) over each [a, b], using ``dew_point`` if present, else Buck approximation from ``rh``."""
    if "dew_point" in weather.columns:
        td = _window_mean(weather, "dew_point", a, b)
    else:
        td = np.full(len(a), np.nan)
    need_rh = ~np.isfinite(td) & np.isfinite(to)
    if need_rh.any() and "rh" in weather.columns:
        rh = _window_mean(weather, "rh", a, b)
        ok = need_rh & np.isfinite(rh) & (rh > 0)
        if ok.any():
            from hvac.weather.psychro import dew_point_f
            td = td.copy()
            td[ok] = [float(dew_point_f(float(t_), float(r_))) for t_, r_ in zip(to[ok], rh[ok])]
    return td


def defrost_flags(cycles: pd.DataFrame, samples: pd.DataFrame, weather: pd.DataFrame) -> pd.Series:
    """True for complete heating cycles showing a *possible* defrost event (low confidence at 1 F resolution).

    Detector (mid-run stall/dip):
    * Complete heating cycle lasting at least ``DEFROST_MIN_RUN_MIN`` (20 min).
    * Coil-based frost gate: outdoor temperature in ``DEFROST_TO_F`` (17 to 42 F), estimated coil temperature
      ``To - DEFROST_COIL_DELTA_F`` (12 F) below 32 F and below the outdoor dew point.
    * Strict in-run indexing (``side="left"`` with ``DEFROST_SAMPLE_TOL_S`` tolerance around ``status_changed_ts``
      so stale idle readings before a call starts are never picked).
    * Within the continuing heat call, the indoor reading falls by at least ``DEFROST_MIN_DROP_F`` (1.0 F) below
      the running maximum (or start reading) and subsequently recovers by at least ``DEFROST_MIN_DROP_F`` (1.0 F)
      before or at the end of the call.

    Informational only — do not treat as a hard fault. Same index as ``cycles``."""
    flags = pd.Series(False, index=cycles.index, dtype=bool, name="defrost_suspected")
    if len(cycles) == 0 or len(samples) == 0:
        return flags
    a, b = _epoch(cycles["start"]), _epoch(cycles["end"])
    minutes = (b - a) / 60.0
    eligible = (
        (cycles["mode"] == "heat") & cycles["complete"].astype(bool)
    ).to_numpy() & np.isfinite(minutes) & (minutes >= DEFROST_MIN_RUN_MIN)
    if not eligible.any():
        return flags
    to = _window_mean(weather, "temp", a, b)
    if "out_temp" in cycles.columns:
        recorded = cycles["out_temp"].to_numpy(dtype="float64")
        to = np.where(np.isfinite(to), to, recorded)
    td = _outdoor_dew_point(weather, a, b, to)
    t_coil = to - DEFROST_COIL_DELTA_F
    frost_prone = (
        np.isfinite(to) & np.isfinite(td)
        & (to >= DEFROST_TO_F[0]) & (to <= DEFROST_TO_F[1])
        & (t_coil < 32.0) & (t_coil < td)
    )
    cand_idx = np.flatnonzero(eligible & frost_prone)
    if len(cand_idx) == 0:
        return flags
    indoor = samples["indoor_temp"].astype("float64").dropna()
    if len(indoor) == 0:
        return flags
    t = secs(indoor.index)
    v = indoor.to_numpy(dtype="float64")
    has_in_start = "indoor_start" in cycles.columns
    has_in_end = "indoor_end" in cycles.columns
    tol = DEFROST_SAMPLE_TOL_S
    for idx in cand_idx:
        start_s, end_s = a[idx], b[idx]
        # Strict in-run slice using side="left" (never picking stale idle samples before the call)
        i_lo = int(np.searchsorted(t, start_s - tol, side="left"))
        i_hi = int(np.searchsorted(t, end_s + tol, side="right"))
        run_v = v[i_lo:i_hi]
        # If the first sample is slightly before start_s but another exists at/after start_s within tol, keep in-run
        if len(run_v) == 0:
            continue
        run_t = t[i_lo:i_hi]
        # Drop any sample strictly before start_s if it's more than 0 s before and there is a sample at/after start_s
        if run_t[0] < start_s and len(run_t) > 1 and run_t[1] <= start_s + tol:
            run_v = run_v[1:]
            run_t = run_t[1:]
        seq: list[tuple[float, float]] = list(zip(run_t.tolist(), run_v.tolist()))
        if has_in_start:
            sv = cycles["indoor_start"].iloc[idx]
            if _finite(sv) and (len(seq) == 0 or abs(seq[0][1] - float(sv)) > 1e-6):
                seq = [(float(start_s), float(sv))] + seq
        if has_in_end:
            ev = cycles["indoor_end"].iloc[idx]
            if _finite(ev) and (len(seq) == 0 or abs(seq[-1][1] - float(ev)) > 1e-6):
                seq = seq + [(float(end_s), float(ev))]
        if len(seq) < 3:
            continue
        # Detect a brief mid-run dip of >= DEFROST_MIN_DROP_F followed by a >= DEFROST_MIN_DROP_F rebound
        # within DEFROST_MAX_REBOUND_MIN (caps prolonged door-open droops during long runs).
        max_rebound_s = DEFROST_MAX_REBOUND_MIN * 60.0
        peak = seq[0][1]
        dipped = False
        dip_low = seq[0][1]
        dip_t = seq[0][0]
        recovered = False
        for ts_cur, val in seq[1:]:
            if not dipped:
                if val > peak:
                    peak = val
                elif peak - val >= DEFROST_MIN_DROP_F:
                    dipped = True
                    dip_low = val
                    dip_t = ts_cur
            else:
                if ts_cur - dip_t > max_rebound_s:
                    dipped = False
                    peak = val
                    dip_low = val
                    continue
                if val < dip_low:
                    dip_low = val
                    dip_t = ts_cur
                elif val - dip_low >= DEFROST_MIN_DROP_F:
                    recovered = True
                    break
        if dipped and recovered:
            flags.iloc[idx] = True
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


def _cool_band_of(value: float) -> str | None:
    if not np.isfinite(value):
        return None
    return next((label for label, lo, hi in COOL_BANDS if lo <= value < hi), None)


PART_LOAD_DUTY_BAND = (0.20, 0.80)
MIN_PART_LOAD_HOURS = 5


def _active_cycling_rate(
    starts_s: np.ndarray,
    ends_s: np.ndarray,
    mode: str,
    hours: pd.DataFrame | None = None,
) -> float | None:
    """Starts per clock hour over part-load hours (20-80% duty), falling back to starts per active hour (duty > 0)."""
    if len(starts_s) == 0:
        return None
    start_hours_s = (np.floor(starts_s / 3600.0) * 3600.0).astype("int64")
    if hours is not None and len(hours) > 0 and "run_frac" in hours.columns:
        h = hours
        if "mode_name" in h.columns:
            h = h[h["mode_name"] == mode]
        rf = pd.to_numeric(h["run_frac"], errors="coerce")
        h_valid = h[rf.notna()]
        rf_valid = rf[rf.notna()].to_numpy(dtype="float64")
        if len(h_valid) > 0:
            h_sec = (np.floor(secs(h_valid.index) / 3600.0) * 3600.0).astype("int64")
            in_band = (rf_valid >= PART_LOAD_DUTY_BAND[0]) & (rf_valid <= PART_LOAD_DUTY_BAND[1])
            if int(in_band.sum()) >= MIN_PART_LOAD_HOURS:
                band_set = set(h_sec[in_band].tolist())
                n_starts = sum(1 for sh in start_hours_s.tolist() if sh in band_set)
                return float(n_starts / len(band_set))
            act = rf_valid > 0
            if int(act.sum()) > 0:
                act_set = set(h_sec[act].tolist())
                n_starts = sum(1 for sh in start_hours_s.tolist() if sh in act_set)
                return float(n_starts / len(act_set))

    # Fallback when hourly grid is not supplied: compute per-clock-hour duty directly from cycle intervals.
    hour_run_s: dict[int, float] = {}
    for a_i, b_i in zip(starts_s, ends_s):
        if not (math.isfinite(a_i) and math.isfinite(b_i)) or b_i <= a_i:
            continue
        h0 = int(math.floor(a_i / 3600.0)) * 3600
        h1 = int(math.floor((b_i - 1e-9) / 3600.0)) * 3600
        for hs in range(h0, h1 + 3600, 3600):
            ov = min(b_i, hs + 3600.0) - max(a_i, float(hs))
            if ov > 0:
                hour_run_s[hs] = hour_run_s.get(hs, 0.0) + ov
    if not hour_run_s:
        return None
    band_hours = {hs for hs, rs in hour_run_s.items() if PART_LOAD_DUTY_BAND[0] <= rs / 3600.0 <= PART_LOAD_DUTY_BAND[1]}
    if len(band_hours) >= MIN_PART_LOAD_HOURS:
        n_starts = sum(1 for sh in start_hours_s.tolist() if sh in band_hours)
        return float(n_starts / len(band_hours))
    return float(len(starts_s) / len(hour_run_s))


def cycle_health(
    cycles: pd.DataFrame,
    weather: pd.DataFrame,
    thresholds: dict,
    *,
    mode: str = "heat",
    hours: pd.DataFrame | None = None,
) -> dict:
    """Short cycling and over-long runs among the complete heating cycles (``mode="cool"``: cooling cycles, where a long
    mild run is one with the outdoor temperature *below* ``mild_f``, 80 by default, and the bands are summer ones).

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
    cool = mode == "cool"
    mild_f = float(thresholds.get("mild_f", COOL_MILD_F if cool else MILD_F))
    labels_of_mode = tuple(b[0] for b in COOL_BANDS) if cool else setbacks.BAND_LABELS
    band_of = _cool_band_of if cool else setbacks.band_of
    min_on = thresholds.get("compressor_min_on_min")
    threshold = max(VERY_SHORT_MIN, float(min_on) + 1.0) if min_on else short_min
    empty = {
        "cycles": 0, "days": 0, "short_cycles": 0, "short_per_day": None, "short_by_day": {}, "short_threshold_min": threshold,
        "cycles_per_hour": None, "cycles_per_active_hour": None, "cycles_per_run_hour": None, "short_off_count": 0,
        "run_length_p10_min": None, "run_length_p50_min": None, "run_length_p90_min": None,
        "share_under_10min": None,
        "long_mild_runs": 0, "long_mild": [],
        "long_mild_severity": "info",
        "long_mild_note": "For a variable-speed/inverter unit, long runs in mild weather are normal and efficient.",
        "length_by_band": [{"band": b, "n": 0, "mean_min": None, "median_min": None, "p10_min": None, "p90_min": None} for b in labels_of_mode],
    }
    if len(cycles) == 0:
        return empty
    done = cycles[(cycles["mode"] == mode) & cycles["complete"].astype(bool) & cycles["end"].notna()]
    if len(done) == 0:
        return empty
    a, b = _epoch(done["start"]), _epoch(done["end"])
    minutes = (b - a) / 60.0
    to = done["out_temp"].to_numpy(dtype="float64") if "out_temp" in done.columns else np.full(len(done), np.nan)
    to = np.where(np.isfinite(to), to, _window_mean(weather, "temp", a, b))
    day = _local_date(pd.DatetimeIndex(pd.to_datetime(done["start"], utc=True)), tz)
    is_short = minutes < threshold
    by_day = pd.Series(is_short.astype(int), index=day).groupby(level=0).sum()
    span_h = float((np.nanmax(b) - np.nanmin(a)) / 3600.0) if len(a) and np.isfinite(a).any() and np.isfinite(b).any() else 0.0
    cycles_per_hour = float(len(done) / span_h) if span_h > 0 else None
    mean_cycle_m = float(np.nanmean(minutes)) if len(minutes) and np.isfinite(minutes).any() else 0.0
    cycles_per_run_hour = float(60.0 / mean_cycle_m) if mean_cycle_m > 0 else None
    cycles_per_active_hour = _active_cycling_rate(a, b, mode, hours=hours)
    if "off_before_s" in done.columns:
        off_s = pd.to_numeric(done["off_before_s"], errors="coerce").to_numpy(dtype="float64")
        short_off_count = int(np.sum(np.isfinite(off_s) & (off_s >= 0) & (off_s < SHORT_OFF_S)))
    else:
        order = np.argsort(a)
        gaps_s = a[order[1:]] - b[order[:-1]]
        short_off_count = int(np.sum(np.isfinite(gaps_s) & (gaps_s >= 0) & (gaps_s < SHORT_OFF_S)))
    p10 = float(np.percentile(minutes, 10))
    p50 = float(np.percentile(minutes, 50))
    p90 = float(np.percentile(minutes, 90))
    share_under_10 = float(np.mean(minutes < 10.0))
    long_mild = (minutes > long_min) & np.isfinite(to) & ((to < mild_f) if cool else (to > mild_f))
    listed = [
        {"start": pd.Timestamp(done["start"].iloc[i]).isoformat(), "minutes": float(minutes[i]), "out_temp": float(to[i])}
        for i in np.flatnonzero(long_mild)[-MAX_LONG_MILD_LISTED:]
    ]
    bands = []
    labels = np.array([band_of(v) or "" for v in to], dtype=object)
    for label in labels_of_mode:
        m = minutes[labels == label]
        bands.append({
            "band": label, "n": int(len(m)),
            "mean_min": float(m.mean()) if len(m) else None, "median_min": float(np.median(m)) if len(m) else None,
            "p10_min": float(np.percentile(m, 10)) if len(m) else None, "p90_min": float(np.percentile(m, 90)) if len(m) else None,
        })
    return {
        "cycles": int(len(done)), "days": int(len(by_day)), "short_cycles": int(is_short.sum()),
        "short_per_day": float(is_short.sum() / len(by_day)), "short_by_day": {d.date().isoformat(): int(n) for d, n in by_day.items()},
        "short_threshold_min": threshold,
        "cycles_per_hour": cycles_per_hour,
        "cycles_per_active_hour": cycles_per_active_hour,
        "cycles_per_run_hour": cycles_per_run_hour,
        "short_off_count": short_off_count,
        "run_length_p10_min": p10, "run_length_p50_min": p50, "run_length_p90_min": p90,
        "share_under_10min": share_under_10,
        "long_mild_runs": int(long_mild.sum()), "long_mild": listed,
        "long_mild_severity": "info",
        "long_mild_note": "For a variable-speed/inverter unit, long runs in mild weather are normal and efficient.",
        "length_by_band": bands,
    }


# ---------------------------------------------------------------------------------- the analysis
SERIES_LABEL = {"recovery": "Recovery speed after setbacks", "capacity": "Heat-pump capacity",
                "cool_recovery": "Cooling recovery speed after a raised setpoint", "cool_capacity": "Cooling capacity"}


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


def _capacity_rows(cap: pd.DataFrame, mode: str) -> list[dict]:
    numeric = [c for c in capacity_columns(mode) if c not in ("window_start", "anchored")]
    return [{"t": pd.Timestamp(i).isoformat(), "window_start": pd.Timestamp(r["window_start"]).isoformat(), "anchored": bool(r["anchored"]),
             **{c: (None if pd.isna(r[c]) else float(r[c])) for c in numeric}}
            for i, r in cap.iterrows()]


def _recovery_rows(rec: pd.DataFrame) -> list[dict]:
    return [{"week": i.date().isoformat(), "n": int(r["n"]), "index": float(r["index"]), "raw": float(r["raw"]),
             "lo": None if pd.isna(r["lo"]) else float(r["lo"]), "hi": None if pd.isna(r["hi"]) else float(r["hi"])}
            for i, r in rec.iterrows()]


def _whole_weeks(rec: pd.DataFrame, end: pd.Timestamp, tz: str) -> pd.DataFrame:
    """A week still running is incomplete: only whole weeks count."""
    local_now = end.tz_convert(tz).tz_localize(None).normalize()
    return rec[rec.index + pd.Timedelta(days=7) <= local_now + pd.Timedelta(days=1)]


def _recovery_change(rec: pd.DataFrame) -> float | None:
    """The last 4 weeks against the first 8, in percent."""
    if len(rec) < BASELINE_WEEKS + 4:
        return None
    base, now4 = rec["index"].iloc[:BASELINE_WEEKS].mean(), rec["index"].iloc[-4:].mean()
    return None if base == 0 else float(100.0 * (now4 - base) / abs(base))


def _cooling(inp: EngineInput, end: pd.Timestamp, tz: str, min_on: float | None) -> tuple[dict, dict, dict, list[dict], dict]:
    """The cooling half of ``equipment``: (values, intervals, details["cooling"], alarms, refusals), keys ``cool_*``."""
    values: dict[str, float | None] = {}
    intervals: dict[str, tuple[float, float]] = {}
    refusals: dict[str, str] = {}
    alarms: list[dict] = []

    cap = capacity_index([h for h in rolling_history(inp.conn, "rc_cool") if pd.Timestamp(h[1]) <= end], mode="cool")
    if len(cap) == 0:
        refusals["cool_capacity"] = "the cooling thermal model has no fitted window yet"
    else:
        for to in CAPACITY_TEMPS["cool"]:
            col = f"q_at_{to}"
            v = _latest_row(cap, col)
            if v is not None:
                values[f"cool_q{to}_latest"] = v
                last = cap.loc[cap[col].notna()].iloc[-1]
                if np.isfinite(last[f"{col}_lo"]) and np.isfinite(last[f"{col}_hi"]):
                    intervals[f"cool_q{to}_latest"] = (float(last[f"{col}_lo"]), float(last[f"{col}_hi"]))
        q95 = cap["q_at_95"].dropna()
        if len(q95) > 1:
            values["cool_q95_change_pct"] = float(100.0 * (q95.iloc[-1] - q95.iloc[0]) / q95.iloc[0])
        ca = trend_alarms(cap["q_at_95"])
        if ca["refusal"]:
            refusals["cool_capacity_trend"] = (ca["refusal"]
                                               + " (about one window a month in summer only, so this takes more than one summer)")
        alarms += _alarm_rows("cool_capacity", ca, pd.Timedelta(0), _iso)

    events = setbacks.detect_events(inp.samples, load_gaps(inp.conn, inp.start, inp.end), mode="cool")
    rec = _whole_weeks(recovery_index(events, inp.weather_1h, tz=tz, mode="cool"), end, tz)
    if len(rec) == 0:
        refusals["cool_recovery"] = rec.attrs.get("refusal") or "no complete week has enough cooling recoveries yet"
    else:
        values["cool_recovery_latest"] = float(rec["index"].iloc[-1])
        change = _recovery_change(rec)
        if change is not None:
            values["cool_recovery_change_pct"] = change
        ra = trend_alarms(rec["index"], min_rel_change=RECOVERY_MIN_REL_CHANGE)
        if ra["refusal"]:
            refusals["cool_recovery_trend"] = ra["refusal"]
        alarms += _alarm_rows("cool_recovery", ra, pd.Timedelta(days=7), _iso)

    thresholds = {"tz": tz, "compressor_min_on_min": min_on}
    health = cycle_health(inp.cycles, inp.weather_1h, thresholds, mode="cool", hours=inp.hours)
    if health["cycles"] == 0:
        refusals["cool_cycles"] = "no complete cooling cycles in the window yet"
    elif health["days"] < MIN_CYCLE_DAYS:
        refusals["cool_cycles"] = (f"only {health['days']} day(s) with complete cooling cycles in the window; "
                                   f"at least {MIN_CYCLE_DAYS} are needed before cycling can be judged")
        health = cycle_health(inp.cycles.iloc[0:0], inp.weather_1h, thresholds, mode="cool", hours=inp.hours)
    else:
        values.update(
            cool_short_cycles_per_day=health["short_per_day"],
            cool_cycles_per_active_hour=health["cycles_per_active_hour"],
            cool_cycles_per_run_hour=health["cycles_per_run_hour"],
            cool_long_mild_runs=float(health["long_mild_runs"]),
        )

    weeks = len(rec)
    details = {
        "capacity": _capacity_rows(cap, "cool"), "recovery": _recovery_rows(rec),
        "recovery_fit": rec.attrs.get("fit") if weeks else None, "cycle_health": health,
        "n": max(weeks, len(cap), health["cycles"]), "grade": _grade(weeks),
    }
    return values, intervals, details, alarms, refusals


def _grade(weeks: int) -> str:
    return "A" if weeks >= 26 else "B" if weeks >= 12 else "C"


def equipment(inp: EngineInput) -> AnalysisResult:
    """Everything the equipment page shows, in one result (kind ``equipment``).

    ``values``: ``q17_latest``/``q47_latest`` (relative heat-pump delivery of the newest thermal-model window, with intervals),
    ``q17_change_pct`` (against the first window), ``recovery_latest`` and ``recovery_change_pct`` (last 4 weeks against the
    first 8), ``short_cycles_per_day``, ``long_mild_runs``, ``defrost_cycles``, ``defrost_share_pct``, ``alarms_recent``.
    ``details``: ``capacity`` and ``recovery`` rows, ``alarms``, ``cycle_health``, ``defrost``, ``markers`` (filter-change and
    maintenance log entries in the window), ``refusals`` (why a piece is missing) and notes. A refusal only when no piece has
    anything to show.

    Cooling: ``values`` ``cool_q82_latest``/``cool_q95_latest``, ``cool_q95_change_pct``, ``cool_recovery_latest``,
    ``cool_recovery_change_pct``, ``cool_short_cycles_per_day``, ``cool_long_mild_runs``; ``details["cooling"]`` with its own
    ``capacity``, ``recovery``, ``cycle_health``, ``n`` and ``grade``; cooling alarms and refusals share ``alarms`` and
    ``refusals``. ``n`` and ``grade`` of the result are the heating ones unless there is only cooling to show."""
    from hvac.analysis import engine

    tz = inp.settings.get("tz") or DEFAULT_TZ
    start, end = pd.Timestamp(inp.start), pd.Timestamp(inp.end)
    refusals: dict[str, str] = {}
    values: dict[str, float | None] = {}
    intervals: dict[str, tuple[float, float]] = {}

    # capacity: every stored rolling thermal-model window that ended by now (not the nightly trailing ones, which
    # overlap by all but a day and would make the trend series strongly autocorrelated)
    unseen = engine.unseen_refusal(inp.conn, "rc_heat")
    hist = [] if unseen is not None else [h for h in rolling_history(inp.conn, "rc_heat") if pd.Timestamp(h[1]) <= end]
    cap = capacity_index(hist)
    alarms: list[dict] = []
    cap_rows: list[dict] = []
    if unseen is not None:
        refusals["capacity"] = unseen
    elif len(cap) == 0:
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
        cap_rows = _capacity_rows(cap, "heat")
        ca = trend_alarms(cap["q_at_17"])
        if ca["refusal"]:
            refusals["capacity_trend"] = ca["refusal"] + " (the thermal model produces about one window a month)"
        alarms += _alarm_rows("capacity", ca, pd.Timedelta(0), _iso)

    # recovery after setbacks
    events = setbacks.detect_events(inp.samples, load_gaps(inp.conn, inp.start, inp.end))
    rec = recovery_index(events, inp.weather_1h, tz=tz)
    rec = _whole_weeks(rec, end, tz)
    rec_rows: list[dict] = []
    if len(rec) == 0:
        refusals["recovery"] = rec.attrs.get("refusal") or "no complete week has enough setback recoveries yet"
    else:
        values["recovery_latest"] = float(rec["index"].iloc[-1])
        change = _recovery_change(rec)
        if change is not None:
            values["recovery_change_pct"] = change
        rec_rows = _recovery_rows(rec)
        ra = trend_alarms(rec["index"], min_rel_change=RECOVERY_MIN_REL_CHANGE)
        if ra["refusal"]:
            refusals["recovery_trend"] = ra["refusal"]
        alarms += _alarm_rows("recovery", ra, pd.Timedelta(days=7), lambda t: pd.Timestamp(t).date().isoformat())

    # cycles
    cyc = inp.cycles
    thresholds = {"tz": tz, "compressor_min_on_min": compressor_min_on_minutes(inp.conn)}
    health = cycle_health(cyc, inp.weather_1h, thresholds, hours=inp.hours)
    defrost: dict = {
        "cycles": 0, "heating_cycles": 0, "share_pct": None, "recent": [],
        "defrost_possible": False, "confidence": "low", "method": "mid_run_dip_coil_gate",
        "coil_delta_f": DEFROST_COIL_DELTA_F,
        "note": "Low-confidence estimate from 1 F indoor readings: mid-run dip and recovery while estimated coil temp "
                "(To - 12 F) < 32 F and below outdoor dew point. Informational only, not a fault.",
    }
    if health["cycles"] == 0:
        refusals["cycles"] = "no complete heating cycles in the window yet"
    elif health["days"] < MIN_CYCLE_DAYS:
        refusals["cycles"] = (f"only {health['days']} day(s) with complete heating cycles in the window; "
                              f"at least {MIN_CYCLE_DAYS} are needed before cycling can be judged")
        health = cycle_health(cyc.iloc[0:0], inp.weather_1h, thresholds, hours=inp.hours)
    else:
        flags = defrost_flags(cyc, inp.samples, inp.weather_1h)
        heat = (cyc["mode"] == "heat") & cyc["complete"].astype(bool)
        n_flag = int(flags.sum())
        defrost = {
            "cycles": n_flag, "heating_cycles": int(heat.sum()), "share_pct": float(100.0 * n_flag / max(int(heat.sum()), 1)),
            "recent": [pd.Timestamp(t).isoformat() for t in cyc.loc[flags, "start"].tail(10)],
            "defrost_possible": bool(n_flag > 0), "confidence": "low", "method": "mid_run_dip_coil_gate",
            "coil_delta_f": DEFROST_COIL_DELTA_F,
            "note": "Low-confidence estimate from 1 F indoor readings: mid-run dip and recovery while estimated coil temp "
                    "(To - 12 F) < 32 F and below outdoor dew point. Informational only, not a fault.",
        }
        values.update(
            short_cycles_per_day=health["short_per_day"],
            cycles_per_hour=health["cycles_per_hour"],
            cycles_per_active_hour=health["cycles_per_active_hour"],
            cycles_per_run_hour=health["cycles_per_run_hour"],
            share_under_10min=health["share_under_10min"],
            long_mild_runs=float(health["long_mild_runs"]),
            defrost_cycles=float(n_flag),
            defrost_share_pct=defrost["share_pct"],
        )

    cool_values, cool_intervals, cooling, cool_alarms, cool_refusals = _cooling(inp, end, tz, thresholds["compressor_min_on_min"])
    values.update(cool_values)
    intervals.update(cool_intervals)
    alarms += cool_alarms
    refusals.update(cool_refusals)
    heating_shown = len(cap) > 0 or len(rec) > 0 or health["cycles"] > 0
    cooling_shown = cooling["n"] > 0

    now_date = end.tz_convert(tz).date()
    recent = [a for a in alarms if 0 <= (now_date - pd.Timestamp(a["detected"]).date()).days <= RECENT_ALARM_DAYS]
    values["alarms_recent"] = float(len(recent))
    markers = _markers(inp.conn, start, end, tz)

    if not heating_shown and not cooling_shown:
        # explain the season the unit has actually been running in
        keys = ["capacity", "recovery", "cycles"]
        done = inp.cycles[inp.cycles["complete"].astype(bool)] if len(inp.cycles) else inp.cycles
        if len(done) and (done["mode"] == "cool").any():
            keys = ["cool_capacity", "cool_recovery", "cool_cycles"] + (keys if (done["mode"] == "heat").any() else [])
        why = "; ".join(f"{k.replace('cool_', 'cooling ')}: {refusals[k]}" for k in keys if k in refusals)
        return AnalysisResult.refuse(KIND, why or "no equipment data yet")
    weeks = len(rec)
    details = {
        "capacity": cap_rows, "recovery": rec_rows, "recovery_fit": rec.attrs.get("fit") if len(rec) else None, "alarms": alarms,
        "cycle_health": health, "defrost": defrost, "markers": markers, "refusals": refusals,
        "cooling": cooling,
        "note": "capacity values are relative (degF/h of air heat capacity) unless anchored; the recovery index is weather-adjusted "
                "to 30 F without sun (cooling: 85 F); alarms are advice to look at the filter, coils or outdoor unit, not a diagnosis",
    }
    n, grade = max(weeks, len(cap), health["cycles"]), _grade(weeks)
    if not heating_shown:
        n, grade = cooling["n"], cooling["grade"]
    return AnalysisResult(
        kind=KIND, ok=True, n=n, grade=grade,
        values=values, intervals=intervals, details=details,
    )


def run_equipment(inp: EngineInput) -> AnalysisResult:
    return equipment(inp)
