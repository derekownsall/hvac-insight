"""Suggested day tags (spec 6.7): things a person would want to confirm because they explain an odd day.

Rules, each looking at one local day (suggestions are never accepted automatically):

* ``windows_open``: on a heating day, the indoor temperature fell by 2 F or more within 30 minutes while
  the heat was running (inside one heating cycle that does not span a data gap).
* ``fireplace_or_heater``: on a heating day, the house stayed at least 3 F above the heating setting for
  2 hours or more with the equipment idle and little sun (mean radiation under 100 W/m2): something other
  than the heat pump is heating it. Without hourly weather the day's mean radiation stands in for it.
* ``windows_open`` in summer: on a cooling day, the indoor temperature rose by 2 F or more within 30 minutes
  while cooling was running (inside one cooling cycle without a gap) and, when the weather is known, it was
  warmer outdoors than in (cooler air coming in cannot warm a house).
* ``other`` in summer, "something else may be cooling": on a cooling day, the house stayed at least 3 F below
  the cooling setting for 2 hours or more with the equipment idle, without warming at all, while it was at
  least as hot outdoors as the setting all that time (a window unit or a second system). A house that is merely
  still cool from the night warms up in such weather. Without hourly weather nothing is suggested.
* ``power_outage``: a data gap of 30 minutes or more whose cause is not a sign-in problem.
* ``other`` with the note "unusual runtime": the expected-vs-actual analysis flagged the day and no rule
  above explains it (days that already carry an accepted tag are left alone).

``store_suggestions`` writes them to ``day_tag`` (suggested = 1, accepted NULL) without touching an existing
row, so an accepted or dismissed (accepted = 0) tag is never suggested again.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime

import numpy as np
import pandas as pd

from hvac.analysis.frames import merged_gaps, secs
from hvac.analysis.stats import AnalysisResult

DEFAULT_TZ = "America/New_York"
WINDOW_DROP_F = 2.0
WINDOW_MIN = 30
FIREPLACE_ABOVE_F = 3.0
FIREPLACE_MIN_H = 2.0
FIREPLACE_MAX_GHI = 100.0
OUTAGE_MIN = 30
UNUSUAL_NOTE = "unusual runtime"
COOL_RISE_F = 2.0
OTHER_COOLING_BELOW_F = 3.0
OTHER_COOLING_MIN_H = 2.0


def _local(seconds: float, tz: str) -> pd.Timestamp:
    return pd.Timestamp(seconds, unit="s", tz="UTC").tz_convert(tz)


def _days_of(day_rows: pd.DataFrame, season: str) -> set[date]:
    if len(day_rows) == 0 or "season" not in day_rows.columns:
        return set()
    return {d.date() for d in day_rows.index[(day_rows["season"] == season).to_numpy()]}


def _windows_open(
    samples: pd.DataFrame,
    cycles: pd.DataFrame,
    heating: set[date],
    tz: str,
    weather_1h: pd.DataFrame | None = None,
    cold_limit_f: float | None = None,
) -> dict[date, str]:
    out: dict[date, str] = {}
    if len(samples) == 0 or len(cycles) == 0:
        return out
    t = secs(samples.index)
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    wt, wv = _temps_at(weather_1h) if (cold_limit_f is not None and np.isfinite(cold_limit_f)) else (np.empty(0), np.empty(0))
    heat = cycles[(cycles["mode"] == "heat") & ~cycles["spans_gap"].astype(bool)]
    for start, end in zip(heat["start"], heat["end"]):
        a = secs([start])[0]
        b = np.inf if pd.isna(end) else secs([end])[0]
        idx = np.nonzero((t >= a) & (t <= b) & np.isfinite(temp))[0]
        tt, tp = t[idx], temp[idx]
        for k in range(len(idx)):
            lo = int(np.searchsorted(tt, tt[k] - WINDOW_MIN * 60, side="left"))
            drop = float(tp[lo:k + 1].max() - tp[k])
            if drop >= WINDOW_DROP_F:
                if len(wt) and wt[0] <= tt[k] <= wt[-1] and float(np.interp(tt[k], wt, wv)) < float(cold_limit_f):
                    continue  # below heat pump's cold limit: indoor drop is capacity shortfall, not open windows
                when = _local(tt[k], tz)
                day = when.date()
                if day in heating and day not in out:
                    minutes = (tt[k] - tt[lo + int(np.argmax(tp[lo:k + 1]))]) / 60
                    out[day] = f"indoor fell {drop:.0f} F in {max(minutes, 1):.0f} min while the heat was running (around {when:%H:%M})"
                break
    return out


def _temps_at(weather_1h: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """(seconds, outdoor temperature) of the known hourly readings; both empty without weather."""
    if weather_1h is None or "temp" not in weather_1h.columns:
        return np.empty(0), np.empty(0)
    w = weather_1h["temp"].dropna()
    return (np.asarray(secs(w.index), dtype="float64"), w.to_numpy(dtype="float64")) if len(w) else (np.empty(0), np.empty(0))


def _windows_open_cooling(samples: pd.DataFrame, cycles: pd.DataFrame, cooling: set[date], weather_1h, tz: str) -> dict[date, str]:
    out: dict[date, str] = {}
    if len(samples) == 0 or len(cycles) == 0:
        return out
    t = secs(samples.index)
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    wt, wv = _temps_at(weather_1h)
    cool = cycles[(cycles["mode"] == "cool") & ~cycles["spans_gap"].astype(bool)]
    for start, end in zip(cool["start"], cool["end"]):
        a = secs([start])[0]
        b = np.inf if pd.isna(end) else secs([end])[0]
        idx = np.nonzero((t >= a) & (t <= b) & np.isfinite(temp))[0]
        tt, tp = t[idx], temp[idx]
        for k in range(len(idx)):
            lo = int(np.searchsorted(tt, tt[k] - WINDOW_MIN * 60, side="left"))
            rise = float(tp[k] - tp[lo:k + 1].min())
            if rise >= COOL_RISE_F:
                when = _local(tt[k], tz)
                day = when.date()
                warmer = not len(wt) or float(np.interp(tt[k], wt, wv)) > tp[k]
                if warmer and day in cooling and day not in out:
                    minutes = (tt[k] - tt[lo + int(np.argmin(tp[lo:k + 1]))]) / 60
                    out[day] = f"indoor rose {rise:.0f} F in {max(minutes, 1):.0f} min while cooling was running (around {when:%H:%M})"
                break
    return out


def _idle_runs(samples: pd.DataFrame, gaps: pd.DataFrame | None, cond: np.ndarray, t: np.ndarray):
    """Stretches ``(first row, last row, start, end)`` over which ``cond`` holds without a data gap."""
    ku = samples.attrs.get("known_until")
    horizon = t[-1] if ku is None or pd.isna(ku) else max(t[-1], float(secs(pd.DatetimeIndex([pd.Timestamp(ku)]))[0]))
    ends = np.append(t[1:], horizon).copy()
    gs, ge = merged_gaps(gaps, horizon=horizon)
    for i in np.nonzero(cond)[0]:
        inside = np.nonzero((gs > t[i]) & (gs < ends[i]))[0]
        if len(inside):
            ends[i] = gs[inside[0]]
        elif len(gs) and np.any((gs <= t[i]) & (ge > t[i])):
            ends[i] = t[i]
    i = 0
    while i < len(t):
        if not cond[i] or ends[i] <= t[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and cond[j + 1] and ends[j] == t[j + 1] and ends[j + 1] > t[j + 1]:
            j += 1
        yield i, j, t[i], ends[j]
        i = j + 1


def _other_cooling(samples: pd.DataFrame, gaps: pd.DataFrame | None, weather_1h, cooling: set[date], tz: str) -> dict[date, str]:
    out: dict[date, str] = {}
    wt, wv = _temps_at(weather_1h)
    if len(samples) == 0 or not len(wt):
        return out
    t = secs(samples.index)
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    sp = samples["cool_sp"].to_numpy(dtype="float64")
    status = samples["equipment_status"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    # only the hours when it is at least as hot outside as the setting count, so a cool night is never in a run
    outdoor = np.where((t >= wt[0]) & (t <= wt[-1]), np.interp(t, wt, wv), np.nan)
    cond = (samples["mode_name"] == "cool").to_numpy() & (status == 0) & (temp <= sp - OTHER_COOLING_BELOW_F) & (outdoor >= sp)
    for i, j, a, b in _idle_runs(samples, gaps, cond, t):
        day = _local(a, tz).date()
        if b - a < OTHER_COOLING_MIN_H * 3600 or day not in cooling or day in out or temp[j] > temp[i]:
            continue
        hot = (wt >= a) & (wt <= b)   # rows change only when the house does, so check the weather through the run too
        if not hot.any() or wv[hot].min() < float(np.max(sp[i:j + 1])):
            continue
        below = float(np.max(sp[i:j + 1] - temp[i:j + 1]))
        out[day] = (f"something other than the heat pump may be cooling the house: indoor stayed up to {below:.0f} F below "
                    f"the cooling setting for {(b - a) / 3600:.1f} h with cooling off while it was hot outside")
    return out


def _mean_ghi(weather_1h: pd.DataFrame | None, day_rows: pd.DataFrame, a: float, b: float, day: date) -> float:
    """Mean radiation over [a, b]; rows are stamped at the end of the hour they describe."""
    if weather_1h is not None:
        if "ghi" not in weather_1h.columns:
            return float("nan")
        w = weather_1h["ghi"]
        s = secs(w.index)
        sel = (s > a) & (s <= b)
        if not sel.any():
            sel = (s >= a) & (s <= b)
        vals = w.to_numpy(dtype="float64")[sel]
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    ts = pd.Timestamp(day)
    if ts in day_rows.index and "sun_kwh" in day_rows.columns and pd.notna(day_rows.loc[ts, "sun_kwh"]):
        return float(day_rows.loc[ts, "sun_kwh"]) * 1000.0 / 24.0
    return float("nan")


def _recent_setback(t: np.ndarray, sp: np.ndarray, idx: int, a: float, lookback_s: float = 7200.0) -> bool:
    """True if ``heat_sp`` stepped downward by >= 2 F starting this idle run or within ``lookback_s`` before it."""
    if idx <= 0:
        return False
    lo = int(np.searchsorted(t, a - lookback_s, side="left"))
    for k in range(max(lo, 1), idx + 1):
        if np.isfinite(sp[k]) and np.isfinite(sp[k - 1]) and (sp[k] <= sp[k - 1] - 2.0):
            return True
    return False


def _fireplace(samples: pd.DataFrame, gaps: pd.DataFrame | None, day_rows: pd.DataFrame, weather_1h, heating: set[date], tz: str) -> dict[date, str]:
    out: dict[date, str] = {}
    if len(samples) == 0:
        return out
    t = secs(samples.index)
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    sp = samples["heat_sp"].to_numpy(dtype="float64")
    status = samples["equipment_status"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    ku = samples.attrs.get("known_until")
    horizon = t[-1] if ku is None or pd.isna(ku) else max(t[-1], float(secs(pd.DatetimeIndex([pd.Timestamp(ku)]))[0]))
    ends = np.append(t[1:], horizon)
    gs, ge = merged_gaps(gaps, horizon=horizon)
    cond = (samples["mode_name"] == "heat").to_numpy() & (status == 0) & (temp >= sp + FIREPLACE_ABOVE_F)
    ends = ends.copy()
    for i in np.nonzero(cond)[0]:
        inside = np.nonzero((gs > t[i]) & (gs < ends[i]))[0]
        if len(inside):
            ends[i] = gs[inside[0]]
        elif len(gs) and np.any((gs <= t[i]) & (ge > t[i])):
            ends[i] = t[i]
    i = 0
    while i < len(t):
        if not cond[i] or ends[i] <= t[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and cond[j + 1] and ends[j] == t[j + 1] and ends[j + 1] > t[j + 1]:
            j += 1
        a, b = t[i], ends[j]
        day = _local(a, tz).date()
        # Do not flag passive coasting after a bedtime setback (indoor cooling down or flat after a >= 2 F setback)
        run_max = float(np.nanmax(temp[i:j + 1])) if np.isfinite(temp[i:j + 1]).any() else float("nan")
        coasting_down = np.isfinite(temp[i]) and np.isfinite(temp[j]) and (temp[j] < temp[i]) and (run_max <= temp[i])
        post_setback = _recent_setback(t, sp, i, a) and np.isfinite(temp[i]) and (run_max <= temp[i])
        if b - a >= FIREPLACE_MIN_H * 3600 and day in heating and day not in out and not coasting_down and not post_setback:
            ghi = _mean_ghi(weather_1h, day_rows, a, b, day)
            if np.isfinite(ghi) and ghi < FIREPLACE_MAX_GHI:
                above = float(np.max(temp[i:j + 1] - sp[i:j + 1]))
                out[day] = f"indoor stayed up to {above:.0f} F above the heat setting for {(b - a) / 3600:.1f} h with the heat off and little sun"
        i = j + 1
    return out


def _outages(gaps: pd.DataFrame | None, tz: str) -> dict[date, str]:
    out: dict[date, tuple[float, str]] = {}
    if gaps is None or len(gaps) == 0:
        return {}
    for start, end, cause in zip(gaps["start"], gaps["end"], gaps["cause"]):
        if pd.isna(end) or cause == "sign-in":
            continue
        minutes = (end - start) / pd.Timedelta(minutes=1)
        if minutes < OUTAGE_MIN:
            continue
        local = start.tz_convert(tz)
        day = local.date()
        if day not in out or minutes > out[day][0]:
            out[day] = (minutes, f"no data for {minutes:.0f} min from {local:%H:%M}")
    return {d: note for d, (_, note) in out.items()}


def suggest(
    day_rows: pd.DataFrame,
    samples: pd.DataFrame,
    cycles: pd.DataFrame,
    gaps: pd.DataFrame | None,
    expected: AnalysisResult | None,
    weather_1h: pd.DataFrame | None = None,
    tz: str = DEFAULT_TZ,
    cold_limit_f: float | None = None,
) -> list[tuple[date, str, str]]:
    """Tag suggestions ``(local date, tag, note)`` for the days of ``day_rows`` (daily rows, naive date
    index; their ``season`` and ``excluded_reason`` are used). Sorted by date and tag."""
    days = {d.date() for d in day_rows.index}
    heating = _days_of(day_rows, "heating")
    found: dict[tuple[date, str], str] = {}
    for day, note in _windows_open(samples, cycles, heating, tz, weather_1h=weather_1h, cold_limit_f=cold_limit_f).items():
        found[(day, "windows_open")] = note
    for day, note in _fireplace(samples, gaps, day_rows, weather_1h, heating, tz).items():
        found[(day, "fireplace_or_heater")] = note
    cooling = _days_of(day_rows, "cooling")
    for day, note in _windows_open_cooling(samples, cycles, cooling, weather_1h, tz).items():
        found[(day, "windows_open")] = note
    for day, note in _other_cooling(samples, gaps, weather_1h, cooling, tz).items():
        found[(day, "other")] = note
    for day, note in _outages(gaps, tz).items():
        found[(day, "power_outage")] = note
    found = {k: v for k, v in found.items() if k[0] in days}
    explained = {k[0] for k in found}
    if expected is not None and expected.ok:
        for entry in expected.details.get("days", []):
            if entry.get("flag") is None:
                continue
            day = date.fromisoformat(entry["date"])
            ts = pd.Timestamp(day)
            reason = day_rows.loc[ts, "excluded_reason"] if ts in day_rows.index and "excluded_reason" in day_rows.columns else None
            if day in days and day not in explained and not (isinstance(reason, str) and reason.startswith("tag:")):
                found[(day, "other")] = UNUSUAL_NOTE
    return [(d, tag, note) for (d, tag), note in sorted(found.items())]


def store_suggestions(conn: sqlite3.Connection, suggestions: list[tuple[date, str, str]]) -> int:
    """Insert suggestions as ``suggested = 1, accepted = NULL``; a (date, tag) that already has a row
    (suggested, accepted or dismissed) is left exactly as it is. Returns how many rows were added."""
    added = 0
    with conn:
        for day, tag, note in suggestions:
            cur = conn.execute(
                "INSERT OR IGNORE INTO day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,1,NULL)",
                (day.isoformat() if isinstance(day, (date, datetime)) else str(day), tag, note),
            )
            added += cur.rowcount
    return added

