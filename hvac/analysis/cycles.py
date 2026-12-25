"""Heating/cooling cycles from thermostat samples (spec 6.1).

A cycle is one continuous run of ``equipment_status == 1``. Its start and end are the thermostat's
own ``status_changed_ts`` when it lies between the neighbouring samples, else the sample time.

Unknown is not idle: a cycle is ``complete`` only if both ends were observed and no gap lies
inside it. A cycle still running when we last heard from the thermostat (``known_until``, from
``samples.attrs``, else the last sample) is open: ``end`` is NaT and ``complete`` is False.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from hvac.weather.store import load_weather

from hvac.analysis.direction import infer_auto_direction
from hvac.analysis.frames import as_utc_ts, load_gaps, load_samples, merged_gaps, secs

CYCLE_COLUMNS = [
    "start", "end", "mode", "stage", "aux", "indoor_start", "indoor_end", "setpoint",
    "off_before_s", "out_temp", "complete", "defrost_suspected",
]
_AUTO_HEAT_MARGIN_F = 1.0


def known_until_secs(samples: pd.DataFrame) -> float:
    """Epoch seconds up to which the recorded state is current (never before the last sample)."""
    last = float(secs(samples.index)[-1])
    ku = samples.attrs.get("known_until")
    return last if ku is None or pd.isna(ku) else max(last, float(secs(pd.DatetimeIndex([as_utc_ts(ku)]))[0]))


def _to_utc(seconds: np.ndarray) -> pd.Series:
    """UTC datetimes from epoch seconds, NaN -> NaT."""
    return pd.to_datetime(pd.Series(seconds, dtype="float64"), unit="s", utc=True)


def _overlaps_gap(starts: np.ndarray, ends: np.ndarray, gs: np.ndarray, ge: np.ndarray) -> np.ndarray:
    """True where (start, end) shares any time with a merged gap; NaN ends are open (never gap-free)."""
    out = np.zeros(len(starts), dtype=bool)
    if len(gs) == 0 or len(starts) == 0:
        return out
    j = np.searchsorted(gs, np.where(np.isnan(ends), np.inf, ends), side="left") - 1  # last gap starting before the end
    ok = j >= 0
    return ok & (ge[np.clip(j, 0, None)] > starts)


def _mean_outdoor_temp(weather_1h: pd.DataFrame, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Mean outdoor temperature over each [start, end]: the stored hourly values are instantaneous at
    their own timestamps, so integrate their linear interpolation. NaN outside the weather's span."""
    out = np.full(len(starts), np.nan)
    if "temp" not in weather_1h.columns:
        return out
    temp = weather_1h["temp"].dropna()
    if len(temp) < 2 or len(starts) == 0:
        return out
    x, y = secs(temp.index), temp.to_numpy(dtype="float64")
    for k, (a, b) in enumerate(zip(starts, ends)):
        if np.isnan(a) or np.isnan(b) or a < x[0] or b > x[-1]:
            continue
        n = max(2, int((b - a) // 60) + 1)
        out[k] = np.interp(np.linspace(a, b, n), x, y).mean()
    return out


def build_cycles(samples: pd.DataFrame, gaps: pd.DataFrame | None, weather_1h: pd.DataFrame) -> pd.DataFrame:
    """Cycles in ``samples`` as rows of the ``cycle`` table (UTC ``start``/``end``).

    ``mode`` is the sample's ``mode_name`` at the start (in auto, what the equipment said it was doing). Only when
    nothing said so does ``auto`` become ``heat`` for an indoor temperature below ``heat_sp + 1`` and ``cool``
    otherwise (``unknown`` if either is missing).
    ``off_before_s`` is the time since the directly preceding cycle ended, only when that cycle is
    complete and no gap lies between the two. ``out_temp`` is the mean outdoor temperature over the cycle."""
    if len(samples) == 0:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in CYCLE_COLUMNS})
    ku = known_until_secs(samples)
    samples = samples.sort_index(kind="stable")
    t = secs(samples.index)
    status = samples["equipment_status"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    sct = samples["status_changed_ts"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    heat_sp = samples["heat_sp"].to_numpy(dtype="float64")
    cool_sp = samples["cool_sp"].to_numpy(dtype="float64")
    stage = samples["stage"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    aux = samples["aux_power"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    modes = samples["mode_name"].to_numpy(dtype=object)
    gs, ge = merged_gaps(gaps, horizon=ku)

    on = status == 1
    first = np.nonzero(on & ~np.concatenate([[False], on[:-1]]))[0]
    off = np.nonzero(~on)[0]
    rows = []
    for i in first:
        k = np.searchsorted(off, i, side="right")
        j = int(off[k]) if k < len(off) else None

        if i == 0:
            start_known = bool(np.isfinite(sct[0]) and sct[0] <= t[0])
            start = sct[0] if start_known else t[0]
        else:
            start_known = bool(np.isfinite(status[i - 1]))
            if np.isfinite(sct[i]):
                start = float(np.clip(sct[i], t[i - 1], t[i]))
            else:
                start = t[i]
                # no status time and a gap since the previous sample: the start is somewhere in the gap
                start_known = start_known and not _overlaps_gap(np.array([t[i - 1]]), np.array([t[i]]), gs, ge)[0]
        if j is None:
            end, end_known = np.nan, False
        else:
            end_known = bool(np.isfinite(status[j]))
            end = float(np.clip(sct[j], t[j - 1], t[j])) if end_known and np.isfinite(sct[j]) else t[j]

        run = slice(i, j if j is not None else len(t))
        aux_on = bool(aux[run].any())
        mode = modes[i]
        if mode == "auto":
            ti_val = None if np.isnan(temp[i]) else float(temp[i])
            hsp_val = None if np.isnan(heat_sp[i]) else float(heat_sp[i])
            csp_val = None if np.isnan(cool_sp[i]) else float(cool_sp[i])
            if not aux_on and ti_val is not None and hsp_val is not None and ti_val >= hsp_val + _AUTO_HEAT_MARGIN_F:
                mode = "cool"
            else:
                mode = infer_auto_direction(ti_val, hsp_val, csp_val, 1, aux_on) or "unknown"
        sp = cool_sp[i] if mode == "cool" else heat_sp[i]
        rows.append((start, end, mode, np.nanmax(stage[run]) if np.isfinite(stage[run]).any() else np.nan,
                     aux_on, temp[i], temp[j] if j is not None else np.nan, sp, start_known and end_known))

    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in CYCLE_COLUMNS})
    cols = list(zip(*rows))
    start, end, stg, ti0, ti1, sp = (np.array(cols[n], dtype="float64") for n in (0, 1, 3, 5, 6, 7))
    mode, ax, observed = list(cols[2]), np.array(cols[4], dtype=bool), np.array(cols[8], dtype=bool)
    complete = observed & ~_overlaps_gap(start, end, gs, ge)

    off_before = np.full(len(start), np.nan)
    for n in range(1, len(start)):
        gap_between = _overlaps_gap(np.array([end[n - 1]]), np.array([start[n]]), gs, ge)[0]
        if complete[n - 1] and not gap_between and start[n] >= end[n - 1]:
            off_before[n] = start[n] - end[n - 1]

    out_temp = _mean_outdoor_temp(weather_1h, start, np.where(np.isnan(end), ku, end))
    result = pd.DataFrame(
        {
            "start": _to_utc(start),
            "end": _to_utc(end),
            "mode": pd.Series(mode, dtype="str"),
            "stage": pd.array([None if np.isnan(v) else int(v) for v in stg], dtype="Int64"),
            "aux": ax,
            "indoor_start": ti0,
            "indoor_end": ti1,
            "setpoint": sp,
            "off_before_s": off_before,
            "out_temp": out_temp,
            "complete": complete,
            "defrost_suspected": np.zeros(len(start), dtype=bool),
        }
    )[CYCLE_COLUMNS]
    from hvac.analysis import equipment  # late: equipment imports setbacks, which import much of the analysis package

    result["defrost_suspected"] = equipment.defrost_flags(result, samples, weather_1h).to_numpy()
    return result


def _secs_or_none(v) -> int | None:
    return None if pd.isna(v) else int(pd.Timestamp(v).timestamp())


def _num(v):
    return None if pd.isna(v) else float(v)


def save_cycles(conn: sqlite3.Connection, cycles: pd.DataFrame, start: datetime, end: datetime) -> None:
    """Replace the stored cycles that start in [start, end] with ``cycles``.

    A cycle running when the window opened replaces the stored row(s) that straddle ``start``
    instead of duplicating it, so re-running over overlapping windows is idempotent."""
    s, e = int(as_utc_ts(start).timestamp()), int(as_utc_ts(end).timestamp())
    rows = []
    for c in cycles.itertuples(index=False):
        st = int(pd.Timestamp(c.start).timestamp())
        if st > e:
            continue
        rows.append((
            st, _secs_or_none(c.end), c.mode, None if pd.isna(c.stage) else int(c.stage), int(bool(c.aux)),
            _num(c.indoor_start), _num(c.indoor_end), _num(c.setpoint),
            None if pd.isna(c.off_before_s) else int(round(c.off_before_s)), _num(c.out_temp),
            int(bool(c.complete)), int(bool(c.defrost_suspected)),
        ))
    with conn:
        conn.execute("DELETE FROM cycle WHERE start_ts BETWEEN ? AND ?", (s, e))
        if any(r[0] <= s for r in rows):
            # A cycle running when the window opened: an earlier window may have stored it with a
            # different start (missing, clipped or skewed status time), so drop whatever straddles s.
            conn.execute("DELETE FROM cycle WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)", (s, s))
        conn.executemany("DELETE FROM cycle WHERE start_ts = ?", [(r[0],) for r in rows if r[0] < s])
        conn.executemany(
            "INSERT INTO cycle(start_ts, end_ts, mode, stage, aux, indoor_start, indoor_end, setpoint, off_before_s,"
            " out_temp, complete, defrost_suspected) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )


RECENT = timedelta(days=2)


def refresh_recent_cycles(conn: sqlite3.Connection, now: datetime) -> None:
    """Bring the stored cycles of the last two days up to date, so pages do not wait for the nightly run."""
    if conn.execute("SELECT 1 FROM sample WHERE ts >= ? LIMIT 1", (int((as_utc_ts(now) - RECENT).timestamp()),)).fetchone():
        rebuild_cycles(conn, as_utc_ts(now) - RECENT, now)


def rebuild_cycles(conn: sqlite3.Connection, start: datetime, end: datetime) -> pd.DataFrame:
    """Build and save the cycles that start in [start, end]; the entry point the engine calls.

    Building and saving use different ranges. Cycles are built from a context that reaches back to the
    last real sample strictly before the stored cycle preceding the earliest stored cycle that straddles
    ``start`` (running then, or still open), so the straddler and its ``off_before_s`` come out exactly as
    from the beginning of the data. Only rows from the straddler's stored start (else ``start``) onward
    are replaced; earlier rows are never touched. Re-running over overlapping windows therefore neither
    duplicates a cycle nor loses what an earlier run knew. Returns the cycles saved."""
    s, e = as_utc_ts(start), as_utc_ts(end)
    row = conn.execute(
        "SELECT MIN(start_ts) FROM cycle WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)", (int(s.timestamp()),) * 2
    ).fetchone()
    keep_from = s if row is None or row[0] is None else pd.Timestamp(int(row[0]), unit="s", tz="UTC")
    context = keep_from
    if keep_from < s:
        before = conn.execute("SELECT MAX(start_ts) FROM cycle WHERE start_ts < ?", (int(keep_from.timestamp()),)).fetchone()
        if before is not None and before[0] is not None:
            context = pd.Timestamp(int(before[0]), unit="s", tz="UTC")
        prev = conn.execute("SELECT MAX(ts) FROM sample WHERE ts < ?", (int(context.timestamp()),)).fetchone()
        # a sample at the context start is loaded as is; with none before it, load from the very beginning
        context = pd.Timestamp(0, unit="s", tz="UTC") if prev is None or prev[0] is None else pd.Timestamp(int(prev[0]), unit="s", tz="UTC")
    samples = load_samples(conn, context, e)
    built = build_cycles(samples, load_gaps(conn, context, e), load_weather(conn, context, e, "1h"))
    cycles = built[built["start"] >= keep_from].reset_index(drop=True) if len(built) else built
    save_cycles(conn, cycles, keep_from, e)
    return cycles
