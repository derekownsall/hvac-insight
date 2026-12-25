"""DataFrame loaders and the grid/hourly frames every analysis starts from.

Conventions
-----------
* Every index is a tz-aware UTC ``DatetimeIndex`` named ``ts``. "Days" use the ``tz`` setting.
* ``state_on_grid`` rows are labelled at the START of their interval [H, H+1h). The weather store
  labels rows at the END of the interval they describe. ``hourly_frame`` therefore takes
  columns that are means/totals over the PRECEDING interval (radiation, wall_*, sun position,
  precipitation, snowfall, sunshine_s) from the weather row stored at H+1h, and instantaneous
  columns (temp, dew_point, rh, wind, gust, pressure, cloud, snow_depth) as the mean of the rows at
  H and H+1h (wind_dir: circular mean); NaN if either row is missing.
* Unknown is not idle: time inside a gap, before the first sample, or after the last time
  we heard from the thermostat (``known_until``: argument, else ``samples.attrs["known_until"]`` set
  by ``load_samples`` from the newest raw event, else the last sample) has no runtime. ``run_frac`` is NaN for any grid interval
  that is not fully known, and ``coverage`` says how much of it was.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac.analysis import house_temp
from hvac import config
from hvac.analysis.direction import effective_mode_name
from hvac.weather.store import LINEAR_COLUMNS

log = logging.getLogger(__name__)

_EPOCH = pd.Timestamp(0, unit="s", tz="UTC")
_ONE_S = pd.Timedelta(seconds=1)

FLOAT_COLUMNS = ["indoor_temp", "indoor_rh", "heat_sp", "cool_sp"]
INT_COLUMNS = ["mode", "equipment_status", "stage", "preset_id", "status_changed_ts"]
BOOL_COLUMNS = ["fan_running", "aux_power", "hold_active"]
SAMPLE_COLUMNS = [
    "indoor_temp", "indoor_rh", "mode", "heat_sp", "cool_sp", "equipment_status", "stage",
    "fan_running", "aux_power", "preset_id", "hold_active", "action_source", "status_changed_ts",
]
_STATE_COLUMNS = [
    "indoor_temp", "indoor_rh", "mode", "mode_name", "heat_sp", "cool_sp", "equipment_status",
    "stage", "fan_running", "aux_power", "preset_id", "hold_active",
]
HOURLY_STATE_COLUMNS = ["run_frac", "coverage", "indoor_temp", "indoor_rh", "heat_sp", "cool_sp", "mode_name", "preset_id", "aux_frac"]


# ---- small helpers --------------------------------------------------------------
def as_utc_ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def secs(index) -> np.ndarray:
    """Whole seconds since the epoch as float64 (independent of the index's time unit)."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return ((idx - _EPOCH) // _ONE_S).to_numpy(dtype="float64")


def _utc_index(seconds, name: str = "ts") -> pd.DatetimeIndex:
    arr = np.asarray(seconds, dtype="int64")
    return pd.DatetimeIndex(pd.to_datetime(arr, unit="s", utc=True), name=name)


def _utc_series(values) -> pd.Series:
    """UTC datetimes from seconds that may contain None (-> NaT)."""
    out = pd.to_datetime(pd.Series(values, dtype="float64"), unit="s", utc=True)
    return out


def _local_tz(conn: sqlite3.Connection) -> ZoneInfo:
    try:
        return ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    except Exception:
        log.warning("invalid tz setting %r; using America/New_York", config.get_setting(conn, "tz"))
        return ZoneInfo("America/New_York")


# ---- samples ---------------------------------------------------------------------
def samples_frame(ts: list[int], rows: list[tuple]) -> pd.DataFrame:
    data: dict[str, pd.Series | pd.api.extensions.ExtensionArray] = {}
    for k, name in enumerate(SAMPLE_COLUMNS):
        vals = [r[k] for r in rows]
        if name in FLOAT_COLUMNS:
            data[name] = pd.array(vals, dtype="Float64").astype("float64") if vals else pd.Series([], dtype="float64")
        elif name in INT_COLUMNS:
            data[name] = pd.array([None if v is None else int(v) for v in vals], dtype="Int64")
        elif name in BOOL_COLUMNS:
            data[name] = pd.array([None if v is None else bool(v) for v in vals], dtype="boolean")
        else:
            data[name] = pd.Series(vals, dtype="str" if vals else "object")
    frame = pd.DataFrame({k: np.asarray(v) if isinstance(v, pd.Series) and v.dtype == "float64" else v for k, v in data.items()})
    frame["mode_name"] = [effective_mode_name(None if pd.isna(m) else int(m), a)
                          for m, a in zip(frame["mode"], frame["action_source"])]
    frame.index = _utc_index(ts)
    return frame


def load_samples(conn: sqlite3.Connection, start: datetime, end: datetime) -> pd.DataFrame:
    """Samples in [start, end] on a UTC ``ts`` index, plus ``mode_name`` (in auto: "heat"/"cool" by what the equipment
    last did, see ``direction``).

    The last sample before ``start`` is included, re-stamped to ``start``, so the state at the
    start of the window is known (its ``status_changed_ts`` is unchanged).
    """
    s, e = int(as_utc_ts(start).timestamp()), int(as_utc_ts(end).timestamp())
    cols = ", ".join(SAMPLE_COLUMNS)
    rows = conn.execute(f"SELECT ts, {cols} FROM sample WHERE ts BETWEEN ? AND ? ORDER BY ts, rowid", (s, e)).fetchall()
    stamps = [r[0] for r in rows]
    values = [tuple(r)[1:] for r in rows]
    if not rows or rows[0][0] > s:
        prior = conn.execute(f"SELECT ts, {cols} FROM sample WHERE ts < ? ORDER BY ts DESC, rowid DESC LIMIT 1", (s,)).fetchone()
        if prior is not None:
            stamps.insert(0, s)
            values.insert(0, tuple(prior)[1:])
    frame = samples_frame(stamps, values)
    frame.attrs["known_until"] = last_heard(conn, as_utc_ts(end))
    return frame


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def last_heard(conn: sqlite3.Connection, until: pd.Timestamp | None = None) -> pd.Timestamp | None:
    """When the thermostat cloud last sent us anything (newest raw event); None if never.

    Samples are stored only when something changes, so this, not the last sample, says how
    far the recorded state is still current. Pass it as ``known_until``. A stamp later than both the clock and ``until``
    came from a wrong PC clock and is ignored."""
    now = _now()
    limit = int((now if until is None else max(until, now)).timestamp()) + 300
    row = conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?", (limit,)).fetchone()
    return None if row is None or row[0] is None else pd.Timestamp(int(row[0]), unit="s", tz="UTC")


# ---- gaps ------------------------------------------------------------------------
def load_gaps(conn: sqlite3.Connection, start: datetime, end: datetime) -> pd.DataFrame:
    """Gaps overlapping [start, end]: ``start``, ``end`` (NaT while ongoing), ``cause``."""
    s, e = int(as_utc_ts(start).timestamp()), int(as_utc_ts(end).timestamp())
    rows = conn.execute(
        "SELECT start_ts, end_ts, cause FROM gap WHERE start_ts <= ? AND (end_ts IS NULL OR end_ts >= ?) ORDER BY start_ts",
        (e, s),
    ).fetchall()
    return pd.DataFrame(
        {
            "start": _utc_series([r[0] for r in rows]),
            "end": _utc_series([r[1] for r in rows]),
            "cause": pd.Series([r[2] for r in rows], dtype="str" if rows else "object"),
        }
    )


def merged_gaps(gaps: pd.DataFrame | None, horizon: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Gap bounds in epoch seconds, sorted and merged; an open end runs to ``horizon``."""
    if gaps is None or len(gaps) == 0:
        return np.empty(0), np.empty(0)
    gs = secs(pd.DatetimeIndex(gaps["start"]))
    ends = pd.DatetimeIndex(gaps["end"])
    ge = np.where(ends.isna(), horizon, secs(ends.fillna(_EPOCH)))
    order = np.argsort(gs, kind="stable")
    gs, ge = gs[order], ge[order]
    out_s, out_e = [gs[0]], [ge[0]]
    for a, b in zip(gs[1:], ge[1:]):
        if a <= out_e[-1]:
            out_e[-1] = max(out_e[-1], b)
        else:
            out_s.append(a)
            out_e.append(b)
    return np.array(out_s), np.array(out_e)


def _inside(x: np.ndarray, gs: np.ndarray, ge: np.ndarray) -> np.ndarray:
    """True where gs < x < ge for some merged gap."""
    if len(gs) == 0:
        return np.zeros(len(x), dtype=bool)
    j = np.searchsorted(gs, x, side="left") - 1  # last gap starting strictly before x
    ok = j >= 0
    return ok & (x < ge[np.where(ok, j, 0)])


def gap_mask(index: pd.DatetimeIndex, gaps: pd.DataFrame | None) -> np.ndarray:
    """True where a timestamp lies inside a gap (after its last event, before the next)."""
    gs, ge = merged_gaps(gaps)
    return _inside(secs(index), gs, ge)


# ---- state on a grid ---------------------------------------------------------------
def state_on_grid(
    samples: pd.DataFrame,
    freq: str,
    start: datetime,
    end: datetime,
    gaps: pd.DataFrame | None = None,
    known_until: datetime | None = None,
) -> pd.DataFrame:
    """Thermostat state on a regular grid; intervals are [t, t+freq) labelled at ``t``.

    Columns: forward-filled state at ``t`` (NaN/"unknown" where not known), ``run_frac`` (fraction
    of the interval with equipment_status == 1, from exact transition times: when the status
    changed, ``status_changed_ts`` is used if it lies between the previous sample and this one),
    ``coverage`` (fraction of the interval whose state is known) and ``temp_steps`` (list of
    ``(ts, from, to)`` indoor temperature changes in the interval).

    Known time excludes gaps, anything before the first sample, and anything after
    ``known_until`` (default: ``samples.attrs["known_until"]``, else the last sample). ``run_frac`` is NaN unless the whole
    interval is known: an interval touching a gap is neither runtime nor idle.
    """
    step = pd.Timedelta(freq)
    step_s = step / _ONE_S
    if known_until is None:
        known_until = samples.attrs.get("known_until")
    grid = pd.date_range(as_utc_ts(start).floor(step), as_utc_ts(end), freq=step, inclusive="left", name="ts")
    n = len(grid)
    edges = np.append(secs(grid), (secs(grid)[-1] + step_s) if n else 0.0)[: n + 1]
    out = pd.DataFrame(index=grid)

    if len(samples) == 0 or n == 0:
        state = samples[_STATE_COLUMNS].reindex(grid) if len(samples) == 0 else samples[_STATE_COLUMNS].iloc[:0].reindex(grid)
        state["mode_name"] = "unknown"
        out = state
        out["run_frac"] = np.nan
        out["aux_frac"] = np.nan
        out["coverage"] = 0.0
        out["temp_steps"] = pd.Series([[] for _ in range(n)], index=grid, dtype="object")
        return out

    samples = samples.sort_index(kind="stable")
    t = secs(samples.index)
    status = samples["equipment_status"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    sct = samples["status_changed_ts"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    if "aux_power" in samples.columns:
        aux_arr = samples["aux_power"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    else:
        aux_arr = np.zeros(len(samples), dtype=bool)

    # Exact transition times: a status change took effect at status_changed_ts, if that is
    # consistent with the sample times around it.
    tau = t.copy()
    if len(t) > 1:
        changed = (status[1:] != status[:-1]) & ~np.isnan(sct[1:])
        clipped = np.clip(sct[1:], t[:-1], t[1:])
        tau[1:] = np.where(changed, clipped, t[1:])

    last_sample = t[-1]
    ku = last_sample if known_until is None else max(float(secs(pd.DatetimeIndex([as_utc_ts(known_until)]))[0]), last_sample)
    gs, ge = merged_gaps(gaps, horizon=ku)
    ge = np.maximum(ge, gs)

    # Elementary segments between every breakpoint; indicators are constant on each.
    bp = np.unique(np.concatenate([tau, t, [ku], gs, ge, [tau[0]]]))
    bp = bp[np.isfinite(bp)]
    mid = (bp[:-1] + bp[1:]) / 2
    pos = np.searchsorted(tau, mid, side="right") - 1
    seg_status = np.where(pos >= 0, status[np.clip(pos, 0, None)], np.nan)
    seg_aux = np.where(pos >= 0, aux_arr[np.clip(pos, 0, None)], False)
    known = (pos >= 0) & (mid < ku) & ~_inside(mid, gs, ge) & ~np.isnan(seg_status)
    length = np.diff(bp)
    cum_known = np.concatenate([[0.0], np.cumsum(np.where(known, length, 0.0))])
    cum_on = np.concatenate([[0.0], np.cumsum(np.where(known & (seg_status == 1), length, 0.0))])
    cum_aux = np.concatenate([[0.0], np.cumsum(np.where(known & (seg_status == 1) & seg_aux, length, 0.0))])
    known_s = np.diff(np.interp(edges, bp, cum_known))
    on_s = np.diff(np.interp(edges, bp, cum_on))
    aux_s = np.diff(np.interp(edges, bp, cum_aux))
    coverage = known_s / step_s
    full = coverage >= 1 - 1e-9

    # State at each grid point (as of the last sample at or before it).
    g = edges[:-1]
    spos = np.searchsorted(t, g, side="right") - 1
    point_known = (spos >= 0) & (g < ku) & ~_inside(g, gs, ge)
    state = samples[_STATE_COLUMNS].iloc[np.clip(spos, 0, None)].copy()
    state.index = grid
    unknown = pd.Series(~point_known, index=grid)
    for col in _STATE_COLUMNS:
        state[col] = state[col].mask(unknown, "unknown") if col == "mode_name" else state[col].mask(unknown)
    out = state
    out["run_frac"] = np.where(full, on_s / step_s, np.nan)
    out["aux_frac"] = np.where(full, aux_s / step_s, np.nan)
    out["coverage"] = coverage

    # Indoor temperature steps across consecutive finite readings (skipping jumps that span a gap).
    temp = samples["indoor_temp"].to_numpy(dtype="float64")
    steps: list[list] = [[] for _ in range(n)]
    fin = np.nonzero(np.isfinite(temp))[0]
    if len(fin) > 1:
        chg = np.nonzero(temp[fin[1:]] != temp[fin[:-1]])[0]
        for k in chg:
            i_prev, i = int(fin[k]), int(fin[k + 1])
            if len(gs):
                j = np.searchsorted(gs, t[i], side="left") - 1
                if j >= 0 and ge[j] > t[i_prev]:
                    continue
            b = int((t[i] - edges[0]) // step_s)
            if 0 <= b < n:
                steps[b].append((pd.Timestamp(int(t[i]), unit="s", tz="UTC"), float(temp[i_prev]), float(temp[i])))
    out["temp_steps"] = pd.Series(steps, index=grid, dtype="object")
    return out


def hourly_frame(
    samples: pd.DataFrame,
    weather_1h: pd.DataFrame,
    start: datetime,
    end: datetime,
    gaps: pd.DataFrame | None = None,
    known_until: datetime | None = None,
) -> pd.DataFrame:
    """The standard input for hourly analyses: ``state_on_grid(..., "1h")`` joined with weather
    aligned to the same [H, H+1h) interval (see the module note).

    Columns ``run_frac, coverage, indoor_temp, indoor_rh, heat_sp, cool_sp, mode_name, preset_id``
    then every weather column (NaN where the store has no row). See the module note on labels."""
    grid = state_on_grid(samples, "1h", start, end, gaps=gaps, known_until=known_until)
    frame = grid[HOURLY_STATE_COLUMNS].copy()
    frame.index = frame.index.as_unit("ns")
    wx = weather_1h.copy()
    wx.index = pd.DatetimeIndex(wx.index).as_unit("ns")
    hour = pd.Timedelta(hours=1)
    here = wx.reindex(frame.index)  # rows stored at H
    ahead = wx.reindex(frame.index + hour)  # rows stored at H+1h describe [H, H+1h)
    ahead.index = frame.index
    mean_cols = [c for c in LINEAR_COLUMNS if c in wx.columns]
    out = ahead.copy()
    for col in mean_cols:
        out[col] = (here[col] + ahead[col]) / 2
    if "wind_dir" in wx.columns:
        rad_a, rad_b = np.deg2rad(here["wind_dir"]), np.deg2rad(ahead["wind_dir"])
        mean_dir = np.rad2deg(np.arctan2(np.sin(rad_a) + np.sin(rad_b), np.cos(rad_a) + np.cos(rad_b))) % 360
        out["wind_dir"] = mean_dir.where(here["wind_dir"].notna() & ahead["wind_dir"].notna())
    frame = frame.join(out)
    frame.index.name = "ts"
    return frame


# ---- local days ----------------------------------------------------------------------
def local_day_bounds(day: date | pd.Timestamp, tz: str | ZoneInfo) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC instants of the real local midnights that start and end a local calendar day."""
    d = pd.Timestamp(day).tz_localize(None).normalize()
    a = d.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
    b = (d + pd.Timedelta(days=1)).tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
    return a.tz_convert("UTC"), b.tz_convert("UTC")


def local_day_hours(day: date | pd.Timestamp, tz: str | ZoneInfo) -> float:
    """Real length of a local calendar day in hours (23 on spring-forward, 25 on fall-back)."""
    a, b = local_day_bounds(day, tz)
    return float((b - a) / pd.Timedelta(hours=1))


def daily_summary(frame: pd.DataFrame, tz: str, freq: str = "1h") -> pd.DataFrame:
    """Per local day: ``run_min`` (runtime over fully known intervals), ``known_h``, ``day_h``
    (the day's real length) and ``coverage_pct`` (= known_h / day_h). ``frame`` needs ``run_frac``
    on a regular grid of ``freq``; intervals with NaN ``run_frac`` count as unknown, not idle."""
    step = pd.Timedelta(freq)
    local = pd.DatetimeIndex(frame.index).tz_convert(tz).tz_localize(None).normalize()
    known = frame["run_frac"].notna()
    work = pd.DataFrame(
        {
            "run_min": (frame["run_frac"].fillna(0.0) * (step / pd.Timedelta(minutes=1))).to_numpy(),
            "known_h": known.to_numpy() * (step / pd.Timedelta(hours=1)),
        },
        index=local,
    )
    out = work.groupby(level=0).sum()
    out.index.name = "date"
    out["day_h"] = [local_day_hours(d, tz) for d in out.index]
    out["coverage_pct"] = out["known_h"] / out["day_h"] * 100
    return out


# ---- other tables --------------------------------------------------------------------
def _bool(s: pd.Series) -> pd.Series:
    return s.fillna(0).astype(bool)


def load_cycles(conn: sqlite3.Connection, start: datetime, end: datetime) -> pd.DataFrame:
    """Cycles overlapping [start, end] with ``start``/``end`` as UTC datetimes.

    A cycle that spans a gap (or has no end yet) is returned with ``complete=False`` and
    ``spans_gap`` set, so it never counts as runtime."""
    s, e = int(as_utc_ts(start).timestamp()), int(as_utc_ts(end).timestamp())
    rows = conn.execute(
        "SELECT id, start_ts, end_ts, mode, stage, aux, indoor_start, indoor_end, setpoint, off_before_s, out_temp,"
        " complete, defrost_suspected FROM cycle WHERE start_ts <= ? AND (end_ts IS NULL OR end_ts >= ?) ORDER BY start_ts",
        (e, s),
    ).fetchall()
    cols = ["id", "start_ts", "end_ts", "mode", "stage", "aux", "indoor_start", "indoor_end", "setpoint",
            "off_before_s", "out_temp", "complete", "defrost_suspected"]
    df = pd.DataFrame([tuple(r) for r in rows], columns=cols)
    df["start"] = _utc_series(df.pop("start_ts"))
    df["end"] = _utc_series(df.pop("end_ts"))
    for c in ("aux", "complete", "defrost_suspected"):
        df[c] = _bool(df[c])
    for c in ("indoor_start", "indoor_end", "setpoint", "out_temp", "off_before_s"):
        df[c] = df[c].astype("float64")
    df["stage"] = df["stage"].astype("Int64")
    gaps = load_gaps(conn, as_utc_ts(start) - pd.Timedelta(days=1), as_utc_ts(end) + pd.Timedelta(days=1))
    gs, ge = merged_gaps(gaps)
    cs = secs(pd.DatetimeIndex(df["start"])) if len(df) else np.empty(0)
    ce = np.where(df["end"].isna(), np.inf, secs(pd.DatetimeIndex(df["end"]).fillna(_EPOCH))) if len(df) else np.empty(0)
    spans = np.zeros(len(df), dtype=bool)
    if len(gs) and len(df):
        j = np.searchsorted(gs, ce, side="left") - 1  # last gap starting before the cycle ends
        spans = (j >= 0) & (ge[np.clip(j, 0, None)] > cs)
    df["spans_gap"] = spans
    df["complete"] = df["complete"] & ~df["spans_gap"] & df["end"].notna()
    return df[["id", "start", "end", "mode", "stage", "aux", "indoor_start", "indoor_end", "setpoint",
               "off_before_s", "out_temp", "complete", "defrost_suspected", "spans_gap"]]


def _local_dates(conn: sqlite3.Connection, start: datetime, end: datetime) -> tuple[str, str]:
    tz = _local_tz(conn)
    return as_utc_ts(start).tz_convert(tz).date().isoformat(), as_utc_ts(end).tz_convert(tz).date().isoformat()


def load_days(conn: sqlite3.Connection, start: datetime, end: datetime, thermometers: bool = True) -> pd.DataFrame:
    """Day rows between the local dates of start and end, ``data_json`` expanded into columns.
    Indexed by naive local date."""
    d0, _ = _local_dates(conn, start, end)
    # the window ends before ``end``: a window that ends at local midnight does not include the day that starts there
    d1 = (as_utc_ts(end) - _ONE_S).tz_convert(_local_tz(conn)).date().isoformat()
    rows = conn.execute(
        "SELECT date, data_json, coverage_pct, excluded_reason FROM day WHERE date BETWEEN ? AND ? ORDER BY date", (d0, d1)
    ).fetchall()
    records = []
    for r in rows:
        try:
            data = json.loads(r["data_json"]) if r["data_json"] else {}
        except ValueError:
            log.warning("day %s has invalid data_json; ignoring it", r["date"])
            data = {}
        rec = dict(data) if isinstance(data, dict) else {}
        rec["coverage_pct"] = r["coverage_pct"]
        rec["excluded_reason"] = r["excluded_reason"]
        records.append(rec)
    df = pd.DataFrame(records, columns=None if records else ["coverage_pct", "excluded_reason"])
    df.index = pd.DatetimeIndex(pd.to_datetime([r["date"] for r in rows]), name="date")
    _skip_backup_furnace(conn, df)
    return house_temp.apply(conn, df, str(_local_tz(conn))) if thermometers else df   # optional thermometers


def _skip_backup_furnace(conn: sqlite3.Connection, days: pd.DataFrame) -> None:
    """A furnace running as backup makes the heat pump run less, so those days cannot measure the house."""
    row = conn.execute("SELECT value FROM setting WHERE key = 'backup_heat'").fetchone()
    if row is None or row[0] != "furnace" or days.empty:
        return
    tz = _local_tz(conn)
    used = set()
    for start_ts, end_ts in conn.execute("SELECT start_ts, end_ts FROM cycle WHERE aux = 1"):
        a = pd.Timestamp(start_ts, unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
        b_ts = start_ts if end_ts is None else max(start_ts, end_ts - 1)
        b = pd.Timestamp(b_ts, unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
        for d in pd.date_range(a, b, freq="D"):
            used.add(d)
    hit = days.index.isin(list(used)) & days["excluded_reason"].isna().to_numpy()
    days.loc[hit, "excluded_reason"] = "backup furnace"


def load_tags(conn: sqlite3.Connection, start: datetime, end: datetime, include_suggested: bool = False) -> pd.DataFrame:
    """Day tags between the local dates of start and end: accepted ones, or also suggested."""
    d0, d1 = _local_dates(conn, start, end)
    where = "(accepted = 1 OR (suggested = 1 AND accepted IS NULL))" if include_suggested else "accepted = 1"
    rows = conn.execute(
        f"SELECT date, tag, note, suggested, accepted FROM day_tag WHERE date BETWEEN ? AND ? AND {where} ORDER BY date, tag",
        (d0, d1),
    ).fetchall()
    df = pd.DataFrame([tuple(r) for r in rows], columns=["date", "tag", "note", "suggested", "accepted"])
    df["date"] = pd.to_datetime(df["date"])
    df["suggested"] = _bool(df["suggested"])
    df["accepted"] = _bool(df["accepted"])
    return df


def load_log(conn: sqlite3.Connection) -> pd.DataFrame:
    """Every log entry: ``id, date, category, title, details, auto``."""
    rows = conn.execute("SELECT id, date, category, title, details, auto FROM log_entry ORDER BY date, id").fetchall()
    df = pd.DataFrame([tuple(r) for r in rows], columns=["id", "date", "category", "title", "details", "auto"])
    df["date"] = pd.to_datetime(df["date"])
    df["auto"] = _bool(df["auto"])
    return df


# Spec 6.11: only these thermostat settings change the house or the sensor, so only they start a new baseline and
# exclude their day. Preset and setpoint edits are comfort changes (the models take the setpoint as an input);
# the collector still records them in ``config_change`` and the log.
BASELINE_FIELDS = ("equipmentSettings", "thresholdSettings", "tempCalibrationOffset", "humCalibrationOffset")


def load_config_changes(conn: sqlite3.Connection, start: datetime, end: datetime, baseline_only: bool = False) -> pd.DataFrame:
    """Thermostat configuration changes in [start, end]: ``ts, field, old, new``. ``baseline_only`` keeps
    just the ``BASELINE_FIELDS`` (the ones that start a new baseline)."""
    s, e = int(as_utc_ts(start).timestamp()), int(as_utc_ts(end).timestamp())
    where = f" AND field IN ({','.join('?' * len(BASELINE_FIELDS))})" if baseline_only else ""
    rows = conn.execute(
        f"SELECT ts, field, old, new FROM config_change WHERE ts BETWEEN ? AND ?{where} ORDER BY ts, id",
        (s, e, *(BASELINE_FIELDS if baseline_only else ())),
    ).fetchall()
    df = pd.DataFrame([tuple(r) for r in rows], columns=["ts", "field", "old", "new"])
    df["ts"] = _utc_series(df["ts"])
    return df
