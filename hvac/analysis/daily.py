"""One summary row per local day (spec 6.2): runtime, cycles, weather, sun, coverage, exclusions.

Days run from real local midnight to real local midnight (``frames.local_day_bounds``), so they are
23 h / 25 h long on DST changes and coverage is measured against that real length. Time inside a
gap, before the first sample, or after ``known_until`` is unknown: it counts neither as runtime nor
as idle, and lowers ``coverage_pct``.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd

from hvac.analysis.cycles import known_until_secs
from hvac.analysis.frames import BASELINE_FIELDS, _local_tz, hourly_frame, local_day_bounds, merged_gaps, secs
from hvac.analysis.humidity import moisture_gkg

COVERAGE_MIN_PCT = 95.0
SHORT_CYCLE_MIN = 5.0
HEATING_OUTDOOR_MAX_F = 60.0
MIN_WEATHER_HOURS = 20
MINUTES_PER_DAY = 1440.0

DAY_COLUMNS = [
    "runtime_heat_min", "runtime_cool_min", "runtime_heat_norm_min", "runtime_cool_norm_min",
    "duty_heat", "duty_cool", "cycles", "cycles_short", "mean_cycle_min",
    "indoor_mean", "setpoint_mean", "out_mean", "out_min", "out_max", "out_weather_hours",
    "dT", "wind_mean", "sun_kwh",
    "wall_n_kwh", "wall_e_kwh", "wall_s_kwh", "wall_w_kwh", "sunshine_h", "snow_depth_mean",
    "indoor_rh_mean", "coverage_pct", "season", "excluded_reason", "out_w", "runtime_aux_min",
]


def _empty() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="object" if c in ("season", "excluded_reason") else "float64") for c in DAY_COLUMNS})
    df.index = pd.DatetimeIndex([], name="date")
    return df


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name] if name in frame.columns else pd.Series(np.nan, index=frame.index, dtype="float64")


def _gap_before(x: np.ndarray, gs: np.ndarray, ge: np.ndarray) -> np.ndarray:
    """Total merged-gap time before each instant x."""
    if len(gs) == 0:
        return np.zeros(len(x))
    return np.clip(x[:, None] - gs[None, :], 0, (ge - gs)[None, :]).sum(axis=1)


def _known_seconds(a: np.ndarray, b: np.ndarray, first: float, ku: float, gs: np.ndarray, ge: np.ndarray) -> np.ndarray:
    """Seconds of [a, b) that are known: after the first sample, before ``known_until``, outside gaps."""
    lo, hi = np.clip(a, first, ku), np.clip(b, first, ku)
    return (hi - lo) - (_gap_before(hi, gs, ge) - _gap_before(lo, gs, ge))


def _local_dates(index, tz: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).tz_convert(tz).tz_localize(None).normalize()


def build_days(
    samples: pd.DataFrame,
    cycles: pd.DataFrame,
    gaps: pd.DataFrame | None,
    weather_1h: pd.DataFrame,
    tags: pd.DataFrame,
    config_changes: pd.DataFrame,
    tz: str,
) -> pd.DataFrame:
    """Daily summaries indexed by naive local ``date``, from the first sample's day to the day of
    ``known_until`` (``samples.attrs``, else the last sample). See the module note for coverage.

    ``cycles`` is ``build_cycles``/``load_cycles`` output: runtime is the known part of every cycle
    (gap time removed, an open cycle counted up to ``known_until``) attributed to the days it overlaps;
    ``cycles``/``cycles_short``/``mean_cycle_min`` count only complete cycles, by the day they started.
    ``tags`` rows with an ``accepted`` column count only when accepted. Hourly means come from the
    standard hourly frame, so they average over the hours whose values are known."""
    if len(samples) == 0:
        return _empty()
    ku = known_until_secs(samples)
    first = float(secs(samples.index)[0])
    dates = pd.date_range(
        _local_dates([pd.Timestamp(first, unit="s", tz="UTC")], tz)[0],
        _local_dates([pd.Timestamp(ku - 1 if ku > first else first, unit="s", tz="UTC")], tz)[0],
        freq="D",
        name="date",
    )
    bounds = [local_day_bounds(d, tz) for d in dates]
    a = np.array([x.timestamp() for x, _ in bounds])
    b = np.array([y.timestamp() for _, y in bounds])
    gs, ge = merged_gaps(gaps, horizon=ku)

    known_s = _known_seconds(a, b, first, ku, gs, ge)
    out = pd.DataFrame(index=dates)
    out["coverage_pct"] = known_s / (b - a) * 100

    # runtime: the known part of every cycle, per day and mode
    # a cycle's runtime before the first sample is not known (coverage treats it as unknown too)
    cs = np.maximum(secs(pd.DatetimeIndex(cycles["start"])), first) if len(cycles) else np.empty(0)
    ce = np.where(cycles["end"].isna(), ku, secs(pd.DatetimeIndex(cycles["end"]).fillna(pd.Timestamp(0, unit="s", tz="UTC")))) if len(cycles) else np.empty(0)
    for mode, name in (("heat", "runtime_heat_min"), ("cool", "runtime_cool_min")):
        sel = (cycles["mode"] == mode).to_numpy() if len(cycles) else np.zeros(0, dtype=bool)
        mins = np.zeros(len(dates))
        order = np.argsort(cs[sel], kind="stable")
        c_start, c_end = cs[sel][order], ce[sel][order]
        c_reach = np.maximum.accumulate(c_end) if len(c_end) else c_end  # nothing before i0 reaches into the day
        for k in range(len(dates)):
            # only the cycles and gaps that touch this day: O(log n) to find them, so the whole loop is near-linear
            i0, i1 = np.searchsorted(c_reach, a[k], side="right"), np.searchsorted(c_start, b[k], side="left")
            if i1 <= i0:
                continue
            lo, hi = np.maximum(c_start[i0:i1], a[k]), np.minimum(c_end[i0:i1], b[k])
            hi = np.maximum(hi, lo)
            g0, g1 = np.searchsorted(ge, a[k], side="right"), np.searchsorted(gs, b[k], side="left")
            mins[k] = ((hi - lo) - (_gap_before(hi, gs[g0:g1], ge[g0:g1]) - _gap_before(lo, gs[g0:g1], ge[g0:g1]))).sum() / 60
        out[name] = mins
    out["duty_heat"] = np.where(known_s > 0, out["runtime_heat_min"] / np.where(known_s > 0, known_s / 60, 1), np.nan)
    out["duty_cool"] = np.where(known_s > 0, out["runtime_cool_min"] / np.where(known_s > 0, known_s / 60, 1), np.nan)
    full_cov = out["coverage_pct"] >= COVERAGE_MIN_PCT
    out["runtime_heat_norm_min"] = np.where(full_cov & out["duty_heat"].notna(), out["duty_heat"] * MINUTES_PER_DAY, np.nan)
    out["runtime_cool_norm_min"] = np.where(full_cov & out["duty_cool"].notna(), out["duty_cool"] * MINUTES_PER_DAY, np.nan)

    # complete cycles by local start day
    if len(cycles):
        done = cycles[cycles["complete"].astype(bool)]
        d = _local_dates(done["start"], tz)
        dur = (pd.DatetimeIndex(done["end"]) - pd.DatetimeIndex(done["start"])) / pd.Timedelta(minutes=1)
        per = pd.DataFrame({"dur": np.asarray(dur, dtype="float64")}, index=d).groupby(level=0)["dur"]
        out["cycles"] = per.size().reindex(dates).fillna(0).astype(int)
        out["cycles_short"] = per.apply(lambda x: int((x < SHORT_CYCLE_MIN).sum())).reindex(dates).fillna(0).astype(int)
        out["mean_cycle_min"] = per.mean().reindex(dates)
    else:
        out["cycles"], out["cycles_short"], out["mean_cycle_min"] = 0, 0, np.nan

    # hourly means and sums, bucketed by local date
    h = hourly_frame(samples, weather_1h, bounds[0][0], bounds[-1][1], gaps=gaps, known_until=pd.Timestamp(ku, unit="s", tz="UTC"))
    h_dates = _local_dates(h.index, tz)

    def agg(col, how, scale=1.0):
        s = _col(h, col).groupby(h_dates)
        return (getattr(s, how)(min_count=1) if how == "sum" else getattr(s, how)()).reindex(dates) * scale

    out["indoor_mean"] = agg("indoor_temp", "mean")
    out["indoor_rh_mean"] = agg("indoor_rh", "mean")
    heat_sp, cool_sp = agg("heat_sp", "mean"), agg("cool_sp", "mean")
    out["out_mean"], out["out_min"], out["out_max"] = agg("temp", "mean"), agg("temp", "min"), agg("temp", "max")
    wx_count = _col(h, "temp").groupby(h_dates).count().reindex(dates).fillna(0).astype("float64")
    out["out_weather_hours"] = wx_count
    # Require at least MIN_WEATHER_HOURS hourly readings for a reliable daily mean outdoor temperature
    out["out_mean"] = out["out_mean"].where(wx_count >= MIN_WEATHER_HOURS, np.nan)
    raw_temp = _col(weather_1h, "temp").dropna() if len(weather_1h) else pd.Series(dtype="float64")
    if len(raw_temp):  # the day's extremes come from the stored readings, not from the two-reading hourly averages
        by_day = raw_temp.groupby(_local_dates(raw_temp.index, tz))
        out["out_min"] = by_day.min().reindex(dates).fillna(out["out_min"])
        out["out_max"] = by_day.max().reindex(dates).fillna(out["out_max"])
    out["wind_mean"] = agg("wind", "mean")
    # outdoor moisture, g of water per kg of dry air: the mean over the hours with temperature and humidity
    moisture = moisture_gkg(_col(h, "temp"), _col(h, "rh"), _col(h, "pressure"))
    out["out_w"] = pd.Series(moisture, index=h.index, dtype="float64").groupby(h_dates).mean().reindex(dates)
    out["sun_kwh"] = agg("ghi", "sum", 1 / 1000)
    for w in "nesw":
        out[f"wall_{w}_kwh"] = agg(f"wall_{w}", "sum", 1 / 1000)
    out["sunshine_h"] = agg("sunshine_s", "sum", 1 / 3600)
    out["snow_depth_mean"] = agg("snow_depth", "mean")
    # Integrate exact auxiliary heat minutes across known intervals of each local day
    if "aux_power" in samples.columns and len(samples):
        s_sorted = samples.sort_index(kind="stable")
        st_t = secs(s_sorted.index)
        st_eq = s_sorted["equipment_status"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
        st_sct = s_sorted["status_changed_ts"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
        st_aux = s_sorted["aux_power"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        tau = st_t.copy()
        if len(st_t) > 1:
            chg = (st_eq[1:] != st_eq[:-1]) & ~np.isnan(st_sct[1:])
            tau[1:] = np.where(chg, np.clip(st_sct[1:], st_t[:-1], st_t[1:]), st_t[1:])
        bp = np.unique(np.concatenate([tau, st_t, a, b, [first, ku], gs, ge]))
        bp = bp[np.isfinite(bp)]
        if len(bp) > 1:
            mid = (bp[:-1] + bp[1:]) / 2
            p_eq = np.searchsorted(tau, mid, side="right") - 1
            seg_eq = np.where(p_eq >= 0, st_eq[np.clip(p_eq, 0, None)], np.nan)
            seg_aux = np.where(p_eq >= 0, st_aux[np.clip(p_eq, 0, None)], False)
            seg_known = (mid >= first) & (mid < ku) & (p_eq >= 0) & ~np.isnan(seg_eq)
            if len(gs):
                j_gap = np.searchsorted(gs, mid, side="left") - 1
                in_gap = (j_gap >= 0) & (mid < ge[np.where(j_gap >= 0, j_gap, 0)])
                seg_known &= ~in_gap
            cum_aux = np.concatenate([[0.0], np.cumsum(np.where(seg_known & (seg_eq == 1) & seg_aux, np.diff(bp), 0.0))])
            out["runtime_aux_min"] = (np.interp(b, bp, cum_aux) - np.interp(a, bp, cum_aux)) / 60.0
        else:
            out["runtime_aux_min"] = 0.0
    else:
        out["runtime_aux_min"] = agg("aux_frac", "sum", 60.0).fillna(0.0)

    # H5: classify heating/cooling by thermostat mode and absence of opposite runtime, not by runtime > 0.
    # Mode-off days are marked season="off" and excluded from baseline fits.
    if "mode_name" in h.columns and len(h):
        mode_s = h["mode_name"].astype("object")
        mode_by_day = mode_s.groupby(h_dates)
        frac_heat = mode_by_day.apply(lambda x: float((x == "heat").mean()) if len(x) else 0.0).reindex(dates).fillna(0.0)
        frac_cool = mode_by_day.apply(lambda x: float((x == "cool").mean()) if len(x) else 0.0).reindex(dates).fillna(0.0)
        frac_off = mode_by_day.apply(lambda x: float((x == "off").mean()) if len(x) else 0.0).reindex(dates).fillna(0.0)
        frac_auto = mode_by_day.apply(lambda x: float((x == "auto").mean()) if len(x) else 0.0).reindex(dates).fillna(0.0)
    else:
        frac_heat = pd.Series(0.0, index=dates)
        frac_cool = pd.Series(0.0, index=dates)
        frac_off = pd.Series(0.0, index=dates)
        frac_auto = pd.Series(0.0, index=dates)

    no_cool = out["runtime_cool_min"] == 0
    no_heat = out["runtime_heat_min"] == 0
    is_off = (frac_off > 0.5) & no_heat & no_cool
    heating_mode = ((frac_heat > 0.5) | ((frac_auto > 0.5) & (out["out_mean"] < HEATING_OUTDOOR_MAX_F))) & no_cool
    cooling_mode = ((frac_cool > 0.5) | ((frac_auto > 0.5) & (out["out_mean"] >= HEATING_OUTDOOR_MAX_F))) & no_heat
    fallback_heat = (out["runtime_heat_min"] > out["runtime_cool_min"]) | (
        no_heat & no_cool & (out["out_mean"] < HEATING_OUTDOOR_MAX_F)
    )
    is_unknown = (~is_off) & (~heating_mode) & (~cooling_mode) & no_heat & no_cool & out["out_mean"].isna()
    heating = np.where(heating_mode, True, np.where(cooling_mode, False, fallback_heat))
    out["season"] = np.where(is_off, "off", np.where(is_unknown, "unknown", np.where(heating, "heating", "cooling")))
    out["setpoint_mean"] = np.where(is_unknown, np.nan, np.where(heating, heat_sp, cool_sp))
    out["dT"] = np.where(is_unknown, np.nan, np.where(heating, out["indoor_mean"] - out["out_mean"], out["out_mean"] - out["indoor_mean"]))

    # exclusions (see ``exclusion_reason``): coverage, then an accepted tag, then a configuration change that day,
    # then a mode-off day (kept out of baseline fits)
    config_days = set(_local_dates(config_changes["ts"], tz)) if len(config_changes) else set()
    tag_of: dict[pd.Timestamp, str] = {}
    if len(tags):
        t = tags[tags["accepted"].fillna(False).astype(bool)] if "accepted" in tags.columns else tags
        t = t.assign(date=pd.to_datetime(t["date"])).sort_values(["date", "tag"]).drop_duplicates("date")
        tag_of = dict(zip(t["date"], t["tag"]))
    reason = {
        d: (exclusion_reason(c, tag_of.get(d), d in config_days) or ("mode_off" if off else None))
        for d, c, off in zip(dates, out["coverage_pct"], is_off)
    }
    out["excluded_reason"] = pd.Series([reason.get(d) for d in dates], index=dates, dtype="object")
    return out[DAY_COLUMNS]


def exclusion_reason(coverage_pct: float | None, tag: str | None, config_changed: bool) -> str | None:
    """Why a day is left out of baselines and comparisons: too little data ("coverage"), else an accepted tag
    ("tag:<name>", the first by name), else a configuration change that day ("config"); None = the day counts."""
    if coverage_pct is not None and coverage_pct < COVERAGE_MIN_PCT:
        return "coverage"
    if tag:
        return f"tag:{tag}"
    return "config" if config_changed else None


def refresh_exclusion(conn: sqlite3.Connection, date: str) -> bool:
    """Recompute ``excluded_reason`` of one stored day from its accepted tags and configuration changes, with the
    same rule as ``build_days``. Used when a tag is added, accepted, dismissed or deleted, so the change counts
    at once (``build_days`` only rebuilds recent days). False if there is no such day yet."""
    row = conn.execute("SELECT coverage_pct, data_json FROM day WHERE date = ?", (date,)).fetchone()
    if row is None:
        return False
    is_off = False
    if row["data_json"]:
        try:
            is_off = json.loads(row["data_json"]).get("season") == "off"
        except ValueError:
            pass
    tag = conn.execute("SELECT tag FROM day_tag WHERE date = ? AND accepted = 1 ORDER BY tag LIMIT 1", (date,)).fetchone()
    a, b = local_day_bounds(pd.Timestamp(date).date(), _local_tz(conn))
    marks = ",".join("?" * len(BASELINE_FIELDS))
    changed = conn.execute(
        f"SELECT 1 FROM config_change WHERE ts >= ? AND ts < ? AND field IN ({marks}) LIMIT 1",
        (int(a.timestamp()), int(b.timestamp()), *BASELINE_FIELDS),
    ).fetchone()
    reason = exclusion_reason(row["coverage_pct"], tag["tag"] if tag else None, changed is not None) or (
        "mode_off" if is_off else None
    )
    with conn:
        conn.execute("UPDATE day SET excluded_reason = ? WHERE date = ?", (reason, date))
    return True


def _py(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
        return None if isinstance(v, float) and np.isnan(v) else v
    return v


def save_days(conn: sqlite3.Connection, days: pd.DataFrame) -> None:
    """Insert or replace one ``day`` row per date (same date -> same row, so re-running is idempotent).
    Everything except ``coverage_pct`` and ``excluded_reason`` goes into ``data_json``; NaN is stored as null."""
    rows = []
    for date, rec in days.iterrows():
        data = {k: _py(v) for k, v in rec.items() if k not in ("coverage_pct", "excluded_reason")}
        rows.append((pd.Timestamp(date).date().isoformat(), json.dumps(data), _py(rec["coverage_pct"]), _py(rec["excluded_reason"])))
    with conn:
        conn.executemany("INSERT OR REPLACE INTO day(date, data_json, coverage_pct, excluded_reason) VALUES (?,?,?,?)", rows)
