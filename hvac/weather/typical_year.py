"""Typical meteorological year (Finkelstein-Schafer), degree-day normals, design temperature.

Time handling is split on purpose. Daily statistics (the FS inputs and the degree days)
use calendar days in the `tz` setting (default America/New_York), per the project rule
that "day" means a local day; a local day with fewer than 23 hourly temperatures
(partial day at the edge of the data) is ignored, and each local day belongs to the month
and year of its local date. The typical year itself is spliced from UTC hours: the
chosen year's rows for each UTC month are re-stamped into 2001, so the output is always
exactly 8760 UTC hourly rows (Feb 29 skipped).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from hvac import config
from hvac.db import WEATHER_COLUMNS
from hvac.weather import openmeteo, psychro, sun
from hvac.weather.fetcher import ensure_location, latest_device_record, weather_point

BIAS_MIN_OVERLAP_HOURS = 200
BIAS_SHRINKAGE_N = 12
BIAS_KERNEL_MAX_DAYS = 60.0
_MONTH_CENTER_DOY = np.array([15.0, 45.0, 74.0, 105.0, 135.0, 166.0, 196.0, 227.0, 258.0, 288.0, 319.0, 349.0])

# daily statistic -> weight in the Finkelstein-Schafer sum (weights add up to 1)
FS_WEIGHTS = {
    "temp_mean": 0.20,
    "temp_max": 0.10,
    "temp_min": 0.10,
    "dew_mean": 0.10,
    "wind_mean": 0.10,
    "ghi_total": 0.40,
}
MIN_YEARS = 2
_BASE_F = 65.0
DEFAULT_TZ = "America/New_York"
MIN_HOURS_PER_DAY = 23  # fewer hourly temperatures than this (23 h DST days are fine): not a usable day


def _local_days(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    return index.tz_convert(tz).tz_localize(None).normalize()


def _daily(hourly: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Daily statistics over local days (`tz`) used by the FS statistic."""
    def col(name: str) -> pd.Series:
        return hourly[name] if name in hourly else pd.Series(np.nan, index=hourly.index)

    days = _local_days(hourly.index, tz)
    temp = col("temp").groupby(days)
    out = pd.DataFrame(
        {
            "temp_mean": temp.mean(),
            "temp_max": temp.max(),
            "temp_min": temp.min(),
            "dew_mean": col("dew_point").groupby(days).mean(),
            "wind_mean": col("wind").groupby(days).mean(),
            "ghi_total": col("ghi").groupby(days).sum(min_count=1),
        }
    )
    out = out[col("temp").notna().groupby(days).sum().reindex(out.index) >= MIN_HOURS_PER_DAY]
    out["year"] = out.index.year
    out["month"] = out.index.month
    return out


def _cdf(sample: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(sample), x, side="right") / len(sample)


def _fs(candidate: pd.DataFrame, month_all: pd.DataFrame) -> float:
    """Weighted mean absolute CDF difference over the variables that have data."""
    total, weight = 0.0, 0.0
    for name, w in FS_WEIGHTS.items():
        cand = candidate[name].dropna().to_numpy()
        pool = month_all[name].dropna().to_numpy()
        if len(cand) == 0 or len(pool) == 0:
            continue
        total += w * float(np.mean(np.abs(_cdf(cand, cand) - _cdf(pool, cand))))
        weight += w
    return total / weight if weight else np.inf


def build_typical_year(hourly: pd.DataFrame, tz: str = DEFAULT_TZ) -> tuple[pd.DataFrame, dict[int, int]]:
    """Pick, per calendar month, the year whose daily distribution is closest to the all-years one.

    Returns (8760-row frame stamped in 2001, {month: chosen source year}). Feb 29 is never used.
    Raises ValueError with fewer than two years of data or when a month has no complete candidate year.
    """
    if hourly.index.tz is None:
        raise ValueError("hourly frame needs a tz-aware UTC index")
    hourly = hourly.tz_convert("UTC").sort_index()
    n_years = hourly.index.year.nunique()
    if n_years < MIN_YEARS:
        raise ValueError(f"need at least {MIN_YEARS} years of hourly weather, have {n_years}")
    daily = _daily(hourly, tz)

    chosen: dict[int, int] = {}
    pieces = []
    for month in range(1, 13):
        in_month = daily[daily["month"] == month]
        best_year, best_fs = None, np.inf
        for year, cand in in_month.groupby("year"):
            expected_days = pd.Period(f"{year}-{month:02d}").days_in_month
            if len(cand) < expected_days:  # a partial month is not a candidate
                continue
            fs = _fs(cand, in_month)
            if fs < best_fs:
                best_year, best_fs = int(year), fs
        if best_year is None:
            raise ValueError(f"no complete year of data for month {month}")
        chosen[month] = best_year
        rows = hourly[(hourly.index.year == best_year) & (hourly.index.month == month)]
        rows = rows[~((rows.index.month == 2) & (rows.index.day == 29))]
        pieces.append(rows.set_axis(rows.index.map(lambda t: t.replace(year=2001))))

    grid = pd.date_range("2001-01-01", "2002-01-01", freq="1h", tz="UTC", inclusive="left")
    frame = pd.concat(pieces).reindex(grid).reindex(columns=WEATHER_COLUMNS)
    frame.index.name = "ts"
    return frame, chosen


def design_temperature_99(hourly: pd.DataFrame) -> float:
    """Temperature (F) that hourly readings are below only 1% of the time."""
    return float(np.nanpercentile(hourly["temp"].to_numpy(dtype="float64"), 1))


def design_temperature_1(hourly: pd.DataFrame) -> float:
    """Temperature (F) that hourly readings are above only 1% of the time: the hot-weather design temperature."""
    return float(np.nanpercentile(hourly["temp"].to_numpy(dtype="float64"), 99))


def normals(hourly: pd.DataFrame, tz: str = DEFAULT_TZ) -> dict:
    """Annual HDD65/CDD65 (from local-day mean temperature), 99% and 1% design temperatures, years covered.

    Degree days are the mean per day scaled to 365 days, so leap years and a partial
    first/last year do not distort the annual figure.
    """
    days = _local_days(hourly.index, tz)
    usable = hourly["temp"].notna().groupby(days).sum() >= MIN_HOURS_PER_DAY
    daily_mean = hourly["temp"].groupby(days).mean()[usable]
    hdd = (_BASE_F - daily_mean).clip(lower=0).mean() * 365
    cdd = (daily_mean - _BASE_F).clip(lower=0).mean() * 365
    return {
        "hdd65_annual": float(hdd),
        "cdd65_annual": float(cdd),
        "design_temp_99": design_temperature_99(hourly),
        "design_temp_1": design_temperature_1(hourly),
        "years": [int(hourly.index.year.min()), int(hourly.index.year.max())],
    }


def store_typical_year(
    conn: sqlite3.Connection, frame: pd.DataFrame, chosen: dict[int, int], normals_data: dict | None = None
) -> None:
    """Replace the typical_year table (and the normals_json setting when `normals_data` is given)."""
    seconds = (frame.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)
    values = frame.reindex(columns=WEATHER_COLUMNS).astype("float64").to_numpy()
    rows = [
        (int(ts), *[None if np.isnan(v) else float(v) for v in vals], chosen.get(month))
        for ts, vals, month in zip(seconds, values, frame.index.month)
    ]
    names = ", ".join(WEATHER_COLUMNS)
    marks = ", ".join("?" * (len(WEATHER_COLUMNS) + 2))
    with conn:
        conn.execute("DELETE FROM typical_year")
        conn.executemany(f"INSERT INTO typical_year (ts, {names}, source_year) VALUES ({marks})", rows)
    if normals_data is not None:
        config.set_setting(conn, "normals_json", json.dumps(normals_data))


def load_typical_year(conn: sqlite3.Connection) -> pd.DataFrame:
    """The stored typical year (UTC index in 2001, weather columns); empty if none is stored."""
    cols = ", ".join(WEATHER_COLUMNS)
    rows = conn.execute(f"SELECT ts, {cols} FROM typical_year ORDER BY ts").fetchall()
    if not rows:
        return pd.DataFrame(columns=WEATHER_COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    frame = pd.DataFrame([tuple(r) for r in rows], columns=["ts", *WEATHER_COLUMNS]).astype("float64")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("ts").astype("int64"), unit="s", utc=True), name="ts")
    return frame


def _smooth_unobserved_months(bias_series: pd.Series, count_series: pd.Series) -> pd.Series:
    """Propagate shrunk bias from observed months to nearby unobserved months via a circular raised-cosine
    day-of-year kernel that decays smoothly to 0.0 at >= BIAS_KERNEL_MAX_DAYS (60 days)."""
    out = bias_series.copy()
    for hour in range(24):
        obs_months = [m for m in range(1, 13) if int(count_series.loc[(m, hour)]) > 0]
        if not obs_months or len(obs_months) == 12:
            continue
        obs_centers = np.array([_MONTH_CENTER_DOY[m - 1] for m in obs_months], dtype="float64")
        obs_vals = np.array([float(bias_series.loc[(m, hour)]) for m in obs_months], dtype="float64")
        for m in range(1, 13):
            if int(count_series.loc[(m, hour)]) > 0:
                continue
            cm = _MONTH_CENTER_DOY[m - 1]
            diff = np.abs(cm - obs_centers)
            dist = np.minimum(diff, 365.0 - diff)
            w = np.where(dist < BIAS_KERNEL_MAX_DAYS, 0.5 * (1.0 + np.cos(np.pi * dist / BIAS_KERNEL_MAX_DAYS)), 0.0)
            w_sum = float(w.sum())
            if w_sum > 0:
                decay = float(w.max())
                out.loc[(m, hour)] = decay * float(np.dot(w, obs_vals) / w_sum)
            else:
                out.loc[(m, hour)] = 0.0
    return out


def _solar_offset_hours(lon: float | None) -> float:
    if lon is None:
        return 0.0
    try:
        v = float(lon)
    except (TypeError, ValueError):
        return 0.0
    return v / 15.0 if np.isfinite(v) else 0.0


def _to_solar_index(idx: pd.DatetimeIndex, lon: float | None) -> pd.DatetimeIndex:
    offset_h = _solar_offset_hours(lon)
    return idx + pd.Timedelta(hours=offset_h) if offset_h != 0.0 else idx


def compute_station_bias(
    station_hourly: pd.DataFrame,
    archive_hourly: pd.DataFrame,
    min_overlap: int = BIAS_MIN_OVERLAP_HOURS,
    shrinkage_n: float = BIAS_SHRINKAGE_N,
    lon: float | None = None,
) -> tuple[pd.DataFrame | None, dict]:
    """Compute month x local-solar-hour mean bias (station minus archive) over overlap hours.

    When ``lon`` is supplied, timestamps are shifted by ``lon / 15.0`` hours so diurnal bias
    cells follow local solar time rather than raw UTC hours (and without DST discontinuities).
    When fewer than ``min_overlap`` UTC hours have finite temperature in both frames, returns
    ``(None, {"applied": False, "reason": "insufficient_overlap", ...})``.
    Cell means are shrunk toward 0 via ``n / (n + shrinkage_n)`` so sparse cells do not overfit.
    """
    if station_hourly.empty or archive_hourly.empty:
        return None, {"applied": False, "reason": "insufficient_overlap", "overlap_hours": 0, "min_overlap": min_overlap}
    st = station_hourly.tz_convert("UTC") if station_hourly.index.tz is not None else station_hourly.tz_localize("UTC")
    ar = archive_hourly.tz_convert("UTC") if archive_hourly.index.tz is not None else archive_hourly.tz_localize("UTC")
    common = st.index.intersection(ar.index)
    if len(common) == 0 or "temp" not in st.columns or "temp" not in ar.columns:
        return None, {"applied": False, "reason": "insufficient_overlap", "overlap_hours": 0, "min_overlap": min_overlap}

    t_st = pd.to_numeric(st.loc[common, "temp"], errors="coerce")
    t_ar = pd.to_numeric(ar.loc[common, "temp"], errors="coerce")
    valid = t_st.notna() & t_ar.notna()
    n_overlap = int(valid.sum())
    if n_overlap < min_overlap:
        return None, {
            "applied": False,
            "reason": "insufficient_overlap",
            "overlap_hours": n_overlap,
            "min_overlap": min_overlap,
        }

    idx = common[valid.to_numpy()]
    solar_idx = _to_solar_index(idx, lon)
    diff_t = (t_st.loc[idx] - t_ar.loc[idx]).astype("float64")
    has_dew = "dew_point" in st.columns and "dew_point" in ar.columns
    if has_dew:
        d_st = pd.to_numeric(st.loc[idx, "dew_point"], errors="coerce")
        d_ar = pd.to_numeric(ar.loc[idx, "dew_point"], errors="coerce")
        diff_d = (d_st - d_ar).astype("float64")
    else:
        diff_d = pd.Series(np.nan, index=idx, dtype="float64")

    work = pd.DataFrame(
        {"month": solar_idx.month, "hour": solar_idx.hour, "dt": diff_t.to_numpy(), "dd": diff_d.to_numpy()}
    )
    grid = pd.MultiIndex.from_product([range(1, 13), range(24)], names=["month", "hour"])
    g = work.groupby(["month", "hour"])
    n_t = g["dt"].count().reindex(grid, fill_value=0).astype("int64")
    mean_t = g["dt"].mean().reindex(grid).fillna(0.0)
    shrink_t = n_t / (n_t + float(shrinkage_n))
    bias_t = mean_t * shrink_t

    n_d = g["dd"].count().reindex(grid, fill_value=0).astype("int64")
    mean_d = g["dd"].mean().reindex(grid).fillna(0.0)
    shrink_d = n_d / (n_d + float(shrinkage_n))
    bias_d = mean_d * shrink_d

    bias_t = _smooth_unobserved_months(bias_t, n_t)
    bias_d = _smooth_unobserved_months(bias_d, n_d)

    bias_df = pd.DataFrame(
        {"temp_bias": bias_t, "dew_point_bias": bias_d, "n": n_t, "n_dew": n_d},
        index=grid,
    )
    offset_h = _solar_offset_hours(lon)
    if lon is not None and np.isfinite(float(lon)):
        bias_df.attrs["lon"] = float(lon)
    meta = {
        "applied": True,
        "overlap_hours": n_overlap,
        "min_overlap": min_overlap,
        "shrinkage_n": float(shrinkage_n),
        "solar_offset_h": offset_h,
        "mean_temp_bias": float(diff_t.mean()),
        "mean_dew_point_bias": float(diff_d.mean()) if diff_d.notna().any() else None,
        "months_covered": sorted(int(m) for m in work["month"].unique()),
    }
    return bias_df, meta


def _interp_circular_bias(idx: pd.DatetimeIndex, bias_col: pd.Series, lon: float | None = None) -> np.ndarray:
    """Smoothly interpolate a (month, solar_hour) bias table across circular day-of-year so month boundaries have no cliff."""
    solar_idx = _to_solar_index(idx, lon)
    full_grid = pd.MultiIndex.from_product([range(1, 13), range(24)], names=["month", "hour"])
    table = bias_col.reindex(full_grid).fillna(0.0).to_numpy(dtype="float64").reshape(12, 24)
    xp = np.concatenate([[_MONTH_CENTER_DOY[-1] - 365.0], _MONTH_CENTER_DOY, [_MONTH_CENTER_DOY[0] + 365.0]])
    # Map leap-year DOY into [1, 365] smoothly
    is_leap = solar_idx.is_leap_year
    doy = solar_idx.day_of_year.to_numpy(dtype="float64")
    doy = np.where(is_leap & (doy > 60.0), doy - 1.0, np.minimum(doy, 365.0))
    hours = solar_idx.hour.to_numpy(dtype="int64")
    res = np.zeros(len(idx), dtype="float64")
    for h in range(24):
        mask = hours == h
        if not np.any(mask):
            continue
        col_h = table[:, h]
        yp = np.concatenate([[col_h[-1]], col_h, [col_h[0]]])
        x = doy[mask]
        j = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
        span = np.maximum(xp[j + 1] - xp[j], 1e-9)
        frac = np.clip((x - xp[j]) / span, 0.0, 1.0)
        # Cosine-eased interpolation hits every month center (e.g. Jan 15, Jul 15) identically with zero slope jump
        w = 0.5 * (1.0 - np.cos(np.pi * frac))
        res[mask] = (1.0 - w) * yp[j] + w * yp[j + 1]
    return res


def apply_station_bias(
    tmy: pd.DataFrame,
    bias_df: pd.DataFrame | None,
    lon: float | None = None,
) -> pd.DataFrame:
    """Apply smooth circular day-of-year x local-solar-hour station-minus-archive bias to an hourly weather frame.

    Adjusts ``temp`` (and ``dew_point`` where bias samples exist), clips ``dew_point <= temp``,
    and recomputes ``rh`` consistently when both ``temp`` and ``dew_point`` are finite.
    """
    if bias_df is None or tmy.empty:
        return tmy.copy()
    eff_lon = lon if lon is not None else bias_df.attrs.get("lon")
    out = tmy.copy()
    idx = out.index.tz_convert("UTC") if out.index.tz is not None else out.index.tz_localize("UTC")
    if "temp" in out.columns and "temp_bias" in bias_df.columns:
        out["temp"] = pd.to_numeric(out["temp"], errors="coerce") + _interp_circular_bias(idx, bias_df["temp_bias"], lon=eff_lon)
    if "dew_point" in out.columns and "dew_point_bias" in bias_df.columns:
        out["dew_point"] = pd.to_numeric(out["dew_point"], errors="coerce") + _interp_circular_bias(idx, bias_df["dew_point_bias"], lon=eff_lon)
        both = out["temp"].notna() & out["dew_point"].notna()
        out.loc[both, "dew_point"] = np.minimum(out.loc[both, "dew_point"], out.loc[both, "temp"])
        if "rh" in out.columns:
            out.loc[both, "rh"] = np.asarray(
                psychro.rh_from_dew_point(out.loc[both, "temp"].to_numpy(), out.loc[both, "dew_point"].to_numpy()),
                dtype="float64",
            )
    return out


def _load_overlap_frames(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 1h station and archive temp/dew_point frames for overlapping timestamps."""
    empty = pd.DataFrame(columns=["temp", "dew_point"], index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    st_rows = conn.execute(
        "SELECT ts, temp, dew_point FROM weather WHERE resolution = '1h' AND source = 'station' AND temp IS NOT NULL ORDER BY ts"
    ).fetchall()
    if not st_rows:
        return empty, empty
    lo, hi = int(st_rows[0][0]), int(st_rows[-1][0])
    ar_rows = conn.execute(
        "SELECT ts, temp, dew_point FROM weather WHERE resolution = '1h' AND source = 'archive' "
        "AND ts BETWEEN ? AND ? AND temp IS NOT NULL ORDER BY ts",
        (lo, hi),
    ).fetchall()
    if not ar_rows:
        return empty, empty

    def _to_df(rows) -> pd.DataFrame:
        df = pd.DataFrame([tuple(r) for r in rows], columns=["ts", "temp", "dew_point"]).astype("float64")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts").astype("int64"), unit="s", utc=True), name="ts")
        return df

    return _to_df(st_rows), _to_df(ar_rows)


async def refresh_normals(conn: sqlite3.Connection, http, first_year: int = 1991, last_year: int = 2020) -> dict:
    """Fetch the archive for first_year..last_year, build and store the typical year and normals.

    Returns the normals dict. The long archive is used in memory only; it is not written to `weather`.
    """
    lat, lon = await ensure_location(conn, http, latest_device_record(conn))
    point = weather_point(lat, lon)
    hourly = await openmeteo.fetch_archive(http, *point, date(first_year, 1, 1), date(last_year, 12, 31))
    hourly = sun.add_sun_columns(hourly, lat, lon, 60, *sun.house_geometry(conn))
    tz = config.get_setting(conn, "tz") or DEFAULT_TZ
    st_ov, ar_ov = _load_overlap_frames(conn)
    bias_df, bias_meta = compute_station_bias(st_ov, ar_ov, lon=lon)
    if bias_df is not None:
        hourly = apply_station_bias(hourly, bias_df, lon=lon)
    frame, chosen = build_typical_year(hourly, tz)
    result = normals(hourly, tz)
    result["station_bias"] = bias_meta
    store_typical_year(conn, frame, chosen, result)
    return result
