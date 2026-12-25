"""Import utility hourly and daily kWh CSV exports (SmartHub, Green Button CSV, etc.)
into the ``power`` table as ``whole_home`` readings and regress usage against
thermostat runtime to estimate real heat-pump kW draw without dedicated CT clamps.
"""
from __future__ import annotations

from collections import OrderedDict
import csv
import io
import json
import logging
import re
import shutil
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats as sps

from hvac import config
from hvac.analysis.frames import as_utc_ts, hourly_frame, load_gaps, load_samples
from hvac.weather.store import load_weather

log = logging.getLogger(__name__)

_TIME_COLS = ("date/time", "datetime", "timestamp", "read time", "start time", "date time", "time", "date")
_DAILY_DATE_COLS = ("date", "day", "read date", "start date", "bill date")
_KWH_COLS = ("kwh", "usage", "usage (kwh)", "consumption", "energy", "value", "total usage")
_STEP_S = 300  # 5-minute points across each hour (<= power.MAX_GAP_S = 600s) so power.integrate() has 100% coverage
_MIN_PLAUSIBLE_UTC = pd.Timestamp("2000-01-01", tz="UTC")
_INT_HOUR_RE = re.compile(r"^\d{1,2}$")
_MAX_SKIPPED_IMPORTS = 512


def _safe_zone(tz: str | None) -> ZoneInfo:
    try:
        return ZoneInfo((tz or "").strip() or "America/New_York")
    except Exception:
        return ZoneInfo("America/New_York")


def _localize_naive(naive_list: list[pd.Timestamp], zone: ZoneInfo) -> list[pd.Timestamp | None]:
    """Localize naive timestamps without dropping autumn DST fallback hours."""
    if not naive_list:
        return []
    idx = pd.DatetimeIndex(naive_list)
    try:
        localized = idx.tz_localize(zone, ambiguous="infer", nonexistent="shift_forward")
        return [ts.tz_convert("UTC").floor("h") if pd.notna(ts) else None for ts in localized]
    except Exception:
        out: list[pd.Timestamp | None] = []
        prev_utc: int | None = None
        for ts in naive_list:
            try:
                t0 = ts.tz_localize(zone, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC").floor("h")
                if prev_utc is not None and int(t0.timestamp()) <= prev_utc:
                    t1 = ts.tz_localize(zone, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC").floor("h")
                    chosen = t1 if int(t1.timestamp()) > prev_utc else t0
                else:
                    chosen = t0
                prev_utc = int(chosen.timestamp())
                out.append(chosen)
            except (TypeError, ValueError):
                out.append(None)
        return out


def _pick_col(headers: list[str], candidates: tuple[str, ...]) -> int | None:
    lower = [h.strip().lower() for h in headers]
    for cand in candidates:
        for i, h in enumerate(lower):
            if h == cand or cand in h:
                return i
    return None


def _max_plausible_utc(now: pd.Timestamp | None = None) -> pd.Timestamp:
    ref = pd.Timestamp.now(tz="UTC") if now is None else as_utc_ts(now)
    return ref + pd.Timedelta(days=2)


def parse_hourly_csv(
    text: str, tz: str = "America/New_York", now: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Parse a SmartHub / utility hourly kWh CSV into a UTC-indexed DataFrame with column ``kwh``."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return pd.DataFrame(columns=["kwh"], index=pd.DatetimeIndex([], tz="UTC", name="ts"))

    # Find the header row (skip utility metadata preamble lines if present).
    header_idx = 0
    for idx, ln in enumerate(lines[:15]):
        cells = next(csv.reader([ln]))
        if _pick_col(cells, _KWH_COLS) is not None and _pick_col(cells, _TIME_COLS) is not None:
            header_idx = idx
            break

    reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])))
    headers = next(reader, [])
    if not headers:
        return pd.DataFrame(columns=["kwh"], index=pd.DatetimeIndex([], tz="UTC", name="ts"))

    kwh_i = _pick_col(headers, _KWH_COLS)
    dt_i = _pick_col(headers, ("date/time", "datetime", "timestamp", "read time", "start time", "date time"))
    date_i = _pick_col(headers, ("date",))
    time_i = _pick_col(headers, ("hour", "time"))
    if kwh_i is None or (dt_i is None and date_i is None):
        raise ValueError("CSV must contain a timestamp (or Date/Time) column and a kWh/Usage column")

    zone = _safe_zone(tz)
    max_utc = _max_plausible_utc(now)
    saw_time_token = dt_i is not None or (time_i is not None and time_i != date_i)

    raw_records: list[tuple[str, str, float]] = []
    for rec in reader:
        if len(rec) <= kwh_i:
            continue
        raw_kwh = rec[kwh_i].strip().replace(",", "")
        try:
            val = float(raw_kwh)
        except ValueError:
            continue
        if not np.isfinite(val) or val < 0 or val > 100.0:
            continue
        if dt_i is not None and dt_i < len(rec):
            raw_records.append((rec[dt_i].strip(), "", val))
        elif date_i is not None and date_i < len(rec):
            d_tok = rec[date_i].strip()
            t_tok = rec[time_i].strip() if (time_i is not None and time_i != date_i and time_i < len(rec)) else ""
            raw_records.append((d_tok, t_tok, val))

    # Detect separate Date + integer Hour (0..23 vs 1..24) exports
    int_hours = [int(t) for _, t, _ in raw_records if t and _INT_HOUR_RE.fullmatch(t)]
    one_based_hours = bool(int_hours) and (24 in int_hours or 0 not in int_hours)

    parsed_entries: list[tuple[pd.Timestamp, bool, float]] = []  # (ts, is_naive, kwh)
    for primary, time_tok, val in raw_records:
        if not primary:
            continue
        if time_tok:
            if _INT_HOUR_RE.fullmatch(time_tok):
                h = int(time_tok)
                if one_based_hours:
                    if not 1 <= h <= 24:
                        continue
                    h -= 1
                elif not 0 <= h <= 23:
                    continue
                raw_ts = f"{primary} {h:02d}:00"
                saw_time_token = True
            else:
                raw_ts = f"{primary} {time_tok}"
        else:
            raw_ts = primary
        if ":" in raw_ts or "am" in raw_ts.lower() or "pm" in raw_ts.lower():
            saw_time_token = True
        try:
            ts = pd.Timestamp(raw_ts)
        except (TypeError, ValueError):
            continue
        if pd.isna(ts):
            continue
        if ts.tzinfo is None:
            parsed_entries.append((ts, True, val))
        else:
            parsed_entries.append((ts.tz_convert("UTC").floor("h"), False, val))

    if not saw_time_token:
        raise ValueError("CSV contains dates without hourly timestamps")

    naive_positions = [idx for idx, (_, is_naive, _) in enumerate(parsed_entries) if is_naive]
    localized_naive = _localize_naive([parsed_entries[idx][0] for idx in naive_positions], zone)
    naive_map = dict(zip(naive_positions, localized_naive))

    rows: list[tuple[pd.Timestamp, float]] = []
    for idx, (ts, is_naive, val) in enumerate(parsed_entries):
        utc_ts = naive_map[idx] if is_naive else ts
        if utc_ts is None or pd.isna(utc_ts):
            continue
        if utc_ts < _MIN_PLAUSIBLE_UTC or utc_ts > max_utc:
            continue
        rows.append((utc_ts, val))

    if not rows:
        return pd.DataFrame(columns=["kwh"], index=pd.DatetimeIndex([], tz="UTC", name="ts"))
    df = pd.DataFrame(rows, columns=["ts", "kwh"]).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype("float64")


def _ols_with_se(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float, float, float, float]:
    """Return ``(intercept, slope, slope_se, r2, p_value)`` for ``y ~ 1 + x`` (optionally weighted)."""
    n = len(y)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    yhat = X @ beta
    y_bar = float(np.average(y, weights=w))
    ss_res = float(np.sum(w * (y - yhat) ** 2))
    ss_tot = float(np.sum(w * (y - y_bar) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    dof = max(n - 2, 1)
    eff_dof = max(float(np.sum(w)) - 2.0, 1.0)
    s2 = ss_res / eff_dof
    x_bar = float(np.average(x, weights=w))
    sxx = float(np.sum(w * (x - x_bar) ** 2))
    slope = float(beta[1])
    se = float(np.sqrt(s2 / sxx)) if sxx > 1e-12 and s2 > 0.0 else 0.0
    if se <= 1e-12:
        p_val = 0.0 if slope > 1e-9 else 1.0
    else:
        t_stat = slope / se
        p_val = float(2.0 * sps.t.sf(abs(t_stat), df=dof))
    return float(beta[0]), slope, se, float(r2), p_val


def _huber_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Huber IRLS robust simple linear regression returning ``(intercept, slope, slope_se, r2, p_value)``."""
    b0, b1, se, r2, p_val = _ols_with_se(x, y)
    resid = y - (b0 + b1 * x)
    mad = float(np.median(np.abs(resid - np.median(resid)))) / 0.6745
    if mad <= 1e-9:
        return b0, b1, se, r2, p_val
    w = np.ones_like(y)
    for _ in range(15):
        c = 1.345 * mad
        abs_r = np.abs(resid)
        w = np.where(abs_r <= c, 1.0, c / np.maximum(abs_r, 1e-12))
        b0, b1, se, r2, p_val = _ols_with_se(x, y, weights=w)
        resid = y - (b0 + b1 * x)
        mad_next = float(np.median(np.abs(resid - np.median(resid)))) / 0.6745
        if mad_next > 1e-9:
            mad = mad_next
    return b0, b1, se, r2, p_val


def _hour_flags(samples: pd.DataFrame, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(has_aux, has_cool)`` boolean masks over ``[H, H+1h)`` for each ``H`` in ``index``."""
    n = len(index)
    if samples.empty or n == 0:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    s_sorted = samples.sort_index(kind="stable")
    s_idx = pd.DatetimeIndex(s_sorted.index).as_unit("ns")
    h_idx = pd.DatetimeIndex(index).as_unit("ns")
    h_end = h_idx + pd.Timedelta(hours=1)
    pos = np.searchsorted(s_idx, h_idx, side="right") - 1

    has_aux = np.zeros(n, dtype=bool)
    if "aux_power" in s_sorted.columns and s_sorted["aux_power"].fillna(False).any():
        s_aux = s_sorted["aux_power"].fillna(False).to_numpy(dtype=bool)
        s_run = (s_sorted["equipment_status"] == 1).fillna(False).to_numpy(dtype=bool) if "equipment_status" in s_sorted.columns else np.ones(len(s_sorted), dtype=bool)
        active_aux = s_aux & s_run
        at_start = np.where(pos >= 0, active_aux[np.clip(pos, 0, None)], False)
        aux_times = s_idx[active_aux]
        if len(aux_times):
            nxt = np.searchsorted(aux_times, h_idx, side="right")
            inside = (nxt < len(aux_times)) & (aux_times[np.clip(nxt, 0, len(aux_times) - 1)] < h_end)
        else:
            inside = np.zeros(n, dtype=bool)
        has_aux = at_start | inside

    has_cool = np.zeros(n, dtype=bool)
    if "mode_name" in s_sorted.columns:
        s_cool = (s_sorted["mode_name"] == "cool").to_numpy(dtype=bool)
        if s_cool.any():
            at_start_c = np.where(pos >= 0, s_cool[np.clip(pos, 0, None)], False)
            cool_times = s_idx[s_cool]
            nxt_c = np.searchsorted(cool_times, h_idx, side="right")
            inside_c = (nxt_c < len(cool_times)) & (cool_times[np.clip(nxt_c, 0, len(cool_times) - 1)] < h_end)
            has_cool = at_start_c | inside_c
    return has_aux, has_cool


def estimate_hp_draw(conn: sqlite3.Connection, hourly_kwh: pd.DataFrame, tz: str) -> dict | None:
    """Regress whole-home hourly kWh on thermostat ``run_frac`` over heating/idle hours to estimate heat-pump kW."""
    if hourly_kwh.empty or len(hourly_kwh) < 24:
        return None
    start = hourly_kwh.index[0].to_pydatetime()
    end = (hourly_kwh.index[-1] + pd.Timedelta(hours=1)).to_pydatetime()
    samples = load_samples(conn, start, end)
    if samples.empty:
        return None
    wx = load_weather(conn, start, end, "1h")
    gaps = load_gaps(conn, start, end)
    hf = hourly_frame(samples, wx, start, end, gaps=gaps)
    if hf.empty or "run_frac" not in hf.columns or "mode_name" not in hf.columns:
        return None
    has_aux, has_cool = _hour_flags(samples, hf.index)
    hf = hf.copy()
    hf["_aux"] = has_aux
    hf["_cool"] = has_cool

    hk = hourly_kwh.copy()
    hk.index = pd.DatetimeIndex(hk.index).as_unit("ns")
    joined = hk.join(hf[["run_frac", "temp", "mode_name", "_aux", "_cool"]], how="inner")
    joined = joined[joined["run_frac"].notna() & joined["kwh"].notna()]
    joined = joined[~joined["_aux"] & ~joined["_cool"]]
    heating_or_idle = (joined["mode_name"] == "heat") | (
        (joined["run_frac"] == 0.0) & (~joined["mode_name"].isin(["cool", "unknown"]))
    )
    joined = joined[heating_or_idle]
    if len(joined) < 24 or float(joined["run_frac"].std()) < 0.05:
        return None

    y = joined["kwh"].to_numpy(dtype=float)
    r = joined["run_frac"].to_numpy(dtype=float)
    b0, hp_kw, hp_kw_se, r2, p_val = _ols_with_se(r, y)
    est = {
        "n_hours": int(len(joined)),
        "baseload_kw": round(max(b0, 0.0), 2),
        "avg_hp_kw": round(max(hp_kw, 0.0), 2),
        "hp_kw_se": round(hp_kw_se, 4),
        "p_value": round(p_val, 6),
        "r2": round(r2, 3),
        "total_kwh": round(float(y.sum()), 1),
        "est_hp_kwh": round(float(max(hp_kw, 0.0) * r.sum()), 1),
    }
    if len(joined) >= 48 and 0.3 <= hp_kw <= 15.0 and r2 >= 0.20:
        config.set_setting(conn, "utility_hp_kw", f"{hp_kw:.4f}")
        config.set_setting(conn, "utility_hp_kw_meta", json.dumps(est))
    return est


def import_hourly_csv(conn: sqlite3.Connection, text: str, tz: str | None = None) -> dict:
    """Parse and store SmartHub hourly kWh into ``power(circuit='whole_home')`` and estimate HP draw."""
    zone = tz or config.get_setting(conn, "tz") or "America/New_York"
    df = parse_hourly_csv(text, tz=zone)
    if df.empty:
        raise ValueError("no valid hourly kWh rows found in CSV")

    # Expand each hour into 5-min readings at average watts = kwh * 1000 so power.integrate() is exact.
    points: list[tuple[int, str, float]] = []
    for ts, row in df.iterrows():
        base_s = int(ts.timestamp())
        watts = float(row["kwh"]) * 1000.0
        for off in range(0, 3600 + _STEP_S, _STEP_S):
            if off == 3600:
                continue
            points.append((base_s + off, "whole_home", watts))

    has_live_whole_home = (
        config.get_setting(conn, "power_source") == "home_assistant"
        and bool((config.get_setting(conn, "ha_power_whole_home") or "").strip())
    )
    with conn:
        t0, t1 = int(df.index[0].timestamp()), int(df.index[-1].timestamp()) + 3599
        if has_live_whole_home:
            # Never wipe live HA whole_home CT clamp readings; only backfill hours with no existing readings.
            existing = conn.execute(
                "SELECT DISTINCT (ts / 3600) * 3600 FROM power WHERE circuit = 'whole_home' AND ts BETWEEN ? AND ?",
                (t0, t1),
            ).fetchall()
            covered = {int(r[0]) for r in existing}
            fill_points = [p for p in points if (p[0] // 3600) * 3600 not in covered]
            if fill_points:
                conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?, ?, ?)", fill_points)
        else:
            conn.execute("DELETE FROM power WHERE circuit = 'whole_home' AND ts BETWEEN ? AND ?", (t0, t1))
            conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?, ?, ?)", points)

    est = estimate_hp_draw(conn, df, zone)
    return {
        "hours": int(len(df)),
        "start": df.index[0].isoformat(),
        "end": df.index[-1].isoformat(),
        "total_kwh": round(float(df["kwh"].sum()), 1),
        "hp_estimate": est,
    }


def import_daily_csv(conn: sqlite3.Connection, text: str) -> dict:
    """Parse a daily ``date,kwh`` utility CSV, regress against complete heating days, and persist ``utility_hp_kw``."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("CSV has no data rows")

    header_idx = 0
    for idx, ln in enumerate(lines[:15]):
        cells = next(csv.reader([ln]))
        if _pick_col(cells, _KWH_COLS) is not None and _pick_col(cells, _DAILY_DATE_COLS) is not None:
            header_idx = idx
            break

    reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])))
    headers = next(reader, [])
    date_i = _pick_col(headers, _DAILY_DATE_COLS)
    kwh_i = _pick_col(headers, _KWH_COLS)
    if date_i is None or kwh_i is None:
        raise ValueError("daily CSV must contain date and kWh columns")

    min_date = _MIN_PLAUSIBLE_UTC.date()
    max_date = _max_plausible_utc().date()
    daily_map: dict[str, float] = {}
    for rec in reader:
        if len(rec) <= max(date_i, kwh_i):
            continue
        raw_d = rec[date_i].strip()
        raw_k = rec[kwh_i].strip().replace(",", "")
        try:
            d_obj = pd.Timestamp(raw_d).date()
            val = float(raw_k)
        except (TypeError, ValueError):
            continue
        if min_date <= d_obj <= max_date and np.isfinite(val) and 0.0 <= val <= 500.0:
            daily_map[d_obj.isoformat()] = val
    if not daily_map:
        raise ValueError("no valid daily kWh rows found in CSV")

    matched_kwh: list[float] = []
    matched_h: list[float] = []
    for d, raw_json, cov, excl in conn.execute(
        "SELECT date, data_json, coverage_pct, excluded_reason FROM day ORDER BY date"
    ).fetchall():
        if d not in daily_map or not cov or cov < 95.0 or not raw_json or excl is not None:
            continue
        try:
            rec = json.loads(raw_json)
        except ValueError:
            continue
        if rec.get("season") == "cooling":
            continue
        if float(rec.get("runtime_cool_min") or 0.0) != 0.0:
            continue
        if float(rec.get("runtime_aux_min") or 0.0) != 0.0:
            continue
        matched_kwh.append(daily_map[d])
        matched_h.append(float(rec.get("runtime_heat_min") or 0.0) / 60.0)

    est = None
    if len(matched_kwh) >= 14:
        y = np.asarray(matched_kwh, dtype=float)
        h = np.asarray(matched_h, dtype=float)
        if float(h.std()) >= 0.5:
            b0, hp_kw, hp_kw_se, r2, p_val = _huber_ols(h, y)
            baseload = max(b0, 0.0)
            est = {
                "n_days": int(len(y)),
                "baseload_kwh_day": round(baseload, 1),
                "avg_hp_kw": round(max(hp_kw, 0.0), 2),
                "hp_kw_se": round(hp_kw_se, 4),
                "p_value": round(p_val, 6),
                "r2": round(r2, 3),
                "mean_kwh_day": round(float(y.mean()), 1),
                "mean_heat_h_day": round(float(h.mean()), 2),
            }
            if 0.3 <= hp_kw <= 15.0 and r2 >= 0.25 and p_val < 0.05:
                config.set_setting(conn, "utility_hp_kw", f"{hp_kw:.4f}")
                config.set_setting(conn, "utility_hp_kw_meta", json.dumps(est))

    dates = sorted(daily_map)
    return {
        "granularity": "daily",
        "days": len(daily_map),
        "start": dates[0],
        "end": dates[-1],
        "total_kwh": round(float(sum(daily_map.values())), 1),
        "hp_estimate": est,
    }


def import_any_csv(conn: sqlite3.Connection, text: str, tz: str | None = None) -> dict:
    """Auto-detect hourly vs. daily SmartHub / utility CSV and import it."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) >= 2:
        sample = "\n".join(lines[:15]).lower()
        has_time = any(tok in sample for tok in (":", "am", "pm", "hour", "datetime", "date/time", "timestamp"))
        if not has_time:
            return import_daily_csv(conn, text)
    try:
        return import_hourly_csv(conn, text, tz=tz)
    except ValueError:
        return import_daily_csv(conn, text)


_SKIPPED_IMPORTS: OrderedDict[tuple[str, int], None] = OrderedDict()


def scan_import_folder(conn: sqlite3.Connection, folder: Path) -> list[dict]:
    """Auto-import any ``*.csv`` dropped into ``folder`` and archive processed files to ``folder/done/``."""
    if not folder.is_dir():
        return []
    done_dir = folder / "done"
    results: list[dict] = []
    for path in sorted(folder.glob("*.csv")):
        try:
            sig = (str(path.resolve()), path.stat().st_mtime_ns)
        except OSError:
            sig = (str(path), 0)
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            res = import_any_csv(conn, text)
            done_dir.mkdir(parents=True, exist_ok=True)
            dest = done_dir / path.name
            if dest.exists():
                stem, suffix = path.stem, path.suffix
                n = 1
                while dest.exists():
                    n += 1
                    dest = done_dir / f"{stem}-{n}{suffix}"
            shutil.move(str(path), str(dest))
            res["file"] = path.name
            results.append(res)
            if "hours" in res:
                log.info("auto-imported utility CSV %s (%d hours)", path.name, res["hours"])
            else:
                log.info("auto-imported utility CSV %s (%d days)", path.name, res.get("days", 0))
        except Exception as exc:
            if sig not in _SKIPPED_IMPORTS:
                _SKIPPED_IMPORTS[sig] = None
                while len(_SKIPPED_IMPORTS) > _MAX_SKIPPED_IMPORTS:
                    _SKIPPED_IMPORTS.popitem(last=False)
                log.info("skipped non-utility CSV %s in imports folder: %s", path.name, exc)
    return results
