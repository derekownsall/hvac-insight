"""Import utility hourly kWh CSV exports (Clark Energy SmartHub, Green Button CSV, etc.)
into the ``power`` table as ``whole_home`` readings and regress hourly kWh against
thermostat runtime to estimate real heat-pump kW draw without dedicated CT clamps.
"""
from __future__ import annotations

import csv
import io
import logging
import shutil
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac import config
from hvac.analysis.frames import hourly_frame

log = logging.getLogger(__name__)

_TIME_COLS = ("date/time", "datetime", "timestamp", "read time", "start time", "date time", "time", "date")
_KWH_COLS = ("kwh", "usage", "usage (kwh)", "consumption", "energy", "value", "total usage")
_STEP_S = 300  # 5-minute points across each hour (<= power.MAX_GAP_S = 600s) so power.integrate() has 100% coverage


def _pick_col(headers: list[str], candidates: tuple[str, ...]) -> int | None:
    lower = [h.strip().lower() for h in headers]
    for cand in candidates:
        for i, h in enumerate(lower):
            if h == cand or cand in h:
                return i
    return None


def parse_hourly_csv(text: str, tz: str = "America/New_York") -> pd.DataFrame:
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

    zone = ZoneInfo(tz)
    rows: list[tuple[pd.Timestamp, float]] = []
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
            raw_ts = rec[dt_i].strip()
        elif date_i is not None and date_i < len(rec):
            raw_ts = rec[date_i].strip()
            if time_i is not None and time_i != date_i and time_i < len(rec) and rec[time_i].strip():
                raw_ts = f"{raw_ts} {rec[time_i].strip()}"
        else:
            continue
        if not raw_ts:
            continue
        try:
            ts = pd.Timestamp(raw_ts)
            if ts.tzinfo is None:
                ts = ts.tz_localize(zone, ambiguous="NaT", nonexistent="shift_forward")
            else:
                ts = ts.tz_convert("UTC")
            if pd.isna(ts):
                continue
            ts = ts.tz_convert("UTC").floor("h")
        except (TypeError, ValueError):
            continue
        rows.append((ts, val))

    if not rows:
        return pd.DataFrame(columns=["kwh"], index=pd.DatetimeIndex([], tz="UTC", name="ts"))
    df = pd.DataFrame(rows, columns=["ts", "kwh"]).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype("float64")


def estimate_hp_draw(conn: sqlite3.Connection, hourly_kwh: pd.DataFrame, tz: str) -> dict | None:
    """Regress whole-home hourly kWh on thermostat ``run_frac`` (+ outdoor temp) to estimate heat-pump kW."""
    if hourly_kwh.empty or len(hourly_kwh) < 24:
        return None
    start = hourly_kwh.index[0].to_pydatetime()
    end = (hourly_kwh.index[-1] + pd.Timedelta(hours=1)).to_pydatetime()
    hf = hourly_frame(conn, start, end)
    if hf.empty or "run_frac" not in hf.columns:
        return None
    joined = hourly_kwh.join(hf[["run_frac", "temp", "mode"]], how="inner")
    joined = joined[joined["run_frac"].notna() & joined["kwh"].notna()]
    if len(joined) < 24 or float(joined["run_frac"].std()) < 0.05:
        return None

    y = joined["kwh"].to_numpy(dtype=float)
    r = joined["run_frac"].to_numpy(dtype=float)
    X = np.column_stack([np.ones_like(r), r])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "n_hours": int(len(joined)),
        "baseload_kw": round(max(float(beta[0]), 0.0), 2),
        "avg_hp_kw": round(max(float(beta[1]), 0.0), 2),
        "r2": round(float(r2), 3),
        "total_kwh": round(float(y.sum()), 1),
        "est_hp_kwh": round(float(max(float(beta[1]), 0.0) * r.sum()), 1),
    }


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

    with conn:
        t0, t1 = int(df.index[0].timestamp()), int(df.index[-1].timestamp()) + 3599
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
    import json

    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("CSV has no data rows")
    reader = csv.reader(io.StringIO("\n".join(lines)))
    headers = next(reader, [])
    date_i = _pick_col(headers, ("date", "day", "read date"))
    kwh_i = _pick_col(headers, _KWH_COLS)
    if date_i is None or kwh_i is None:
        raise ValueError("daily CSV must contain date and kWh columns")

    daily_map: dict[str, float] = {}
    for rec in reader:
        if len(rec) <= max(date_i, kwh_i):
            continue
        raw_d = rec[date_i].strip()
        raw_k = rec[kwh_i].strip().replace(",", "")
        try:
            iso = pd.Timestamp(raw_d).date().isoformat()
            val = float(raw_k)
        except (TypeError, ValueError):
            continue
        if np.isfinite(val) and 0.0 <= val <= 500.0:
            daily_map[iso] = val
    if not daily_map:
        raise ValueError("no valid daily kWh rows found in CSV")

    matched_kwh: list[float] = []
    matched_h: list[float] = []
    for d, raw_json, cov in conn.execute("SELECT date, data_json, coverage_pct FROM day ORDER BY date").fetchall():
        if d not in daily_map or not cov or cov < 95.0 or not raw_json:
            continue
        try:
            rec = json.loads(raw_json)
        except ValueError:
            continue
        matched_kwh.append(daily_map[d])
        matched_h.append(float(rec.get("runtime_heat_min") or 0.0) / 60.0)

    est = None
    if len(matched_kwh) >= 14:
        y = np.asarray(matched_kwh, dtype=float)
        h = np.asarray(matched_h, dtype=float)
        if float(h.std()) >= 0.5:
            X = np.column_stack([np.ones_like(h), h])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            yhat = X @ beta
            ss_res = float(np.sum((y - yhat) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            hp_kw = float(beta[1])
            baseload = max(float(beta[0]), 0.0)
            est = {
                "n_days": int(len(y)),
                "baseload_kwh_day": round(baseload, 1),
                "avg_hp_kw": round(max(hp_kw, 0.0), 2),
                "r2": round(float(r2), 3),
                "mean_kwh_day": round(float(y.mean()), 1),
                "mean_heat_h_day": round(float(h.mean()), 2),
            }
            if 0.3 <= hp_kw <= 15.0 and r2 >= 0.15:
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
        sample = "\n".join(lines[:5]).lower()
        has_time = any(tok in sample for tok in (":", "am", "pm", "hour", "datetime", "date/time", "timestamp"))
        if not has_time:
            return import_daily_csv(conn, text)
    try:
        return import_hourly_csv(conn, text, tz=tz)
    except ValueError:
        return import_daily_csv(conn, text)


def scan_import_folder(conn: sqlite3.Connection, folder: Path) -> list[dict]:
    """Auto-import any ``*.csv`` dropped into ``folder`` and archive processed files to ``folder/done/``."""
    if not folder.is_dir():
        return []
    done_dir = folder / "done"
    results: list[dict] = []
    for path in sorted(folder.glob("*.csv")):
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            res = import_hourly_csv(conn, text)
            done_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(done_dir / path.name))
            res["file"] = path.name
            results.append(res)
            log.info("auto-imported SmartHub CSV %s (%d hours)", path.name, res["hours"])
        except Exception as exc:
            log.warning("skipped CSV %s in imports folder: %s", path.name, exc)
    return results
