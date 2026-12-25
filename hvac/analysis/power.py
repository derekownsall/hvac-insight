"""Measured electricity from the ``power(ts, circuit, watts)`` table: energy, cost, and what the draw says.

Integration. A reading holds until the next one. When the next one is more than ``MAX_GAP_S`` (10 minutes) later, the
time between them is *missing*: not zero, and nothing is extrapolated over it (nor after the last reading). Every total
is what was measured, shown with the share of the time it covers. A negative reading on the heat pump or air handler
(a reversed clamp, noise) is treated as missing; on the whole home it is kept (solar export).

Cost is kWh times ``tariff.price_per_kwh`` of that local day, None when no price is known.

The analyses (registered with the engine as ``power``):

* running watts against outdoor temperature, binned, and compressor load: running watts relative to the unit's own
  observed maximum (the 99.5th percentile, so one start-up spike does not set it). Runtime alone misses the modulation
  of a variable-speed compressor. "Running" is a draw of at least ``max(150 W, 8% of the maximum)``.
* a heating and a cooling energy baseline, kWh per degree-day, fitted by ``changepoint.fit_heating`` / ``fit_cooling``
  (balance point and bootstrap intervals) with kWh in place of runtime; refused below ``MIN_BASELINE_DAYS`` usable days.
  The cooling one also needs cooling to have run on ``MIN_COOLING_RUN_DAYS`` of them (mild days with nothing running
  count as "cooling" season in the day table, and idle draw alone is not a cooling baseline).
* rising draw: the latest ``RECENT_DAYS`` running days against the unit's own earlier days *at the same outdoor
  temperature* (each hour against the baseline hours within ``MATCH_F``). The flag needs a change that is both large
  (``RISE_MIN``), clear (one-sided 99.5% on daily values, widened for day-to-day autocorrelation) and present in both
  halves of the recent days, so unchanged equipment rarely trips it. It is a sign to look, not a diagnosis.
* standby watts when idle.

Heat delivered is not measured, so no efficiency (COP) figure is claimed here.
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats as sps

from hvac import tariff
from hvac.analysis import changepoint
from hvac.analysis.frames import local_day_bounds, secs
from hvac.analysis.stats import AnalysisResult, lag1_autocorr
from hvac.sources.base import CIRCUITS

if TYPE_CHECKING:  # pragma: no cover
    from hvac.analysis.engine import EngineInput

KIND = "power"
WINDOW_DAYS = 365
NO_MONITOR = "no power monitor yet"
DEFAULT_TZ = "America/New_York"

MAX_GAP_S = 600
RECENT_WINDOW_DAYS = 30

RUNNING_MIN_W = 150.0
RUNNING_SHARE = 0.08           # ... or this share of the observed maximum, whichever is larger
AIR_IDLE_W = 30.0              # the air handler is idle below this
MAX_QUANTILE = 0.995
MIN_LOAD_HOURS = 10.0
BIN_F = 5
BIN_MIN_RUN_S = 600
BIN_MIN_HOURS = 3

MIN_BASELINE_DAYS = 14
BASELINE_COVERAGE = 0.95       # a day's energy counts only when the monitor covered this much of it
MIN_COOLING_RUN_DAYS = 5       # ... and cooling must have run on this many of the cooling baseline's days
ENERGY_UNOBSERVED_B0_MAX = 1.5 # max standby kWh/day when no flat-side days were observed (avoids 20 kWh/day intercept)

RECENT_DAYS = 14               # running days compared ...
BASE_MIN_DAYS = 30             # ... against at least this many earlier ones
BASE_MAX_DAYS = 120            # the earliest ones: a later, already changed stretch must not become the baseline
HOUR_MIN_RUN_S = 900
DAY_MIN_HOURS = 2
MATCH_F = 2.5
MATCH_MIN_HOURS = 10
MATCH_MIN_DAYS = 3
MIN_RECENT_MATCHED = 10
MIN_BASE_MATCHED = 20
RISE_MIN = 0.10
HALF_MIN = 0.05
SD_FLOOR = 0.02

HEATING_CIRCUITS = ("heat_pump", "air_handler")
_NEEDS_HEAT_PUMP = "this needs a monitor on the heat pump's own circuit; no readings from it are available"


# ---------------------------------------------------------------------------------- reading and integrating
def has_data(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM power LIMIT 1").fetchone() is not None


def _first_ts(conn: sqlite3.Connection, circuit: str) -> int | None:
    return conn.execute("SELECT MIN(ts) FROM power WHERE circuit = ?", (circuit,)).fetchone()[0]


def load_power(conn: sqlite3.Connection, circuit: str, start, end) -> tuple[np.ndarray, np.ndarray]:
    """(epoch seconds, watts) of one circuit around [start, end], sorted, one reading per second (the last stored).
    Unusable readings are NaN, so the time they would cover counts as missing."""
    a, b = int(pd.Timestamp(start).timestamp()) - MAX_GAP_S, int(pd.Timestamp(end).timestamp()) + MAX_GAP_S
    rows = conn.execute(
        "SELECT ts, watts FROM power WHERE circuit = ? AND ts BETWEEN ? AND ? ORDER BY ts, rowid", (circuit, a, b)
    ).fetchall()
    if not rows:
        return np.empty(0), np.empty(0)
    data = np.array([tuple(r) for r in rows], dtype="float64")
    ts, watts = data[:, 0], data[:, 1]
    keep = np.append(ts[1:] != ts[:-1], True)
    ts, watts = ts[keep], watts[keep]
    bad = ~np.isfinite(watts)
    if circuit != "whole_home":
        bad |= watts < 0
    return ts, np.where(bad, np.nan, watts)


def integrate(ts: np.ndarray, watts: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(kWh, covered seconds) in each [edges[i], edges[i+1]): a reading holds until the next one, unless that is more
    than ``MAX_GAP_S`` later or the reading is NaN, in which case the stretch is not covered."""
    n = max(len(edges) - 1, 0)
    if len(ts) < 2:
        return np.zeros(n), np.zeros(n)
    dt = np.diff(ts)
    ok = (dt > 0) & (dt <= MAX_GAP_S) & np.isfinite(watts[:-1])
    cum_s = np.concatenate([[0.0], np.cumsum(np.where(ok, dt, 0.0))])
    cum_j = np.concatenate([[0.0], np.cumsum(np.where(ok, np.nan_to_num(watts[:-1]) * dt, 0.0))])
    return np.diff(np.interp(edges, ts, cum_j)) / 3.6e6, np.diff(np.interp(edges, ts, cum_s))


def _segments(ts: np.ndarray, watts: np.ndarray, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(watts, seconds) of every measured stretch, optionally cut to [start, end]."""
    if len(ts) < 2:
        return np.empty(0), np.empty(0)
    dt = np.diff(ts)
    lo = ts[:-1] if start is None else np.maximum(ts[:-1], start)
    hi = ts[1:] if end is None else np.minimum(ts[1:], end)
    ok = (dt > 0) & (dt <= MAX_GAP_S) & (hi > lo) & np.isfinite(watts[:-1])
    return watts[:-1][ok], (hi - lo)[ok]


def _quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cum, q * cum[-1]), len(values) - 1)])


def hourly(conn: sqlite3.Connection, circuit: str, start, end) -> pd.DataFrame:
    """Per UTC hour in [start, end): ``kwh`` (NaN when nothing was measured) and ``covered_s``."""
    index = pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end), freq="1h", inclusive="left", name="ts")
    ts, watts = load_power(conn, circuit, start, end)
    edges = np.append(secs(index), secs(index)[-1] + 3600) if len(index) else np.empty(0)
    kwh, covered = integrate(ts, watts, edges)
    return pd.DataFrame({"kwh": np.where(covered > 0, kwh, np.nan), "covered_s": covered}, index=index)


def _daily(ts, watts, first: date, last: date, tz: str) -> pd.DataFrame:
    dates = pd.date_range(first, last, freq="D", name="date")
    bounds = [local_day_bounds(d, tz) for d in dates]
    if not bounds:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in ("kwh", "covered_s", "coverage", "start", "end")}, index=dates)
    edges = np.array([a.timestamp() for a, _ in bounds] + [bounds[-1][1].timestamp()])
    kwh, covered = integrate(ts, watts, edges)
    return pd.DataFrame({"kwh": np.where(covered > 0, kwh, np.nan), "covered_s": covered, "coverage": covered / np.diff(edges),
                         "start": edges[:-1], "end": edges[1:]}, index=dates)


def daily(conn: sqlite3.Connection, circuit: str, first: date, last: date, tz: str) -> pd.DataFrame:
    """Per local day from ``first`` to ``last``: ``kwh`` (NaN when nothing was measured), ``covered_s`` and
    ``coverage`` (share of the day's real length)."""
    a, b = local_day_bounds(first, tz)[0], local_day_bounds(last, tz)[1]
    ts, watts = load_power(conn, circuit, a, b)
    return _daily(ts, watts, first, last, tz)[["kwh", "covered_s", "coverage"]]


# ---------------------------------------------------------------------------------- cost and summaries
def _tz(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except Exception:
        return ZoneInfo(DEFAULT_TZ)


def _prices(conn: sqlite3.Connection, dates) -> list[float | None]:
    return [tariff.price_per_kwh(conn, pd.Timestamp(d).date()) for d in dates]


def _total(values) -> float | None:
    """The sum; None when there is nothing to add or any part is unknown."""
    values = list(values)
    return None if not values or any(v is None for v in values) else float(sum(values))


def _circuit_days(conn: sqlite3.Connection, now: pd.Timestamp, tz: str, first: date) -> dict[str, pd.DataFrame]:
    """Per circuit that measured anything since ``first``: daily energy up to ``now``, with ``expected_s`` (the part of
    the day since the monitor's first reading and before now) and ``cost``."""
    last = now.tz_convert(tz).date()
    out = {}
    for circuit in CIRCUITS:
        since = _first_ts(conn, circuit)
        if since is None:
            continue
        ts, watts = load_power(conn, circuit, local_day_bounds(first, tz)[0], now)
        upto = ts <= now.timestamp()
        d = _daily(ts[upto], watts[upto], first, last, tz)
        if not d["covered_s"].sum() > 0:
            continue
        d["expected_s"] = np.maximum(np.minimum(d["end"], now.timestamp()) - np.maximum(d["start"], since), 0.0)
        price = _prices(conn, d.index)
        d["cost"] = pd.Series([None if p is None or np.isnan(k) else k * p for k, p in zip(d["kwh"], price)], index=d.index, dtype="object")
        out[circuit] = d
    return out


def _sum(d: pd.DataFrame) -> dict:
    """Totals of a slice of one circuit's daily rows."""
    measured = d[d["covered_s"] > 0]
    expected = float(d["expected_s"].sum())
    return {
        "kwh": float(measured["kwh"].sum()) if len(measured) else None,
        "cost": _total(measured["cost"]),
        "coverage": min(float(d["covered_s"].sum()) / expected, 1.0) if expected > 0 else None,
        "days_measured": int(len(measured)),
        "since": measured.index[0].date().isoformat() if len(measured) else None,
    }


def _headline(circuits: dict[str, dict]) -> dict | None:
    """The one total to say first: heat pump plus air handler, else the whole home (which contains them, so they are
    never added to it)."""
    if "heat_pump" in circuits:
        used = [c for c in HEATING_CIRCUITS if c in circuits]
        label = "Heat pump and air handler" if len(used) == 2 else "Heat pump"
    elif "whole_home" in circuits:
        used, label = ["whole_home"], "Whole house"
    elif "air_handler" in circuits:
        used, label = ["air_handler"], "Air handler"
    else:
        return None
    coverage = [circuits[c]["coverage"] for c in used if circuits[c]["coverage"] is not None]
    return {
        "label": label, "circuits": used, "kwh": _total(circuits[c]["kwh"] for c in used),
        "cost": _total(circuits[c]["cost"] for c in used), "coverage": min(coverage) if coverage else None,
        "since": min(circuits[c]["since"] for c in used),
    }


def recent_summary(conn: sqlite3.Connection, now: pd.Timestamp, tz: str, days: int = RECENT_WINDOW_DAYS) -> dict:
    """The last ``days`` local days (today included): totals per circuit, the headline total and the daily rows."""
    last = now.tz_convert(tz).date()
    first = last - timedelta(days=days - 1)
    per = _circuit_days(conn, now, tz, first)
    circuits = {c: _sum(d) for c, d in per.items()}
    rows = []
    for i, day in enumerate(pd.date_range(first, last, freq="D")):
        row: dict = {"date": day.date().isoformat(), "kwh": {}, "cost": {}, "coverage": {}}
        for c, d in per.items():
            r = d.iloc[i]
            row["kwh"][c] = None if np.isnan(r["kwh"]) else float(r["kwh"])
            row["cost"][c] = r["cost"]
            row["coverage"][c] = min(float(r["covered_s"] / r["expected_s"]), 1.0) if r["expected_s"] > 0 else None
        rows.append(row)
    return {"first_day": first.isoformat(), "last_day": last.isoformat(), "circuits": circuits, "headline": _headline(circuits), "days": rows}


def months(conn: sqlite3.Connection, now: pd.Timestamp, tz: str) -> list[dict]:
    """kWh, cost and coverage per circuit for each local month of the last year that has readings."""
    per = _circuit_days(conn, now, tz, now.tz_convert(tz).date() - timedelta(days=WINDOW_DAYS))
    by: dict[str, dict] = {}
    for c, d in per.items():
        for month, part in d.groupby(d.index.strftime("%Y-%m")):
            s = _sum(part)
            if not s["days_measured"]:
                continue
            row = by.setdefault(month, {"month": month, "kwh": {}, "cost": {}, "coverage": {}, "days": {}})
            for key, name in (("kwh", "kwh"), ("cost", "cost"), ("coverage", "coverage"), ("days", "days_measured")):
                row[key][c] = s[name]
    return [by[m] for m in sorted(by)]


def last_reading(conn: sqlite3.Connection, now: pd.Timestamp) -> int | None:
    sql = "SELECT MAX(ts) FROM power WHERE circuit = ? AND ts <= ?"   # per circuit, so the index answers it
    found = [conn.execute(sql, (c, int(now.timestamp()))).fetchone()[0] for c in CIRCUITS]
    return max((t for t in found if t is not None), default=None)


def now_summary(conn: sqlite3.Connection, now: pd.Timestamp, tz: str) -> dict | None:
    """What the Now page adds; None without a power monitor. ``watts`` is None when the newest reading is stale."""
    if not has_data(conn):
        return None
    head = recent_summary(conn, now, tz, days=1)["headline"]
    used = head["circuits"] if head else []
    watts = []
    for circuit in used:
        row = conn.execute("SELECT ts, watts FROM power WHERE circuit = ? AND ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
                           (circuit, int(now.timestamp()))).fetchone()
        fresh = row is not None and row[1] is not None and now.timestamp() - row[0] <= MAX_GAP_S
        watts.append(float(row[1]) if fresh else None)
    newest = last_reading(conn, now)
    return {
        "label": head["label"] if head else None, "watts": _total(watts), "today_kwh": head["kwh"] if head else None,
        "today_cost": head["cost"] if head else None, "coverage": head["coverage"] if head else None,
        "last_reading": None if newest is None else newest * 1000,
    }


# ---------------------------------------------------------------------------------- running power
def observed_max(ts: np.ndarray, watts: np.ndarray) -> float | None:
    w, s = _segments(ts, watts)
    return _quantile(w, s, MAX_QUANTILE) if len(w) else None


def running_threshold(max_w: float | None) -> float:
    return max(RUNNING_MIN_W, RUNNING_SHARE * (max_w or 0.0))


def load_distribution(ts: np.ndarray, watts: np.ndarray, max_w: float | None, start: float | None = None, end: float | None = None) -> dict:
    """Share of the running time in each tenth of the unit's own observed maximum draw."""
    w, s = _segments(ts, watts, start, end)
    on = w >= running_threshold(max_w)
    w, s = w[on], s[on]
    hours = float(s.sum()) / 3600
    if hours < MIN_LOAD_HOURS or not max_w:
        return {"ok": False, "message": f"not enough running time yet: {hours:.1f} h of the {MIN_LOAD_HOURS:.0f} h needed"}
    band = np.clip((w / max_w * 10).astype(int), 0, 9)
    total = np.bincount(band, weights=s, minlength=10)
    return {
        "ok": True, "max_w": round(max_w), "running_h": round(hours, 1),
        "bands": [{"from_pct": 10 * i, "share": float(total[i] / s.sum())} for i in range(10)],
        "below_half_share": float(total[:5].sum() / s.sum()),
    }


def standby(ts: np.ndarray, watts: np.ndarray, threshold: float, start, end) -> dict | None:
    """The typical (time-weighted median) draw while idle in [start, end], and the energy it added up to."""
    w, s = _segments(ts, watts, pd.Timestamp(start).timestamp(), pd.Timestamp(end).timestamp())
    idle = w < threshold
    if not idle.any():
        return None
    w, s = w[idle], s[idle]
    return {"watts": round(_quantile(w, s, 0.5), 1), "hours": round(float(s.sum()) / 3600, 1), "kwh": float((w * s).sum()) / 3.6e6}


def running_hours(ts: np.ndarray, watts: np.ndarray, threshold: float, weather_hours: pd.DataFrame) -> pd.DataFrame:
    """Per hour of ``weather_hours`` (columns ``temp``, ``mode_name``): running seconds ``run_s``, mean watts while
    running ``run_w``, and ``mode`` "heat"/"cool" (from the thermostat, else from the temperature)."""
    index = weather_hours.index
    out = pd.DataFrame(index=index)
    out["temp"] = weather_hours["temp"] if "temp" in weather_hours.columns else np.nan
    edges = np.append(secs(index), secs(index)[-1] + 3600) if len(index) else np.empty(0)
    kwh, run_s = integrate(ts, np.where(watts >= threshold, watts, np.nan), edges)
    out["run_s"] = run_s
    out["run_w"] = np.where(run_s > 0, kwh * 3.6e6 / np.where(run_s > 0, run_s, 1), np.nan)
    said = weather_hours["mode_name"] if "mode_name" in weather_hours.columns else pd.Series("unknown", index=index)
    by_temp = np.where(out["temp"] < 55, "heat", np.where(out["temp"] > 70, "cool", None))
    out["mode"] = np.where(said == "heat", "heat", np.where(said == "cool", "cool", by_temp))
    return out


def temperature_bins(hours: pd.DataFrame) -> list[dict]:
    """Mean running watts per ``BIN_F`` outdoor band and mode, with the number of hours behind each."""
    h = hours[(hours["run_s"] >= BIN_MIN_RUN_S) & hours["temp"].notna() & hours["mode"].isin(("heat", "cool"))]
    out = []
    for (mode, low), g in h.groupby([h["mode"], (np.floor(h["temp"] / BIN_F) * BIN_F).astype(int)]):
        if len(g) >= BIN_MIN_HOURS:
            out.append({"mode": mode, "from_f": int(low), "watts": float((g["run_w"] * g["run_s"]).sum() / g["run_s"].sum()), "hours": int(len(g))})
    return out


# ---------------------------------------------------------------------------------- energy baselines
def _energy_baseline(
    days: pd.DataFrame,
    season: str,
    *,
    hours: pd.DataFrame | None = None,
    tz: str = "America/New_York",
) -> dict:
    """kWh = base + slope * degree-days past a fitted balance point, on the usable days of ``season``."""
    need = ["out_mean", "kwh", "season", "excluded_reason"]
    cooling = season == "cooling"
    use = days if set(need) <= set(days.columns) else pd.DataFrame(columns=need)
    use = use[(use["season"] == season) & use["excluded_reason"].isna() & use["kwh"].notna() & use["out_mean"].notna()]
    n = int(len(use))
    # ``ran``: the days the equipment actually cooled, so a page can stay quiet about cooling in a winter-only record
    extra = {"ran": int((use["runtime_cool_min"] > 0).sum()) if "runtime_cool_min" in use.columns else 0} if cooling else {}
    refuse = lambda message: {"ok": False, "n": n, "needed": MIN_BASELINE_DAYS, "message": message, **extra}  # noqa: E731
    if n < MIN_BASELINE_DAYS:
        return refuse(f"only {n} usable {season} days of the {MIN_BASELINE_DAYS} needed (a day counts when the monitor covered it)")
    if cooling and extra["ran"] < MIN_COOLING_RUN_DAYS:
        return refuse(f"only {extra['ran']} of the measured days had any cooling; {MIN_COOLING_RUN_DAYS} are needed")
    # Preserve weather/indoor covariates when available so wind, solar, snow, moisture and hourly degree-days are used
    cov_candidates = [
        "out_mean", "out_eff", "house_mean", "indoor_mean", "setpoint_mean",
        "wind_mean", "sun_kwh", "wall_s_kwh", "snow_depth_mean", "season", "excluded_reason",
    ] + (["out_w"] if cooling else [])
    columns = [c for c in cov_candidates if c in use.columns]
    y = "runtime_cool_min" if cooling else "runtime_heat_min"
    fit = (changepoint.fit_cooling if cooling else changepoint.fit_heating)(
        use[columns].assign(**{y: use["kwh"].astype("float64")}),
        hours=hours,
        tz=tz,
        b0_max=ENERGY_UNOBSERVED_B0_MAX,
    )
    if not fit.ok:
        return refuse(str(fit.refusal).replace("runtime", "energy use"))
    interval = lambda k: list(fit.intervals[k]) if k in fit.intervals else None  # noqa: E731
    slope = "heat_gain_index" if cooling else "heat_loss_index"
    return {
        "ok": True, "n": int(fit.n), "grade": fit.grade, "early": bool(fit.details.get("early")),
        "kwh_per_dd": fit.values.get(slope), "kwh_per_dd_interval": interval(slope),
        "balance_point": fit.values.get("balance_point"), "balance_point_interval": interval("balance_point"),
        "base_kwh": fit.values.get("b0"), **extra,
        "points": [{"date": pd.Timestamp(d).date().isoformat(), "out_mean": float(o), "kwh": float(k)}
                   for d, o, k in zip(use.index, use["out_mean"], use["kwh"])],
    }


def heating_baseline(days: pd.DataFrame, *, hours: pd.DataFrame | None = None, tz: str = "America/New_York") -> dict:
    """kWh = base + slope * degree-days below a fitted balance point. ``days``: ``out_mean``, ``kwh`` (NaN when the
    monitor did not cover the day), ``season``, ``excluded_reason``."""
    return _energy_baseline(days, "heating", hours=hours, tz=tz)


def cooling_baseline(days: pd.DataFrame, *, hours: pd.DataFrame | None = None, tz: str = "America/New_York") -> dict:
    """The mirror: kWh = base + slope * degree-days above a fitted balance point, on cooling days. ``days`` as for
    ``heating_baseline``, plus ``runtime_cool_min`` and (when known) ``out_w``."""
    return _energy_baseline(days, "cooling", hours=hours, tz=tz)


# ---------------------------------------------------------------------------------- rising draw
def _matched_days(q: pd.DataFrame, base: pd.DataFrame) -> pd.Series:
    """Per day of ``q``: its draw relative to the baseline hours at the same outdoor temperature (0.1 = 10% more).
    A day's own hours never serve as its baseline. Days with too few matched hours are left out."""
    if len(q) == 0 or len(base) == 0:
        return pd.Series(dtype="float64")
    near = np.abs(q["temp"].to_numpy()[:, None] - base["temp"].to_numpy()[None, :]) <= MATCH_F
    near &= q["day"].to_numpy()[:, None] != base["day"].to_numpy()[None, :]
    weight = base["run_s"].to_numpy()
    codes, _ = pd.factorize(base["day"])
    one_hot = np.zeros((len(base), codes.max() + 1))
    one_hot[np.arange(len(base)), codes] = 1.0
    enough = (near.sum(axis=1) >= MATCH_MIN_HOURS) & (((near.astype("float64") @ one_hot) > 0).sum(axis=1) >= MATCH_MIN_DAYS)
    total = near.astype("float64") @ weight
    expected = (near.astype("float64") @ (weight * base["run_w"].to_numpy())) / np.where(total > 0, total, 1.0)
    m = q[enough].assign(expected=expected[enough])
    m = m.assign(got=m["run_w"] * m["run_s"], want=m["expected"] * m["run_s"])
    g = m.groupby("day")[["got", "want"]].sum()
    g = g[m.groupby("day").size() >= DAY_MIN_HOURS]
    return (g["got"] / g["want"] - 1.0).sort_index()


def rising_draw(hours: pd.DataFrame, tz: str) -> dict:
    """Is the running draw higher than the unit's own earlier draw at the same outdoor temperature? ``hours``: UTC
    index, ``temp``, ``run_w``, ``run_s``. See the module note for the rule."""
    h = hours[(hours["run_s"] >= HOUR_MIN_RUN_S) & hours["temp"].notna() & hours["run_w"].notna()][["temp", "run_w", "run_s"]]
    h = h.assign(day=pd.DatetimeIndex(h.index).tz_convert(tz).tz_localize(None).normalize())
    counts = h.groupby("day").size()
    days = counts[counts >= DAY_MIN_HOURS].index.sort_values()
    need = BASE_MIN_DAYS + RECENT_DAYS
    if len(days) < need:
        return {"ok": False, "message": f"only {len(days)} days with running time so far; {need} are needed "
                                        f"({BASE_MIN_DAYS} to learn the unit's normal draw and the latest {RECENT_DAYS} to compare)"}
    recent_days = days[-RECENT_DAYS:]
    base_days = days[:-RECENT_DAYS][:BASE_MAX_DAYS]
    base = h[h["day"].isin(base_days)]
    recent = _matched_days(h[h["day"].isin(recent_days)], base)
    earlier = _matched_days(base, base)
    if len(recent) < MIN_RECENT_MATCHED or len(earlier) < MIN_BASE_MATCHED:
        return {"ok": False, "message": f"only {len(recent)} of the latest {RECENT_DAYS} running days were at outdoor temperatures "
                                        f"the earlier days had seen; {MIN_RECENT_MATCHED} are needed to compare like with like"}
    diff = float(recent.mean() - earlier.mean())
    rho = min(max(lag1_autocorr(earlier.to_numpy(), dates=earlier.index), 0.0), 0.8)
    var = max(float(earlier.std()), SD_FLOOR) ** 2 / len(earlier) + max(float(recent.std()), SD_FLOOR) ** 2 / len(recent)
    se = float(np.sqrt(var * (1 + rho) / (1 - rho)))
    dof = len(recent) - 1
    margin = float(sps.t.ppf(0.95, dof)) * se
    half = len(recent) // 2
    both = min(recent.iloc[:half].mean(), recent.iloc[half:].mean()) - earlier.mean() >= HALF_MIN
    rising = bool(diff >= RISE_MIN and diff - float(sps.t.ppf(0.995, dof)) * se > 0 and both)
    iso = lambda d: pd.Timestamp(d).date().isoformat()  # noqa: E731
    return {
        "ok": True, "rising": rising, "change_pct": diff * 100, "interval": [(diff - margin) * 100, (diff + margin) * 100],
        "recent_days": int(len(recent)), "baseline_days": int(len(earlier)),
        "recent_from": iso(recent.index[0]), "recent_to": iso(recent.index[-1]),
        "baseline_from": iso(earlier.index[0]), "baseline_to": iso(earlier.index[-1]),
    }


# ---------------------------------------------------------------------------------- the registered analysis
AUX_DOMINATED_MIN = 15.0


def _aux_dominated_dates(conn: sqlite3.Connection, days: pd.DataFrame, tz: str, first, last) -> set[pd.Timestamp]:
    """Local dates with >= AUX_DOMINATED_MIN minutes of auxiliary/backup heat when ``backup_heat != 'none'``."""
    row = conn.execute("SELECT value FROM setting WHERE key = 'backup_heat'").fetchone()
    backup = (row[0] if row is not None and row[0] is not None else "none").strip().lower()
    if backup in ("", "none"):
        return set()
    dom: set[pd.Timestamp] = set()
    if "runtime_aux_min" in days.columns:
        aux_col = pd.to_numeric(days["runtime_aux_min"], errors="coerce").fillna(0.0)
        dom.update(pd.DatetimeIndex(days.index[aux_col >= AUX_DOMINATED_MIN]).normalize())
    tz_obj = _tz(tz)
    s_ts = int(local_day_bounds(first, tz_obj)[0].timestamp())
    e_ts = int(local_day_bounds(last, tz_obj)[1].timestamp())
    per_day: dict[pd.Timestamp, float] = {}
    for a_ts, b_ts in conn.execute(
        "SELECT start_ts, COALESCE(end_ts, ?) FROM cycle WHERE aux = 1 AND start_ts < ? AND COALESCE(end_ts, ?) > ?",
        (e_ts, e_ts, e_ts, s_ts),
    ):
        lo, hi = max(int(a_ts), s_ts), min(int(b_ts), e_ts)
        if hi <= lo:
            continue
        d0 = pd.Timestamp(lo, unit="s", tz="UTC").tz_convert(tz_obj).tz_localize(None).normalize()
        d1 = pd.Timestamp(max(lo, hi - 1), unit="s", tz="UTC").tz_convert(tz_obj).tz_localize(None).normalize()
        for d in pd.date_range(d0, d1, freq="D"):
            da, db = local_day_bounds(d.date(), tz_obj)
            ov = max(0, min(hi, int(db.timestamp())) - max(lo, int(da.timestamp()))) / 60.0
            per_day[d] = per_day.get(d, 0.0) + ov
    dom.update(d for d, mins in per_day.items() if mins >= AUX_DOMINATED_MIN)
    return dom


def _baseline_days(conn: sqlite3.Connection, days: pd.DataFrame, tz: str, end: pd.Timestamp) -> pd.DataFrame:
    """The engine's day rows with ``kwh``: the heat pump plus the air handler when measured, only on days the monitor
    covered and without aux-dominated backup heat days when ``backup_heat != 'none'``."""
    if len(days) == 0:
        return days.assign(kwh=pd.Series(dtype="float64"))
    first, last = pd.Timestamp(days.index[0]).date(), pd.Timestamp(days.index[-1]).date()
    total = None
    for circuit in HEATING_CIRCUITS:
        d = daily(conn, circuit, first, last, tz)
        if not d["covered_s"].sum() > 0:
            continue
        kwh = d["kwh"].where(d["coverage"] >= BASELINE_COVERAGE)
        total = kwh if total is None else total + kwh
    if total is None:
        return days.assign(kwh=np.nan)
    out = days.assign(kwh=total.reindex(pd.DatetimeIndex(days.index)).to_numpy())
    aux_days = _aux_dominated_dates(conn, out, tz, first, last)
    if aux_days:
        hit = pd.DatetimeIndex(out.index).normalize().isin(list(aux_days)) & out["excluded_reason"].isna().to_numpy()
        out.loc[hit, "excluded_reason"] = "backup_heat"
    return out


def run_power(inp: EngineInput) -> AnalysisResult:
    """The ``power`` analysis. Totals cover the last year; the fits and comparisons only the time since the last
    thermostat configuration change (``inp.start``)."""
    conn = inp.conn
    if not has_data(conn):
        return AnalysisResult.refuse(KIND, NO_MONITOR)
    tz = str(_tz(inp.settings.get("tz") or DEFAULT_TZ))
    end = pd.Timestamp(inp.end)
    start = pd.Timestamp(inp.start)
    recent = recent_summary(conn, end, tz)
    by_month = months(conn, end, tz)
    if not by_month:
        return AnalysisResult.refuse(KIND, "no power readings in the last year")

    ts, watts = load_power(conn, "heat_pump", start, end)
    ts, watts = ts[ts <= end.timestamp()], watts[ts <= end.timestamp()]
    w, s = _segments(ts, watts, start.timestamp(), end.timestamp())
    idle: dict = {}
    bins: list = []
    load = baseline = baseline_cool = rising = rising_cool = {"ok": False, "message": _NEEDS_HEAT_PUMP}
    max_w = None
    since30 = end - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    if len(w):
        max_w = _quantile(w, s, MAX_QUANTILE)
        threshold = running_threshold(max_w)
        hours = running_hours(ts, watts, threshold, inp.hours)
        bins = temperature_bins(hours)
        load = load_distribution(ts, watts, max_w, start.timestamp(), end.timestamp())
        measured = _baseline_days(conn, inp.days, tz, end)
        baseline = heating_baseline(measured, hours=inp.hours, tz=tz)
        baseline_cool = cooling_baseline(measured, hours=inp.hours, tz=tz)
        rising = rising_draw(hours[hours["mode"] == "heat"], tz)
        rising_cool = rising_draw(hours[hours["mode"] == "cool"], tz)
        idle_hp = standby(ts, watts, threshold, since30, end)
        if idle_hp:
            idle["heat_pump"] = idle_hp
    air_ts, air_w = load_power(conn, "air_handler", since30, end)
    idle_air = standby(air_ts, air_w, AIR_IDLE_W, since30, end)
    if idle_air:
        idle["air_handler"] = idle_air

    head = recent["headline"]
    values = {
        "kwh_30d": head["kwh"] if head else None, "cost_30d": head["cost"] if head else None,
        "standby_w": idle.get("heat_pump", {}).get("watts"), "observed_max_w": None if max_w is None else round(max_w),
        "kwh_per_dd": baseline.get("kwh_per_dd"), "rising_pct": rising.get("change_pct"),
        "kwh_per_dd_cool": baseline_cool.get("kwh_per_dd"),
    }
    intervals = {}
    for key, pair in (("kwh_per_dd", baseline.get("kwh_per_dd_interval")), ("balance_point", baseline.get("balance_point_interval")),
                      ("rising_pct", rising.get("interval")),
                      ("kwh_per_dd_cool", baseline_cool.get("kwh_per_dd_interval"))):
        if pair:
            intervals[key] = (pair[0], pair[1])
    measured_days = max((sum(m["days"].get(c, 0) for m in by_month) for c in CIRCUITS), default=0)
    return AnalysisResult(
        kind=KIND, ok=True, n=int(measured_days), grade=baseline.get("grade") or baseline_cool.get("grade", "insufficient"), values=values, intervals=intervals,
        details={"recent": recent, "months": by_month, "bins": bins, "load": load, "baseline": baseline, "baseline_cool": baseline_cool, "rising": rising,
                 "rising_cool": rising_cool, "standby": idle},
    )
