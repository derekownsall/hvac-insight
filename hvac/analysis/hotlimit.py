"""Hot limit, hold time and the 7-day "will it keep up" forecast for cooling: the mirror of ``coldlimit``.

Two independent estimates of the outdoor temperature above which the heat pump can no longer hold the cooling
setpoint (hot limit):

* ``empirical``: the hours the house actually lived through. Hours with the sun up (the sun's heat is part of what
  the cooling has to remove on a hot day, so a limit read from nights would be too hopeful) in cooling with the
  outdoor temperature above the cooling balance point, the setpoint held at the comfort setpoint and not within
  ``RECOVERY_GRACE_H`` hours of the setpoint being lowered. The 0.9-quantile line of the fraction of the hour the
  equipment ran against the outdoor temperature; the limit is where it reaches 1.0, with a bootstrap over blocks
  of local days. Below 100 qualifying hours, or 12 hours above 85 F, it refuses.
* ``physical``: the fitted thermal model (``rc_cool``). In steady state the heat getting in,
  ``k_ua (To - setpoint) + g_day + sun``, equals what the heat pump removes,
  ``-(q0 + q1 (To - 32) + q_w (W - w_ref))``. The main value uses the sun and outdoor moisture ``W`` of the sunny
  afternoons recorded; a second one has no sun.

``hold_time`` runs the model with the cooling off, and ``forecast`` runs the next 7 days of the weather forecast
under the setpoints of the same hours one week earlier. Catching up after the setpoint was lowered is normal, so
those hours do not count as a shortfall.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from hvac import config
from hvac.analysis import coldlimit, rc_model, towt
from hvac.analysis.frames import as_utc_ts
from hvac.analysis.humidity import moisture_gkg
from hvac.analysis.stats import AnalysisResult, bootstrap_interval
from hvac.analysis.direction import AUTO, MARKS, effective_mode_name

EMPIRICAL = "hot_limit_emp"
PHYSICAL = "hot_limit_phys"
DEFAULT_TZ = coldlimit.DEFAULT_TZ

MIN_HOURS = 100                 # daytime cooling hours above the balance point
MIN_HOT_HOURS = 12              # of which this many above HOT_F
HOT_F = 85.0
DEFAULT_BALANCE_F = 65.0        # when the cooling change-point model has not run (or is only an early estimate)
HOLD_RISE_F = 10.0
DEFICIT_ALERT_F = coldlimit.DEFICIT_ALERT_F
MIN_SUN_HOURS = 24              # afternoon hours of weather needed to say what a sunny afternoon is
SEASON_HIGH_F = 75.0            # mode off/auto and nothing run lately: a forecast this warm means cooling weather
RUN_LOOKBACK_DAYS = 14
_SUN = ("wall_n", "wall_e", "wall_s", "wall_w", "ghi")
_NOTE_PHYS = (
    "removed heat is learned from normal cycling, so the true full-speed limit may be hotter (this estimate is conservative)"
)


# ---------------------------------------------------------------------------------- season
def cooling_weather(conn, now) -> bool:
    """True when the question of the moment is heat, not cold: the thermostat is set to cool; or, when it is off or
    on auto, the equipment last ran to cool, or (nothing run lately) the next 24 hours reach ``SEASON_HIGH_F``."""
    now = as_utc_ts(now)
    now_s = int(now.timestamp())
    row = conn.execute("SELECT mode, action_source FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (now_s,)).fetchone()
    if row is None:
        return False
    mode = effective_mode_name(row["mode"], None)   # auto is judged by what last ran, below
    if mode in ("heat", "cool"):
        return mode == "cool"
    ran = conn.execute(
        "SELECT mode, action_source FROM sample WHERE ts <= ? AND ts > ? AND equipment_status = 1"
        " AND (mode IN (1, 2) OR (mode = ? AND action_source IN (?, ?))) ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s, now_s - RUN_LOOKBACK_DAYS * 86400, AUTO, *MARKS),
    ).fetchone()
    if ran is not None:
        return effective_mode_name(ran["mode"], ran["action_source"]) == "cool"
    temps = coldlimit.load_forecast_hours(conn, now, now + pd.Timedelta(hours=24))["temp"].dropna()
    return bool(len(temps)) and float(temps.max()) >= SEASON_HIGH_F


# ---------------------------------------------------------------------------------- setpoints
def comfort_setpoint(hours: pd.DataFrame) -> float | None:
    """The cooling setpoint the house is normally held at: the 10th percentile of the recorded cooling setpoints
    (so raising it while away does not raise it), rounded to half a degree."""
    if len(hours) == 0 or not {"cool_sp", "mode_name"} <= set(hours.columns):
        return None
    sp = pd.to_numeric(hours.loc[hours["mode_name"] == "cool", "cool_sp"], errors="coerce").dropna()
    if len(sp) == 0:
        return None
    return round(float(np.percentile(sp, 10)) * 2) / 2


def _held_at_comfort(hours: pd.DataFrame) -> pd.Series:
    """True for hours at the comfort setpoint (within ``HELD_SP_F``) at the start of the hour and of the next one,
    and not within ``RECOVERY_GRACE_H`` hours of the setpoint being lowered (catching up runs flat out)."""
    idx = pd.DatetimeIndex(hours.index)
    comfort = comfort_setpoint(hours)
    if "cool_sp" not in hours.columns or comfort is None:
        return pd.Series(True, index=idx)
    sp = pd.Series(pd.to_numeric(hours["cool_sp"], errors="coerce").to_numpy(dtype="float64"), index=idx)
    one = pd.Timedelta(hours=1)
    nxt = sp.reindex(idx + one).to_numpy()
    nxt = np.where(np.isfinite(nxt), nxt, sp.to_numpy())
    near = coldlimit.HELD_SP_F
    held = (np.abs(sp.to_numpy() - comfort) <= near) & (np.abs(nxt - comfort) <= near)
    fall = (sp.reindex(idx - one).to_numpy() - sp) >= coldlimit.RAISE_F
    recovering = np.zeros(len(idx), dtype=bool)
    for k in range(-1, coldlimit.RECOVERY_GRACE_H):
        recovering |= fall.reindex(idx - k * one, fill_value=False).to_numpy(dtype=bool)
    return pd.Series(held & ~recovering, index=idx)


# ---------------------------------------------------------------------------------- empirical
def _qualifying(hours: pd.DataFrame, balance_point: float) -> pd.DataFrame:
    """Daytime hours in cooling, known runtime, above the balance point, setpoint held at comfort and not
    catching up: columns ``run_frac`` and ``temp``."""
    need = {"run_frac", "temp", "sun_elevation", "mode_name"}
    if len(hours) == 0 or not need <= set(hours.columns):
        return pd.DataFrame({"run_frac": [], "temp": []}, dtype="float64")
    temp = pd.to_numeric(hours["temp"], errors="coerce")
    ok = (
        (hours["mode_name"] == "cool") & hours["run_frac"].notna() & temp.notna()
        & (pd.to_numeric(hours["sun_elevation"], errors="coerce") > 0) & (temp > balance_point)
        & _held_at_comfort(hours).to_numpy()
    )
    return pd.DataFrame({"run_frac": hours.loc[ok, "run_frac"].astype("float64"), "temp": temp[ok].astype("float64")})


def _quantile_limit(temp: np.ndarray, run: np.ndarray) -> tuple[float, float, float] | None:
    """(limit, intercept, slope) of the 0.9-quantile line, or None when runtime does not rise as it gets hotter."""
    # the heating helper finds lines that fall with temperature, so give it the temperatures mirrored
    got = coldlimit._quantile_limit(-temp, run)
    if got is None:
        return None
    limit, a, b = got
    return -limit, a, -b


def empirical(hours: pd.DataFrame, balance_point: float | None = None, tz: str = DEFAULT_TZ,
              n_boot: int = coldlimit.N_BOOT, seed: int = 0) -> AnalysisResult:
    """Hot limit from the hours themselves (kind ``hot_limit_emp``); see the module note.

    Mirrors ``coldlimit.empirical``: computes both ``continuous_run_f`` (q90 duty reaches 1.0, fitted on hours with
    duty > 0.3 or To > BP + 15 F) and ``cannot_hold_f`` (logistic P=0.5 where run_frac >= 0.98 and indoor >= sp + 1 F
    outside recovery). ``limit_f`` is ``cannot_hold_f`` when available else ``continuous_run_f``."""
    bp = DEFAULT_BALANCE_F if balance_point is None or not math.isfinite(balance_point) else float(balance_point)
    q = _qualifying(hours, bp)
    n, hot = len(q), int((q["temp"] > HOT_F).sum())
    if n < MIN_HOURS or hot < MIN_HOT_HOURS:
        needs = []
        if n < MIN_HOURS:
            needs.append(f"{MIN_HOURS - n} more daytime cooling hours")
        if hot < MIN_HOT_HOURS:
            needs.append(f"{MIN_HOT_HOURS - hot} more hours above {HOT_F:.0f} °F")
        return AnalysisResult.refuse(
            EMPIRICAL, f"{n} daytime cooling hours above {bp:.0f} °F at the usual setting so far (hours set higher, and catching up, do not count), "
                       f"{hot} of them above {HOT_F:.0f} °F; need " + " and ".join(needs), n=n)
    # Filter strictly on predictor temperature above balance point (no dependent-variable run_frac truncation bias)
    q_fit = q[q["temp"] > bp + coldlimit.QUANTILE_TEMP_MARGIN_F]
    if len(q_fit) < 20:
        q_fit = q
    temp, run = q_fit["temp"].to_numpy(), q_fit["run_frac"].to_numpy()
    fitted = _quantile_limit(temp, run)
    if fitted is None:
        return AnalysisResult.refuse(EMPIRICAL, "the heat pump does not run more as it gets hotter in this data, so no limit can be read from it", n=n)
    cont_limit, a, b = fitted
    days = pd.DatetimeIndex(q_fit.index).tz_convert(tz).tz_localize(None).normalize()
    uniques = days.unique()
    day_no = ((days - days.min()) // pd.Timedelta(days=1)).to_numpy() // coldlimit.BOOT_BLOCK_DAYS
    block_codes, block_uniques = pd.factorize(day_no)
    rows_by_block = [np.nonzero(block_codes == k)[0] for k in range(len(block_uniques))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(rows_by_block), len(rows_by_block))
        idx = np.concatenate([rows_by_block[i] for i in pick])
        got = _quantile_limit(temp[idx], run[idx])
        if got is not None:
            draws.append(got[0])
    intervals: dict[str, tuple[float, float]] = {}
    if len(draws) >= 0.8 * n_boot:
        if len(rows_by_block) >= 2:
            lo, hi = bootstrap_interval(draws, cont_limit, len(rows_by_block), level=0.95, robust=True)
        else:
            lo, hi = np.percentile(draws, coldlimit.INTERVAL)
        intervals["continuous_run_f"] = (float(lo), float(hi))

    ch_flags_all = coldlimit._cannot_hold_flags(hours, mode="cool")
    ch_in_q = ch_flags_all.reindex(q.index).to_numpy(dtype="float64")
    ch_n = int(np.sum(np.isfinite(ch_in_q) & (ch_in_q >= 0.5)))
    ch_temp_all = q["temp"].to_numpy()
    ch_res = coldlimit._logistic_limit(ch_temp_all, ch_in_q, direction="hot")
    ch_limit: float | None = None
    ch_reason: str | None = None
    if ch_res[0] is not None:
        ch_limit = ch_res[0]
        limit = ch_limit
        limit_kind = "cannot_hold"
        ch_ok = np.isfinite(ch_temp_all) & np.isfinite(ch_in_q)
        ch_t_fin, ch_y_fin = ch_temp_all[ch_ok], ch_in_q[ch_ok]
        ch_days = pd.DatetimeIndex(q.index[ch_ok]).tz_convert(tz).tz_localize(None).normalize()
        ch_day_no = ((ch_days - ch_days.min()) // pd.Timedelta(days=1)).to_numpy() // coldlimit.BOOT_BLOCK_DAYS
        ch_bc, ch_bu = pd.factorize(ch_day_no)
        ch_rows = [np.nonzero(ch_bc == k)[0] for k in range(len(ch_bu))]
        ch_draws = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(ch_rows), len(ch_rows))
            idx = np.concatenate([ch_rows[i] for i in pick])
            got = coldlimit._logistic_limit(ch_t_fin[idx], ch_y_fin[idx], direction="hot")
            if got[0] is not None:
                ch_draws.append(got[0])
        if len(ch_draws) >= 0.5 * n_boot:
            if len(ch_rows) >= 2:
                lo, hi = bootstrap_interval(ch_draws, ch_limit, len(ch_rows), level=0.95, robust=True)
            else:
                lo, hi = np.percentile(ch_draws, coldlimit.INTERVAL)
            intervals["cannot_hold_f"] = (float(lo), float(hi))
            intervals["limit_f"] = (float(lo), float(hi))
    else:
        ch_reason = ch_res[1]
        limit = cont_limit
        limit_kind = "continuous_run"
        if "continuous_run_f" in intervals:
            intervals["limit_f"] = intervals["continuous_run_f"]

    indoor_w_mean: float | None = None
    if "indoor_temp" in hours.columns and "indoor_rh" in hours.columns:
        sub = hours.loc[q.index]
        p_col = sub["pressure"].to_numpy(dtype="float64") if "pressure" in sub.columns else np.full(len(sub), np.nan)
        iw = moisture_gkg(
            pd.to_numeric(sub["indoor_temp"], errors="coerce").to_numpy(dtype="float64"),
            pd.to_numeric(sub["indoor_rh"], errors="coerce").to_numpy(dtype="float64"),
            p_col,
        )
        iw_ok = np.asarray(iw, dtype="float64")
        iw_ok = iw_ok[np.isfinite(iw_ok)]
        if len(iw_ok):
            indoor_w_mean = float(iw_ok.mean())

    hottest = float(q["temp"].max())
    return AnalysisResult(
        kind=EMPIRICAL, ok=True, n=int(len(uniques)),
        grade=coldlimit._grade_by_width(*intervals["limit_f"]) if "limit_f" in intervals else "insufficient",
        values={
            "limit_f": limit,
            "continuous_run_f": cont_limit,
            "cannot_hold_f": ch_limit,
            "intercept": a,
            "slope_per_f": b,
            "n_hours": float(n),
            "n_hot_hours": float(hot),
            "n_cannot_hold_hours": float(ch_n),
            "hottest_f": hottest,
        },
        intervals=intervals,
        details={
            "limit_kind": limit_kind,
            "continuous_run_f": cont_limit,
            "cannot_hold_f": ch_limit,
            "cannot_hold_hours": ch_n,
            "cannot_hold_reason": ch_reason,
            "q_fit_hours": int(len(q_fit)),
            "indoor_w_gkg_mean": indoor_w_mean,
            "balance_point_f": bp,
            "extrapolated": bool(limit > hottest),
            "boot_draws": len(draws),
            "boot_block_days": coldlimit.BOOT_BLOCK_DAYS,
            "comfort_setpoint_f": comfort_setpoint(hours),
            "note": (
                f"limit_kind={limit_kind}: "
                + ("cannot-hold setpoint limit (logistic P=0.5 where run_frac >= 0.98 and indoor >= sp + 1 F outside recovery)"
                   if limit_kind == "cannot_hold"
                   else "continuous-run temperature (q90 duty reaches 100%; for an inverter this means running continuously, not necessarily falling behind)")
                + ("; hotter than any hour seen so far, so it is an extrapolation" if limit > hottest else "; within the temperatures seen so far")
            ),
        },
    )


# ---------------------------------------------------------------------------------- physical
def _moisture(frame) -> np.ndarray:
    """Outdoor moisture (g/kg) of every row of ``frame`` (or of a dict of columns); NaN where unknown."""
    n = len(frame["temp"])
    col = lambda name: np.asarray(frame[name], dtype="float64") if name in frame else np.full(n, np.nan)  # noqa: E731
    return moisture_gkg(col("temp"), col("rh"), col("pressure"))


def sunny_afternoon(hours: pd.DataFrame, tz: str = DEFAULT_TZ) -> tuple[np.ndarray, float] | None:
    """(sun on wall n, e, s, w, roof in W/m2, outdoor moisture in g/kg or NaN) on a sunny afternoon: the means over
    the brightest quarter of the recorded 12:00-18:00 hours; None without enough weather."""
    if len(hours) == 0 or not set(_SUN) <= set(hours.columns):
        return None
    local = pd.DatetimeIndex(hours.index).tz_convert(tz)
    rows = hours.loc[(local.hour >= 12) & (local.hour < 18), list(_SUN)].apply(pd.to_numeric, errors="coerce").dropna()
    if len(rows) < MIN_SUN_HOURS:
        return None
    bright = rows[rows["ghi"] >= rows["ghi"].quantile(0.75)]
    wet = np.asarray(_moisture(hours.loc[bright.index]), dtype="float64") if "temp" in hours.columns else np.empty(0)
    wet = wet[np.isfinite(wet)]
    return bright.mean().to_numpy(dtype="float64"), float(wet.mean()) if len(wet) else float("nan")


def _limit_from(theta: np.ndarray, setpoint: float, sun: np.ndarray, excess: float = 0.0, wind: float = 0.0) -> np.ndarray:
    """Outdoor temperature where heat getting in equals heat removed, for one parameter vector or a matrix of them
    (rows); NaN where that never happens as it gets hotter, or where the fit would remove no heat there.
    ``excess``: outdoor moisture above the fit's reference (g/kg); ``wind``: wind speed (mph)."""
    th = np.atleast_2d(theta)
    P = rc_model.P
    k = th[:, P["k_ua"]] + th[:, P["k_inf"]] * float(wind)
    gain = th[:, P["g_day"]] + th[:, [P[n] for n in rc_model.SUN_PARAMS]] @ np.asarray(sun, dtype="float64")
    denom = k + th[:, P["q1"]]
    q0 = th[:, P["q0"]] + th[:, P["q_w"]] * excess
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (k * setpoint - gain - q0 + 32.0 * th[:, P["q1"]]) / denom
    removes = q0 + th[:, P["q1"]] * (out - 32.0) < 0
    return np.where((denom > 1e-9) & removes, out, np.nan)


def physical(fit: rc_model.RCFit, setpoint: float, sun: np.ndarray, n_draws: int = coldlimit.N_DRAWS, seed: int = 0,
             out_w: float | None = None, wind: float = 0.0) -> AnalysisResult:
    """Hot limit from the fitted cooling model at ``setpoint`` with ``sun`` on the house, wind ``wind`` mph, and
    outdoor moisture ``out_w`` (g/kg; None: the fit's typical moisture) (kind ``hot_limit_phys``)."""
    theta = fit.theta()
    none = np.zeros(5)
    excess = float(rc_model._excess(out_w, fit.w_ref))
    base = float(_limit_from(theta, setpoint, sun, excess, wind)[0])
    dull = float(_limit_from(theta, setpoint, none, excess, wind)[0])
    if not math.isfinite(base):
        return AnalysisResult.refuse(PHYSICAL, "the fitted cooling never falls behind the heat getting in as it gets hotter, so the model gives no limit")
    sample = coldlimit._sample_theta(fit, n_draws, seed)
    intervals: dict[str, tuple[float, float]] = {}
    for key, s, centre in (("limit_f", sun, base), ("limit_nosun_f", none, dull)):
        d = _limit_from(sample, setpoint, s, excess, wind)
        d = d[np.isfinite(d)]
        if len(d) >= 0.8 * n_draws and math.isfinite(centre):
            lo, hi = np.percentile(d, coldlimit.INTERVAL)
            intervals[key] = (float(lo), float(hi))
    return AnalysisResult(
        kind=PHYSICAL, ok=True, n=int(fit.n_obs),
        grade=coldlimit._grade_by_width(*intervals["limit_f"]) if "limit_f" in intervals else "insufficient",
        values={"limit_f": base, "limit_nosun_f": dull if math.isfinite(dull) else None, "setpoint_f": float(setpoint)},
        intervals=intervals,
        details={"structure": fit.structure, "draws": n_draws, "wind_mph": float(wind), "note": _NOTE_PHYS},
    )


# ---------------------------------------------------------------------------------- hold time
def hold_time(fit: rc_model.RCFit, ti0: float, to: float, sun: np.ndarray, rise_f: float = HOLD_RISE_F) -> float | None:
    """Hours for the house to warm ``rise_f`` degrees from a reading of ``ti0`` with the cooling off, at a constant
    outdoor temperature ``to`` with ``sun`` on it and daytime internal gains; None if it never does in 72 h."""
    n = int(coldlimit.HOLD_MAX_H * 12)
    start = float(ti0) - fit.params["c_off"]
    sim = rc_model.simulate(
        fit, np.full(n, float(to)), np.zeros(n), np.tile(np.asarray(sun, dtype="float64"), (n, 1)), np.full(n, 2),
        np.full(n, float(ti0)), (start, start), "cool", heat_on=False, substeps=1,
    )
    above = np.nonzero(sim.ti >= start + rise_f)[0]
    if len(above) == 0:
        return None
    k = int(above[0])
    if k == 0:
        return 0.0
    lo, hi = sim.ti[k - 1], sim.ti[k]
    frac = ((start + rise_f) - lo) / (hi - lo) if hi > lo else 1.0
    return float((k - 1 + frac) * rc_model.DT_H)


# ---------------------------------------------------------------------------------- forecast
def forecast(
    fit: rc_model.RCFit, model_towt: towt.TowtModel | None, forecast_hours: pd.DataFrame, x0: tuple[float, float],
    setpoint_schedule: pd.Series, start: datetime | None = None, tz: str = DEFAULT_TZ,
) -> pd.DataFrame:
    """As ``coldlimit.forecast`` for cooling. ``over_f = max(0, sim_indoor - setpoint)``; ``recovering`` is within
    ``RECOVERY_GRACE_H`` hours after the setpoint was lowered."""
    if len(forecast_hours) == 0:
        raise ValueError("the forecast has no hours")
    features = list(coldlimit._FEATURES)
    fh = forecast_hours.copy()
    fh.index = pd.DatetimeIndex(fh.index).as_unit("ns")
    if not np.isfinite(fh[features].to_numpy(dtype="float64")).all():
        raise ValueError("the forecast weather is incomplete")
    t0 = fh.index[0] if start is None else as_utc_ts(start).floor("5min").as_unit("ns")
    wet = [c for c in ("rh", "pressure") if c in fh.columns]   # for a fit that counts the moisture in the air
    idx, arr = coldlimit._hourly_to_5min(fh, features + wet, t0)
    sched = setpoint_schedule.astype("float64").sort_index()
    sched.index = pd.DatetimeIndex(sched.index).as_unit("ns")
    sp = sched.reindex(sched.index.union(idx)).ffill().bfill().reindex(idx).to_numpy()
    if not np.isfinite(sp).all():
        raise ValueError("the setpoint schedule is empty")
    sun = np.column_stack([arr["wall_n"], arr["wall_e"], arr["wall_s"], arr["wall_w"], arr["ghi"]])
    sim = rc_model.simulate(fit, arr["temp"], arr["wind"], sun, rc_model._period_of(idx, tz), sp, x0, "cool", index=idx,
                            out_w=_moisture(arr))
    reading = pd.Series(sim.ti + fit.params["c_off"], index=idx)
    hours = fh.index[fh.index >= idx[0].floor("1h")]
    out = pd.DataFrame(index=hours)
    out["temp"], out["wind"], out["ghi"] = fh.loc[hours, "temp"], fh.loc[hours, "wind"], fh.loc[hours, "ghi"]
    out["expected_min"] = towt.forecast_runtime(model_towt, fh.loc[hours]).to_numpy()[:, 0] if model_towt is not None else np.nan
    out["sim_min"] = sim.runtime_min_per_hour.reindex(hours).to_numpy()
    out["setpoint_f"] = pd.Series(sp, index=idx).groupby(idx.floor("1h")).first().reindex(hours).to_numpy()
    out["sim_indoor_f"] = reading.groupby(idx.floor("1h")).mean().reindex(hours).to_numpy()
    out["over_f"] = np.maximum(0.0, out["sim_indoor_f"].to_numpy() - out["setpoint_f"].to_numpy())
    fall = np.diff(out["setpoint_f"].to_numpy(), prepend=out["setpoint_f"].iloc[0]) <= -coldlimit.RAISE_F
    recovering = np.zeros(len(out), dtype=bool)
    for i in np.nonzero(fall)[0]:
        recovering[i:i + coldlimit.RECOVERY_GRACE_H] = True
    out["recovering"] = recovering
    out.index.name = "ts"
    return out


def setpoint_from_history(hours: pd.DataFrame, index: pd.DatetimeIndex, current: float | None = None, days: int = 7) -> pd.Series:
    """The cooling setpoint at each hour of ``index`` taken from the same hour ``days`` days earlier (hours spent in
    cooling only). Hours with no record take the nearest known value, else ``current``."""
    if {"cool_sp", "mode_name"} <= set(hours.columns):
        sp = pd.to_numeric(hours["cool_sp"], errors="coerce").where(hours["mode_name"] == "cool")
    else:
        sp = pd.Series(dtype="float64")
    src = sp.reindex(pd.DatetimeIndex(index) - pd.Timedelta(days=days))
    out = pd.Series(src.to_numpy(), index=index, dtype="float64").ffill().bfill()
    if current is not None:
        out = out.fillna(float(current))
    return out


def _latest_reading(conn, now: pd.Timestamp):
    return conn.execute(
        "SELECT indoor_temp, mode, action_source, cool_sp FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1", (int(now.timestamp()),)
    ).fetchone()


def _stored_fit(conn) -> tuple[rc_model.RCFit | None, str | None]:
    from hvac.analysis import engine

    stored = engine.latest(conn, "rc_cool")
    fit = rc_model.usable_fit(stored, "cool")
    if fit is not None:
        return fit, None
    why = "it has not run yet" if stored is None else (
        (stored.details or {}).get("physics_warning") or stored.refusal or "model confidence is still insufficient"
    )
    return None, f"the cooling thermal model is not available yet ({why})"


def build_forecast(conn, now, tz: str = DEFAULT_TZ, hours: pd.DataFrame | None = None) -> tuple[pd.DataFrame | None, str | None]:
    """(forecast table, None) for the next 7 days of cooling, or (None, reason)."""
    now = as_utc_ts(now)
    fit, why = _stored_fit(conn)
    if fit is None:
        return None, why
    row = _latest_reading(conn, now)
    if row is None or row["indoor_temp"] is None or row["cool_sp"] is None:
        return None, "no thermostat reading is recorded yet"
    if effective_mode_name(row["mode"], row["action_source"]) != "cool":
        return None, "the thermostat is not in cool mode"
    fh = coldlimit._complete_prefix(coldlimit.load_forecast_hours(conn, now, now + pd.Timedelta(days=coldlimit.FORECAST_DAYS)))
    if len(fh) < coldlimit.MIN_FORECAST_H:
        return None, f"the weather forecast reaches only {len(fh)} hour(s) ahead; at least {coldlimit.MIN_FORECAST_H} are needed"
    if hours is None:
        hours = coldlimit._recent_hours(conn, now)
    try:
        model = towt.fit(hours, "cool", tz)
    except ValueError:
        model = None
    schedule = setpoint_from_history(hours, fh.index, current=float(row["cool_sp"]))
    ti = float(row["indoor_temp"]) - fit.params["c_off"]
    x0 = coldlimit._initial_rc_state(conn, fit, now, tz, "cool", ti)
    frame = forecast(fit, model, fh, x0, schedule, start=now, tz=tz)
    sim_ti = frame["sim_indoor_f"] - fit.params["c_off"]
    a_sun = np.array([fit.params[n] for n in rc_model.SUN_PARAMS], dtype="float64")
    sun_arr = fh[list(_SUN)].to_numpy(dtype="float64")
    max_solar = float(np.nanmax(sun_arr @ a_sun)) if len(sun_arr) else 0.0
    max_gain = max(float(fit.params[n]) for n in rc_model.GAIN_PARAMS)
    sol_air_excess = max(0.0, (max_solar + max_gain) / max(float(fit.params["k_ua"]), 1e-4))
    ceil_t = max(ti, float(fh["temp"].max()) + min(sol_air_excess, 40.0)) + 1.5
    if not np.isfinite(sim_ti).all() or (sim_ti > ceil_t).any():
        return None, "the cooling thermal model forecast failed a physical sanity check"
    return frame, None


# ---------------------------------------------------------------------------------- the keep-up outlook (alert)
def keep_up_outlook(conn, now, tz: str = DEFAULT_TZ) -> dict | None:
    """Worst real overshoot in the next 24 hours of the forecast, or None when it cannot be judged. Keys:
    ``max_over_f``, ``when`` (ISO UTC), ``to_f``, ``indoor_f``, ``setpoint_f``."""
    now = as_utc_ts(now)
    frame, _why = build_forecast(conn, now, tz)
    if frame is None:
        return None
    ahead = frame[frame.index < now.floor("1h") + pd.Timedelta(hours=coldlimit.ALERT_HORIZON_H + 1)]
    if len(ahead) < coldlimit.MIN_FORECAST_H - 2:
        return None
    real = ahead[~ahead["recovering"]]
    if len(real) == 0:
        return {"max_over_f": 0.0}
    worst = real["over_f"].idxmax()
    r = real.loc[worst]
    return {
        "max_over_f": float(r["over_f"]), "when": worst.isoformat(), "to_f": float(r["temp"]),
        "indoor_f": float(r["sim_indoor_f"]), "setpoint_f": float(r["setpoint_f"]),
    }


def outlook_cached(conn, now, tz: str = DEFAULT_TZ) -> dict | None:
    """``keep_up_outlook``, cached per clock hour and invalidated immediately if setpoint/mode or forecast changes."""
    now = as_utc_ts(now)
    key, hour = "hot_outlook", int(now.timestamp()) // 3600
    sig = coldlimit._outlook_signature(conn, now, "cool_sp")
    try:
        cached = json.loads(config.get_setting(conn, key) or "null")
    except ValueError:
        cached = None
    if isinstance(cached, dict) and cached.get("hour") == hour and cached.get("sig") == sig:
        return cached.get("outlook")
    outlook = keep_up_outlook(conn, now, tz)
    config.set_setting(conn, key, json.dumps({"hour": hour, "sig": sig, "outlook": outlook}))
    return outlook


# ---------------------------------------------------------------------------------- engine hooks
def stored_balance_point(conn) -> float | None:
    """The balance point of the newest ``cp_cool`` result, or None when missing, refused or only early."""
    from hvac.analysis import engine

    stored = engine.latest(conn, "cp_cool")
    if stored is None or not stored.ok or (stored.details or {}).get("early"):
        return None
    return stored.values.get("balance_point")


def run_empirical(inp) -> AnalysisResult:
    return empirical(inp.hours, stored_balance_point(inp.conn), inp.settings.get("tz") or DEFAULT_TZ)


def run_physical(inp) -> AnalysisResult:
    fit, why = _stored_fit(inp.conn)
    if fit is None:
        return AnalysisResult.refuse(PHYSICAL, why)
    sp = comfort_setpoint(inp.hours)
    if sp is None:
        return AnalysisResult.refuse(PHYSICAL, "no cooling setpoint has been recorded in the window")
    tz_s = inp.settings.get("tz") or DEFAULT_TZ
    afternoon = sunny_afternoon(inp.hours, tz_s)
    if afternoon is None:
        return AnalysisResult.refuse(PHYSICAL, "not enough afternoon weather is stored to know how much sun the house gets")
    wind_aft = 0.0
    if "wind" in inp.hours.columns and len(inp.hours):
        local = pd.DatetimeIndex(inp.hours.index).tz_convert(tz_s)
        w_vals = pd.to_numeric(inp.hours.loc[(local.hour >= 12) & (local.hour < 18), "wind"], errors="coerce").dropna()
        if len(w_vals):
            wind_aft = float(w_vals.mean())
    return physical(fit, sp, afternoon[0], out_w=afternoon[1], wind=wind_aft)


# ---------------------------------------------------------------------------------- today or tomorrow
def day_window(now: pd.Timestamp, tz: str) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """("today", now, 21:00) before 18:00 local, else ("tomorrow", 09:00, 21:00)."""
    local = as_utc_ts(now).tz_convert(tz)
    day = local.normalize().tz_localize(None)
    at = lambda d, h: (d + pd.Timedelta(hours=h)).tz_localize(tz, ambiguous=True, nonexistent="shift_forward")  # noqa: E731
    if local.hour < 18:
        return "today", local.tz_convert("UTC"), at(day, 21).tz_convert("UTC")
    nxt = day + pd.Timedelta(days=1)
    return "tomorrow", at(nxt, 9).tz_convert("UTC"), at(nxt, 21).tz_convert("UTC")


def hot_day(conn, now, tz: str, fit: rc_model.RCFit | None, frame: pd.DataFrame | None = None) -> dict:
    """The high still to come today (tomorrow's, in the evening) and how long the house would take to warm 10
    degrees from the current cooling setting with the cooling off at that temperature."""
    now = as_utc_ts(now)
    day, a, b = day_window(now, tz)
    weather = coldlimit.load_forecast_hours(conn, a, b)
    temps = frame["temp"] if frame is not None else weather["temp"]
    temps = temps[(temps.index >= a.floor("1h")) & (temps.index < b)].dropna()
    if len(temps) == 0:
        return {"ok": False, "day": day, "message": f"the weather forecast does not cover {day} yet"}
    high = float(temps.max())
    out = {"ok": True, "day": day, "high_f": high, "at": temps.idxmax().isoformat(), "hold_h": None, "setpoint_f": None, "message": None}
    row = _latest_reading(conn, now)
    if row is None or row["cool_sp"] is None:
        out["message"] = "no cooling setpoint is recorded yet"
        return out
    out["setpoint_f"] = float(row["cool_sp"])
    if fit is None:
        out["message"] = "the cooling thermal model is not available yet"
        return out
    local = pd.DatetimeIndex(weather.index).tz_convert(tz)
    sun = weather[list(_SUN)].dropna()
    afternoon = sun[sun.index.isin(weather.index[(local.hour >= 12) & (local.hour < 18)])]
    sun = afternoon if len(afternoon) else sun
    if len(sun) == 0:
        out["message"] = f"the weather forecast has no sunshine figure for {day}"
        return out
    out["hold_h"] = hold_time(fit, float(row["cool_sp"]), high, sun.mean().to_numpy(dtype="float64"))
    return out


def best_limit(conn) -> dict | None:
    """The stored hot limit: from the thermal model, else from the measured hours; None when neither is known."""
    from hvac.analysis import engine

    for kind in (PHYSICAL, EMPIRICAL):
        r = engine.latest(conn, kind)
        if r is not None and r.ok and r.values.get("limit_f") is not None:
            iv = r.intervals.get("limit_f")
            return {"kind": kind, "limit_f": r.values["limit_f"], "interval": list(iv) if iv else None, "grade": r.grade}
    return None


def now_summary(conn, now, tz: str = DEFAULT_TZ) -> dict | None:
    """The hot-weather line on the Now page, or None outside cooling weather."""
    if not cooling_weather(conn, now):
        return None
    fit, _why = _stored_fit(conn)
    return {"day": hot_day(conn, now, tz, fit), "limit": best_limit(conn)}


# ---------------------------------------------------------------------------------- the page
def _scatter(hours: pd.DataFrame, balance_point: float, max_points: int = 1500) -> list[list[float]]:
    q = _qualifying(hours, balance_point)
    if len(q) > max_points:
        q = q.iloc[np.linspace(0, len(q) - 1, max_points).astype(int)]
    return [[round(float(t), 1), round(float(r), 3)] for t, r in zip(q["temp"], q["run_frac"])]


def _daily(frame: pd.DataFrame, tz: str) -> list[dict]:
    local = pd.DatetimeIndex(frame.index).tz_convert(tz).tz_localize(None).normalize()
    rows = []
    for day, g in frame.groupby(local):
        real = g[~g["recovering"]]
        rows.append({
            "date": day.date().isoformat(), "low_f": float(g["temp"].min()), "high_f": float(g["temp"].max()),
            "expected_min": None if g["expected_min"].isna().all() else float(g["expected_min"].sum()),
            "sim_min": float(g["sim_min"].sum()), "hours": int(len(g)),
            "max_over_f": float(real["over_f"].max()) if len(real) else 0.0,
        })
    return rows


def hot_page(inp) -> dict:
    """The hot-weather half of the weather page (``empirical`` and ``physical`` are ``AnalysisResult`` or None)."""
    from hvac.analysis import engine

    conn, now = inp.conn, as_utc_ts(inp.end)
    tz = inp.settings.get("tz") or DEFAULT_TZ
    emp, phys = engine.latest(conn, EMPIRICAL), engine.latest(conn, PHYSICAL)
    bp = stored_balance_point(conn)
    recent = inp.hours[inp.hours.index >= now - pd.Timedelta(days=coldlimit.TRAIN_DAYS)]
    frame, why = build_forecast(conn, now, tz, hours=recent)
    fit, _ = _stored_fit(conn)
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "null")
    except ValueError:
        normals = None
    design = normals.get("design_temp_1") if isinstance(normals, dict) else None
    line = None
    if emp is not None and emp.ok:
        v = emp.values
        line = {"intercept": v["intercept"], "slope": v["slope_per_f"], "limit_f": v["limit_f"]}
    return {
        "empirical": emp, "physical": phys,
        "design_temp_f": design, "design_note": None if design is not None else "the typical-year normals do not include it yet",
        "scatter": {"points": _scatter(inp.hours, bp if bp is not None else DEFAULT_BALANCE_F), "line": line, "balance_point_f": bp},
        "day": hot_day(conn, now, tz, fit, frame),
        "forecast": {
            "ok": frame is not None, "message": why,
            "rows": [] if frame is None else [
                {"ts": int(ts.timestamp() * 1000), "temp": r.temp, "wind": r.wind, "expected_min": r.expected_min, "sim_min": r.sim_min,
                 "setpoint_f": r.setpoint_f, "sim_indoor_f": r.sim_indoor_f, "over_f": r.over_f, "recovering": bool(r.recovering)}
                for ts, r in frame.iterrows()],
            "days": [] if frame is None else _daily(frame, tz),
        },
    }
