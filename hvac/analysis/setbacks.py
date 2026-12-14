"""Setbacks and presets: what lowering the heating setpoint really saves (spec: setbacks, advice only).

Three pieces:

* ``detect_events`` finds heating setback events in the stored thermostat samples: the heating setpoint
  falls by at least 2 degF, stays down for at least an hour and is ended by a rise. It also measures how long
  the house took to get back to the restored setpoint.
* ``measured`` (kind ``setback_measured``) compares the daily runtime on setback days with what the
  change-point model (``cp``) predicts for those days, against the same comparison on days without a
  setback, by preset and by outdoor-temperature band, with block-bootstrap intervals. A band with fewer than
  5 days on either side is refused.
* ``simulated`` (kind ``setback_simulated``) runs the fitted thermal model through every event twice, once
  with the setpoints that were really used and once with the setpoint held at its pre-setback value, and reports
  the net runtime difference (recovery included). Intervals come from 100 draws of the model parameters.

Everything here is analysis. The app never sends a setpoint to the thermostat: a result is advice, not a command.

Conventions: percentages are of the "hold the setpoint" runtime (simulated) or of the predicted runtime
(measured); negative means the setback used less. Result keys are ``pct:<preset>:<band>``; ``details["rows"]``
lists every preset x band cell (including the refused ones, with the reason) for the page.

Documented simplifications:

* The simulated difference compares each event with its own window: three hours of warm-up at the pre-setback
  setpoint, then from the setback start to 24 hours later or the next event, whichever comes first. Weather,
  sun and wind are the recorded ones; only the setpoint differs.
* Simulation intervals reflect uncertainty in the fitted parameters, not weather variation, and when the fit
  is rebuilt from a stored result (``fit_from_result``) the parameters are drawn independently (the stored
  result keeps intervals, not the covariance).
* ``measured`` is best used with a baseline model without a setpoint term (``fit_heating(days, extended=False)``),
  otherwise the model itself explains part of the setback effect.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hvac.analysis import changepoint, rc_model
from hvac.analysis.frames import load_gaps, local_day_bounds, merged_gaps
from hvac.analysis.stats import AnalysisResult, block_bootstrap, interval
from hvac.analysis.rc_model import PARAM_NAMES, RCFit, RCInputs
from hvac.weather.store import load_weather

if TYPE_CHECKING:  # pragma: no cover
    from hvac.analysis.engine import EngineInput

MEASURED = "setback_measured"
SIMULATED = "setback_simulated"
WINDOW_DAYS = 120

MIN_DROP_F = 2.0               # a setback is a fall of at least this much
MIN_DURATION = pd.Timedelta(hours=1)
RECOVERY_TOLERANCE_F = 0.5     # recovered when the reading is within this of the restored setpoint
RECOVERY_LOOKAHEAD = pd.Timedelta(hours=12)
MIN_DAYS_PER_SIDE = 5
BOOT_N = 300
N_DRAWS = 100
CI_LEVEL = 0.90
WARMUP_STEPS = 36              # 3 h at 5 minutes
WINDOW_STEPS = 288             # 24 h
SUBSTEPS = 1                   # the simulated thermostat looks at the reading every 5 minutes
MIN_EVENT_OVERLAP_H = 1.0      # a day is a setback day when events cover at least this much of it
DEFAULT_TZ = "America/New_York"

BANDS: tuple[tuple[str, float, float], ...] = (
    ("<15", -math.inf, 15.0), ("15–30", 15.0, 30.0), ("30–45", 30.0, 45.0), ("≥45", 45.0, math.inf),
)
BAND_LABELS = tuple(b[0] for b in BANDS)
# refusals that more data will not cure (the page shows them as they are, not as "not enough data yet")
NOT_ABOUT_DATA = ("every heating day", "almost every heating day", "the baseline model predicts no heating runtime",
                  "setback simulation needs")
EVENT_COLUMNS = ["start", "end", "from_sp", "to_sp", "restored_sp", "preset_id", "recovery_end", "recovery_rate_f_per_h"]


def band_of(out_mean: float) -> str | None:
    """The outdoor-temperature band (daily mean degF) a day falls in, None if unknown."""
    if out_mean is None or not np.isfinite(out_mean):
        return None
    for label, lo, hi in BANDS:
        if lo <= out_mean < hi:
            return label
    return None


# ---------------------------------------------------------------------------------- detection
def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({
        "start": pd.Series([], dtype="datetime64[ns, UTC]"), "end": pd.Series([], dtype="datetime64[ns, UTC]"),
        "from_sp": pd.Series([], dtype="float64"), "to_sp": pd.Series([], dtype="float64"),
        "restored_sp": pd.Series([], dtype="float64"), "preset_id": pd.Series([], dtype="Int64"),
        "recovery_end": pd.Series([], dtype="datetime64[ns, UTC]"),
        "recovery_rate_f_per_h": pd.Series([], dtype="float64"),
    })


def detect_events(samples: pd.DataFrame, gaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Heating setback events in ``samples`` (a ``load_samples`` frame).

    An event starts when the heating setpoint falls by at least 2 degF between two samples while the
    thermostat is in heat mode, and ends at the first later sample where the setpoint has risen by at least 2 degF
    above its lowest value in the event. Only events that lasted at least one hour are kept; one that is
    still running, or that ends because the mode changed, is not an event (we do not know how it ended).
    A stepwise fall (68, 66, 63) is one event from 68 to 63.

    Columns: ``start``, ``end`` (UTC), ``from_sp`` (before), ``to_sp`` (lowest), ``restored_sp`` (after the rise),
    ``preset_id`` (active when it started, ``<NA>`` if unknown), ``recovery_end`` (first time after the rise the reading
    was at least ``restored_sp - 0.5``, within 12 h; ``NaT`` if never seen), ``recovery_rate_f_per_h`` (reading gained
    per hour between the rise and ``recovery_end``; NaN when already recovered at the rise or unknown).

    ``gaps`` (``load_gaps``): the collector was not listening then, so the samples say nothing about it. An event that
    overlaps a gap is dropped (its fall or its rise may have happened unseen), and a recovery that spans one is
    reported as not seen (the first sample after a gap would otherwise end it late and understate the rate)."""
    if len(samples) == 0:
        return _empty_events()
    s = samples.sort_index(kind="stable")
    t = s.index
    sp = pd.to_numeric(s["heat_sp"], errors="coerce").to_numpy(dtype="float64")
    indoor = pd.to_numeric(s["indoor_temp"], errors="coerce").to_numpy(dtype="float64")
    heat = (s["mode_name"] == "heat").to_numpy() & np.isfinite(sp)
    preset = pd.array(s["preset_id"], dtype="Int64") if "preset_id" in s else pd.array([pd.NA] * len(s), dtype="Int64")
    n = len(s)
    out: list[dict] = []
    prev: float | None = None
    start_i = -1
    lo = from_sp = 0.0
    for i in range(n):
        if not heat[i]:
            start_i, prev = -1, None  # not heating: an open event cannot be ended by a rise
            continue
        if start_i >= 0:
            lo = min(lo, sp[i])
            if sp[i] >= lo + MIN_DROP_F:
                if t[i] - t[start_i] >= MIN_DURATION:
                    out.append(_event(t, indoor, heat, sp, preset, start_i, i, from_sp, lo))
                start_i, prev = -1, sp[i]
                continue
        elif prev is not None and sp[i] <= prev - MIN_DROP_F:
            start_i, from_sp, lo = i, prev, sp[i]
        if start_i < 0:
            prev = sp[i]
    if not out:
        return _empty_events()
    gs, ge = merged_gaps(gaps)
    if len(gs):
        def spans_gap(a, b) -> bool:
            a, b = pd.Timestamp(a).timestamp(), pd.Timestamp(b).timestamp()
            return bool(np.any((gs < b) & (ge > a)))
        out = [e for e in out if not spans_gap(e["start"], e["end"])]
        for e in out:
            if not pd.isna(e["recovery_end"]) and spans_gap(e["end"], e["recovery_end"]):
                e["recovery_end"], e["recovery_rate_f_per_h"] = pd.NaT, np.nan
        if not out:
            return _empty_events()
    df = pd.DataFrame(out, columns=EVENT_COLUMNS)
    df["start"] = pd.DatetimeIndex(df["start"]).as_unit("ns")
    df["end"] = pd.DatetimeIndex(df["end"]).as_unit("ns")
    df["recovery_end"] = pd.to_datetime(df["recovery_end"], utc=True).dt.as_unit("ns")
    df["preset_id"] = pd.array(df["preset_id"], dtype="Int64")
    return df.astype({"from_sp": "float64", "to_sp": "float64", "restored_sp": "float64", "recovery_rate_f_per_h": "float64"})


def _event(t, indoor, heat, sp, preset, a: int, b: int, from_sp: float, to_sp: float) -> dict:
    """One event from samples ``a`` (first low) to ``b`` (the rise), with its recovery."""
    restored = float(sp[b])
    target = restored - RECOVERY_TOLERANCE_F
    rec_end, rate = pd.NaT, np.nan
    for k in range(b, len(t)):
        if t[k] - t[b] > RECOVERY_LOOKAHEAD or not heat[k] or (k > b and sp[k] <= restored - MIN_DROP_F):
            break  # out of range, mode changed or a new setback began: recovery was not observed
        if np.isfinite(indoor[k]) and indoor[k] >= target:
            rec_end = t[k]
            hours = (t[k] - t[b]) / pd.Timedelta(hours=1)
            if hours > 0 and np.isfinite(indoor[b]):
                rate = float((indoor[k] - indoor[b]) / hours)
            break
    return {
        "start": t[a], "end": t[b], "from_sp": float(from_sp), "to_sp": float(to_sp), "restored_sp": restored,
        "preset_id": preset[a], "recovery_end": rec_end, "recovery_rate_f_per_h": rate,
    }


def _preset_label(v) -> str:
    return "none" if v is None or v is pd.NA or (isinstance(v, float) and not np.isfinite(v)) else str(int(v))


# ---------------------------------------------------------------------------------- measured
def _setback_days(events: pd.DataFrame, tz: str) -> dict[pd.Timestamp, str]:
    """Local dates covered at least an hour by events, with the preset of the event covering most of the day.

    Both days an overnight setback touches count: the saving of a 22:00-06:00 setback sits mostly on the evening it
    starts (the house coasts) while the morning it ends carries the setback's later hours *and* the recovery, which
    nearly cancel. Measured on the synthetic house: the start day used 43 min less than without setbacks, the end day
    2-7 min less (377 min/day). Giving each event only to the day holding most of its hours would therefore call most
    of the saving an ordinary day and report about nothing, so it is not done; with setbacks on (nearly) every night
    there are no ordinary days left and ``measured`` refuses, pointing at the simulated estimate."""
    best: dict[pd.Timestamp, tuple[float, str]] = {}
    total: dict[pd.Timestamp, float] = {}
    for ev in events.itertuples(index=False):
        d = pd.Timestamp(ev.start).tz_convert(tz).normalize().tz_localize(None)
        last = pd.Timestamp(ev.end).tz_convert(tz).normalize().tz_localize(None)
        while d <= last:
            a, b = local_day_bounds(d, tz)
            hours = max(0.0, (min(pd.Timestamp(ev.end), b) - max(pd.Timestamp(ev.start), a)) / pd.Timedelta(hours=1))
            total[d] = total.get(d, 0.0) + hours
            if hours > best.get(d, (0.0, ""))[0]:
                best[d] = (hours, _preset_label(ev.preset_id))
            d += pd.Timedelta(days=1)
    return {d: best[d][1] for d, h in total.items() if h >= MIN_EVENT_OVERLAP_H and d in best}


def _cell_key(preset: str, band: str) -> str:
    return f"{preset}:{band}"


def measured(days: pd.DataFrame, events: pd.DataFrame, cp: AnalysisResult, *, tz: str = DEFAULT_TZ,
             n_boot: int = BOOT_N, seed: int = 0) -> AnalysisResult:
    """Runtime on setback days against the baseline model, relative to the same on other days (kind ``setback_measured``).

    ``days`` are the daily rows (``load_days``), ``events`` from ``detect_events``, ``cp`` a heating change-point fit
    (``fit_heating``). For each preset (and all presets together) and each outdoor band (and all bands together):
    mean residual (actual - predicted runtime) on setback days minus the mean residual on other days of the
    same band, as a percentage of the mean predicted runtime on those setback days. Negative: setback days used less
    than the model expects. 90% intervals from a weekly block bootstrap. A cell needs at least 5 days on each side. An early
    baseline (``details["early"]``, 5-20 days) is a refusal: a provisional fit's residuals are not a measurement."""
    if not cp.ok:
        return AnalysisResult.refuse(MEASURED, f"the baseline heating model is not available yet ({cp.refusal})")
    if (cp.details or {}).get("early"):
        return AnalysisResult.refuse(
            MEASURED, f"the baseline heating model is only an early estimate from {cp.n} usable days; setback savings are measured "
                      f"against the full model, which needs {changepoint.MIN_DAYS} days")
    if len(events) == 0:
        return AnalysisResult.refuse(MEASURED, "no setback events (a heating setpoint drop of 2 F or more lasting an hour) were found in the window")
    need = {"out_mean", "runtime_heat_min", "season", "excluded_reason"}
    if len(days) == 0 or not need <= set(days.columns):
        return AnalysisResult.refuse(MEASURED, "no usable heating days in the window yet")
    ok = (days["season"] == "heating") & days["excluded_reason"].isna()
    d = days[ok].sort_index()
    pred = changepoint.predict(cp, d)
    runtime = pd.to_numeric(d["runtime_heat_min"], errors="coerce").astype("float64")
    out = pd.to_numeric(d["out_mean"], errors="coerce").astype("float64")
    keep = pred.notna() & runtime.notna() & out.notna()
    d, pred, runtime, out = d[keep], pred[keep], runtime[keep], out[keep]
    if len(d) == 0:
        return AnalysisResult.refuse(MEASURED, "no usable heating days in the window yet")

    sb_days = _setback_days(events, tz)
    idx = pd.DatetimeIndex(d.index)
    is_sb = np.array([x in sb_days for x in idx])
    preset = np.array([sb_days.get(x, "") for x in idx], dtype=object)
    band = np.array([band_of(v) or "" for v in out], dtype=object)
    frame = pd.DataFrame({"resid": (runtime - pred).to_numpy(), "pred": pred.to_numpy()}, index=idx)

    presets = ["all"] + sorted({p for p in preset[is_sb]})
    cells: list[dict] = []
    for p in presets:
        for b in ("all", *BAND_LABELS):
            in_band = np.ones(len(d), dtype=bool) if b == "all" else band == b
            sb = is_sb & in_band & (np.ones(len(d), dtype=bool) if p == "all" else preset == p)
            ns = ~is_sb & in_band
            cell = {"preset": p, "band": b, "n_setback": int(sb.sum()), "n_other": int(ns.sum()), "ok": False,
                    "pct": None, "lo": None, "hi": None, "refusal": None}
            if sb.sum() < MIN_DAYS_PER_SIDE or ns.sum() < MIN_DAYS_PER_SIDE:
                cell["refusal"] = (f"only {int(sb.sum())} setback and {int(ns.sum())} other day(s); "
                                   f"at least {MIN_DAYS_PER_SIDE} of each are needed")
            else:
                key = _cell_key(p, b)
                frame[f"sb:{key}"], frame[f"ns:{key}"] = sb, ns
                cell["ok"], cell["key"] = True, key
            cells.append(cell)
    good = [c for c in cells if c["ok"]]
    if int((~is_sb).sum()) < MIN_DAYS_PER_SIDE:
        return AnalysisResult.refuse(
            MEASURED,
            f"{'every' if not (~is_sb).any() else 'almost every'} heating day in the window has a setback "
            f"({int(is_sb.sum())} setback and {int((~is_sb).sum())} ordinary day(s); an overnight setback touches the evening it starts "
            f"and the morning it ends), so there are not {MIN_DAYS_PER_SIDE} ordinary days to measure against; "
            "the simulated estimate uses the thermal model instead",
            n=len(d),
        )
    if not good:
        have = int(is_sb.sum())
        return AnalysisResult.refuse(
            MEASURED,
            f"no outdoor-temperature band has at least {MIN_DAYS_PER_SIDE} setback days and {MIN_DAYS_PER_SIDE} other days to compare "
            f"({have} setback and {int((~is_sb).sum())} other heating days in the window)",
            n=len(d),
        )

    def stat_of(f: pd.DataFrame) -> dict:
        r, pr = f["resid"].to_numpy(), f["pred"].to_numpy()
        res = {}
        for c in good:
            sb, ns = f[f"sb:{c['key']}"].to_numpy(dtype=bool), f[f"ns:{c['key']}"].to_numpy(dtype=bool)
            if sb.any() and ns.any() and pr[sb].mean() > 0:
                res[c["key"]] = 100.0 * (r[sb].mean() - r[ns].mean()) / pr[sb].mean()
            else:
                res[c["key"]] = np.nan
        return res

    point = stat_of(frame)
    boot = block_bootstrap(frame, stat_of, block="7D", n=n_boot, seed=seed)
    values: dict[str, float | None] = {}
    intervals: dict[str, tuple[float, float]] = {}
    for c in good:
        key = c["key"]
        c["pct"] = float(point[key]) if np.isfinite(point[key]) else None
        try:
            c["lo"], c["hi"] = interval(boot[key], CI_LEVEL)
        except ValueError:
            c["lo"] = c["hi"] = None
        if c["pct"] is None:
            c["ok"] = False
            c["refusal"] = "the predicted runtime on those days is zero, so a percentage is undefined"
            continue
        values[f"pct:{key}"] = c["pct"]
        values[f"n_setback:{key}"] = float(c["n_setback"])
        values[f"n_other:{key}"] = float(c["n_other"])
        if c["lo"] is not None:
            intervals[f"pct:{key}"] = (c["lo"], c["hi"])
    for c in cells:
        c.pop("key", None)
    if not values:
        return AnalysisResult.refuse(MEASURED, "the baseline model predicts no heating runtime on the setback days, so there is nothing to compare", n=len(d))
    details = {
        "rows": cells, "bands": list(BAND_LABELS), "setback_days": int(is_sb.sum()), "other_days": int((~is_sb).sum()),
        "note": "negative = setback days used less runtime than the baseline model predicts, compared with the same gap on other days; "
                "a day is a setback day when events cover at least an hour of it (an overnight setback makes both days setback days)",
    }
    return AnalysisResult(kind=MEASURED, ok=True, n=len(d), grade=cp.grade, values=values, intervals=intervals,
                          metrics={"setback_days": float(is_sb.sum()), "other_days": float((~is_sb).sum())}, details=details)


# ---------------------------------------------------------------------------------- simulated
def param_draws(fit_: RCFit, n: int, seed: int) -> list[RCFit]:
    """``n`` parameter sets drawn around the fit (normal, from its covariance, correlations included when the fit
    carries them; NaN or zero variance = fixed), kept inside the parameter bounds. Empty when the fit has no usable
    covariance. Shared with the before/after comparison."""
    cov = np.nan_to_num(np.asarray(fit_.cov, dtype=float), nan=0.0)
    cov = (cov + cov.T) / 2
    fixed = ~(np.diag(cov) > 0)   # decided before the clean-up below, which can leave round-off on a fixed row
    if fixed.all():
        return []
    cov[fixed, :] = 0.0
    cov[:, fixed] = 0.0
    w, v = np.linalg.eigh(cov)
    cov = (v * np.clip(w, 0.0, None)) @ v.T
    rng = np.random.default_rng(seed)
    theta = fit_.theta()
    sample = rng.multivariate_normal(theta, cov, size=n, method="eigh")
    sp = rc_model._space(fit_.mode)
    sample = np.clip(sample, sp.lo, sp.hi)
    sample[:, fixed] = theta[fixed]
    return [replace(fit_, params={name: float(row[i]) for i, name in enumerate(PARAM_NAMES)}) for row in sample]


def _event_runs(fit_: RCFit, x: RCInputs, wins: list[dict]) -> list[tuple[float, float]]:
    """(runtime with the actual setpoints, runtime holding the pre-setback setpoint), minutes, per window."""
    res = []
    c_off = fit_.params["c_off"]
    for w in wins:
        sl = slice(w["i0"], w["i1"])
        a = w["sp_actual"]
        x0 = (w["from_sp"] - c_off, w["from_sp"] - c_off)
        common = (x.to[sl], x.wind[sl], x.sun[sl], x.period[sl])
        ra = rc_model.simulate(fit_, *common, a, x0, "heat", substeps=SUBSTEPS).run[w["warm"]:].sum() * 5.0
        rb = rc_model.simulate(fit_, *common, np.full(len(a), w["from_sp"]), x0, "heat", substeps=SUBSTEPS).run[w["warm"]:].sum() * 5.0
        res.append((float(ra), float(rb)))
    return res


def _windows(x: RCInputs, events: pd.DataFrame, tz: str) -> tuple[list[dict], list[str]]:
    """The simulation window of every event that has complete inputs, and the reasons the others were skipped."""
    idx = pd.DatetimeIndex(x.index)
    local = idx.tz_convert(tz)
    day_no = np.asarray((local.tz_localize(None).normalize() - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1), dtype="int64")
    starts = list(pd.DatetimeIndex(events["start"]))
    wins, skipped = [], []
    for k, ev in enumerate(events.itertuples(index=False)):
        i_start = int(idx.searchsorted(pd.Timestamp(ev.start).floor("5min")))
        stop = pd.Timestamp(ev.start) + pd.Timedelta(minutes=5 * WINDOW_STEPS)
        if k + 1 < len(starts):
            stop = min(stop, starts[k + 1])
        i1 = min(int(idx.searchsorted(stop)), len(idx))
        warm = min(WARMUP_STEPS, i_start)
        if i_start >= len(idx) or warm < 12 or i1 - i_start < 12:
            skipped.append("no inputs around")
            continue
        i0 = i_start - warm
        sl = slice(i0, i1)
        if not (np.isfinite(x.to[sl]).all() and np.isfinite(x.wind[sl]).all() and np.isfinite(x.sun[sl]).all()):
            skipped.append("weather missing")
            continue
        sp = pd.Series(x.setpoint[sl]).ffill().fillna(float(ev.from_sp)).to_numpy(dtype=float).copy()
        sp[:warm] = ev.from_sp  # the warm-up holds the pre-setback setpoint in both runs
        mask = day_no == day_no[i_start]
        out_mean = float(np.nanmean(x.to[mask])) if mask.any() else float("nan")
        wins.append({"i0": i0, "i1": i1, "warm": warm, "from_sp": float(ev.from_sp), "sp_actual": sp,
                     "preset": _preset_label(ev.preset_id), "band": band_of(out_mean)})
    return wins, skipped


def simulated(fit: RCFit, inputs: RCInputs, events: pd.DataFrame, *, tz: str = DEFAULT_TZ,
              n_draws: int = N_DRAWS, seed: int = 0) -> AnalysisResult:
    """Net runtime of the setbacks, by simulating the fitted house (kind ``setback_simulated``).

    For every event the house starts at the pre-setback setpoint, warms up for three hours, then runs for 24 hours
    (or until the next event) twice: with the setpoints actually used and with the pre-setback setpoint held.
    The weather is the recorded one. The net difference is (setback - hold) / hold in percent of runtime, recovery after
    the setback included, pooled over the events of each preset x band cell. Intervals (90%) are percentiles over
    ``n_draws`` draws of the model parameters (``details["interval_basis"]`` says when none were available)."""
    if fit.mode != "heat" or inputs.mode != "heat":
        return AnalysisResult.refuse(SIMULATED, "setback simulation needs the heating-mode thermal model")
    if len(events) == 0:
        return AnalysisResult.refuse(SIMULATED, "no setback events (a heating setpoint drop of 2 F or more lasting an hour) were found in the window")
    wins, skipped = _windows(inputs, events, tz)
    if not wins:
        return AnalysisResult.refuse(SIMULATED, f"none of the {len(events)} setback event(s) has complete weather and thermostat inputs ({', '.join(sorted(set(skipped)))})")
    runs = _event_runs(fit, inputs, wins)
    draws = param_draws(fit, n_draws, seed)
    draw_runs = [_event_runs(d, inputs, wins) for d in draws]

    def pooled(rs: list[tuple[float, float]], sel: list[int]) -> float:
        a, b = sum(rs[i][0] for i in sel), sum(rs[i][1] for i in sel)
        return float(100.0 * (a - b) / b) if b > 0 else float("nan")

    presets = ["all"] + sorted({w["preset"] for w in wins})
    cells, values, intervals = [], {}, {}
    for p in presets:
        for b in ("all", *BAND_LABELS):
            sel = [i for i, w in enumerate(wins) if (p == "all" or w["preset"] == p) and (b == "all" or w["band"] == b)]
            cell = {"preset": p, "band": b, "n": len(sel), "ok": False, "pct": None, "lo": None, "hi": None, "refusal": None}
            cells.append(cell)
            if not sel:
                cell["refusal"] = "no setback events in this band"
                continue
            pct = pooled(runs, sel)
            if not np.isfinite(pct):
                cell["refusal"] = "the house would not have run at all without the setback"
                continue
            cell.update(ok=True, pct=pct, net_min=float(sum(runs[i][0] - runs[i][1] for i in sel) / len(sel)))
            key = _cell_key(p, b)
            values[f"pct:{key}"], values[f"n:{key}"] = pct, float(len(sel))
            draw_pct = [pooled(r, sel) for r in draw_runs]
            if any(np.isfinite(v) for v in draw_pct):
                cell["lo"], cell["hi"] = interval(draw_pct, CI_LEVEL)
                intervals[f"pct:{key}"] = (cell["lo"], cell["hi"])
    details = {
        "rows": cells, "bands": list(BAND_LABELS), "events_used": len(wins), "events_skipped": len(skipped), "draws": len(draws),
        "interval_basis": "model parameter draws" if draws else "none: the fitted model carries no parameter uncertainty",
        "note": "negative = the setback used less runtime than holding the pre-setback setpoint over the same hours, recovery included",
    }
    return AnalysisResult(kind=SIMULATED, ok=bool(values), refusal=None if values else "no usable setback events", n=len(wins),
                          grade="insufficient", values=values, intervals=intervals, details=details)


# ---------------------------------------------------------------------------------- stored fits
fit_from_result = rc_model.fit_from_result  # one shared rebuild of a stored fit (kept here under its old name)


# ---------------------------------------------------------------------------------- engine hooks
def _tz(inp: EngineInput) -> str:
    return inp.settings.get("tz") or DEFAULT_TZ


def run_measured(inp: EngineInput) -> AnalysisResult:
    cp = changepoint.fit_heating(inp.days, extended=False)
    gaps = load_gaps(inp.conn, inp.start, inp.end)
    return measured(inp.days, detect_events(inp.samples, gaps), cp, tz=_tz(inp))


def run_simulated(inp: EngineInput) -> AnalysisResult:
    from hvac.analysis import engine

    events = detect_events(inp.samples, load_gaps(inp.conn, inp.start, inp.end))
    if len(events) == 0:
        return AnalysisResult.refuse(SIMULATED, "no setback events (a heating setpoint drop of 2 F or more lasting an hour) were found in the window")
    stored = engine.latest(inp.conn, "rc_heat")
    fit_ = fit_from_result(stored)
    if fit_ is None:
        why = "the thermal model has not run yet" if stored is None else (stored.refusal or "it could not be rebuilt")
        return AnalysisResult.refuse(SIMULATED, f"the heating thermal model is not available yet ({why})")
    tz = _tz(inp)
    start, end = max(pd.Timestamp(inp.start), pd.Timestamp(inp.baseline_start)), pd.Timestamp(inp.end)
    gaps = load_gaps(inp.conn, start, end)
    wx = load_weather(inp.conn, start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), "5min")
    x = rc_model.build_inputs(inp.samples, wx, start, end, tz, "heat", gaps=gaps, known_until=inp.samples.attrs.get("known_until"))
    return simulated(fit_, x, events, tz=tz)
