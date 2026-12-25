"""Before/after comparison: did a home improvement (insulation, air sealing, ...) help? (spec 6.x, Task 24)

``compare(conn, before, after, season="heating"|"cooling")`` is computed on demand (it is not an engine analysis) from two local-date
ranges ``(first_day, last_day)``, both inclusive. ``compare_log_entry(conn, log_id)`` picks them around a house-log
entry: up to ``days_each_side`` days ending the day before the entry, and as many starting the day after it.

Four views of the same change, all read-only on stored days and samples:

* **Counterfactual (the headline when it can run).** The grey-box thermal model fitted to the before period
  (``rc_heat``, see Physical) is run through the after period's recorded weather (temperature, wind, the sun on each
  wall and the roof) and setpoints, starting a day early to warm up, under its own simulated thermostat. Its runtime
  is what the old house would have needed; the runtime that actually happened is compared with it over the grid steps
  of the usable after days whose run state and weather are known:
  ``values.savings_pct = values.savings_pct_model = (simulated - actual) / simulated * 100``. Because the model sees
  the sun physically, a sunnier (spring) after period is not mistaken for a saving. Interval: the 5th-95th percentile
  of the saving re-simulated with ``N_MODEL_DRAWS`` draws of the before fit's parameters (its covariance from
  ``rc_model.fit_from_result``), combined in quadrature with the fit's hold-out runtime bias (``runtime_nmbe``, taken
  as one standard deviation of the model-structure error). ``details.method`` is ``"thermal model"``; the per-day
  simulated minutes go to ``details.days[].model`` for the chart.
* **Statistical (cross-check; the headline only when the thermal model cannot run).** The heating change-point
  baseline (``changepoint.fit_heating``) is fitted on the before days and asked what the after days would have needed:
  ``values.savings_pct_statistical = (predicted - actual) / predicted * 100``. Its interval adds in quadrature (a) the
  ASHRAE Guideline 14 term (CV(RMSE) and lag-1 autocorrelation of the before fit, n before days, m after days), in
  percentage points and scaled by before-mean / predicted-after-mean; (b) the spread over the baseline's stored
  block-bootstrap coefficient draws (``bootstrap_params``), i.e. the cost of extrapolating the baseline to after days
  with other weather; (c) the sun term's whole contribution from the shift of mean daily sun between the periods: the
  daily sun coefficient is learnt from cloud-to-cloud variation of a daily radiation total and does not carry over to a
  seasonal change of sun (measured on a synthetic house: an unchanged house showed +6% or -11% depending on the cloud
  pattern), so that part of the prediction is counted as unknown. Over a season whose sun changes, this interval is
  wide and ``details.caveats`` says so. When the two estimates' intervals do not overlap, a caveat says that too.
* **Physical.** The grey-box thermal model (``rc_heat``, the engine's registered analysis) is fitted to each period and the
  parameters are compared: ``details.param_changes[param] = {before, after, change_pct, interval}`` for ``k_ua``
  (conduction), ``k_inf`` (infiltration), ``tau_h`` (time constant), the solar apertures ``a_*`` and ``q0`` (heat-pump
  output). ``details.headline`` is one sentence built only from parameters whose change interval excludes 0 (and that
  changed by at least 5%: a 1% change that is statistically clear is not news). The fit is
  slow (minutes), so each period contributes at most its ``RC_MAX_DAYS`` days nearest the change (the last days of before,
  the first days of after). If either fit refuses, the physical part is left out and ``details.physical_note`` says why
  (the counterfactual still runs when the before fit worked; otherwise ``details.model_note`` says why it did not).
* **Normal year.** With both thermal fits, each is run through the typical weather year under the after period's
  hour-of-day setpoints and ``values.normal_year_heating_hours_change`` is the difference (hours per year, negative =
  fewer), its interval from paired parameter draws plus both fits' hold-out bias (``details.normal_year.method`` is
  ``"thermal model"``). Otherwise both change-point fits are rated over the typical year (as ``normal_year`` does) with a
  bootstrap interval from their stored draws; that version carries the same seasonal bias as the statistical saving,
  and a caveat says so when the sun shifted. Left out, with ``details.normal_year_note``, if there is no typical year or
  the after period is too short to fit its own full baseline (21 heating days).

An early change-point estimate (5-20 days, ``details["early"]``, see ``changepoint``) never drives a comparison: a before
period whose baseline is only early is refused (``REFUSE_EARLY``), and an after period whose baseline is only early is not
rated over the typical year (``details.normal_year_note`` says why).

Days with ``excluded_reason`` (coverage, an accepted tag, a configuration change) count in neither period. A configuration
change (presets, equipment settings) anywhere inside either period is a refusal: the house and the controls changed
together and the effect cannot be told apart. Refusals never raise; each carries a human-readable reason.

**Cooling** (``season="cooling"``) is the same four views on the cooling side: cooling days and ``runtime_cool_min``,
``changepoint.fit_cooling``, ``rc_cool`` simulated under its own thermostat at the recorded cool setpoints, and the
cooling hours of the typical year (``values.normal_year_cooling_hours_change``). Three differences, all in the direction
of saying less: the thermal-model windows are the ``RC_MAX_DAYS`` ending at the last usable cooling day before and
starting at the first one after (a period given by dates may begin or end months from any cooling); the typical-year
change from the change-point models is left out, with a note, when the typical year is mostly hotter than a fit saw or
lacks a value the fit needs; and a caveat says so when the outdoor air was clearly muggier or drier in one period, which
the figure shown does not account for. ``seasons_to_compare`` says which season(s) two periods can be compared for.

Nothing here talks to the thermostat or the weather service.
"""
from __future__ import annotations

import inspect
import logging
import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from hvac.analysis import changepoint, engine, normal_year, rc_model, setbacks
from hvac.analysis.frames import load_config_changes, load_days, load_gaps, load_samples, local_day_bounds
from hvac.analysis.stats import AnalysisResult, bootstrap_interval, fractional_savings_uncertainty, interval
from hvac.weather.store import load_weather
from hvac.weather.typical_year import load_typical_year

log = logging.getLogger(__name__)

KIND = "compare"
MIN_DAYS = 14                 # usable heating days needed on each side
OUT_OF_RANGE_SHARE = 0.20     # more after days than this outside the before temperature range: refuse
RC_MAX_DAYS = 30              # the thermal-model fit is slow; the engine fits 30-day windows too
DEFAULT_DAYS_EACH_SIDE = 60
CI = rc_model.CI_LEVEL        # the thermal model's half-width in standard deviations (90% two-sided)
N_MODEL_DRAWS = 50            # parameter draws re-simulated for the counterfactual's interval
N_NORMAL_YEAR_DRAWS = 20      # ... and for the thermal-model normal-year change (a whole year per draw)
WARMUP = timedelta(days=1)    # the counterfactual simulation starts this long before the after period
SEED = 0

REFUSE_FEW_DAYS = "needs at least 14 usable days before and after"
REFUSE_GRADE = "the before model's grade is C or worse"
REFUSE_EARLY = ("the {period} period has only {n} usable heating days: enough for an early estimate of its heating model, "
                f"not for a comparison, which needs the full model ({changepoint.MIN_DAYS} days)")
REFUSE_EARLY_COOL = ("the {period} period has only {n} usable cooling days: enough for an early estimate of its cooling model, "
                     f"not for a comparison, which needs the full model ({changepoint.MIN_DAYS} days)")
REFUSE_CONFIG = "a thermostat configuration change happened inside the comparison window"
REFUSE_ORDER = "the before period must end before the after period starts"

# physical parameters compared, with the words the headline uses
PHYSICAL = ("k_ua", "k_inf", "tau_h", *rc_model.SUN_PARAMS, "q0")
_LABEL = {
    "k_ua": "conduction", "k_inf": "infiltration", "tau_h": "the house's time constant", "q0": "heat-pump output",
    "a_n": "north solar gain", "a_e": "east solar gain", "a_s": "south solar gain", "a_w": "west solar gain",
    "a_roof": "roof solar gain",
}
MATERIAL_PCT = 5.0            # a change smaller than this is not worth a sentence even when its interval excludes 0
_CORE = ("k_inf", "k_ua")     # always mentioned in the headline, even when unchanged
DEW_SHIFT_F = 3.0             # cooling: mean outdoor dew points this far apart are worth a caveat
MIN_RUN_DAYS = 5              # a season is compared when the heat pump ran for it on at least this many before days


@dataclass(frozen=True)
class Season:
    name: str      # "heating" / "cooling", the day table's season
    mode: str      # "heat" / "cool", the thermostat mode and the thermal model's

    @property
    def runtime(self) -> str:
        return f"runtime_{self.mode}_min"

    @property
    def cp_kind(self) -> str:
        return f"cp_{self.mode}"

    @property
    def rc_kind(self) -> str:
        return f"rc_{self.mode}"

    @property
    def slope(self) -> str:
        return "heat_loss_index" if self.mode == "heat" else "heat_gain_index"

    def fit(self, days: pd.DataFrame, hours: pd.DataFrame | None = None, tz: str = "America/New_York") -> AnalysisResult:
        return (changepoint.fit_heating if self.mode == "heat" else changepoint.fit_cooling)(days, hours=hours, tz=tz)

    def refuse_early(self, period: str, n: int) -> str:
        return (REFUSE_EARLY if self.mode == "heat" else REFUSE_EARLY_COOL).format(period=period, n=n)


SEASONS = {"heating": Season("heating", "heat"), "cooling": Season("cooling", "cool")}
HEATING, COOLING = SEASONS["heating"], SEASONS["cooling"]


# ---------------------------------------------------------------------------------- dates
def _as_date(x) -> date:
    return pd.Timestamp(x).date()


def _tz(conn: sqlite3.Connection) -> str:
    return engine._tz(engine._settings(conn)).key


def _day_range(conn: sqlite3.Connection, tz: str, first: date, last: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC start of ``first`` and the last second of ``last`` (local days)."""
    return local_day_bounds(first, tz)[0], local_day_bounds(last, tz)[1] - pd.Timedelta(seconds=1)


def _days(conn: sqlite3.Connection, tz: str, first: date, last: date) -> pd.DataFrame:
    a, b = _day_range(conn, tz, first, last)
    days = load_days(conn, a, b)
    if len(days):
        days = days[(days.index >= pd.Timestamp(first)) & (days.index <= pd.Timestamp(last))]
    return days


def _hours_weather(conn: sqlite3.Connection, tz: str, first: date, last: date) -> pd.DataFrame | None:
    """Hourly outdoor temperature frame aligned to [H, H+1h) interval starts for degree-hour baseline fits."""
    a, b = local_day_bounds(first, tz)[0], local_day_bounds(last, tz)[1]
    wx = load_weather(conn, a, b + pd.Timedelta(hours=1), "1h")
    if len(wx) == 0 or "temp" not in wx.columns:
        return None
    wx_t = pd.to_numeric(wx["temp"], errors="coerce")
    wx_t.index = pd.DatetimeIndex(wx_t.index).as_unit("ns")
    grid = pd.date_range(a, b, freq="1h", inclusive="left", name="ts").as_unit("ns")
    here = wx_t.reindex(grid)
    ahead = wx_t.reindex(grid + pd.Timedelta(hours=1))
    ahead.index = grid
    return pd.DataFrame({"temp": (here + ahead) / 2.0}, index=grid)


def _config_changes(conn: sqlite3.Connection, tz: str, first: date, last: date) -> list[dict]:
    a, b = _day_range(conn, tz, first, last)
    # only equipment, threshold and calibration settings start a new baseline; a preset (setpoint) edit does not
    if "baseline_only" in inspect.signature(load_config_changes).parameters:
        ch = load_config_changes(conn, a, b, baseline_only=True)
    else:
        ch = load_config_changes(conn, a, b)
    return [
        {"ts": int(t.timestamp()), "date": t.tz_convert(tz).date().isoformat(), "field": f, "old": o, "new": n}
        for t, f, o, n in zip(ch["ts"], ch["field"], ch["old"], ch["new"])
    ]


def _refusal(reason: str, n: int = 0, **details) -> AnalysisResult:
    r = AnalysisResult.refuse(KIND, reason, n=n)
    r.details = details
    return r


# ---------------------------------------------------------------------------------- physical (thermal model)
def _rc_fit(conn: sqlite3.Connection, tz: str, first: date, last: date, settings: dict[str, str], season: Season) -> AnalysisResult:
    a, b = _day_range(conn, tz, first, last)
    inp = engine._make_input(conn, a, b, a, settings)   # no configuration change inside, so the baseline is the start
    fn = engine.ANALYSES.get(season.rc_kind, rc_model.run_rc_heat if season.mode == "heat" else rc_model.run_rc_cool)
    return fn(inp)


def _sd(iv: tuple[float, float] | None) -> float | None:
    if iv is None:
        return None
    sd = (iv[1] - iv[0]) / (2 * CI)
    return sd if math.isfinite(sd) and sd >= 0 else None


def param_change(before: float, after: float, iv_before, iv_after) -> dict | None:
    """Relative change of one parameter, with a delta-method interval from the two fits' intervals
    (independent fits). None when the before value is zero or either value is not a number."""
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (before, after)) or before == 0:
        return None
    change = (after - before) / before * 100.0
    sb, sa = _sd(iv_before), _sd(iv_after)
    iv = None
    if sb is not None and sa is not None:
        sd = math.sqrt((sa / before) ** 2 + (after * sb / before**2) ** 2) * 100.0
        iv = [float(change - CI * sd), float(change + CI * sd)]
    return {"before": float(before), "after": float(after), "change_pct": float(change), "interval": iv}


def _same_moisture(before: AnalysisResult, after: AnalysisResult) -> float:
    """What to add to the after fit's ``q0`` so that it means the output at the before window's outdoor moisture (a
    cooling fit states ``q0`` at its own window's typical moisture). 0 without a moisture term."""
    wb, wa = ((r.details or {}).get("w_ref_gkg") for r in (before, after))
    q_w = after.values.get("q_w")
    return 0.0 if wb is None or wa is None or q_w is None else float(q_w) * (wb - wa)


def param_changes(before: AnalysisResult, after: AnalysisResult) -> dict[str, dict]:
    out = {}
    for p in PHYSICAL:
        b, a = before.values.get(p), after.values.get(p)
        if b is None or a is None:
            continue
        iv_b, iv_a = before.intervals.get(p), after.intervals.get(p)
        if p == "q0":
            shift = _same_moisture(before, after)
            a, iv_a = a + shift, None if iv_a is None else (iv_a[0] + shift, iv_a[1] + shift)
        if p == "q0" and b < 0:     # cooling: q0 is heat removed, stored negative; compare the output itself
            b, a = -b, -a
            iv_b, iv_a = (None if iv is None else (-iv[1], -iv[0]) for iv in (iv_b, iv_a))
        c = param_change(b, a, iv_b, iv_a)
        if c is not None:
            out[p] = c
    return out


def _clear(c: dict) -> bool:
    """The change interval excludes 0 and the change is big enough to matter (at least ``MATERIAL_PCT`` percent)."""
    iv = c.get("interval")
    return iv is not None and (iv[0] > 0 or iv[1] < 0) and abs(c["change_pct"]) >= MATERIAL_PCT


def headline(changes: dict[str, dict]) -> str:
    """One sentence from the parameters whose change interval excludes 0 (and is at least ``MATERIAL_PCT`` percent), e.g.
    "infiltration down 18 +- 7%, conduction unchanged". Conduction and infiltration are always named."""
    parts = []
    for p, c in sorted(changes.items(), key=lambda kv: -abs(kv[1]["change_pct"])):
        if _clear(c):
            half = (c["interval"][1] - c["interval"][0]) / 2
            parts.append(f"{_LABEL[p]} {'up' if c['change_pct'] > 0 else 'down'} {abs(c['change_pct']):.0f} ± {half:.0f}%")
    for p in _CORE:
        if p in changes and not _clear(changes[p]):
            parts.append(f"{_LABEL[p]} unchanged")
    if not changes:
        return "the thermal model found no parameter to compare"
    if not any(_clear(c) for c in changes.values()):
        return "no thermal-model parameter changed clearly (" + ", ".join(parts) + ")" if parts else "no thermal-model parameter changed clearly"
    return ", ".join(parts)


def _physical(conn, tz, before_days, after_days, settings, season: Season) -> tuple[dict, str | None, str | None, dict, AnalysisResult | None, AnalysisResult | None]:
    """(param_changes, headline, note, windows, before fit, after fit). Never raises: a failed fit is a note (and the
    fit that did work is still returned, so the counterfactual can use the before fit alone)."""
    b0, b1 = before_days
    a0, a1 = after_days
    wb = (max(b0, b1 - timedelta(days=RC_MAX_DAYS - 1)), b1)
    wa = (a0, min(a1, a0 + timedelta(days=RC_MAX_DAYS - 1)))
    windows = {"before": [wb[0].isoformat(), wb[1].isoformat()], "after": [wa[0].isoformat(), wa[1].isoformat()]}
    rb = ra = None
    try:
        rb = _rc_fit(conn, tz, *wb, settings, season)
        ra = _rc_fit(conn, tz, *wa, settings, season)
    except Exception:
        log.exception("thermal-model fit for the comparison failed")
        return {}, None, "the thermal model failed unexpectedly; see the log", windows, rb, None
    for name, r in (("before", rb), ("after", ra)):
        if not r.ok:
            return {}, None, f"the thermal model could not be fitted to the {name} period: {r.refusal}", windows, rb, ra
        if rc_model.usable_fit(r, season.mode) is None:
            why = (r.details or {}).get("physics_warning") or "model confidence is still insufficient"
            return {}, None, f"the thermal model for the {name} period is not reliable enough yet ({why})", windows, rb, ra
    changes = param_changes(rb, ra)
    return changes, headline(changes), None, windows, rb, ra


# ---------------------------------------------------------------------------------- counterfactual (thermal model)
def _day_numbers(index: pd.DatetimeIndex, tz: str) -> np.ndarray:
    local = pd.DatetimeIndex(index).tz_convert(tz).tz_localize(None).normalize()
    return np.asarray((local - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1), dtype="int64")


def _filled(a: np.ndarray) -> np.ndarray:
    """Gaps in a weather input filled by linear interpolation (ends held), so the simulated house never sees NaN."""
    out = pd.Series(np.asarray(a, dtype="float64")).interpolate(limit_direction="both").to_numpy()
    return np.nan_to_num(out, nan=0.0)


def _sim_inputs(conn, tz: str, a0: date, a1: date, mode: str):
    """(model inputs from ``WARMUP`` before the after period to its end, the after period's first grid instant),
    or (None, why not)."""
    start = local_day_bounds(a0 - WARMUP, tz)[0]
    first = local_day_bounds(a0, tz)[0]
    end = local_day_bounds(a1, tz)[1]
    samples = load_samples(conn, start, end)
    if len(samples) == 0:
        return None, "there are no thermostat samples in the after period"
    wx = load_weather(conn, start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), "5min")
    if len(wx) == 0:
        return None, "there is no weather for the after period"
    x = rc_model.build_inputs(samples, wx, start, end, tz, mode, gaps=load_gaps(conn, start, end),
                              known_until=samples.attrs.get("known_until"))
    if len(x) == 0:
        return None, "there are no model inputs for the after period"
    return (x, first), None


def _run_minutes(fit_: rc_model.RCFit, x: rc_model.RCInputs, sim: dict) -> np.ndarray:
    """Runtime (minutes) of every grid step when ``fit_`` runs under the recorded setpoints and weather."""
    r = rc_model.simulate(fit_, sim["to"], sim["wind"], sim["sun"], x.period, sim["sp"], sim["x0"](fit_), fit_.mode, out_w=x.out_w)
    return r.run * 5.0


def _counterfactual(conn, tz: str, rb: AnalysisResult | None, a0: date, a1: date, usable: pd.DatetimeIndex,
                    season: Season) -> tuple[dict | None, str | None]:
    """The before period's thermal model run through the after period's recorded weather and setpoints, against the
    runtime that actually happened, on the usable days of the season (see the module note). (result, None) or (None, why)."""
    if rb is None or not rb.ok:
        return None, "the before period's thermal model is not available"
    fit_ = rc_model.usable_fit(rb, season.mode)
    if fit_ is None:
        why = (rb.details or {}).get("physics_warning") or (
            "model confidence is still insufficient" if rb.grade == "insufficient" else "it cannot be rebuilt for a simulation"
        )
        return None, f"the before period's thermal model is not reliable enough yet ({why})"
    got, why = _sim_inputs(conn, tz, a0, a1, season.mode)
    if got is None:
        return None, why
    x, first = got
    sp = pd.Series(x.setpoint).ffill().bfill().to_numpy(dtype="float64")
    if not np.isfinite(sp).all():
        return None, f"no {season.name} setpoint is known for the after period"
    y0 = x.y[np.isfinite(x.y)]
    start_reading = float(y0[0]) if len(y0) else float(sp[0])
    sim = {
        "to": _filled(x.to), "wind": _filled(x.wind), "sun": np.column_stack([_filled(x.sun[:, j]) for j in range(x.sun.shape[1])]),
        "sp": sp, "x0": lambda f: (start_reading - f.params["c_off"], start_reading - f.params["c_off"]),
    }
    day_no = _day_numbers(x.index, tz)
    usable_no = np.asarray((pd.DatetimeIndex(usable).normalize() - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1), dtype="int64")
    known_wx = np.isfinite(x.to) & np.isfinite(x.wind) & np.isfinite(x.sun).all(axis=1)
    count = np.isfinite(x.run) & known_wx & np.asarray(x.index >= first) & np.isin(day_no, usable_no)
    if count.sum() < 12 * 24 * MIN_DAYS:
        return None, f"fewer than {MIN_DAYS} days of the after period have complete thermostat and weather data for the simulation"
    actual = np.where(count, x.run * 5.0, 0.0)
    total_actual = float(actual.sum())
    minutes = _run_minutes(fit_, x, sim)
    total_sim = float(minutes[count].sum())
    if total_sim <= 0:
        return None, f"the before period's thermal model needs no {season.name} in the after period, so there is nothing to compare"
    point = (total_sim - total_actual) / total_sim * 100.0

    draws = setbacks.param_draws(fit_, N_MODEL_DRAWS, SEED)
    draw_pct = []
    for d in draws:
        tot = float(_run_minutes(d, x, sim)[count].sum())
        if tot > 0:
            draw_pct.append((tot - total_actual) / tot * 100.0)
    nmbe = (rb.metrics or {}).get("runtime_nmbe")
    struct = CI * abs(float(nmbe)) if isinstance(nmbe, (int, float)) and math.isfinite(nmbe) else None
    lo_gap = hi_gap = None
    if len(draw_pct) >= 10:
        p_lo, p_hi = interval(draw_pct, changepoint.CI_LEVEL)
        lo_gap, hi_gap = max(point - p_lo, 0.0), max(p_hi - point, 0.0)
    iv, basis = None, []
    if lo_gap is not None:
        basis.append(f"{len(draw_pct)} draws of the before model's parameters")
    if struct is not None:
        basis.append(f"the model's hold-out runtime bias ({float(nmbe):+.1f}%)")
    if lo_gap is not None or struct is not None:
        s2 = (struct or 0.0) ** 2
        iv = (point - math.sqrt((lo_gap or 0.0) ** 2 + s2), point + math.sqrt((hi_gap or 0.0) ** 2 + s2))

    # per-day minutes for the chart (days whose steps were all counted)
    frame = pd.DataFrame({"day": day_no, "count": count, "sim": np.where(count, minutes, 0.0)})
    per = frame[frame["day"].isin(usable_no)].groupby("day").agg(n=("count", "sum"), sim=("sim", "sum"))
    steps_in_day = frame.groupby("day").size()
    by_day = {
        (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(k))).date().isoformat(): float(r.sim)
        for k, r in per.iterrows() if r.n > 0 and r.n >= 0.95 * steps_in_day.get(k, 288)
    }
    m = int(len(np.unique(day_no[count])))
    return {
        "savings_pct": point, "interval": iv, "interval_basis": basis, "simulated_min_per_day": total_sim / m,
        "actual_min_per_day": total_actual / m, "days": m, "draws": len(draw_pct), "by_day": by_day,
        "runtime_nmbe_before": float(nmbe) if struct is not None else None,
        "setpoint_by_hour": _setpoint_by_hour(x, sp, tz),
    }, None


def _setpoint_by_hour(x: rc_model.RCInputs, sp: np.ndarray, tz: str) -> list[float]:
    """Median setpoint (of the season's mode) of each local hour of the day in the after period (for the normal-year rating)."""
    s = pd.Series(sp, index=pd.DatetimeIndex(x.index).tz_convert(tz).hour)
    by = s.groupby(level=0).median().reindex(range(24))
    return by.fillna(float(np.nanmedian(sp))).astype(float).tolist()


# ---------------------------------------------------------------------------------- normal year
def _hours_draws(typical_days: pd.DataFrame, result: AnalysisResult, kind: str) -> tuple[float, list[float]]:
    hours = normal_year._total_hours(typical_days, result.values, result.details, kind)[0]
    draws = [normal_year._total_hours(typical_days, d, result.details, kind)[0] for d in normal_year._draws(result)]
    return hours, draws


def _unrateable(days: pd.DataFrame, result: AnalysisResult, season: Season, period: str) -> str | None:
    """Why a cooling baseline cannot be run over the typical year (the same limits ``normal_year`` uses), or None."""
    _, season_days, filled = normal_year._total_hours(days, result.values, result.details, season.cp_kind)
    if season_days and filled > normal_year.MAX_FILLED_SHARE * season_days:
        return (f"the typical year lacks values the {period} period's {season.name} model needs on {filled} of its "
                f"{season_days} {season.name} days")
    share = normal_year._extrapolated_share(days, result, season.cp_kind)
    if share is not None and share > normal_year.REFUSE_SHARE:
        return (f"{100 * share:.0f}% of a typical year's cooling degree-days are on days hotter than any the {period} "
                "period saw, so the figure would be mostly guesswork")
    return None


def _normal_year(conn, tz, before_fit: AnalysisResult, after_days: pd.DataFrame,
                 season: Season) -> tuple[float | None, tuple[float, float] | None, dict]:
    """(change in the season's running hours per typical year, interval, details)."""
    typical = load_typical_year(conn)
    if len(typical) == 0:
        return None, None, {"normal_year_note": "there is no typical weather year yet; run `python -m hvac weather normals` to build it"}
    days = normal_year.typical_days(typical, tz)
    if days["out_mean"].notna().sum() < 0.9 * len(days):
        return None, None, {"normal_year_note": "the stored typical year has too few temperatures; run `python -m hvac weather normals` again"}
    if len(after_days):
        ahours = _hours_weather(conn, tz, after_days.index[0].date(), after_days.index[-1].date())
    else:
        ahours = None
    after_fit = season.fit(after_days, hours=ahours, tz=tz)
    if not after_fit.ok:
        return None, None, {"normal_year_note": f"the after period cannot be rated alone: {after_fit.refusal}"}
    if after_fit.details.get("early"):
        return None, None, {"normal_year_note": season.refuse_early("after", after_fit.n)}
    why = _unrateable(days, before_fit, season, "before") or _unrateable(days, after_fit, season, "after")
    if why:
        return None, None, {"normal_year_note": why}
    hb, db_ = _hours_draws(days, before_fit, season.cp_kind)
    ha, da = _hours_draws(days, after_fit, season.cp_kind)
    iv = None
    k = min(len(db_), len(da))
    if k >= 20:   # the draws are independent, so pairing them by position is as good as any pairing
        diffs = np.asarray(da[:k]) - np.asarray(db_[:k])
        blocks_b = int((before_fit.details or {}).get("bootstrap_blocks") or 0)
        blocks_a = int((after_fit.details or {}).get("bootstrap_blocks") or 0)
        n_blk = min(blocks_b, blocks_a)
        try:
            if n_blk >= 2:
                iv = bootstrap_interval(diffs, ha - hb, n_blk, changepoint.CI_LEVEL)
            else:
                iv = interval(diffs, changepoint.CI_LEVEL)
        except ValueError:
            iv = None
    return ha - hb, iv, {"normal_year": {f"{season.name}_hours_before": hb, f"{season.name}_hours_after": ha, "typical_days": int(len(days))}}


def _year_hours(fit_: rc_model.RCFit, x: dict, period: np.ndarray, setpoint: np.ndarray) -> float:
    x0 = (float(setpoint[0]) - fit_.params["c_off"],) * 2
    r = rc_model.simulate(fit_, x["to"], x["wind"], x["sun"], period, setpoint, x0, fit_.mode, substeps=1, out_w=x.get("out_w"))
    return float(r.run.sum() * 5.0 / 60.0)


def _rc_normal_year(conn, tz: str, rb: AnalysisResult | None, ra: AnalysisResult | None,
                    sp_by_hour: list[float] | None, season: Season) -> tuple[float | None, tuple[float, float] | None, dict | None]:
    """Both thermal models run through the typical weather year under the after period's hour-of-day setpoints:
    (change in heating hours, interval, details), or (None, None, None) when they cannot be (the change-point
    rating is used then). Sun is handled physically here, so a season-to-season change of sun does not leak in."""
    fb = rc_model.usable_fit(rb, season.mode) if rb is not None else None
    fa = rc_model.usable_fit(ra, season.mode) if ra is not None else None
    if fb is None or fa is None or sp_by_hour is None:
        return None, None, None
    typical = load_typical_year(conn)
    x = normal_year._five_minute(typical) if len(typical) else None
    if x is None:
        return None, None, None
    index = pd.date_range(typical.index[0], periods=len(typical) * 12, freq="5min")
    local_hour = index.tz_convert(tz).hour.to_numpy()
    setpoint = np.asarray(sp_by_hour, dtype="float64")[local_hour]
    period = rc_model._period_of(index, tz)
    hb, ha = _year_hours(fb, x, period, setpoint), _year_hours(fa, x, period, setpoint)
    db_ = setbacks.param_draws(fb, N_NORMAL_YEAR_DRAWS, SEED)
    da = setbacks.param_draws(fa, N_NORMAL_YEAR_DRAWS, SEED + 1)
    change = ha - hb
    gaps = []
    k = min(len(db_), len(da))
    if k >= 10:
        diffs = [_year_hours(a, x, period, setpoint) - _year_hours(b, x, period, setpoint) for a, b in zip(da[:k], db_[:k])]
        lo, hi = interval(diffs, changepoint.CI_LEVEL)
        gaps = [max(change - lo, 0.0), max(hi - change, 0.0)]
    struct = []
    for r, hours in ((rb, hb), (ra, ha)):
        nm = (r.metrics or {}).get("runtime_nmbe")
        if isinstance(nm, (int, float)) and math.isfinite(nm):
            struct.append(CI * abs(nm) / 100.0 * hours)
    iv = None
    if gaps or struct:
        s2 = sum(v * v for v in struct)
        lo_gap, hi_gap = gaps or (0.0, 0.0)
        iv = (change - math.sqrt(lo_gap**2 + s2), change + math.sqrt(hi_gap**2 + s2))
    details = {f"{season.name}_hours_before": hb, f"{season.name}_hours_after": ha, "typical_days": int(len(typical) // 24),
               "method": "thermal model", "draws": k}
    return change, iv, details


# ---------------------------------------------------------------------------------- the comparison
SUN_SHIFT = 0.25      # the periods' mean daily sun differing by more than this share is worth a caveat


def _caveats(ub: pd.DataFrame, ua: pd.DataFrame) -> tuple[dict, list[str]]:
    """Mean weather of the two periods (the caveats about them come later, once the method is known)."""
    mean = lambda f, c: float(pd.to_numeric(f[c], errors="coerce").mean()) if c in f.columns else float("nan")  # noqa: E731
    weather = {c: {"before": mean(ub, c), "after": mean(ua, c)} for c in ("out_mean", "sun_kwh", "wind_mean")}
    return weather, []


def _sun_shift(weather: dict) -> float | None:
    """Relative change of the mean daily sun from before to after, when it is more than ``SUN_SHIFT``."""
    sb, sa = weather["sun_kwh"]["before"], weather["sun_kwh"]["after"]
    if math.isfinite(sb) and math.isfinite(sa) and sb > 0 and abs(sa - sb) / sb > SUN_SHIFT:
        return (sa - sb) / sb
    return None


def _season_caveats(weather: dict, method: str, season: Season) -> list[str]:
    shift = _sun_shift(weather)
    if shift is None:
        return []
    sb, sa = weather["sun_kwh"]["before"], weather["sun_kwh"]["after"]
    what = f"the after period was {abs(shift) * 100:.0f}% {'sunnier' if shift > 0 else 'less sunny'} per day than the before period ({sa:.1f} vs {sb:.1f} kWh/m\u00b2)"
    if method == "thermal model":
        return [what + "; the saving shown comes from the thermal model, which accounts for the sun on each wall, "
                "while the statistical cross-check corrects for sun only partly and can show part of the season as a "
                + ("saving" if season.mode == "heat" else "change")]
    return [what + "; the statistical baseline corrects for sun only partly, so part of the difference may be the season, "
            "not the house; its interval is wide because the season changed. Comparing the same dates a year apart avoids this"]


def _outdoor_dew(conn, tz: str, days: pd.DataFrame, first: date, last: date) -> float:
    """Mean outdoor dew point over the usable ``days`` of a period (NaN when the weather does not have it)."""
    a, b = _day_range(conn, tz, first, last)
    wx = load_weather(conn, a, b, "1h")
    if len(wx) == 0 or "dew_point" not in wx.columns:
        return float("nan")
    local = pd.DatetimeIndex(wx.index).tz_convert(tz).tz_localize(None).normalize()
    return float(pd.to_numeric(wx["dew_point"][local.isin(days.index)], errors="coerce").mean())


def _humidity_caveats(weather: dict, method: str, terms, model_has_moisture: bool) -> list[str]:
    """Cooling also removes moisture, so muggier weather costs runtime that temperature, wind and sun do not show."""
    dew = weather.get("dew_point")
    if not dew or not all(math.isfinite(v) for v in dew.values()) or abs(dew["after"] - dew["before"]) < DEW_SHIFT_F:
        return []
    if method == "thermal model":
        covered = model_has_moisture
    else:
        covered = any(changepoint._TERM_COL.get(t) == "out_w" for t in terms)   # the baseline has a moisture term
    if covered:
        return []
    what = (f"the outdoor air was {'muggier' if dew['after'] > dew['before'] else 'drier'} after (dew point {dew['after']:.0f} °F "
            f"against {dew['before']:.0f} °F before)")
    who = "the thermal model behind the saving shown" if method == "thermal model" else "the statistical baseline"
    return [f"{what}, and {who} does not account for humidity, so part of the difference may be the weather, not the house"]


def _statistical_interval(fit: AnalysisResult, ub: pd.DataFrame, ua: pd.DataFrame, savings: float, total_actual: float,
                          pred_mean: float, runtime: str = "runtime_heat_min") -> tuple[tuple[float, float] | None, float | None, int, float | None]:
    """(interval, Guideline-14 half-width in points, number of bootstrap draws, sun-shift points) of the statistical
    saving.

    Two parts in quadrature: (1) the ASHRAE Guideline 14 term (residual noise), computed in percentage points so a
    zero saving still has one, and scaled by before-mean / predicted-after-mean, because the CV is relative to the
    before mean and a milder after period has a smaller denominator; (2) the spread of the saving over the baseline's
    stored block-bootstrap coefficient draws (incl. the balance point), which is what extrapolating the baseline to
    after days with other weather (more sun, milder days) costs; (3) the whole contribution of the sun term's shift
    from the before mean, because the daily sun coefficient is learnt from day-to-day (cloud) variation of a daily
    radiation total and is not a reliable guide to a seasonal change of sun (the sun climbs, and the walls and the roof
    see different shares of it), so that part of the prediction is counted as unknown, not as corrected."""
    n_params = int((fit.details or {}).get("n_params", 2))
    rho_val = fit.metrics.get("rho", float("nan"))
    u1 = fractional_savings_uncertainty(
        fit.metrics.get("cv_rmse", float("nan")), int(fit.n), len(ua),
        rho_val, 1.0, changepoint.CI_LEVEL, n_params=n_params,
    )
    before_mean = float(pd.to_numeric(ub[runtime], errors="coerce").mean())
    g14 = None
    if math.isfinite(u1) and pred_mean > 0 and math.isfinite(before_mean) and before_mean > 0:
        g14 = 100.0 * u1 * before_mean / pred_mean
    # each bootstrap draw of the baseline coefficients, asked the same question
    pcts = []
    for draw in normal_year._draws(fit):
        p = changepoint.predict(replace(fit, values={**fit.values, **draw}), ua).to_numpy(dtype="float64")
        tot = float(np.maximum(p[np.isfinite(p)], 0.0).sum())
        if tot > 0 and np.isfinite(p).all():
            pcts.append((tot - total_actual) / tot * 100.0)
    lo_gap = hi_gap = 0.0
    have_boot = len(pcts) >= 20
    if have_boot:
        blocks = int((fit.details or {}).get("bootstrap_blocks") or 0)
        if blocks >= 2:
            p_lo, p_hi = bootstrap_interval(pcts, savings, blocks, changepoint.CI_LEVEL)
        else:
            p_lo, p_hi = interval(pcts, changepoint.CI_LEVEL)
        lo_gap, hi_gap = max(savings - p_lo, 0.0), max(p_hi - savings, 0.0)
    if g14 is None and not have_boot:
        return None, None, len(pcts), None
    # When bootstrap parameter draws are present, strip the baseline regression variance term (2/n_eff) from
    # GL14 FSU so baseline parameter uncertainty is not double-counted on top of the bootstrap interval.
    g14_use = g14
    if have_boot and g14 is not None:
        r_eff = max(0.0, float(rho_val)) if math.isfinite(rho_val) else 0.0
        n_eff = float(fit.n) * (1.0 - r_eff) / (1.0 + r_eff) if r_eff < 1.0 else float(fit.n)
        g14_use = g14 / math.sqrt(1.0 + 2.0 / max(n_eff, 1.0))
    sun = _sun_term_points(fit, ub, ua, pred_mean)
    g2 = (g14_use or 0.0) ** 2 + (sun or 0.0) ** 2
    return (savings - math.sqrt(lo_gap**2 + g2), savings + math.sqrt(hi_gap**2 + g2)), g14, len(pcts), sun


def _sun_term_points(fit: AnalysisResult, ub: pd.DataFrame, ua: pd.DataFrame, pred_mean: float) -> float | None:
    """Percentage points of the predicted after-runtime that come from the sun term's shift between the periods."""
    coef = fit.values.get("sun_coef")
    if "sun" not in (fit.details or {}).get("terms", ()) or coef is None or not math.isfinite(coef) or pred_mean <= 0:
        return None
    sun_col = (fit.details or {}).get("sun_col") or "sun_kwh"
    sb = float(pd.to_numeric(ub.get(sun_col), errors="coerce").mean())
    sa = float(pd.to_numeric(ua.get(sun_col), errors="coerce").mean())
    if not (math.isfinite(sb) and math.isfinite(sa)):
        return None
    return abs(coef * (sa - sb)) / pred_mean * 100.0


def _usable(days: pd.DataFrame, season: Season = HEATING) -> pd.DataFrame:
    return changepoint._usable(days, season.runtime, season.name)


def seasons_to_compare(conn: sqlite3.Connection, before: tuple, after: tuple) -> list[str]:
    """The season(s) these two periods can be compared for, the one with more days first: those with ``MIN_DAYS``
    usable days on both sides and at least ``MIN_RUN_DAYS`` before days on which the heat pump ran for that season
    (mild days without any runtime are filed under cooling). When neither qualifies, the single season closest to it
    (heating when there is nothing at all), so the refusal is about the right one."""
    try:
        b0, b1, a0, a1 = (_as_date(x) for x in (before[0], before[1], after[0], after[1]))
    except (TypeError, ValueError, IndexError):
        return ["heating"]
    if b1 < b0 or a1 < a0:
        return ["heating"]
    tz = _tz(conn)
    bdays, adays = _days(conn, tz, b0, b1), _days(conn, tz, a0, a1)
    score = {}
    for name, season in SEASONS.items():
        ub, ua = _usable(bdays, season), _usable(adays, season)
        ran = int((pd.to_numeric(ub[season.runtime], errors="coerce") > 0).sum()) if len(ub) else 0
        score[name] = (ran >= MIN_RUN_DAYS, min(len(ub), len(ua)), len(ub) + len(ua))
    ready = [n for n, (ran, both, _) in score.items() if ran and both >= MIN_DAYS]
    if ready:
        return sorted(ready, key=lambda n: score[n][1:], reverse=True)
    return [max(score, key=score.get)]


def compare(conn: sqlite3.Connection, before: tuple, after: tuple, season: str = "heating") -> AnalysisResult:
    """Before/after comparison of heating or cooling runtime; see the module note. ``before`` and ``after`` are
    ``(first_day, last_day)`` local dates, inclusive. Never raises for a bad range or too little data."""
    result = _compare(conn, before, after, SEASONS[season])
    result.details = {**result.details, "season": season}
    return result


def _compare(conn: sqlite3.Connection, before: tuple, after: tuple, season: Season) -> AnalysisResult:
    try:
        b0, b1 = _as_date(before[0]), _as_date(before[1])
        a0, a1 = _as_date(after[0]), _as_date(after[1])
    except (TypeError, ValueError, IndexError):
        return _refusal("the comparison periods must be (first day, last day) dates")
    if b1 < b0 or a1 < a0:
        return _refusal("each period must end on or after the day it starts")
    if a0 <= b1:
        return _refusal(REFUSE_ORDER)
    periods = {"before": [b0.isoformat(), b1.isoformat()], "after": [a0.isoformat(), a1.isoformat()]}
    tz = _tz(conn)
    settings = engine._settings(conn)

    changes = _config_changes(conn, tz, b0, b1) + _config_changes(conn, tz, a0, a1)
    if changes:
        return _refusal(REFUSE_CONFIG, periods=periods, config_changes=changes)

    bdays, adays = _days(conn, tz, b0, b1), _days(conn, tz, a0, a1)
    ub, ua = _usable(bdays, season), _usable(adays, season)
    counts = {"before": int(len(ub)), "after": int(len(ua))}
    if min(counts.values()) < MIN_DAYS:
        return _refusal(REFUSE_FEW_DAYS, n=min(counts.values()), periods=periods, usable_days=counts)

    lo, hi = float(ub["out_mean"].min()), float(ub["out_mean"].max())
    outside = int(((ua["out_mean"] < lo) | (ua["out_mean"] > hi)).sum())
    if outside > OUT_OF_RANGE_SHARE * len(ua):
        return _refusal(
            f"the after period has outdoor temperatures outside the before period's range ({lo:.0f}–{hi:.0f} °F)",
            n=len(ua), periods=periods, usable_days=counts, before_range_f=[lo, hi], days_outside=outside,
        )

    bhours = _hours_weather(conn, tz, b0, b1)
    fit = season.fit(bdays, hours=bhours, tz=tz)
    if not fit.ok:
        return _refusal(f"the before period's {season.name} model could not be fitted: {fit.refusal}", n=fit.n, periods=periods, usable_days=counts)
    if fit.details.get("early"):
        return _refusal(season.refuse_early("before", fit.n), n=fit.n, periods=periods, usable_days=counts)
    if fit.grade not in ("A", "B"):
        return _refusal(REFUSE_GRADE, n=fit.n, periods=periods, usable_days=counts, before_grade=fit.grade)

    pred = changepoint.predict(fit, ua).to_numpy(dtype="float64")
    actual = ua[season.runtime].to_numpy(dtype="float64")
    ok = np.isfinite(pred) & np.isfinite(actual)
    m = int(ok.sum())
    if m < MIN_DAYS:
        return _refusal(REFUSE_FEW_DAYS, n=m, periods=periods, usable_days={**counts, "after_with_weather": m})
    ua_ok = ua[ok]
    pred = np.maximum(pred[ok], 0.0)
    actual = actual[ok]
    total_pred, total_actual = float(pred.sum()), float(actual.sum())
    if total_pred <= 0:
        return _refusal(f"the before model predicts no {season.name} runtime for the after days, so there is nothing to compare", n=m, periods=periods)
    savings = (total_pred - total_actual) / total_pred * 100.0
    stat_iv, u, boot_n, sun_pts = _statistical_interval(fit, ub, ua_ok, savings, total_actual, total_pred / m, season.runtime)

    values: dict[str, float | None] = {
        "savings_pct": savings, "savings_pct_statistical": savings, "predicted_min_per_day": total_pred / m,
        "actual_min_per_day": total_actual / m, "savings_pct_model": None, "model_expected_min_per_day": None,
        "model_actual_min_per_day": None, f"normal_year_{season.name}_hours_change": None,
    }
    intervals: dict[str, tuple[float, float]] = {}
    if stat_iv is not None:
        intervals["savings_pct"] = intervals["savings_pct_statistical"] = stat_iv
    details: dict = {
        "periods": periods, "usable_days": {**counts, "after_with_weather": m}, "before_range_f": [lo, hi], "days_outside_range": outside,
        "before_model": {"grade": fit.grade, "n": int(fit.n), "cv_rmse": fit.metrics.get("cv_rmse"), "rho": fit.metrics.get("rho"),
                         "balance_point": fit.values.get("balance_point"), season.slope: fit.values.get(season.slope)},
        "savings_uncertainty_points": u, "statistical_bootstrap_draws": boot_n, "statistical_sun_shift_points": sun_pts, "method": "statistical",
    }
    weather, caveats = _caveats(ub, ua)
    if season.mode == "cool":
        weather["dew_point"] = {"before": _outdoor_dew(conn, tz, ub, b0, b1), "after": _outdoor_dew(conn, tz, ua, a0, a1)}
    details["weather"] = weather
    if stat_iv is None:
        details["interval_note"] = "the uncertainty of the statistical estimate cannot be computed for these numbers (too few effective days)"

    # chart rows: the baseline's fitted days before, its prediction for the after days (actual runtime beside both)
    fitted = changepoint.predict(fit, ub).to_numpy(dtype="float64")
    rows = []
    for period, frame, yhat in (("before", ub, fitted), ("after", ua, changepoint.predict(fit, ua).to_numpy(dtype="float64"))):
        for d, o, a, p in zip(frame.index, frame["out_mean"], frame[season.runtime], yhat):
            rows.append({"date": pd.Timestamp(d).date().isoformat(), "period": period, "out_mean": float(o), "actual": float(a),
                         "predicted": None if not np.isfinite(p) else float(max(p, 0.0)), "model": None})
    details["days"] = rows

    # the thermal fits take the days nearest the change among usable days of that season
    near = ((b0, ub.index[-1].date()), (ua.index[0].date(), a1))
    changes_, head, note, windows, rb, ra = _physical(conn, tz, *near, settings, season)
    details["param_changes"] = changes_
    details["headline"] = head
    details["physical_windows"] = windows
    if note:
        details["physical_note"] = note

    # the headline saving: the before thermal model's counterfactual when it can be run (it handles sun physically)
    try:
        cf, why = _counterfactual(conn, tz, rb, a0, a1, pd.DatetimeIndex(ua_ok.index), season)
    except Exception:
        log.exception("thermal-model counterfactual for the comparison failed")
        cf, why = None, "the thermal-model simulation failed unexpectedly; see the log"
    if cf is not None:
        values.update(savings_pct=cf["savings_pct"], savings_pct_model=cf["savings_pct"],
                      model_expected_min_per_day=cf["simulated_min_per_day"], model_actual_min_per_day=cf["actual_min_per_day"])
        intervals.pop("savings_pct", None)
        if cf["interval"] is not None:
            intervals["savings_pct"] = intervals["savings_pct_model"] = cf["interval"]
        details["method"] = "thermal model"
        details["model"] = {k: cf[k] for k in ("days", "draws", "interval_basis", "runtime_nmbe_before")}
        if cf["interval"] is None:
            details["interval_note"] = "the thermal model carries no parameter uncertainty or hold-out bias, so its saving has no interval"
        for row in rows:
            if row["period"] == "after":
                row["model"] = cf["by_day"].get(row["date"])
        if stat_iv is not None and cf["interval"] is not None and (stat_iv[0] > cf["interval"][1] or stat_iv[1] < cf["interval"][0]):
            caveats.append(
                f"the statistical estimate ({savings:+.1f}%) and the thermal model ({cf['savings_pct']:+.1f}%) disagree by more than "
                "their intervals; the thermal model's figure is shown because it accounts for sun and the setpoint schedule, "
                "but treat the result with care"
            )
    else:
        details["model_note"] = why
    details["caveats"] = caveats + _season_caveats(weather, details["method"], season)
    if details["method"] != "thermal model" and (fit.details or {}).get("balance_point_observed") is False:
        details["caveats"].append(
            "the before period had no flat-side days to observe the balance point (2P linear model used); "
            "the comparison grade is capped at C"
        )
    if season.mode == "cool":
        details["caveats"] += _humidity_caveats(weather, details["method"], fit.details.get("terms", ()),
                                               rb is not None and rb.ok and rb.details.get("w_ref_gkg") is not None)

    hours = None
    try:
        hours, hiv, ny = _rc_normal_year(conn, tz, rb, ra, cf["setpoint_by_hour"] if cf is not None else None, season)
    except Exception:
        log.exception("thermal-model normal-year rating for the comparison failed")
        ny = None
    if ny is not None:
        details["normal_year"] = ny
    else:
        hours, hiv, extra = _normal_year(conn, tz, fit, adays, season)
        details.update(extra)
        if hours is not None and _sun_shift(weather) is not None:
            details["caveats"].append(
                "the typical-year change comes from two change-point models fitted to periods with different sun; "
                "it carries the same seasonal bias as the statistical saving"
            )
    values[f"normal_year_{season.name}_hours_change"] = hours
    if hours is not None and hiv is not None:
        intervals[f"normal_year_{season.name}_hours_change"] = hiv

    out_grade = fit.grade
    if details["method"] != "thermal model" and (fit.details or {}).get("balance_point_observed") is False and out_grade in ("A", "B"):
        out_grade = "C"
    return AnalysisResult(kind=KIND, ok=True, n=int(fit.n), grade=out_grade, values=values, intervals=intervals,
                          metrics={"cv_rmse": fit.metrics.get("cv_rmse", float("nan"))}, details=details)


def log_periods(conn: sqlite3.Connection, log_id: int, days_each_side: int = DEFAULT_DAYS_EACH_SIDE) -> tuple[tuple, tuple, date] | None:
    """(before, after, entry date) around a house-log entry, or None without such an entry. The before period ends the
    day before the entry and the after period starts the day after (the entry's own day is in neither); both are cut
    to the days that exist in the day table (the after period stops at the newest day)."""
    row = conn.execute("SELECT date FROM log_entry WHERE id = ?", (int(log_id),)).fetchone()
    if row is None:
        return None
    n = max(int(days_each_side), 1)
    d = _as_date(row["date"])
    first, last = conn.execute("SELECT MIN(date), MAX(date) FROM day").fetchone()
    b1 = d - timedelta(days=1)
    b0 = d - timedelta(days=n)
    a0 = d + timedelta(days=1)
    a1 = d + timedelta(days=n)
    if first is not None:
        b0 = max(b0, _as_date(first))
        a1 = min(a1, _as_date(last))
    b0, a1 = min(b0, b1), max(a1, a0)     # an empty side stays a (too short) period instead of a bad range
    return (b0, b1), (a0, a1), d


def compare_log_entry(conn: sqlite3.Connection, log_id: int, days_each_side: int = DEFAULT_DAYS_EACH_SIDE,
                      season: str = "heating") -> AnalysisResult:
    """Compare the ``days_each_side`` days before a house-log entry with those after it (``log_periods``)."""
    got = log_periods(conn, log_id, days_each_side)
    if got is None:
        return _refusal("there is no such house-log entry", season=season)
    before, after, d = got
    result = compare(conn, before, after, season)
    result.details = {**result.details, "log_id": int(log_id), "log_date": d.isoformat()}
    return result
