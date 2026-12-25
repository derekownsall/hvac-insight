"""What-if planner (spec 6.4): what a house change would do to heating, cooling, the cold limit and the hold time.

The stored thermal models (``rc_heat``, and ``rc_cool`` when one exists) are rebuilt with ``rc_model.fit_from_result``,
changed multiplicatively (``new = old * (1 + f)``, see ``PRESETS``) and simulated through the stored typical weather
year under a thermostat at the chosen setpoints, once as they are and once changed. Everything is a *label estimate*,
not a measurement: the model describes today's house and the typical year is a statistical weather year.

* ``heating_hours_*`` / ``cooling_hours_*``: equipment run hours over the typical year; ``*_change_pct`` is the
  relative change of the changed house against the unchanged one.
* ``cold_limit_*``: the outdoor temperature where the heat pump's output meets the heat loss at the heating setpoint
  (``coldlimit.physical``; no wind), ``hold_time_*``: hours the house takes to fall 10 degF with the heat off at the
  99 percent design temperature (``coldlimit.hold_time``).
* ``summer_peak_runtime_*``: the busiest local day of the cooling simulation, in hours of runtime.

Intervals (95 percent) come from parameter draws (``n_draws``, default 100): each draw is a baseline *and* a changed
house with the same change applied, so the interval of a change is the spread of the differences. The draws follow the
fit's full parameter covariance (``fit.cov``: the stored ``details["param_cov"]``, which keeps the strong correlations
between heat loss, internal gains and heat-pump delivery). A result stored before the covariance was kept rebuilds a
diagonal one from the parameter intervals, which ignores those correlations (and is wider); ``details.note`` says
which was used.

A change to a parameter the fitted model holds at zero (``k_inf`` on a model without a wind term) has no effect and
is listed in ``details.no_effect``. Cooling changes apply to the same envelope parameters as heating; the capacity
presets scale the cooling capacity too. Refusals are human-readable and never raise.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from hvac.analysis import coldlimit, rc_model as rc
from hvac.analysis.normal_year import _five_minute
from hvac.analysis.stats import AnalysisResult

KIND = "whatif"
PRESETS: dict[str, dict[str, float]] = {
    "attic_insulation": {"k_ua": -0.15},
    "air_sealing": {"k_inf": -0.25},
    "window_film_south": {"a_s": -0.30},
    "new_windows": {"k_ua": -0.08, "k_inf": -0.10, "a_n": -0.3, "a_e": -0.3, "a_s": -0.3, "a_w": -0.3},
    "heat_pump_capacity_plus_10": {"q0": 0.10, "q1": 0.10},
    "underbelly_insulation": {"k_ua": -0.12, "k_inf": -0.15},
    "duct_sealing": {"q0": 0.12, "q1": 0.12},
    "skirting_air_seal": {"k_inf": -0.30, "k_ua": -0.05},
}
CHANGEABLE = ("k_ua", "k_inf", "a_n", "a_e", "a_s", "a_w", "a_roof", "q0", "q1")
SLIDER_RANGE = (-0.5, 0.5)
N_DRAWS = 100
INTERVAL = (2.5, 97.5)
DEFAULT_HEAT_SP = 68.0
DEFAULT_COOL_SP = 76.0
MIN_TYPICAL_HOURS = 8000
_STEPS_PER_HOUR = 12
_NOTE = (
    "Estimates, not measurements: the fitted thermal model of today's house is simulated through the typical weather year "
    "with and without the change. Intervals come from {n} parameter draws {how}."
)
_NOTE_FULL = "that follow the fitted parameters' covariance (including how they trade off against each other)"
_NOTE_DIAG = ("that treat the fitted parameters as independent (this stored fit predates the saved covariance), so they ignore "
              "correlations between parameters")


# ---------------------------------------------------------------------------------- helpers
def merge_changes(preset: str | None, changes: dict | None) -> dict[str, float]:
    """A preset's fractions, then explicit ``changes`` on top. Raises ValueError for an unknown preset or parameter, or a
    fraction at or below -100 percent."""
    out: dict[str, float] = {}
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose one of: {', '.join(PRESETS)}")
        out.update(PRESETS[preset])
    for name, frac in (changes or {}).items():
        if name not in CHANGEABLE:
            raise ValueError(f"{name!r} cannot be changed here; choose from: {', '.join(CHANGEABLE)}")
        try:
            f = float(frac)
        except (TypeError, ValueError):
            raise ValueError(f"the change for {name} is not a number") from None
        if not math.isfinite(f) or f <= -1.0 or f > 10.0:
            raise ValueError(f"the change for {name} must be a fraction above -1 (-0.15 means 15% less) and at most 10")
        out[name] = f
    return out


def _apply(fit: rc.RCFit, theta: np.ndarray, changes: dict[str, float]) -> rc.RCFit:
    """``fit`` with parameter vector ``theta`` (PARAM_NAMES order), changed multiplicatively."""
    params = {n: float(theta[i]) for i, n in enumerate(rc.PARAM_NAMES)}
    for name, f in changes.items():
        params[name] *= 1.0 + f
    return dataclasses.replace(fit, params=params)


def _draws(fit: rc.RCFit, n: int, seed: int) -> np.ndarray:
    """``n`` parameter vectors from N(theta, fit.cov) (unknown entries 0, so such a parameter is held; a covariance
    that is not positive semi-definite is repaired by clipping negative eigenvalues), kept inside the optimiser's
    bounds."""
    theta = fit.theta()
    cov = np.nan_to_num(np.asarray(fit.cov, dtype="float64"))
    w, v = np.linalg.eigh((cov + cov.T) / 2)
    root = v * np.sqrt(np.clip(w, 0.0, None))
    z = np.random.default_rng(seed).standard_normal((n, len(theta)))
    sp = rc._space(fit.mode)
    return np.clip(theta + z @ root.T, sp.lo, sp.hi)


def _has_correlations(fit: rc.RCFit) -> bool:
    cov = np.nan_to_num(np.asarray(fit.cov, dtype="float64"))
    return bool(np.any(cov - np.diag(np.diag(cov)) != 0))


def _interval(values: list[float | None], centre: float | None) -> tuple[float, float] | None:
    v = np.array([x for x in values if x is not None and math.isfinite(x)], dtype="float64")
    if centre is None or len(v) < 5:
        return None
    lo, hi = np.percentile(v, INTERVAL)
    return (float(min(lo, centre)), float(max(hi, centre)))


class _Year:
    """The typical year on the 5-minute grid, shared by every simulation."""

    def __init__(self, typical: pd.DataFrame, tz: str):
        x = _five_minute(typical)
        self.ok = x is not None
        if not self.ok:
            return
        self.to, self.wind, self.sun = x["to"], x["wind"], x["sun"]
        self.out_w = x["out_w"]
        self.index = pd.date_range(typical.index[0], periods=len(typical) * _STEPS_PER_HOUR, freq="5min")
        self.period = rc._period_of(self.index, tz)
        self.days = np.asarray(self.index.tz_convert(tz).tz_localize(None).normalize())

    def run(self, fit: rc.RCFit, setpoint: float, mode: str) -> tuple[float, float, float]:
        """(run hours over the year, the busiest local day's run hours, unmet degree-hours when saturated)."""
        sp = np.full(len(self.to), float(setpoint))
        start = float(setpoint) - fit.params["c_off"]
        sim = rc.simulate(fit, self.to, self.wind, self.sun, self.period, sp, (start, start), mode, index=self.index, substeps=1,
                          out_w=self.out_w)
        hours = sim.run * rc.DT_H
        daily = pd.Series(hours).groupby(self.days).sum()
        indoor = sim.ti + fit.params["c_off"]
        saturated = sim.run >= 0.999
        deficit = np.maximum(0.0, sp - indoor) if mode == "heat" else np.maximum(0.0, indoor - sp)
        unmet_dh = float(np.sum(deficit[saturated]) * rc.DT_H)
        return float(hours.sum()), float(daily.max()), unmet_dh


def _pct(base: float, new: float) -> float | None:
    if base > 1e-9:
        return 100.0 * (new - base) / base
    return 0.0 if abs(new - base) < 1e-9 else None


# ---------------------------------------------------------------------------------- the planner
def whatif(
    fit_heat: rc.RCFit | None,
    fit_cool: rc.RCFit | None,
    typical_year: pd.DataFrame,
    changes: dict[str, float],
    setpoints: dict,
    n_draws: int = N_DRAWS,
    seed: int = 0,
) -> AnalysisResult:
    """Simulate the typical year with and without ``changes`` (fractions, see ``PRESETS``) at ``setpoints``
    (``heat_sp``, ``cool_sp``, ``tz``, optionally ``design_temp_f``). Kind ``whatif``, computed on demand."""
    if fit_heat is None and fit_cool is None:
        return AnalysisResult.refuse(KIND, "the what-if planner needs the fitted heating thermal model (rc_heat), which has not been fitted yet")
    if typical_year is None or len(typical_year) < MIN_TYPICAL_HOURS or "temp" not in typical_year.columns:
        return AnalysisResult.refuse(KIND, "there is no typical weather year yet; run `python -m hvac weather normals` to build it")
    try:
        changes = merge_changes(None, changes)
    except ValueError as e:
        return AnalysisResult.refuse(KIND, str(e))
    tz = setpoints.get("tz") or coldlimit.DEFAULT_TZ
    heat_sp = float(setpoints.get("heat_sp") or DEFAULT_HEAT_SP)
    cool_sp = float(setpoints.get("cool_sp") or DEFAULT_COOL_SP)
    year = _Year(typical_year, tz)
    if not year.ok:
        return AnalysisResult.refuse(KIND, "the typical year has too few usable temperatures; run `python -m hvac weather normals` again")
    design = setpoints.get("design_temp_f")
    if design is None:
        design = float(np.nanpercentile(typical_year["temp"].to_numpy(dtype="float64"), 1))
    n_draws = max(int(n_draws), 0)

    models = [("heating", fit_heat, "heat", heat_sp)] if fit_heat is not None else []
    if fit_cool is not None:
        models.append(("cooling", fit_cool, "cool", cool_sp))
    draws = {label: _draws(f, n_draws, seed + i) for i, (label, f, _m, _s) in enumerate(models)}

    values: dict[str, float | None] = {}
    intervals: dict[str, tuple[float, float]] = {}
    details: dict = {
        "changes": changes,
        "setpoints": {"heat_sp": heat_sp, "cool_sp": cool_sp},
        "design_temp_f": float(design),
        "draws": n_draws,
        "unit": "runtime_hours",
    }
    if any(k in changes for k in ("q0", "q1")):
        details["energy_note"] = "Scaling heat-pump capacity changes runtime hours, not necessarily energy consumption (kWh)."

    def put(key: str, centre: float | None, samples: list[float | None]) -> None:
        values[key] = centre
        iv = _interval(samples, centre)
        if iv is not None:
            intervals[key] = iv

    for label, fit, mode, sp in models:
        b = year.run(_apply(fit, fit.theta(), {}), sp, mode)
        nw = year.run(_apply(fit, fit.theta(), changes), sp, mode)
        base_d, new_d = [], []
        for theta in draws[label]:
            base_d.append(year.run(_apply(fit, theta, {}), sp, mode))
            new_d.append(year.run(_apply(fit, theta, changes), sp, mode))
        put(f"{label}_hours_base", b[0], [x[0] for x in base_d])
        put(f"{label}_hours_new", nw[0], [x[0] for x in new_d])
        put(f"{label}_change_pct", _pct(b[0], nw[0]), [_pct(x[0], y[0]) for x, y in zip(base_d, new_d)])
        values[f"{label}_unmet_deg_h_base"] = b[2]
        values[f"{label}_unmet_deg_h_new"] = nw[2]
        if mode == "cool":
            put("summer_peak_runtime_base", b[1], [x[1] for x in base_d])
            put("summer_peak_runtime_new", nw[1], [x[1] for x in new_d])
    if fit_cool is None:
        details["cooling_reason"] = "there is no fitted cooling thermal model (rc_cool) yet, so cooling and the summer peak are not simulated"
        for key in ("cooling_hours_base", "cooling_hours_new", "cooling_change_pct", "summer_peak_runtime_base", "summer_peak_runtime_new"):
            values[key] = None

    if fit_heat is None:   # cooling only: everything below, and the heating hours, come from the heating model
        details["heating_reason"] = "there is no usable heating thermal model (rc_heat), so heating, the cold limit and the hold time are not simulated"
        for key in ("heating_hours_base", "heating_hours_new", "heating_change_pct", "cold_limit_base", "cold_limit_new", "hold_time_base",
                    "hold_time_new"):
            values[key] = None
        return _finish(fit_cool, "cooling", changes, values, intervals, details, n_draws)

    # physical cold limit and hold time (heating fit) at realistic design wind when infiltration is modelled
    has_wind = bool(rc.STRUCTURES.get(fit_heat.structure, {}).get("wind")) and float(fit_heat.params.get("k_inf") or 0.0) > 0.0
    design_wind = float(coldlimit.WIND_MPH) if has_wind else 0.0
    details["design_wind_mph"] = design_wind
    cl_key = "limit_wind10_f" if design_wind > 0.0 else "limit_f"
    base_fit, new_fit = _apply(fit_heat, fit_heat.theta(), {}), _apply(fit_heat, fit_heat.theta(), changes)
    for tag, f in (("base", base_fit), ("new", new_fit)):
        phys = coldlimit.physical(f, heat_sp, n_draws=1)
        values[f"cold_limit_{tag}"] = phys.values.get(cl_key) if phys.ok else None
        if not phys.ok:
            details[f"cold_limit_{tag}_reason"] = phys.refusal
        hold = coldlimit.hold_time(f, heat_sp, float(design), wind=design_wind)
        values[f"hold_time_{tag}"] = hold
        if hold is None:
            details[f"hold_time_{tag}_reason"] = f"the house does not fall {coldlimit.HOLD_DROP_F:.0f} degF within {coldlimit.HOLD_MAX_H} hours at {design:.0f} degF"
    cl_b, cl_n, ho_b, ho_n = [], [], [], []
    for theta in draws["heating"]:
        fb, fn = _apply(fit_heat, theta, {}), _apply(fit_heat, theta, changes)
        cl_b.append(float(coldlimit._limit_from(fb.theta(), heat_sp, design_wind)[0]))
        cl_n.append(float(coldlimit._limit_from(fn.theta(), heat_sp, design_wind)[0]))
        ho_b.append(coldlimit.hold_time(fb, heat_sp, float(design), wind=design_wind))
        ho_n.append(coldlimit.hold_time(fn, heat_sp, float(design), wind=design_wind))
    for key, sample in (("cold_limit_base", cl_b), ("cold_limit_new", cl_n), ("hold_time_base", ho_b), ("hold_time_new", ho_n)):
        iv = _interval(sample, values[key])
        if iv is not None:
            intervals[key] = iv

    return _finish(fit_heat, "heating", changes, values, intervals, details, n_draws)


def _finish(fit: rc.RCFit, label: str, changes: dict, values: dict, intervals: dict, details: dict, n_draws: int) -> AnalysisResult:
    """The result, with the notes and grade taken from ``fit`` (the heating model, else the cooling one)."""
    no_effect = [n for n, f in changes.items() if f != 0 and fit.params.get(n, 0.0) == 0.0]
    if no_effect:
        details["no_effect"] = [f"{n}: the fitted {label} model has none of it (0), so changing it by a fraction does nothing" for n in no_effect]
    details["note"] = _NOTE.format(n=n_draws, how=_NOTE_FULL if _has_correlations(fit) else _NOTE_DIAG)
    width = intervals.get(f"{label}_change_pct")
    grade = "insufficient" if width is None else ("B" if width[1] - width[0] <= 5.0 else "C")
    return AnalysisResult(kind=KIND, ok=True, n=int(fit.n_obs), grade=grade, values=values, intervals=intervals, details=details)
