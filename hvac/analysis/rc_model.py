"""Grey-box thermal model of the house: 1R1C / 2R2C / 2R2C+wind with a quantisation-aware Kalman filter (spec 6.4).

Everything is per unit of air capacitance (``Ca``) and in hours, so nothing here needs a heat input
to be measured: ``k_ua`` = UA/Ca (1/h), ``k_inf`` = UA_inf/Ca (1/h per mph), ``r_m`` = Cm/Ca, ``k_m`` = 1/(Rm*Ca)
(1/h), solar apertures ``a_*`` in degF/h per W/m2, internal gains ``g_*`` in degF/h and the heat-pump
delivery ``q0 + q1 (To - 32)`` in degF/h. Absolute BTU/h values need the rated capacities (``anchor_absolute``).

Model, on a 5-minute grid with zero-order-held inputs and exact discretisation::

    dTi/dt = -(k_ua + k_inf wind)(Ti - To) + k_m (Tm - Ti) + a . sun + g_period + run (q0 + q1 (To - 32))
    dTm/dt = (k_m / r_m)(Ti - Tm)

Cooling only: the delivery is ``q0 + q1 (To - 32) + q_w (W - w_ref)``, ``W`` the outdoor moisture in g of water per kg of
dry air. Part of an air conditioner's work goes into drying the air, so a muggy day removes less heat per minute of
running (``q0 < 0``, ``q_w >= 0``). ``w_ref`` is the mean moisture of the fitted window, so ``q0`` keeps meaning the output
in that window's typical weather. ``q_w`` is fitted only when the moisture is known and varies; it is 0 otherwise.

Measurements: the thermostat reading is the air temperature plus ``c_off``, rounded to a whole degF. The
rounding is modelled as noise of variance 1/12 (plus 0.05 degF of sensor noise) at every grid point, and each
1 degF step of the reading is an extra, sharper observation (the true temperature crossed the midpoint at that
moment; variance 0.02).

Unknown time is never idle time: a grid step whose run fraction or weather is unknown ends a *segment*, and the
filter is restarted at the next one (``build_inputs`` documents what makes a step unknown).

Two documented deviations from the plan text, both to keep a 30-day fit within its time budget:

* the 2x2 matrix exponential is evaluated in closed form (eigen-decomposition, vectorised over all steps)
  instead of calling ``scipy.linalg.expm`` per step; ``test_discretisation_matches_expm`` checks they agree;
* the filter itself is statsmodels' compiled Kalman filter (time-varying system matrices, per-segment restarts
  expressed as a reset step), not a Python loop.

Uncertainty, plainly. The inverse Hessian alone is far too confident: the rounded, held reading is not the
independent Gaussian noise the filter assumes, and that misspecification shifts the *scale* of the parameters
(k_ua, k_inf, q0, the apertures and gains move together by a few percent; ratios such as the time constant hardly
move). On the synthetic house the scale bias was about -3% against Hessian standard deviations of 0.4-2%, so the
90% intervals almost never covered the truth, and more data made it worse (the bias stays, the sd shrinks). The
innovations are close to white (lag-1 autocorrelation ~0.3, summed-ACF factor ~1) and a sandwich (HAC) covariance is
no wider than the Hessian, so the gap is bias, not autocorrelated noise. The fit therefore measures its own
sensitivity to the quantisation model: it is refitted with the grid observations' rounding variance multiplied by
the mean number of grid points a reading is held (the extreme where every held point repeats one rounding error
instead of contributing an independent one). The truth lay between the two fits in every synthetic run (the
independent fit about 3% low, the held fit about 4% high), so the shift ``d`` between them enters the covariance
as a rank-one term ``d d' / 1.645^2``: every 90% interval reaches at least to the other fit, and the parameters
keep the correlation of a common scale error. ``RCFit.model_form`` records which term was added.

Identifiability, plainly: a constant offset of the reading is indistinguishable from a constant level of internal
gains (``g + k_ua c_off`` is all the idle dynamics see). Only the wind term ``k_inf wind (Ti - To)`` separates
them, so ``c_off`` carries a wide interval and the gains are reported *relative to* it.
"""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels.tsa.statespace import kalman_filter
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

from hvac.analysis.frames import state_on_grid
from hvac.analysis.humidity import moisture_gkg
from hvac.analysis.stats import AnalysisResult, cv_rmse, grade, nmbe

if TYPE_CHECKING:  # pragma: no cover
    from hvac.analysis.engine import EngineInput

log = logging.getLogger(__name__)

STEP = pd.Timedelta(minutes=5)
DT_H = 5 / 60
BTUH_PER_FT2_PER_WM2 = 0.3169983  # 1 W/m2 = 0.317 BTU/(h ft2)
WALLS = ("n", "e", "s", "w")

PARAM_NAMES = (
    "k_ua", "k_inf", "r_m", "k_m", "a_n", "a_e", "a_s", "a_w", "a_roof",
    "g_night", "g_morning", "g_day", "g_evening", "q0", "q1", "c_off", "log_qproc", "q_w",
)
P = {name: i for i, name in enumerate(PARAM_NAMES)}
SUN_PARAMS = ("a_n", "a_e", "a_s", "a_w", "a_roof")
GAIN_PARAMS = ("g_night", "g_morning", "g_day", "g_evening")
PERIOD_LABELS = ("night 22-6", "morning 6-9", "day 9-17", "evening 17-22")

STRUCTURES = {
    "1R1C": {"mass": False, "wind": False},
    "2R2C": {"mass": True, "wind": False},
    "2R2C_wind": {"mass": True, "wind": True},
}
_SIMPLICITY = list(STRUCTURES)  # simplest first

MOIST_MIN_KNOWN = 0.85          # q_w is fitted only if this share of the usable steps has a known outdoor moisture
MOIST_MIN_SD = 0.5              # ... and it varies at least this much (g/kg): otherwise it cannot be told from q0
SENSOR_NOISE_SD = 0.05          # irreducible sensor noise floor, degF
MEAS_VAR = 1 / 12 + SENSOR_NOISE_SD**2  # default 1 degF quantisation + sensor noise, degF^2
STEP_VAR = 0.02                 # the midpoint observation at a >= 0.5 degF step
SHORT_BREAK_MAX_H = 3.0         # propagate deep mass Tm across segment breaks up to 3 hours
QUANT_Z = 1.645                 # the quantisation-sensitivity term puts the other fit at the edge of the 90% interval
FALLBACK_SD_FACTOR = 4.0        # sd inflation when that refit fails (the synthetic checks needed ~4-5x)
BOOT_DRAWS = 30                 # week-block bootstrap refits when the Hessian is not positive definite
NOT_IDENTIFIED_RANGE = 0.25     # sd above this share of a parameter's allowed range: no interval, "not identified"
MASS_NOISE_FRACTION = 0.01      # process noise on Tm relative to Ti (keeps the covariance well conditioned)
INIT_COV = (0.5, 2.0)           # prior variance of (Ti, Tm) at the start of every segment
MIN_SEGMENT_POINTS = 6          # a segment shorter than 30 minutes carries no dynamics information
MIN_OBS = 200                   # fewer grid observations than this cannot be fitted
HOLDOUT_FRACTION = 0.2
BAD_LOGLIK = -1e12


# ---------------------------------------------------------------------------------- parameter space
@dataclass(frozen=True)
class _Space:
    """Bounds and optimiser coordinates: ``u = ln(theta)`` for positive scale parameters (``sign`` -1 for the
    cooling ``q0``), else ``u = theta / scale``. ``jitter`` is the spread of the random restarts, in u units."""

    lo: np.ndarray
    hi: np.ndarray
    log: np.ndarray
    scale: np.ndarray
    sign: np.ndarray
    jitter: np.ndarray

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            logs = np.log(np.maximum(self.sign * theta, 1e-300))
        return np.where(self.log, logs, theta / self.scale)

    def to_theta(self, u: np.ndarray) -> np.ndarray:
        return np.where(self.log, self.sign * np.exp(np.minimum(u, 50.0)), u * self.scale)

    def jac(self, theta: np.ndarray) -> np.ndarray:
        """d theta / d u."""
        return np.where(self.log, theta, self.scale)

    def u_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.to_u(np.where(self.log & (self.sign < 0), self.hi, self.lo)), self.to_u(np.where(self.log & (self.sign < 0), self.lo, self.hi))
        lo = np.where(self.log, np.minimum(a, b), self.lo / self.scale)
        hi = np.where(self.log, np.maximum(a, b), self.hi / self.scale)
        return lo, hi


def _space(mode: str) -> _Space:
    heat = mode == "heat"
    rows = {  # name: (lo, hi, log, scale, jitter)
        "k_ua": (0.003, 3.0, True, 1.0, 0.7),
        "k_inf": (0.0, 0.5, False, 0.001, 3.0),
        "r_m": (0.02, 300.0, True, 1.0, 1.0),
        "k_m": (0.01, 30.0, True, 1.0, 1.0),
        "a_n": (0.0, 0.05, False, 0.001, 2.0), "a_e": (0.0, 0.05, False, 0.001, 2.0),
        "a_s": (0.0, 0.05, False, 0.001, 2.0), "a_w": (0.0, 0.05, False, 0.001, 2.0),
        "a_roof": (0.0, 0.05, False, 0.001, 2.0),
        "g_night": (0.0, 6.0, False, 0.1, 3.0), "g_morning": (0.0, 6.0, False, 0.1, 3.0),
        "g_day": (0.0, 6.0, False, 0.1, 3.0), "g_evening": (0.0, 6.0, False, 0.1, 3.0),
        "q0": ((0.2, 80.0, True, 1.0, 0.6) if heat else (0.2, 80.0, True, 1.0, 0.6)),
        "q1": (-1.0, 1.0, False, 0.01, 4.0),
        "c_off": (-3.0, 3.0, False, 0.1, 5.0),
        "log_qproc": (-9.0, 3.0, False, 1.0, 1.5),
        "q_w": (0.0, 1.5, False, 0.02, 3.0),
    }
    lo = np.array([rows[n][0] for n in PARAM_NAMES])
    hi = np.array([rows[n][1] for n in PARAM_NAMES])
    log = np.array([rows[n][2] for n in PARAM_NAMES])
    scale = np.array([rows[n][3] for n in PARAM_NAMES])
    jitter = np.array([rows[n][4] for n in PARAM_NAMES])
    sign = np.ones(len(PARAM_NAMES))
    if not heat:  # cooling removes heat: q0 < 0
        sign[P["q0"]] = -1.0
        lo[P["q0"]], hi[P["q0"]] = -rows["q0"][1], -rows["q0"][0]
    return _Space(lo, hi, log, scale, sign, jitter)


def _free_mask(structure: str, offset: bool = False, moist: bool = False) -> np.ndarray:
    """Parameters the optimiser moves. ``c_off`` is fixed at its current value unless ``offset``: it is
    indistinguishable from the level of the internal gains (see the module note), so freeing it only slows the
    optimiser down along a flat ridge and widens every interval."""
    spec = STRUCTURES[structure]
    free = np.ones(len(PARAM_NAMES), dtype=bool)
    free[P["c_off"]] = offset
    free[P["q_w"]] = moist
    if not spec["wind"]:
        free[P["k_inf"]] = False
    if not spec["mass"]:
        free[P["r_m"]] = free[P["k_m"]] = False
    return free


def default_params(mode: str = "heat") -> np.ndarray:
    th = np.zeros(len(PARAM_NAMES))
    for name, v in {"k_ua": 0.1, "k_inf": 0.0, "r_m": 3.0, "k_m": 0.1, "q0": 5.0, "q1": 0.05, "log_qproc": -5.0}.items():
        th[P[name]] = v
    th[[P[n] for n in SUN_PARAMS]] = 0.002
    th[[P[n] for n in GAIN_PARAMS]] = 0.3
    if mode != "heat":
        th[P["q0"]] = -5.0
    return th


# ---------------------------------------------------------------------------------- inputs
@dataclass
class RCInputs:
    """Model inputs on the 5-minute grid (``index`` labels the START of each interval).

    ``to``/``wind``: mean over the interval; ``sun`` (n x 5: wall_n, wall_e, wall_s, wall_w, ghi as roof): the
    value for the interval (from the hourly row that ENDS after it); ``run``: fraction of the interval the equipment
    ran, NaN when any of it is unknown (gap, no data, another mode); ``period``: 0 night 22-6, 1 morning 6-9,
    2 day 9-17, 3 evening 17-22 (local); ``y``: indoor reading at the start of the interval (NaN where unknown);
    ``steps``: (grid index, midpoint) of every 1 degF change of the reading; ``setpoint``: the active setpoint."""

    index: pd.DatetimeIndex
    to: np.ndarray
    wind: np.ndarray
    sun: np.ndarray
    run: np.ndarray
    period: np.ndarray
    y: np.ndarray
    steps: list[tuple[int, float]]
    mode: str
    setpoint: np.ndarray
    _cache: dict = field(default_factory=dict, repr=False, compare=False)
    out_w: np.ndarray | None = None   # outdoor moisture, g/kg, mean over the interval; NaN unknown
    delta_t: float | None = None      # indoor temperature quantisation step (degF); None -> auto-detected

    def __len__(self) -> int:
        return len(self.index)


def _detect_quant_step(y: np.ndarray) -> float:
    """Auto-detect indoor thermometer quantisation step (1.0 F vs 0.1 F / 0.18 F) from finite readings."""
    yf = np.asarray(y, dtype="float64")
    yf = yf[np.isfinite(yf)]
    if len(yf) == 0:
        return 1.0
    is_int = float(np.mean(np.abs(yf - np.round(yf)) < 1e-2)) > 0.95
    diffs = np.abs(np.diff(yf))
    nz = diffs[diffs > 1e-3]
    if is_int and (len(nz) == 0 or float(np.percentile(nz, 25)) >= 0.8):
        return 1.0
    yf_c10 = ((yf - 32.0) / 1.8) * 10.0
    is_c01 = float(np.mean(np.abs(yf_c10 - np.round(yf_c10)) < 5e-2)) > 0.90
    is_f01 = float(np.mean(np.abs(yf * 10.0 - np.round(yf * 10.0)) < 5e-2)) > 0.90
    if len(nz) == 0:
        if is_int:
            return 1.0
        if is_c01 and not is_f01:
            return 0.18
        return 0.1
    sub = nz[nz < 0.8]
    if len(sub) == 0:
        return 1.0
    q = float(np.percentile(sub, 20))
    if is_c01 and (not is_f01 or abs(q - 0.18) < abs(q - 0.1)):
        return 0.18
    if abs(q - 0.18) < 0.04:
        return 0.18
    if is_f01 or abs(q - 0.1) < 0.04:
        return 0.1
    if abs(q - 0.5) < 0.08:
        return 0.5
    return float(np.clip(q, 0.05, 1.0))


def _meas_var_for_step(delta_t: float) -> float:
    return float((delta_t ** 2) / 12.0 + SENSOR_NOISE_SD ** 2)


def _period_of(index: pd.DatetimeIndex, tz) -> np.ndarray:
    h = index.tz_convert(tz).hour.to_numpy()
    return np.where((h >= 22) | (h < 6), 0, np.where(h < 9, 1, np.where(h < 17, 2, 3))).astype(int)


def build_inputs(
    samples: pd.DataFrame,
    weather_5min: pd.DataFrame,
    start: datetime,
    end: datetime,
    tz,
    mode: str,
    gaps: pd.DataFrame | None = None,
    known_until: datetime | None = None,
) -> RCInputs:
    """Inputs for [start, end) on the 5-minute grid (see ``RCInputs``).

    Unknown is not idle: ``state_on_grid`` leaves ``run_frac`` NaN for any interval touching a gap, the time
    before the first sample or after ``known_until`` and those intervals (and any with missing weather or a
    thermostat mode other than ``mode``/off) end a segment, so the filter restarts after them. Weather is the
    5-minute frame of ``load_weather(..., freq="5min")``: temperature and wind are the mean of the values at both
    ends of an interval, radiation is the value of the hourly row that ends after the interval."""
    if mode not in ("heat", "cool"):
        raise ValueError(f"mode must be 'heat' or 'cool', got {mode!r}")
    grid = state_on_grid(samples, "5min", start, end, gaps=gaps, known_until=known_until)
    idx = pd.DatetimeIndex(grid.index).as_unit("ns")
    n = len(idx)
    wx = weather_5min.copy()
    wx.index = pd.DatetimeIndex(wx.index).as_unit("ns")
    here, ahead = wx.reindex(idx), wx.reindex(idx + STEP)

    def col(frame: pd.DataFrame, name: str) -> np.ndarray:
        return frame[name].to_numpy(dtype="float64") if name in frame else np.full(n, np.nan)

    to = (col(here, "temp") + col(ahead, "temp")) / 2
    wind = (col(here, "wind") + col(ahead, "wind")) / 2
    sun = np.column_stack([col(ahead, f"wall_{w}") for w in WALLS] + [col(ahead, "ghi")]) if n else np.empty((0, 5))
    mode_ok = grid["mode_name"].isin([mode, "off"]).to_numpy()
    if "aux_frac" in grid.columns:
        aux_on = pd.to_numeric(grid["aux_frac"], errors="coerce").fillna(0.0).to_numpy(dtype="float64") > 0
        mode_ok = mode_ok & ~aux_on  # treat aux/strip steps as unknown run (segment break)
    elif "aux_power" in grid.columns:
        aux_col = grid["aux_power"]
        aux_on = pd.to_numeric(aux_col.astype("object"), errors="coerce").fillna(0.0).to_numpy(dtype="float64") > 0
        mode_ok = mode_ok & ~aux_on  # treat aux/strip steps as unknown run (segment break)
    run = np.where(mode_ok, grid["run_frac"].to_numpy(dtype="float64"), np.nan)
    y = pd.to_numeric(grid["indoor_temp"], errors="coerce").to_numpy(dtype="float64")
    sp = pd.to_numeric(grid["heat_sp" if mode == "heat" else "cool_sp"], errors="coerce").to_numpy(dtype="float64")
    raw_steps = [abs(b - a) for lst in grid["temp_steps"] for _, a, b in lst if abs(b - a) > 1e-3] if n else []
    delta_t = _detect_quant_step(y)
    if raw_steps and delta_t < 0.5 and float(np.percentile(raw_steps, 20)) >= 0.8:
        delta_t = 1.0
    steps: list[tuple[int, float]] = []
    if n and delta_t >= 0.5:
        t0 = idx[0]
        for lst in grid["temp_steps"]:
            for ts, a, b in lst:
                if abs(abs(b - a) - delta_t) > 1e-2:
                    continue  # only single-quantum changes on coarse (>= 0.5 F) sensors carry midpoint info
                j = int(round((pd.Timestamp(ts).as_unit("ns") - t0) / STEP))
                steps.append((min(max(j, 0), n - 1), (a + b) / 2))
    wet = lambda f: moisture_gkg(col(f, "temp"), col(f, "rh"), col(f, "pressure"))  # noqa: E731
    out_w = (wet(here) + wet(ahead)) / 2
    return RCInputs(idx, to, wind, sun, run, _period_of(idx, tz) if n else np.empty(0, dtype=int), y, steps, mode, sp,
                    out_w=out_w, delta_t=delta_t)


def slice_inputs(x: RCInputs, i0: int, i1: int) -> RCInputs:
    """Grid indices [i0, i1) of ``x`` as a new, independent ``RCInputs``."""
    c = lambda a: a[i0:i1].copy()  # noqa: E731
    return RCInputs(
        x.index[i0:i1], c(x.to), c(x.wind), c(x.sun), c(x.run), c(x.period), c(x.y),
        [(j - i0, v) for j, v in x.steps if i0 <= j < i1], x.mode, c(x.setpoint),
        out_w=None if x.out_w is None else c(x.out_w), delta_t=x.delta_t,
    )


# ---------------------------------------------------------------------------------- segmentation
@dataclass
class _Prep:
    gidx: np.ndarray        # grid index of every compact point
    first: np.ndarray       # compact point starts a segment
    last: np.ndarray        # compact point ends a segment
    to: np.ndarray
    wind: np.ndarray
    sun: np.ndarray
    run: np.ndarray
    period: np.ndarray
    y: np.ndarray           # grid observation, NaN where none
    ys: np.ndarray          # step (midpoint) observation, NaN where none
    y_init: np.ndarray      # at segment starts: the first reading of that segment
    n_obs: int
    mask: np.ndarray = field(default_factory=lambda: np.empty((2, 0), dtype=bool))  # (2, n) which observations exist
    meas_var: float = MEAS_VAR  # variance of a grid observation (the quantisation-sensitivity refit raises it)
    kfs: dict = field(default_factory=dict)
    w: np.ndarray | None = None  # outdoor moisture per compact point (NaN unknown)
    w_ref: float | None = None   # the moisture q_w is measured from; None: the term is off

    @property
    def n(self) -> int:
        return len(self.gidx)


def _valid_steps(x: RCInputs) -> np.ndarray:
    v = (
        np.isfinite(x.run) & np.isfinite(x.to) & np.isfinite(x.wind) & np.isfinite(x.sun).all(axis=1)
        & (x.period >= 0)
    )
    if len(v):
        v[-1] = False  # the last interval has no end point on the grid
    return v


def _segments(x: RCInputs) -> list[tuple[int, int]]:
    """(first, last) grid indices of every usable segment (>= MIN_SEGMENT_POINTS points, at least one reading)."""
    v = _valid_steps(x)
    out: list[tuple[int, int]] = []
    n = len(v)
    i = 0
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i
        while j < n and v[j]:
            j += 1
        # steps i..j-1 are valid: points i..j; trim any leading NaN readings so y_init has no look-ahead
        fin = np.nonzero(np.isfinite(x.y[i : j + 1]))[0]
        if len(fin):
            a = i + int(fin[0])
            if j - a + 1 >= MIN_SEGMENT_POINTS:
                out.append((a, j))
        i = j + 1
    return out


def _prepare(x: RCInputs) -> _Prep:
    cached = x._cache.get("prep")
    if cached is not None:
        return cached
    segs = _segments(x)
    gidx = np.concatenate([np.arange(a, b + 1) for a, b in segs]) if segs else np.empty(0, dtype=int)
    n = len(gidx)
    first = np.zeros(n, dtype=bool)
    last = np.zeros(n, dtype=bool)
    y_init = np.full(n, np.nan)
    pos = 0
    for a, b in segs:
        m = b - a + 1
        first[pos], last[pos + m - 1] = True, True
        seg_y = x.y[a : b + 1]
        y_init[pos] = seg_y[np.isfinite(seg_y)][0]
        pos += m
    where = np.full(len(x), -1, dtype=int)
    where[gidx] = np.arange(n)
    ys = np.full(n, np.nan)
    for j, mid in x.steps:
        if 0 <= j < len(x) and where[j] >= 0:
            ys[where[j]] = mid
    y = x.y[gidx] if n else np.empty(0)
    y_obs = y.copy()
    if n:
        # Segment-start readings initialize Ti = y_init - c_off; mask them in likelihood to avoid double-counting.
        y_obs[first] = np.nan
        # statsmodels univariate filter packs partial [NaN, ys] into slot 0; mask step midpoints where y_obs is NaN.
        ys[np.isnan(y_obs)] = np.nan
    dt_q = float(x.delta_t) if x.delta_t is not None else _detect_quant_step(x.y)
    base_meas_var = _meas_var_for_step(dt_q)
    prep = _Prep(
        gidx=gidx, first=first, last=last, to=x.to[gidx], wind=x.wind[gidx], sun=x.sun[gidx] if n else np.empty((0, 5)),
        run=x.run[gidx], period=x.period[gidx], y=y, ys=ys, y_init=y_init, n_obs=int(np.isfinite(y).sum()),
        mask=np.isfinite(np.column_stack([y_obs, ys])).T, meas_var=base_meas_var,
        w=None if x.out_w is None else x.out_w[gidx],
    )
    x._cache["prep"] = prep
    return prep


# ---------------------------------------------------------------------------------- dynamics
def _discretize(theta: np.ndarray, structure: str, wind: np.ndarray, dt: float) -> dict:
    """Exact zero-order-hold discretisation over ``dt`` hours for every step: ``phi`` (state transition entries)
    and ``psi`` (first column of the integral of exp(A s), the response to a forcing on Ti)."""
    kappa = theta[P["k_ua"]] + theta[P["k_inf"]] * wind
    if not STRUCTURES[structure]["mass"]:
        e = np.exp(-kappa * dt)
        return {"kappa": kappa, "s": 1, "phi11": e, "psi1": -np.expm1(-kappa * dt) / kappa}
    km, r = theta[P["k_m"]], theta[P["r_m"]]
    a11, a12, a21, a22 = -(kappa + km), km, km / r, -km / r
    tr = a11 + a22
    disc = np.sqrt((a11 - a22) ** 2 + 4 * a12 * a21)
    l1, l2 = (tr + disc) / 2, (tr - disc) / 2
    e1, e2 = np.exp(l1 * dt), np.exp(l2 * dt)
    p1, p2 = np.expm1(l1 * dt) / l1, np.expm1(l2 * dt) / l2
    d = disc
    m11, m12, m21, m22 = (a11 - l2) / d, a12 / d, a21 / d, (a22 - l2) / d
    return {
        "kappa": kappa, "s": 2,
        "l1": l1, "l2": l2, "m11": m11, "m12": m12, "m21": m21, "m22": m22,
        "phi11": (e1 * (a11 - l2) - e2 * (a11 - l1)) / d, "phi12": (e1 - e2) * a12 / d,
        "phi21": (e1 - e2) * a21 / d, "phi22": (e1 * (a22 - l2) - e2 * (a22 - l1)) / d,
        "psi1": (p1 * (a11 - l2) - p2 * (a11 - l1)) / d, "psi2": (p1 - p2) * a21 / d,
    }


def _moisture_ref(x: RCInputs) -> float | None:
    """The mean outdoor moisture of the usable steps when ``q_w`` can be fitted to ``x`` (cooling, moisture known and
    varying), else None."""
    if x.mode != "cool" or x.out_w is None:
        return None
    w = x.out_w[_valid_steps(x)]
    known = w[np.isfinite(w)]
    if len(known) == 0 or len(known) < MOIST_MIN_KNOWN * len(w) or known.std() < MOIST_MIN_SD:
        return None
    return float(known.mean())


def _excess(w: np.ndarray | None, ref: float | None):
    """Moisture above the fit's reference; 0 where there is no reference or the moisture is unknown."""
    if w is None or ref is None or not math.isfinite(ref):
        return 0.0
    return np.nan_to_num(np.asarray(w, dtype="float64") - ref)


def _forcing(theta: np.ndarray, kappa: np.ndarray, to, sun, period, excess=0.0):
    """Forcing on Ti (degF/h) without the heat pump, and the heat-pump rate q0 + q1 (To - 32) + q_w * excess."""
    a = theta[[P[n] for n in SUN_PARAMS]]
    g = theta[[P[n] for n in GAIN_PARAMS]]
    base = kappa * to + sun @ a + g[period]
    q = theta[P["q0"]] + theta[P["q1"]] * (to - 32.0) + theta[P["q_w"]] * excess
    return base, q


def _exp_int(rate: np.ndarray, dt: float) -> np.ndarray:
    """Exact integral ``int_0^dt exp(rate * s) ds``, numerically safe as ``rate -> 0``."""
    x = rate * dt
    return np.where(np.abs(x) > 1e-12, np.expm1(x) / x, 1.0) * dt


def _process_cov(theta: np.ndarray, d: dict, dt: float):
    """Exact discrete-time process noise covariance ``int_0^dt exp(A s) Q_c exp(A^T s) ds`` in the eigen-basis."""
    q = math.exp(theta[P["log_qproc"]])
    if d["s"] == 1:
        return (q * _exp_int(-2.0 * d["kappa"], dt),)
    qm = MASS_NOISE_FRACTION * q
    l1, l2 = d["l1"], d["l2"]
    m11, m12, m21, m22 = d["m11"], d["m12"], d["m21"], d["m22"]
    n11, n12, n21, n22 = 1.0 - m11, -m12, -m21, 1.0 - m22
    i11 = _exp_int(2.0 * l1, dt)
    i12 = _exp_int(l1 + l2, dt)
    i22 = _exp_int(2.0 * l2, dt)
    p11_00 = q * m11 * m11 + qm * m12 * m12
    p11_01 = q * m11 * m21 + qm * m12 * m22
    p11_11 = q * m21 * m21 + qm * m22 * m22
    p12_00 = 2.0 * (q * m11 * n11 + qm * m12 * n12)
    p12_01 = q * (m11 * n21 + n11 * m21) + qm * (m12 * n22 + n12 * m22)
    p12_11 = 2.0 * (q * m21 * n21 + qm * m22 * n22)
    p22_00 = q * n11 * n11 + qm * n12 * n12
    p22_01 = q * n11 * n21 + qm * n12 * n22
    p22_11 = q * n21 * n21 + qm * n22 * n22
    return (
        i11 * p11_00 + i12 * p12_00 + i22 * p22_00,
        i11 * p11_01 + i12 * p12_01 + i22 * p22_01,
        i11 * p11_11 + i12 * p12_11 + i22 * p22_11,
    )


def _kalman(theta: np.ndarray, structure: str, prep: _Prep) -> KalmanFilter:
    """The statsmodels filter for ``theta``; segment restarts are reset steps (zero transition, the new
    initial state as intercept, the prior covariance as process noise)."""
    n = prep.n
    d = _discretize(theta, structure, prep.wind, DT_H)
    s = d["s"]
    base, qrate = _forcing(theta, d["kappa"], prep.to, prep.sun, prep.period, _excess(prep.w, prep.w_ref))
    f = base + prep.run * qrate
    c_off = theta[P["c_off"]]
    kf = prep.kfs.get(s)
    if kf is None:
        kf = KalmanFilter(k_endog=2, k_states=s, k_posdef=s)
        y_kf = np.where(prep.first, np.nan, prep.y)
        kf.bind(np.column_stack([y_kf, prep.ys]))
        kf.design = np.array([[1.0] + [0.0] * (s - 1)] * 2)[:, :, None]
        kf.selection = np.eye(s)[:, :, None]
        kf.filter_univariate = True
        kf.conserve_memory = _CONSERVE
        prep.kfs[s] = kf
    kf.obs_cov = np.diag([prep.meas_var, STEP_VAR])[:, :, None]
    trans = np.zeros((s, s, n), order="F")
    inter = np.zeros((s, n), order="F")
    qc = np.zeros((s, s, n), order="F")
    pq = _process_cov(theta, d, DT_H)
    p0 = np.diag(INIT_COV[:s])
    if s == 1:
        trans[0, 0, :] = d["phi11"]
        inter[0, :] = d["psi1"] * f
        qc[0, 0, :] = pq[0]
    else:
        trans[0, 0, :], trans[0, 1, :], trans[1, 0, :], trans[1, 1, :] = d["phi11"], d["phi12"], d["phi21"], d["phi22"]
        inter[0, :], inter[1, :] = d["psi1"] * f, d["psi2"] * f
        qc[0, 0, :], qc[0, 1, :], qc[1, 0, :], qc[1, 1, :] = pq[0], pq[1], pq[1], pq[2]
    ends = np.nonzero(prep.last)[0][:-1]  # every segment end but the final one resets into the next segment
    starts = np.nonzero(prep.first)[0][1:]
    if len(ends):
        y_new = prep.y_init[starts] - c_off
        trans[:, :, ends] = 0.0
        inter[:, ends] = y_new[None, :]
        qc[:, :, ends] = p0[:, :, None]
        if s == 2:
            gap_steps = np.maximum(prep.gidx[starts] - prep.gidx[ends], 1)
            gap_h = gap_steps * DT_H
            short = gap_h <= SHORT_BREAK_MAX_H
            if np.any(short):
                se = ends[short]
                yn = y_new[short]
                gh = gap_h[short]
                gs_short = gap_steps[short]
                rate_m = float(theta[P["k_m"]]) / max(float(theta[P["r_m"]]), 1e-9)
                alpha_m = np.exp(-rate_m * gh)
                trans[1, 0, se] = 0.5 * (1.0 - alpha_m)
                trans[1, 1, se] = alpha_m
                inter[1, se] = 0.5 * (1.0 - alpha_m) * yn
                q_proc = math.exp(theta[P["log_qproc"]])
                qm = MASS_NOISE_FRACTION * q_proc
                qc[1, 1, se] = np.minimum(INIT_COV[1], np.maximum(pq[2][se] * gs_short, qm * gh + 1e-6))
    kf.transition = trans
    kf.state_intercept = inter
    kf.state_cov = qc
    kf.obs_intercept = np.full((2, 1), c_off)
    kf.initialize_known(np.full(s, prep.y_init[0] - c_off), p0)
    return kf


def kalman_loglik(params: np.ndarray, structure: str, x: RCInputs) -> float:
    """Gaussian log-likelihood of the readings of ``x`` under ``params`` (natural units, order ``PARAM_NAMES``)."""
    prep = _prepare(x)
    if prep.n < MIN_SEGMENT_POINTS or prep.n_obs == 0:
        return BAD_LOGLIK
    return _loglik(np.asarray(params, dtype=float), structure, prep)


def _loglik(theta: np.ndarray, structure: str, prep: _Prep) -> float:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ll = float(_kalman(theta, structure, prep).loglike())
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return BAD_LOGLIK
    return ll if math.isfinite(ll) else BAD_LOGLIK


_CONSERVE = (kalman_filter.MEMORY_NO_PREDICTED | kalman_filter.MEMORY_NO_FILTERED | kalman_filter.MEMORY_NO_GAIN
             | kalman_filter.MEMORY_NO_SMOOTHING | kalman_filter.MEMORY_NO_STD_FORECAST)


def _filter_run(theta: np.ndarray, structure: str, prep: _Prep):
    """Full filter output (predicted and filtered states too)."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kf = _kalman(theta, structure, prep)
        kf.conserve_memory = 0
        try:
            return kf.filter()
        finally:
            kf.conserve_memory = _CONSERVE


def _log_shift(theta: np.ndarray, structure: str, prep: _Prep) -> float:
    """A lower-bound-safe constant that keeps log S + shift strictly positive for every innovation variance S.
    Since the Kalman innovation variance satisfies S = Z P Z' + R >= R, using min(meas_var, STEP_VAR) holds globally."""
    r_min = min(float(getattr(prep, "meas_var", MEAS_VAR)), STEP_VAR)
    if r_min > 0 and math.isfinite(r_min):
        return 1.0 - math.log(r_min)
    return 10.0


def _residuals(theta: np.ndarray, structure: str, prep: _Prep, shift: float) -> np.ndarray:
    """Vector whose sum of squares is -2 log-likelihood (up to a constant): the standardised innovations, and
    sqrt(log S + shift) for every innovation variance S (``shift`` keeps that positive). Least squares on this
    is exact maximum likelihood, with a Gauss-Newton step that copes with the very stiff directions."""
    m = int(prep.mask.sum())
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = _kalman(theta, structure, prep).filter()
            e = np.asarray(res.forecasts_error)[prep.mask]
            cov = np.asarray(res.forecasts_error_cov)
            sd = np.stack([cov[0, 0], cov[1, 1]])[prep.mask]
            out = np.concatenate([e / np.sqrt(sd), np.sqrt(np.maximum(np.log(sd) + shift, 0.0))])
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.full(2 * m, 1e3)
    return out if np.isfinite(out).all() else np.full(2 * m, 1e3)


# ---------------------------------------------------------------------------------- fit
@dataclass
class RCFit:
    structure: str
    params: dict[str, float]
    cov: np.ndarray                 # (18, 18) natural units, PARAM_NAMES order; NaN rows for fixed / at-bound parameters
    loglik: float
    bic: float
    n_obs: int
    holdout_rmse_1step: float
    holdout_rmse_24h: float
    tau_h: float
    converged: bool
    mode: str = "heat"
    n_params: int = 0
    at_bounds: tuple[str, ...] = ()
    cov_method: str = "hessian"     # "hessian" | "bootstrap" | "none"
    holdout_runtime: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    fit_offset: bool = False
    model_form: str = "none"        # term added to the statistical covariance: "quantisation" | "fallback" | "none"
    quant_shift: np.ndarray | None = None  # the quantisation-sensitivity refit minus this fit (PARAM_NAMES order)
    w_ref: float | None = None      # outdoor moisture (g/kg) q_w is measured from; None: no moisture term
    run_lag: int = 0                # heat-delivery / sensor lag in 5-min steps (0 or 1), applied before segmentation

    def theta(self) -> np.ndarray:
        return np.array([self.params[n] for n in PARAM_NAMES])

    def sd(self, name: str) -> float:
        v = self.cov[P[name], P[name]]
        return float(math.sqrt(v)) if np.isfinite(v) and v >= 0 else float("nan")


def _tau(theta: np.ndarray, structure: str) -> float:
    """Slow thermal time constant (hours): ``-1/λ_slow`` of the continuous 2x2 system matrix for 2R2C, else ``1/k_ua``."""
    k = float(theta[P["k_ua"]])
    if not STRUCTURES[structure]["mass"]:
        return 1.0 / k
    km, r = float(theta[P["k_m"]]), float(theta[P["r_m"]])
    if not (km > 0 and r > 0 and k > 0):
        return (1.0 + r) / k if k > 0 else float("nan")
    a11, a12, a21, a22 = -(k + km), km, km / r, -km / r
    tr = a11 + a22
    disc = math.sqrt(max((a11 - a22) ** 2 + 4.0 * a12 * a21, 0.0))
    l_slow = 0.5 * (tr + disc)  # less negative eigenvalue (closer to 0)
    if l_slow < -1e-12 and math.isfinite(l_slow):
        return -1.0 / l_slow
    return (1.0 + r) / k


def _theta_from(structure: str, theta: np.ndarray) -> dict[str, float]:
    out = {n: float(theta[i]) for i, n in enumerate(PARAM_NAMES)}
    free = _free_mask(structure)
    for n, i in P.items():
        if not free[i]:
            out[n] = 0.0 if n in ("k_inf", "r_m", "k_m") else out[n]
    return out


def _initial_guess(x: RCInputs, structure: str) -> np.ndarray:
    """Start values from a regression of the hourly change of the reading on the (hourly mean) drivers:
    -k (y - To), sun, period dummies, run and run (To - 32). Crude (it ignores the mass and the rounding)
    but in the right neighbourhood, which is all the optimiser needs."""
    th = default_params(x.mode)
    L = 12
    v = _valid_steps(x)
    n = len(x)
    if n <= L + 1:
        return th
    cs = np.concatenate([[0], np.cumsum(v)])
    k = np.arange(0, n - L, 6)
    ok = (cs[k + L] - cs[k] == L) & np.isfinite(x.y[k]) & np.isfinite(x.y[k + L])
    k = k[ok]
    if len(k) < 30:
        return th
    win = k[:, None] + np.arange(L)[None, :]
    dy = (x.y[k + L] - x.y[k])  # per hour
    ymid = np.nanmean(np.where(np.isfinite(x.y[win]), x.y[win], np.nan), axis=1)
    to = x.to[win].mean(axis=1)
    run = x.run[win].mean(axis=1)
    cols = [-(ymid - to)]
    cols += [x.sun[win, j].mean(axis=1) for j in range(5)]
    cols += [(x.period[win] == p).mean(axis=1) for p in range(4)]
    cols += [run, (x.run[win] * (x.to[win] - 32)).mean(axis=1)]
    X = np.column_stack(cols)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(dy)
    if ok.sum() < 30:
        return th
    with np.errstate(all="ignore"):
        coef = np.linalg.lstsq(X[ok], dy[ok], rcond=None)[0]
    sp = _space(x.mode)
    guess = th.copy()
    guess[P["k_ua"]] = coef[0]
    for j, name in enumerate(SUN_PARAMS):
        guess[P[name]] = coef[1 + j]
    for j, name in enumerate(GAIN_PARAMS):
        guess[P[name]] = coef[6 + j]
    guess[P["q0"]] = coef[10]
    guess[P["q1"]] = coef[11]
    guess[P["k_ua"]] = min(max(guess[P["k_ua"]], 0.02), 0.4)
    for name in GAIN_PARAMS:  # the regression cannot tell gains from loss; the staged fit sorts that out
        guess[P[name]] = 0.5
    guess[P["r_m"]], guess[P["k_m"]] = 10.0, guess[P["k_ua"]]
    if STRUCTURES[structure]["wind"]:
        guess[P["k_inf"]] = 0.01 * guess[P["k_ua"]]
    bad = ~np.isfinite(guess)
    guess[bad] = th[bad]
    return np.minimum(np.maximum(guess, sp.lo), sp.hi)


def fit(x: RCInputs, structure: str, n_starts: int = 8, seed: int = 0, *, start: np.ndarray | None = None,
        compute_cov: bool = True, screen_iter: int = 25, max_iter: int = 150, fit_offset: bool = False) -> RCFit:
    """Maximum-likelihood fit of ``structure`` to ``x`` (``c_off`` is held at 0 unless ``fit_offset``).

    The first start is a regression-based guess (or ``start``), the others are random perturbations of its
    dynamics parameters. Every start gets ``screen_iter`` function evaluations; the best two continue to
    convergence (``max_iter``). The optimiser is bounded Gauss-Newton (scipy ``least_squares``, trust region) on
    the likelihood written as a sum of squares (``_residuals``): the plan named L-BFGS-B, but the likelihood is
    stiff (condition number ~1e7: heat-pump delivery against heat loss) and L-BFGS-B needed 350+ iterations
    (42 s for 14 days) where Gauss-Newton needs ~10 (4 s). The covariance
    is the inverse of the central-difference Hessian of the negative log-likelihood (delta method back to
    natural units); parameters at a bound or fixed by the structure have NaN rows. If the Hessian is not
    positive definite the week-block bootstrap is used instead. Either way the quantisation-sensitivity term of the
    module note is added (``model_form``)."""
    if structure not in STRUCTURES:
        raise ValueError(f"unknown structure {structure!r}")
    prep = _prepare(x)
    sp = _space(x.mode)
    if prep.n < MIN_SEGMENT_POINTS or prep.n_obs < MIN_OBS:
        return _failed(structure, x.mode, prep.n_obs)
    prep.w_ref = _moisture_ref(x)
    free = _free_mask(structure, fit_offset, prep.w_ref is not None)
    free_idx = np.nonzero(free)[0]
    guess = _initial_guess(x, structure) if start is None else np.asarray(start, dtype=float).copy()
    if not STRUCTURES[structure]["wind"]:
        guess[P["k_inf"]] = 0.0
    if not STRUCTURES[structure]["mass"]:
        guess[P["r_m"]], guess[P["k_m"]] = 1.0, 1.0
    if prep.w_ref is None:
        guess[P["q_w"]] = 0.0
    ulo, uhi = sp.u_bounds()
    lin_idx = np.array([P[n] for n in (*SUN_PARAMS, *GAIN_PARAMS, "q0", "q1")])

    def optimise(theta0: np.ndarray, iters: int) -> tuple[float, np.ndarray, bool]:
        """Bounded Gauss-Newton (trust region) least squares on the residual vector of ``_residuals``."""
        u = np.clip(sp.to_u(theta0), ulo, uhi)
        lo_f, hi_f = ulo[free_idx], uhi[free_idx]
        shift = _log_shift(sp.to_theta(u), structure, prep)

        def fun(uf: np.ndarray) -> np.ndarray:
            uu = u.copy()
            uu[free_idx] = np.clip(uf, lo_f, hi_f)
            return _residuals(sp.to_theta(uu), structure, prep, shift)

        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize.least_squares(
                fun, np.clip(u[free_idx], lo_f + 1e-9, hi_f - 1e-9), bounds=(lo_f, hi_f), method="trf", x_scale="jac",
                diff_step=1e-6, max_nfev=iters, ftol=1e-9, xtol=1e-9, gtol=1e-8,
            )
        u[free_idx] = r.x
        loglik = _loglik(sp.to_theta(u), structure, prep)
        return -loglik, sp.to_theta(u), bool(r.status > 0)

    rng = np.random.default_rng(seed)
    starts = [guess]
    nonlin = [P[n] for n in ("k_ua", "k_inf", "r_m", "k_m", "log_qproc") if free[P[n]]]
    for _ in range(max(n_starts - 1, 0)):
        u = sp.to_u(guess)
        u[nonlin] += rng.normal(0.0, 1.0, len(nonlin)) * sp.jitter[nonlin]
        starts.append(sp.to_theta(np.clip(u, ulo, uhi)))
    if len(starts) == 1:
        best = optimise(starts[0], max_iter)
    else:
        screened = sorted((optimise(t, screen_iter) for t in starts), key=lambda r: r[0])
        results = [optimise(r[1], max_iter) for r in screened[:2]]
        best = min(results, key=lambda r: r[0])
    theta = best[1]
    loglik = -best[0]
    converged = best[2] and loglik > BAD_LOGLIK / 2 and bool(np.isfinite(theta).all())
    return _finish(x, structure, theta, loglik, converged, prep, sp, free, compute_cov, fit_offset)


def _failed(structure: str, mode: str, n_obs: int) -> RCFit:
    th = default_params(mode)
    return RCFit(
        structure, _theta_from(structure, th), np.full((len(PARAM_NAMES),) * 2, np.nan), float("nan"), float("nan"), n_obs,
        float("nan"), float("nan"), _tau(th, structure), False, mode, 0, (), "none",
    )


def _finish(x: RCInputs, structure: str, theta: np.ndarray, loglik: float, converged: bool, prep: _Prep, sp: _Space,
            free: np.ndarray, compute_cov: bool, fit_offset: bool = False) -> RCFit:
    ulo, uhi = sp.u_bounds()
    u = sp.to_u(theta)
    span = np.maximum(uhi - ulo, 1e-12)
    at_bound = free & (((u - ulo) / span < 1e-4) | ((uhi - u) / span < 1e-4))
    k = int(free.sum())
    hold_h = _hold_points(prep)
    n_eff = max(prep.n_obs / hold_h, 2.0)  # M10: account for held 1 F readings
    bic = -2.0 * (loglik / hold_h) + k * math.log(n_eff)
    cov = np.full((len(PARAM_NAMES),) * 2, np.nan)
    method, model_form, shift = "none", "none", None
    if compute_cov and converged:
        active = free & ~at_bound
        cov, method = _covariance(x, structure, theta, sp, active, prep)
        if method != "none":
            cov, model_form, shift = _add_model_form(cov, x, structure, theta, active, fit_offset)
    return RCFit(
        structure, _theta_from(structure, theta), cov, loglik, bic, prep.n_obs, float("nan"), float("nan"),
        _tau(theta, structure), converged, x.mode, k, tuple(n for n, b in zip(PARAM_NAMES, at_bound) if b), method,
        fit_offset=fit_offset, model_form=model_form, quant_shift=shift, w_ref=prep.w_ref,
    )


def _hold_points(prep: _Prep) -> float:
    """Mean number of consecutive grid observations that show the same reading (runs break at gaps and segment
    starts); at least 1."""
    y = prep.y
    ok = np.isfinite(y)
    if not ok.any():
        return 1.0
    prev_ok = np.concatenate([[False], ok[:-1]])
    changed = np.concatenate([[True], y[1:] != y[:-1]])
    starts = ok & (prep.first | ~prev_ok | changed)
    return max(float(ok.sum()) / max(int(starts.sum()), 1), 1.0)


def _quantisation_shift(x: RCInputs, structure: str, theta: np.ndarray, fit_offset: bool) -> np.ndarray | None:
    """The refit with every grid observation's rounding variance multiplied by the mean hold length, minus
    ``theta`` (see the module note); None when the refit fails."""
    xc = slice_inputs(x, 0, len(x))
    prep = _prepare(xc)
    prep.meas_var = prep.meas_var * _hold_points(prep)
    alt = fit(xc, structure, n_starts=1, start=theta, compute_cov=False, fit_offset=fit_offset)
    if not alt.converged:
        return None
    d = alt.theta() - theta
    return d if np.isfinite(d).all() else None


def _add_model_form(cov: np.ndarray, x: RCInputs, structure: str, theta: np.ndarray, active: np.ndarray,
                    fit_offset: bool) -> tuple[np.ndarray, str, np.ndarray | None]:
    """``cov`` plus the quantisation-sensitivity term on the ``active`` parameters, or (if the refit fails) ``cov``
    with every sd multiplied by ``FALLBACK_SD_FACTOR``."""
    idx = np.nonzero(active)[0]
    out = cov.copy()
    shift = _quantisation_shift(x, structure, theta, fit_offset)
    if shift is None:
        log.info("quantisation-sensitivity refit failed for %s; inflating the sds %.0fx", structure, FALLBACK_SD_FACTOR)
        out[np.ix_(idx, idx)] *= FALLBACK_SD_FACTOR**2
        return out, "fallback", None
    d = shift[idx]
    out[np.ix_(idx, idx)] += np.outer(d, d) / QUANT_Z**2
    return out, "quantisation", shift


# ---------------------------------------------------------------------------------- uncertainty
def _hessian(f, u: np.ndarray, h: float) -> np.ndarray:
    """Central-difference Hessian of ``f`` at ``u`` (step ``h`` in each coordinate)."""
    p = len(u)
    f0 = f(u)
    H = np.zeros((p, p))
    fp = np.zeros(p)
    fm = np.zeros(p)
    for i in range(p):
        e = np.zeros(p)
        e[i] = h
        fp[i], fm[i] = f(u + e), f(u - e)
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h**2
    for i in range(p):
        for j in range(i + 1, p):
            ei, ej = np.zeros(p), np.zeros(p)
            ei[i], ej[j] = h, h
            H[i, j] = H[j, i] = (f(u + ei + ej) - f(u + ei - ej) - f(u - ei + ej) + f(u - ei - ej)) / (4 * h**2)
    return H


def _covariance(x: RCInputs, structure: str, theta: np.ndarray, sp: _Space, active: np.ndarray, prep: _Prep):
    """Covariance (natural units) over the ``active`` parameters from the Hessian; bootstrap if not PD."""
    idx = np.nonzero(active)[0]
    u_all = sp.to_u(theta)

    def nll(uf: np.ndarray) -> float:
        u = u_all.copy()
        u[idx] = uf
        return -_loglik(sp.to_theta(u), structure, prep)

    H = _hessian(nll, u_all[idx], 1e-3)
    w, V = np.linalg.eigh((H + H.T) / 2)
    scale = max(abs(w).max(), 1e-12)
    cov = np.full((len(PARAM_NAMES),) * 2, np.nan)
    if np.isfinite(w).all() and w.min() > -1e-6 * scale:
        w = np.maximum(w, 1e-9 * scale)  # a flat direction is a (very) wide interval, not an error
        cov_u = (V / w) @ V.T
        J = sp.jac(theta)[idx]
        cov[np.ix_(idx, idx)] = cov_u * J[:, None] * J[None, :]
        return cov, "hessian"
    log.info("Hessian not positive definite for %s; using the week-block bootstrap", structure)
    return _bootstrap_cov(x, structure, theta, sp, active, prep)


def _bootstrap_cov(x: RCInputs, structure: str, theta: np.ndarray, sp: _Space, active: np.ndarray, prep: _Prep,
                   n_boot: int | None = None, seed: int = 1):
    """Covariance from refits on week-block resamples of the window (each refit starts at ``theta``):
    ``BOOT_DRAWS`` refits (more than the up to 15 free parameters, so the covariance has full rank), of which at
    least half must converge."""
    n_boot = BOOT_DRAWS if n_boot is None else n_boot
    idx = np.nonzero(active)[0]
    cov = np.full((len(PARAM_NAMES),) * 2, np.nan)
    per_week = 7 * 288
    n = len(x)
    blocks = [(i, min(i + per_week, n)) for i in range(0, n, per_week)]
    if len(blocks) < 2:
        return cov, "none"
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        xb = _concat_blocks(x, [blocks[i] for i in pick])
        fb = fit(xb, structure, n_starts=1, start=theta, compute_cov=False, max_iter=40, fit_offset=bool(active[P["c_off"]]))
        if fb.converged:
            draws.append(fb.theta()[idx])
    if len(draws) < max(3, n_boot // 2):
        return cov, "none"
    cov[np.ix_(idx, idx)] = np.atleast_2d(np.cov(np.asarray(draws), rowvar=False))
    return cov, "bootstrap"


def _concat_blocks(x: RCInputs, blocks: list[tuple[int, int]]) -> RCInputs:
    """Blocks of ``x`` joined end to end with an unknown gap (> ``SHORT_BREAK_MAX_H``) between them so the filter
    performs a full state reset at resampled week boundaries."""
    steps, offset = [], 0
    pad_n = int(SHORT_BREAK_MAX_H / DT_H) + 2
    pad_i = lambda a, fill: np.concatenate([a, np.full((pad_n,) + a.shape[1:], fill, dtype=float)])  # noqa: E731
    names = ("to", "wind", "sun", "run", "period", "y", "setpoint") + (("out_w",) if x.out_w is not None else ())
    cols: dict[str, list] = {k: [] for k in names}
    for a, b in blocks:
        s = slice_inputs(x, a, b)
        for k in cols:
            arr = getattr(s, k)
            cols[k].append(pad_i(arr.astype(float), np.nan) if k != "period" else np.concatenate([arr, np.zeros(pad_n, dtype=int)]))
        steps += [(j + offset, v) for j, v in s.steps]
        offset += len(s) + pad_n
    joined = {k: np.concatenate(v) for k, v in cols.items()}
    joined["period"] = joined["period"].astype(int)
    index = pd.date_range("2000-01-01", periods=offset, freq="5min", tz="UTC")
    return RCInputs(index, joined["to"], joined["wind"], joined["sun"], joined["run"], joined["period"], joined["y"],
                    steps, x.mode, joined["setpoint"], out_w=joined.get("out_w"), delta_t=x.delta_t)


def _shift_run(x: RCInputs, lag: int) -> RCInputs:
    """Shift ``x.run`` forward by ``lag`` 5-min steps on the full grid *before* segmentation so gaps remain NaN
    and no runtime ever leaks across a segment boundary."""
    if lag <= 0:
        return x
    run = np.full_like(x.run, np.nan, dtype="float64")
    if len(x.run) > lag:
        run[lag:] = x.run[:-lag]
    return RCInputs(
        x.index, x.to, x.wind, x.sun, run, x.period, x.y,
        x.steps, x.mode, x.setpoint, out_w=x.out_w, delta_t=x.delta_t,
    )


def _obs_split(x: RCInputs, frac: float = 1.0 - HOLDOUT_FRACTION) -> int:
    """Grid index that puts ``frac`` of valid indoor observations in train and the rest in hold-out,
    avoiding empty train splits when early days have no indoor temperature readings."""
    prep = _prepare(x)
    obs = prep.gidx[np.isfinite(prep.y)]
    if len(obs) >= 20:
        return int(obs[int(len(obs) * frac)])
    return int(len(x) * frac)


# ---------------------------------------------------------------------------------- filtering outputs
def _filtered(fitres: RCFit, x: RCInputs):
    prep = _prepare(_shift_run(x, fitres.run_lag))
    prep.w_ref = fitres.w_ref
    return prep, _filter_run(fitres.theta(), fitres.structure, prep)


def last_state(fit_: RCFit, x: RCInputs) -> tuple[float, float]:
    """Filtered (Ti, Tm) at the end of the last segment (Tm = Ti for 1R1C)."""
    prep, res = _filtered(fit_, x)
    if prep.n == 0:
        return float("nan"), float("nan")
    st = np.asarray(res.filtered_state)[:, -1]
    return float(st[0]), float(st[1] if len(st) > 1 else st[0])


def predict_one_step(fit_: RCFit, x: RCInputs) -> np.ndarray:
    """Kalman one-step-ahead prediction of the reading at every grid point (degF, as the thermostat would
    read before rounding); NaN outside segments and at the first point of each segment (no past to predict from)."""
    prep, res = _filtered(fit_, x)
    out = np.full(len(x), np.nan)
    if prep.n == 0:
        return out
    pred = np.asarray(res.predicted_state)[0, : prep.n] + fit_.params["c_off"]
    pred = np.where(prep.first, np.nan, pred)
    out[prep.gidx] = pred
    return out


# ---------------------------------------------------------------------------------- stored fits
def fit_from_result(result: AnalysisResult | None, mode: str = "heat") -> RCFit | None:
    """Rebuild a simulation-ready ``RCFit`` from a stored ``rc_heat`` / ``rc_cool`` result (values, intervals,
    structure, process noise), or None when it is missing, a refusal or lacks the parameters. The covariance is
    ``details["param_cov"]`` (the full matrix in ``PARAM_NAMES`` order, already including the
    quantisation-sensitivity term) when the result has one; results stored before it was kept fall back to
    variances from the stored intervals (independent, no correlations; parameters without an interval get zero
    variance)."""
    if result is None or not result.ok or (result.details or {}).get("structure") not in STRUCTURES:
        return None
    base = default_params(mode)
    params = {n: float(base[i]) for i, n in enumerate(PARAM_NAMES)}
    n_par = len(PARAM_NAMES)
    cov = np.zeros((n_par, n_par))
    for i, name in enumerate(PARAM_NAMES):
        v = result.values.get(name)
        if v is not None and math.isfinite(v):
            params[name] = float(v)
        if name in result.intervals:
            lo, hi = result.intervals[name]
            sd = (hi - lo) / (2 * CI_LEVEL)
            if math.isfinite(sd) and sd >= 0:
                cov[i, i] = sd * sd
    for need in ("k_ua", "q0"):
        if result.values.get(need) is None:
            return None
    stored = _stored_cov(result.details.get("param_cov"))
    if stored is not None:
        cov = stored
    q = result.details.get("log_qproc")  # results stored before it was kept use the default process noise
    if q is not None:
        params["log_qproc"] = float(q)
    tau = result.values.get("tau_h")
    nan = float("nan")
    return RCFit(
        structure=result.details["structure"], params=params, cov=cov, loglik=nan, bic=nan, n_obs=int(result.n),
        holdout_rmse_1step=nan, holdout_rmse_24h=nan, tau_h=float(tau) if tau is not None else nan, converged=True, mode=mode,
        w_ref=result.details.get("w_ref_gkg"),
        run_lag=int(result.details.get("run_lag") or 0),
    )


def usable_fit(result: AnalysisResult | None, mode: str = "heat") -> RCFit | None:
    """Like ``fit_from_result``, but rejects ``insufficient`` fits or fits flagged with a physics warning."""
    if result is None or not result.ok or result.grade == "insufficient":
        return None
    if (result.details or {}).get("physics_warning"):
        return None
    return fit_from_result(result, mode)


def _stored_cov(raw) -> np.ndarray | None:
    """``details["param_cov"]`` as a symmetric (18, 18) array with unknown entries 0, or None if unusable."""
    n_par = len(PARAM_NAMES)
    try:
        arr = np.array(raw, dtype="float64")
    except (TypeError, ValueError):
        return None
    if arr.shape == (n_par - 1, n_par - 1):   # stored before q_w (the last parameter) existed
        arr = np.pad(arr, ((0, 1), (0, 1)))
    if arr.shape != (n_par, n_par):
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return (arr + arr.T) / 2


def _cov_for_storage(cov: np.ndarray) -> list[list[float]]:
    """The covariance as ``details["param_cov"]``: lists of floats, 0 for fixed / at-bound parameters."""
    return np.nan_to_num(np.asarray(cov, dtype="float64"), nan=0.0, posinf=0.0, neginf=0.0).tolist()


# ---------------------------------------------------------------------------------- simulation
@dataclass
class SimResult:
    ti: np.ndarray                   # air temperature at the start of every step (degF)
    tm: np.ndarray
    run: np.ndarray                  # fraction of every step the equipment ran (0/1 when substeps == 1)
    runtime_min_per_hour: pd.Series  # indexed by hour start when ``index`` was given, else by hour number


def simulate(
    fit_: RCFit, to, wind, sun, period, setpoint, x0: tuple[float, float], mode: str, deadband: float = 0.5,
    min_on_steps: int = 1, capacity_scale: float = 1.0, heat_on: bool = True, *, index: pd.DatetimeIndex | None = None,
    substeps: int = 5, out_w=None,
) -> SimResult:
    """Run the fitted house under a thermostat: heating turns on when the reading (Ti + c_off) falls below
    ``setpoint - deadband`` and off when it reaches ``setpoint + deadband`` (cooling: the mirror image). One
    entry per 5-minute step in every input array; the thermostat looks at the reading ``substeps`` times per step
    (default every minute) with the inputs held. ``capacity_scale`` scales the heat-pump delivery, ``heat_on=False``
    keeps the equipment off (the house coasting), ``min_on_steps`` is the shortest run once started. ``out_w`` is the
    outdoor moisture (g/kg) per step for a cooling fit with a moisture term; without it the fit's reference is used."""
    to = np.asarray(to, dtype=float)
    n = len(to)
    wind, setpoint = np.asarray(wind, dtype=float), np.asarray(setpoint, dtype=float)
    sun, period = np.asarray(sun, dtype=float).reshape(n, 5), np.asarray(period, dtype=int)
    theta = fit_.theta()
    dt = DT_H / substeps
    d = _discretize(theta, fit_.structure, wind, dt)
    base, qrate = _forcing(theta, d["kappa"], to, sun, period, _excess(out_w, fit_.w_ref))
    two = d["s"] == 2
    psi1, psi2 = d["psi1"], d.get("psi2")
    c_off = theta[P["c_off"]]
    sign = 1.0 if mode == "heat" else -1.0
    cb1 = (psi1 * base).tolist()
    cr1 = (psi1 * qrate * capacity_scale).tolist()
    cb2 = (psi2 * base).tolist() if two else None
    cr2 = (psi2 * qrate * capacity_scale).tolist() if two else None
    f11 = d["phi11"].tolist()
    f12, f21, f22 = (d["phi12"].tolist(), d["phi21"].tolist(), d["phi22"].tolist()) if two else (None, None, None)
    sp_l, db = setpoint.tolist(), float(deadband)
    ti, tm = float(x0[0]), float(x0[1])
    ti_out, tm_out, run_out = np.empty(n), np.empty(n), np.zeros(n)
    on = False
    on_left = 0  # substeps still to run before the minimum on-time is met
    min_on_sub = max(int(min_on_steps), 1) * substeps
    lag_steps = max(int(getattr(fit_, "run_lag", 0) or 0), 0)
    lag_sub = lag_steps * substeps
    delay_buf = [False] * lag_sub if lag_sub > 0 else None
    buf_pos = 0
    for k in range(n):
        ti_out[k], tm_out[k] = ti, tm
        a11, c1, r1 = f11[k], cb1[k], cr1[k]
        if two:
            a12, a21, a22, c2, r2 = f12[k], f21[k], f22[k], cb2[k], cr2[k]
        sp, ran = sp_l[k], 0
        for _ in range(substeps):
            reading = ti + c_off
            if heat_on:
                if on:
                    if on_left <= 0 and sign * (reading - sp) >= db:
                        on = False
                elif sign * (reading - sp) < -db:
                    on, on_left = True, min_on_sub
            else:
                on = False
            on_left -= 1
            if on:
                ran += 1
            if delay_buf is not None:
                deliver = delay_buf[buf_pos]
                delay_buf[buf_pos] = on
                buf_pos += 1
                if buf_pos == lag_sub:
                    buf_pos = 0
            else:
                deliver = on
            if deliver:
                n_ti = a11 * ti + c1 + r1
                n_tm = (a21 * ti + a22 * tm + c2 + r2) if two else tm
                if two:
                    n_ti += a12 * tm
            else:
                n_ti = a11 * ti + c1
                n_tm = (a21 * ti + a22 * tm + c2) if two else tm
                if two:
                    n_ti += a12 * tm
            ti, tm = n_ti, n_tm
        run_out[k] = ran / substeps
    minutes = run_out * 5.0
    if index is not None:
        hours = pd.DatetimeIndex(index).floor("1h")
        series = pd.Series(minutes, index=hours).groupby(level=0).sum()
    else:
        series = pd.Series(minutes).groupby(np.arange(n) // 12).sum()
        series.index.name = "hour"
    return SimResult(ti_out, tm_out, run_out, series)


# ---------------------------------------------------------------------------------- hold-out evaluation
def _mean_forecast(theta: np.ndarray, structure: str, prep: _Prep, k0: np.ndarray, steps: int, x0: np.ndarray) -> np.ndarray:
    """Open-loop state means for blocks starting at compact points ``k0`` (``steps`` steps each, actual runs)."""
    d = _discretize(theta, structure, prep.wind, DT_H)
    base, qrate = _forcing(theta, d["kappa"], prep.to, prep.sun, prep.period, _excess(prep.w, prep.w_ref))
    f = base + prep.run * qrate
    s = d["s"]
    out = np.empty((len(k0), steps + 1, s))
    state = x0.copy()
    out[:, 0] = state
    for j in range(steps):
        k = k0 + j
        if s == 1:
            state = d["phi11"][k][:, None] * state + (d["psi1"][k] * f[k])[:, None]
        else:
            t1 = d["phi11"][k] * state[:, 0] + d["phi12"][k] * state[:, 1] + d["psi1"][k] * f[k]
            t2 = d["phi21"][k] * state[:, 0] + d["phi22"][k] * state[:, 1] + d["psi2"][k] * f[k]
            state = np.column_stack([t1, t2])
        out[:, j + 1] = state
    return out


def holdout_metrics(fit_: RCFit, x: RCInputs, split: int, horizon_steps: int = 288) -> tuple[float, float, dict]:
    """(one-step RMSE, 24 h RMSE, runtime metrics) of a fit on grid points >= ``split`` of ``x``.

    One step: the Kalman prediction of each reading, with the filter running through the whole window.
    24 h: from the filtered state at the start of each 24 h block, the model is run forward on the actual
    runs (and, for the runtime metrics, under its own thermostat) and compared with the readings."""
    prep, res = _filtered(fit_, x)
    theta, structure = fit_.theta(), fit_.structure
    pos = prep.gidx >= split
    pred = np.asarray(res.predicted_state)[0, : prep.n] + theta[P["c_off"]]
    use = pos & ~prep.first & np.isfinite(prep.y)
    rmse1 = float(np.sqrt(np.mean((prep.y[use] - pred[use]) ** 2))) if use.any() else float("nan")

    filt = np.asarray(res.filtered_state)  # (s, n)
    ends = np.nonzero(prep.last)[0]
    blocks: list[int] = []  # compact start points of the 24 h blocks (each inside one segment)
    seg_of = np.searchsorted(ends, np.arange(prep.n), side="left")
    seg_end_pt = ends[seg_of]
    k = int(np.argmax(pos)) if pos.any() else prep.n
    min_len = min(horizon_steps, 144)
    while k < prep.n:
        avail = seg_end_pt[k] - k
        if avail >= horizon_steps:
            blocks.append(k)
            k += horizon_steps
        elif avail >= min_len and not blocks:
            blocks.append(k)
            k = seg_end_pt[k] + 1
        else:
            k = seg_end_pt[k] + 1
    if not blocks:
        return rmse1, float("nan"), {}
    steps = min(horizon_steps, int(min(seg_end_pt[b] - b for b in blocks)))
    k0 = np.array(blocks)
    x0 = filt[:, k0].T
    traj = _mean_forecast(theta, structure, prep, k0, steps, x0)
    err = []
    for bi, b in enumerate(blocks):
        yy = prep.y[b + 1 : b + steps + 1]
        pp = traj[bi, 1:, 0] + theta[P["c_off"]]
        m = np.isfinite(yy)
        err.append((yy[m] - pp[m]))
    err_all = np.concatenate(err)
    rmse24 = float(np.sqrt(np.mean(err_all**2))) if len(err_all) else float("nan")
    return rmse1, rmse24, _runtime_metrics(fit_, x, prep, filt, blocks, steps)


def _runtime_metrics(fit_: RCFit, x: RCInputs, prep: _Prep, filt: np.ndarray, blocks: list[int], steps: int) -> dict:
    """Hourly runtime (minutes) simulated under the model's own thermostat for each block vs what happened."""
    sim_all, act_all = [], []
    hour = 12
    nh = steps // hour
    if nh == 0:
        return {}
    for b in blocks:
        sl = slice(b, b + nh * hour)
        x0 = (float(filt[0, b]), float(filt[-1, b]))
        sp_slice = pd.Series(x.setpoint[prep.gidx[sl]]).ffill().bfill().to_numpy(dtype="float64")
        if not np.isfinite(sp_slice).all():
            continue
        r = simulate(
            fit_, prep.to[sl], prep.wind[sl], prep.sun[sl], prep.period[sl], sp_slice, x0, fit_.mode,
            deadband=DEFAULT_DEADBAND, out_w=None if prep.w is None else prep.w[sl],
        )
        sim_all.append(r.runtime_min_per_hour.to_numpy())
        act_all.append(prep.run[sl].reshape(nh, hour).sum(axis=1) * 5.0)
    sim, act = np.concatenate(sim_all), np.concatenate(act_all)
    ok = np.isfinite(sim) & np.isfinite(act)
    sim, act = sim[ok], act[ok]
    if len(act) < 6:
        return {}
    return {"n_hours": int(len(act)), "cv_rmse": cv_rmse(act, sim, 0), "nmbe": nmbe(act, sim, 0),
            "actual_mean_min_per_hour": float(act.mean()), "simulated_mean_min_per_hour": float(sim.mean())}


DEFAULT_DEADBAND = 0.5


def _delivery_valid(f: RCFit, x: RCInputs) -> bool:
    """True when fitted heat/cool delivery stays the right physical sign across observed running temperatures."""
    run_mask = np.isfinite(x.to) & np.isfinite(x.run) & (x.run > 0.05)
    if not run_mask.any():
        return True
    to_obs = x.to[run_mask]
    q_lo = f.params["q0"] + f.params["q1"] * (float(np.min(to_obs)) - 32.0)
    q_hi = f.params["q0"] + f.params["q1"] * (float(np.max(to_obs)) - 32.0)
    if f.mode == "heat":
        return min(q_lo, q_hi) > 0.2
    return max(q_lo, q_hi) < -0.2


def _select_lag(x: RCInputs, probe_structure: str, n_starts: int, seed: int) -> int:
    """Screen heat-delivery/sensor lag in {0, 1} (5-min steps) using mean log-likelihood per observation on the
    observed-data train split. Always prefers a physically valid delivery sign over an inverted one; when both
    are valid, lag 1 is chosen only when it beats lag 0 by a clear margin (dBIC > 10) without degrading 24 h RMSE."""
    starts = min(2, max(1, n_starts))
    split0 = _obs_split(x)
    x0_tr = slice_inputs(x, 0, split0)
    f0 = fit(x0_tr, probe_structure, n_starts=starts, seed=seed, compute_cov=False)
    x1 = _shift_run(x, 1)
    split1 = _obs_split(x1)
    x1_tr = slice_inputs(x1, 0, split1)
    f1 = fit(x1_tr, probe_structure, n_starts=starts, seed=seed, compute_cov=False)
    if not f1.converged or f1.n_obs < MIN_OBS:
        return 0
    if not f0.converged or f0.n_obs < MIN_OBS:
        return 1
    ok0, ok1 = _delivery_valid(f0, x0_tr), _delivery_valid(f1, x1_tr)
    if ok1 and not ok0:
        return 1
    if ok0 and not ok1:
        return 0
    ll_gain = (f1.loglik / f1.n_obs - f0.loglik / f0.n_obs) * min(f0.n_obs, f1.n_obs)
    if ll_gain <= 5.0:
        return 0
    _, r24_0, _ = holdout_metrics(f0, x, split0)
    _, r24_1, _ = holdout_metrics(f1, x1, split1)
    if np.isfinite(r24_0) and np.isfinite(r24_1) and r24_1 > 1.05 * r24_0:
        return 0
    return 1


# ---------------------------------------------------------------------------------- structure selection
def select_structure(x: RCInputs, n_starts: int = 8, seed: int = 0, structures: tuple[str, ...] | None = None) -> RCFit:
    """Fit every structure on the first 80% of valid observations, choose by BIC and 24 h hold-out RMSE on the
    last 20% (lowest BIC, unless a simpler structure's hold-out RMSE is within 5% of it), then refit the chosen one
    on 100% of the window. The returned fit carries the hold-out metrics of the 80% fit and the comparison table."""
    names = [s for s in _SIMPLICITY if structures is None or s in structures]
    probe = "2R2C" if "2R2C" in names else names[-1]
    chosen_lag = _select_lag(x, probe, n_starts, seed)
    xl = _shift_run(x, chosen_lag)
    split = _obs_split(xl)
    x_train = slice_inputs(xl, 0, split)
    fits: dict[str, RCFit] = {}
    prev: np.ndarray | None = None
    for name in names:
        f = fit(x_train, name, n_starts=n_starts, seed=seed, start=prev, compute_cov=False)
        if f.converged:
            prev = f.theta()
        fits[name] = f
    table: dict[str, dict] = {}
    for name, f in fits.items():
        if f.converged:
            r1, r24, rt = holdout_metrics(f, xl, split)
            f.holdout_rmse_1step, f.holdout_rmse_24h, f.holdout_runtime = r1, r24, rt
        table[name] = {"bic": f.bic, "loglik": f.loglik, "holdout_rmse_1step": f.holdout_rmse_1step,
                       "holdout_rmse_24h": f.holdout_rmse_24h, "converged": f.converged}
    ok = [nm for nm in names if fits[nm].converged]
    if not ok:
        return fits[names[-1]]
    best = min(ok, key=lambda nm: fits[nm].bic)
    chosen = best
    ref = fits[best].holdout_rmse_24h
    if np.isfinite(ref):
        for nm in ok:  # simplest first
            if _SIMPLICITY.index(nm) >= _SIMPLICITY.index(best):
                break
            r = fits[nm].holdout_rmse_24h
            if np.isfinite(r) and r <= 1.05 * ref:
                chosen = nm
                break
    final = fit(xl, chosen, n_starts=1, start=fits[chosen].theta(), compute_cov=True)
    if not final.converged:
        final = fit(xl, chosen, n_starts=max(3, n_starts // 2), seed=seed, start=fits[chosen].theta(), compute_cov=True)
    final.run_lag = chosen_lag
    final.holdout_rmse_1step = fits[chosen].holdout_rmse_1step
    final.holdout_rmse_24h = fits[chosen].holdout_rmse_24h
    final.holdout_runtime = fits[chosen].holdout_runtime
    final.selection = {"chosen": chosen, "bic_best": best, "run_lag": chosen_lag, "candidates": table}
    return final


# ---------------------------------------------------------------------------------- absolute anchoring
def rated_capacity(rated: dict[float, float], to) -> np.ndarray:
    """Rated heat output (BTU/h) at outdoor temperature(s) ``to``: monotone non-increasing vs falling ``To``,
    piecewise-linear through the rated points, extended beyond the end points with the slope of the nearest segment."""
    pts = sorted((float(k), float(v)) for k, v in rated.items())
    t = np.asarray(to, dtype=float)
    if len(pts) == 1:
        return np.full(t.shape, pts[0][1])
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    # Enforce monotone non-increasing as To falls (walk down from highest To).
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1])
    out = np.interp(t, xs, ys)
    lo_slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    hi_slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    out = np.where(t < xs[0], ys[0] + lo_slope * (t - xs[0]), out)
    return np.where(t > xs[-1], ys[-1] + hi_slope * (t - xs[-1]), out)


ANCHOR_MAX_TO_F = 25.0
ANCHOR_MIN_RUN_STEPS = 12  # 60 minutes
ANCHOR_TABLE_TO_F = (5, 17, 32, 47)
DEFAULT_DUCT_EFFICIENCY = 0.85
SYSTEMATIC_BAND_PCT = 25.0


def _duct_efficiency_from_settings(settings: dict[str, str]) -> float:
    try:
        v = float(settings.get("duct_efficiency", "") or "nan")
    except (TypeError, ValueError):
        return DEFAULT_DUCT_EFFICIENCY
    if math.isfinite(v) and 0.5 <= v <= 1.0:
        return v
    return DEFAULT_DUCT_EFFICIENCY


def anchor(
    fit_: RCFit,
    x: RCInputs,
    rated: dict[float, float],
    *,
    duct_efficiency: float = DEFAULT_DUCT_EFFICIENCY,
    compressor_staging: str = "",
    power_watts: np.ndarray | None = None,
    power_max_w: float | None = None,
) -> tuple[dict | None, str | None]:
    """``anchor_absolute`` plus the reason when it cannot be done."""
    if fit_.mode != "heat":
        return None, "absolute values are only anchored for heating: the rated capacities in Settings are heating capacities"
    if not rated:
        return None, "no rated heat-pump capacities in Settings, so only normalised parameters (per unit of air heat capacity) are shown"
    lag = max(int(getattr(fit_, "run_lag", 0) or 0), 0)
    x_use = _shift_run(x, lag) if lag > 0 else x
    full = np.isfinite(x_use.run) & (x_use.run >= 0.999) & np.isfinite(x_use.to) & (x_use.to < ANCHOR_MAX_TO_F)
    take = np.zeros(len(x_use), dtype=bool)
    i, n = 0, len(full)
    while i < n:
        if not full[i]:
            i += 1
            continue
        j = i
        while j < n and full[j]:
            j += 1
        if j - i >= ANCHOR_MIN_RUN_STEPS:
            take[i:j] = True
        i = j
    if not take.any():
        return None, (f"no continuous heat-pump run of at least 60 minutes below {ANCHOR_MAX_TO_F:.0f} F in this window, "
                      "so the heat-pump output cannot be tied to its rating yet")
    is_inverter = str(compressor_staging or "").strip().lower() in ("variable", "inverter", "modulating")
    load_ratio = 1.0
    inverter_note: str | None = None
    if is_inverter:
        pw = None
        if power_watts is not None and len(power_watts) == len(x_use):
            pw = np.asarray(power_watts, dtype="float64")
            if lag > 0 and len(pw) > lag:
                pw_s = np.full_like(pw, np.nan)
                pw_s[lag:] = pw[:-lag]
                pw = pw_s
        if pw is not None and power_max_w is not None and math.isfinite(power_max_w) and power_max_w > 0:
            pw_take = pw[take]
            if int(np.isfinite(pw_take).sum()) >= max(1, int(0.5 * take.sum())):
                high_load = take & np.isfinite(pw) & (pw >= 0.85 * power_max_w)
                if int(high_load.sum()) >= ANCHOR_MIN_RUN_STEPS:
                    take = high_load
                    pw_take = pw[take]
                mean_w = float(np.nanmean(pw_take))
                if math.isfinite(mean_w) and mean_w > 0:
                    load_ratio = float(np.clip(mean_w / power_max_w, 0.25, 1.0))
                    if load_ratio < 0.92:
                        inverter_note = (
                            f"variable-speed compressor averaged {load_ratio * 100:.0f}% of observed max power during "
                            "continuous cold runs; rated output scaled by measured load ratio"
                        )
        else:
            colder = take & (x_use.to <= 15.0)
            if int(colder.sum()) >= ANCHOR_MIN_RUN_STEPS:
                take = colder
                inverter_note = "variable-speed compressor anchored on continuous runs at <= 15 F to minimize part-load bias"
            else:
                inverter_note = (
                    "variable-speed compressor may modulate below rated output during continuous runs above 15 F; "
                    "absolute Ca/UA may be biased high without a heat-pump power monitor"
                )
    to = x_use.to[take]
    th = fit_.params
    q_model = float(np.mean(th["q0"] + th["q1"] * (to - 32.0)))
    if not q_model > 0:
        return None, "the fitted heat-pump delivery is not positive during the cold runs, so it cannot be scaled to the rating"
    eff = float(duct_efficiency) if math.isfinite(duct_efficiency) and 0.5 <= duct_efficiency <= 1.0 else DEFAULT_DUCT_EFFICIENCY
    s = float(np.mean(rated_capacity(rated, to)) * eff * load_ratio) / q_model
    ua = th["k_ua"] * s
    frac = SYSTEMATIC_BAND_PCT / 100.0
    out = {
        "ca_btu_per_f": s,
        "ca_btu_per_f_lo": s * (1.0 - frac),
        "ca_btu_per_f_hi": s * (1.0 + frac),
        "ua_btuh_per_f": ua,
        "ua_btuh_per_f_lo": ua * (1.0 - frac),
        "ua_btuh_per_f_hi": ua * (1.0 + frac),
        "ua_inf_btuh_per_f_mph": th["k_inf"] * s,
        "aperture_ft2": {w: th[f"a_{w}"] * s / BTUH_PER_FT2_PER_WM2 for w in (*WALLS, "roof")},
        "gains_btuh": {n[2:]: th[n] * s for n in GAIN_PARAMS},
        "q_hp_btuh": {float(t): (th["q0"] + th["q1"] * (t - 32.0)) * s for t in ANCHOR_TABLE_TO_F},
        "cold_run_hours": float(take.sum() * DT_H),
        "duct_efficiency": eff,
        "systematic_band_pct": SYSTEMATIC_BAND_PCT,
    }
    if is_inverter:
        out["inverter_load_ratio"] = load_ratio
    if inverter_note:
        out["inverter_note"] = inverter_note
    return out, None


def anchor_absolute(
    fit_: RCFit,
    x: RCInputs,
    rated: dict[float, float],
    *,
    duct_efficiency: float = DEFAULT_DUCT_EFFICIENCY,
    compressor_staging: str = "",
    power_watts: np.ndarray | None = None,
    power_max_w: float | None = None,
) -> dict | None:
    """Scale the normalised parameters to BTU/h by assuming the heat pump delivers its rated capacity (times
    ``duct_efficiency``, default 0.85) during continuous aux-free runs of at least 60 minutes below 25 F:
    ``s = mean(rated(To)) * duct_efficiency / mean(q0 + q1 (To - 32))`` is the air heat capacity Ca in BTU/F.
    Includes a ±25% systematic band on absolute UA and Ca. Returns dict or None (no such runs, no ratings, or cooling)."""
    return anchor(
        fit_, x, rated, duct_efficiency=duct_efficiency,
        compressor_staging=compressor_staging, power_watts=power_watts, power_max_w=power_max_w,
    )[0]


# ---------------------------------------------------------------------------------- engine analysis
MIN_DAYS = 10
MIN_IDLE_STRETCHES = 3
MIN_IDLE_STEPS = 24  # 2 hours
CI_Z = 1.645         # 90% two-sided normal quantile
CI_LEVEL = CI_Z      # compatibility alias (note: z-score, not probability 0.90)


def rated_from_settings(settings: dict[str, str]) -> dict[float, float]:
    out: dict[float, float] = {}
    try:
        units = max(1, int(settings.get("units") or 1))   # outdoor units that switch on together
    except ValueError:
        units = 1
    for t in (47, 17, 5):
        try:
            v = float(settings.get(f"rated_btuh_{t}", "") or "nan")
        except ValueError:
            continue
        if math.isfinite(v) and v > 0:
            out[float(t)] = v * units
    return out


def _idle_stretches(x: RCInputs) -> int:
    idle = np.isfinite(x.run) & (x.run <= 0.001) & _valid_steps(x)
    count, i, n = 0, 0, len(idle)
    while i < n:
        if not idle[i]:
            i += 1
            continue
        j = i
        while j < n and idle[j]:
            j += 1
        count += (j - i) >= MIN_IDLE_STEPS
        i = j
    return count


def _log_ci(value: float, sd: float, z: float = CI_Z) -> tuple[float, float]:
    """Asymmetric 90% CI in log-space so strictly positive (or strictly negative cooling q0) bounds stay nonzero."""
    if value > 0.0:
        step = min(z * sd / value, 20.0)
        return (value * math.exp(-step), value * math.exp(step))
    av = -value
    step = min(z * sd / av, 20.0)
    return (-av * math.exp(step), -av * math.exp(-step))


def _delta_interval(value: float, grad: dict[str, float], fit_: RCFit, *, log_space: bool = False) -> tuple[float, float] | None:
    names = list(grad)
    idx = [P[n] for n in names]
    sub = fit_.cov[np.ix_(idx, idx)]
    g = np.array([grad[n] for n in names])
    if not np.isfinite(sub).all():
        return None
    var = float(g @ sub @ g)
    if not var >= 0 or not math.isfinite(var):
        return None
    sd = math.sqrt(var)
    if log_space and value != 0.0:
        return _log_ci(value, sd, CI_LEVEL)
    return value - CI_LEVEL * sd, value + CI_LEVEL * sd


def _load_inverter_power(conn, x: RCInputs, start: pd.Timestamp, end: pd.Timestamp) -> tuple[np.ndarray | None, float | None]:
    """Load 5-min mean heat-pump watts aligned to ``x.index`` and observed max draw for inverter anchoring."""
    if len(x) == 0:
        return None, None
    try:
        from hvac.analysis import power
        from hvac.analysis.frames import secs

        if not power.has_data(conn):
            return None, None
        ts_p, w_p = power.load_power(conn, "heat_pump", start, end)
        if len(ts_p) < 2:
            return None, None
        max_w = power.observed_max(ts_p, w_p)
        if max_w is None or not math.isfinite(max_w) or max_w <= 0:
            return None, None
        edges = np.append(secs(x.index), secs(x.index)[-1] + 300.0)
        kwh, cov_s = power.integrate(ts_p, w_p, edges)
        watts_5m = np.where(cov_s > 0, kwh * 3.6e6 / np.where(cov_s > 0, cov_s, 1.0), np.nan)
        return watts_5m, float(max_w)
    except Exception:
        log.debug("Could not load heat-pump power for inverter RC anchoring", exc_info=True)
        return None, None


def rc_analysis(inp: EngineInput, mode: str = "heat") -> AnalysisResult:
    """Fit the grey-box model to the engine window (kind ``rc_heat`` / ``rc_cool``)."""
    from hvac.analysis.frames import load_gaps  # local: frames <-> engine import order
    from hvac.weather.store import load_weather

    kind = f"rc_{mode}"
    season = "heating" if mode == "heat" else "cooling"
    days = inp.days
    if len(days):
        usable = days[(days["season"] == season) & days["excluded_reason"].isna()]
        n_days = int(len(usable))
    else:
        n_days = 0
    if n_days < MIN_DAYS:
        return AnalysisResult.refuse(
            kind, f"not enough {season} data yet: {n_days} usable {season} day(s) in the window, at least {MIN_DAYS} are needed", n=n_days)
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    raw_tz = inp.settings.get("tz") or "America/New_York"
    try:
        tz_obj = ZoneInfo(raw_tz)
    except ZoneInfoNotFoundError:
        tz_obj = ZoneInfo("America/New_York")
    tz = tz_obj.key
    start, end = pd.Timestamp(inp.start), pd.Timestamp(inp.end)
    start = max(start, pd.Timestamp(inp.baseline_start))
    gaps = load_gaps(inp.conn, start, end)
    wx = load_weather(inp.conn, start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), "5min")
    x = build_inputs(inp.samples, wx, start, end, tz, mode, gaps=gaps, known_until=inp.samples.attrs.get("known_until"))
    if len(x.index):
        has_y = np.isfinite(x.y) & np.isfinite(x.run)
        if has_y.any():
            dates_y = pd.Series(x.index[has_y].tz_convert(tz_obj).date)
            per_day = dates_y.value_counts()
            n_indoor_cal = int(len(per_day))
            n_indoor_full = int((per_day >= 18 * 12).sum())
            total_indoor_h = float(has_y.sum()) * DT_H
            n_indoor = n_indoor_full if n_indoor_full >= MIN_DAYS else (
                n_indoor_cal if (n_indoor_cal >= MIN_DAYS and total_indoor_h >= MIN_DAYS * 18.0) else n_indoor_full
            )
        else:
            n_indoor = 0
    else:
        n_indoor = 0
    if n_indoor < MIN_DAYS:
        return AnalysisResult.refuse(
            kind,
            f"waiting for more indoor temperature history: only {n_indoor} full day(s) have indoor temperature readings "
            f"so far ({n_days} usable {season} day(s) in total); at least {MIN_DAYS} are needed",
            n=n_indoor,
        )
    power_watts, power_max_w = (None, None)
    staging = str(inp.settings.get("compressor_staging", "") or "").strip().lower()
    if mode == "heat" and staging in ("variable", "inverter", "modulating"):
        power_watts, power_max_w = _load_inverter_power(inp.conn, x, start, end)
    return _analyse(kind, x, inp.settings, n_indoor, power_watts=power_watts, power_max_w=power_max_w)


def _analyse(
    kind: str,
    x: RCInputs,
    settings: dict[str, str],
    n_days: int,
    n_starts: int = 8,
    *,
    power_watts: np.ndarray | None = None,
    power_max_w: float | None = None,
) -> AnalysisResult:
    prep = _prepare(x)
    if prep.n_obs < MIN_OBS:
        return AnalysisResult.refuse(kind, "not enough continuous thermostat and weather data in the window to fit the thermal model", n=n_days)
    idle = _idle_stretches(x)
    if idle < MIN_IDLE_STRETCHES:
        return AnalysisResult.refuse(
            kind, f"only {idle} stretch(es) with the equipment off for 2 hours or more in this window; at least {MIN_IDLE_STRETCHES} are needed to separate heat loss from heat input", n=n_days)
    f = select_structure(x, n_starts=n_starts)
    if not f.converged:
        return AnalysisResult.refuse(kind, "the thermal model did not converge on this window (try again as more data arrives)", n=n_days)
    th = f.params
    values: dict[str, float | None] = {"tau_h": f.tau_h}
    intervals: dict[str, tuple[float, float]] = {}
    free = _free_mask(f.structure, f.fit_offset, f.w_ref is not None)
    space = _space(f.mode)
    not_identified: list[str] = []
    _LOG_CI_ALWAYS = {"r_m", "k_m", *SUN_PARAMS, "q0"}
    for name in ("k_ua", "k_inf", "r_m", "k_m", *SUN_PARAMS, *GAIN_PARAMS, "q0", "q1", "c_off"):
        if name in ("k_inf", "r_m", "k_m") and not free[P[name]]:
            values[name] = 0.0
            continue
        values[name] = th[name]
        sd = f.sd(name)
        if math.isfinite(sd) and sd > NOT_IDENTIFIED_RANGE * (space.hi[P[name]] - space.lo[P[name]]):
            not_identified.append(name)  # a (nearly) flat likelihood direction: an interval would be meaningless
        elif math.isfinite(sd):
            v_cur = th[name]
            if name in _LOG_CI_ALWAYS and v_cur != 0.0:
                intervals[name] = _log_ci(v_cur, sd, CI_LEVEL)
            elif name == "k_ua" and v_cur > 0.0 and (v_cur - CI_LEVEL * sd) <= 0.25 * v_cur:
                intervals[name] = _log_ci(v_cur, sd, CI_LEVEL)
            else:
                intervals[name] = (v_cur - CI_LEVEL * sd, v_cur + CI_LEVEL * sd)
    if f.w_ref is not None:
        values["q_w"] = th["q_w"]
        sd = f.sd("q_w")
        if math.isfinite(sd) and sd > NOT_IDENTIFIED_RANGE * (space.hi[P["q_w"]] - space.lo[P["q_w"]]):
            not_identified.append("q_w")
        elif math.isfinite(sd):
            intervals["q_w"] = (th["q_w"] - CI_Z * sd, th["q_w"] + CI_Z * sd)
    theta_vec = np.array([th[name] for name in PARAM_NAMES], dtype="float64")
    grad: dict[str, float] = {}
    tau_vars = ("k_ua", "k_m", "r_m") if STRUCTURES[f.structure]["mass"] else ("k_ua",)
    for name in tau_vars:
        idx = P[name]
        val = float(theta_vec[idx])
        eps = 1e-6 * max(abs(val), 1.0)
        if val - eps > 0:
            tp, tm = theta_vec.copy(), theta_vec.copy()
            tp[idx], tm[idx] = val + eps, val - eps
            d_tau = (_tau(tp, f.structure) - _tau(tm, f.structure)) / (2.0 * eps)
        else:
            tp = theta_vec.copy()
            tp[idx] = val + eps
            d_tau = (_tau(tp, f.structure) - f.tau_h) / eps
        if math.isfinite(d_tau):
            grad[name] = float(d_tau)
    iv = _delta_interval(f.tau_h, grad, f, log_space=(f.tau_h > 0.0))
    if iv is not None:
        intervals["tau_h"] = iv
    rated = rated_from_settings(settings)
    duct_eff = _duct_efficiency_from_settings(settings)
    staging = str(settings.get("compressor_staging", "") or "").strip()
    absolute, why = anchor(
        f, x, rated, duct_efficiency=duct_eff,
        compressor_staging=staging, power_watts=power_watts, power_max_w=power_max_w,
    )
    details: dict = {
        "structure": f.structure, "selection": f.selection, "cov_method": f.cov_method, "at_bounds": list(f.at_bounds),
        "run_lag": int(f.run_lag),
        "segments": int(prep.first.sum()), "idle_stretches": idle, "holdout_runtime": f.holdout_runtime,
        "gain_periods": list(PERIOD_LABELS), "log_qproc": th["log_qproc"],  # the overlay on the timeline rebuilds the fit from these
        "param_cov": _cov_for_storage(f.cov), "param_names": list(PARAM_NAMES), "model_form": f.model_form,
        "uncertainty": "90% intervals: inverse Hessian (or week-block bootstrap) plus the shift of a refit that treats each "
                       "held thermostat reading as one rounding error instead of many (the quantisation sensitivity)",
        "note": "ratios (time constant, solar and wind effects relative to heat loss) are identified by the idle periods; "
                "a constant thermometer offset cannot be told from a constant level of internal gains, so c_off has a wide interval",
    }
    if f.w_ref is not None:
        details["w_ref_gkg"] = f.w_ref
    if not_identified:
        details["not_identified"] = not_identified
    if f.quant_shift is not None:
        details["quantisation_shift_pct"] = {
            n: 100.0 * float(f.quant_shift[P[n]]) / abs(th[n]) for n in ("k_ua", "k_inf", "q0", "q1", *SUN_PARAMS)
            if free[P[n]] and abs(th[n]) > 0
        }
    if absolute is not None:
        for key in ("ca_btu_per_f", "ua_btuh_per_f", "ua_inf_btuh_per_f_mph"):
            values[key] = absolute[key]
        values.update({f"aperture_ft2_{w}": v for w, v in absolute["aperture_ft2"].items()})
        values.update({f"gain_btuh_{k}": v for k, v in absolute["gains_btuh"].items()})
        values.update({f"q_hp_btuh_{int(t)}": v for t, v in absolute["q_hp_btuh"].items()})
        details["duct_efficiency"] = absolute["duct_efficiency"]
        details["systematic_band_pct"] = absolute["systematic_band_pct"]
        details["ca_btu_per_f_band"] = [absolute["ca_btu_per_f_lo"], absolute["ca_btu_per_f_hi"]]
        details["ua_btuh_per_f_band"] = [absolute["ua_btuh_per_f_lo"], absolute["ua_btuh_per_f_hi"]]
        details["absolute"] = (
            f"estimated (duct_efficiency={absolute['duct_efficiency']:.2f}, ±{absolute['systematic_band_pct']:.0f}% systematic band): "
            "assumes the heat pump delivers its rated capacity during long aux-free runs in the cold"
        )
        if "inverter_load_ratio" in absolute:
            details["inverter_load_ratio"] = absolute["inverter_load_ratio"]
        if "inverter_note" in absolute:
            details["inverter_note"] = absolute["inverter_note"]
    else:
        details["absolute"] = why
    rt = f.holdout_runtime
    cv, bias = (rt.get("cv_rmse", float("nan")), rt.get("nmbe", float("nan"))) if rt else (float("nan"), float("nan"))
    fit_grade = grade(cv, bias, "hourly")
    # Physical delivery-sign check across observed running temperatures (heating must stay > 0.2 F/h, cooling < -0.2 F/h)
    run_mask = np.isfinite(x.to) & np.isfinite(x.run) & (x.run > 0.05)
    if run_mask.any():
        to_obs = x.to[run_mask]
        q_lo = th["q0"] + th["q1"] * (float(np.min(to_obs)) - 32.0)
        q_hi = th["q0"] + th["q1"] * (float(np.max(to_obs)) - 32.0)
        if f.mode == "heat" and min(q_lo, q_hi) <= 0.2:
            details["physics_warning"] = (
                f"fitted heating delivery turns non-positive ({min(q_lo, q_hi):.2f} °F/h) inside observed weather"
            )
            fit_grade = "insufficient"
        elif f.mode != "heat" and max(q_lo, q_hi) >= -0.2:
            details["physics_warning"] = (
                f"fitted cooling delivery turns non-negative ({max(q_lo, q_hi):.2f} °F/h) inside observed weather"
            )
            fit_grade = "insufficient"
    metrics = {
        "bic": f.bic, "holdout_rmse_1step": f.holdout_rmse_1step, "holdout_rmse_24h": f.holdout_rmse_24h,
        "structure": float(_SIMPLICITY.index(f.structure)), "runtime_cv_rmse": cv, "runtime_nmbe": bias,
    }
    return AnalysisResult(
        kind=kind, ok=True, n=n_days, grade=fit_grade, values=values, intervals=intervals,
        metrics=metrics, details=details,
    )


def run_rc_heat(inp: EngineInput) -> AnalysisResult:
    return rc_analysis(inp, "heat")


def run_rc_cool(inp: EngineInput) -> AnalysisResult:
    return rc_analysis(inp, "cool")
