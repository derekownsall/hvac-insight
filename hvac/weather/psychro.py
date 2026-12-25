"""Psychrometrics: saturation vapour pressure, humidity ratio and dew point.

Inputs are the units the app stores: temperature in F, relative humidity in percent, pressure in hPa.
Saturation vapour pressure over water follows Buck (1981). Every function accepts a scalar or an
array (numpy / pandas) and returns the same shape; a missing or impossible input (NaN, RH <= 0
where a logarithm is needed) gives NaN, never an exception or a warning.
"""
from __future__ import annotations

import numpy as np

STANDARD_PRESSURE_HPA = 1013.25
_EPS = 0.62198  # molar mass ratio water / dry air
# Buck (1981) over water: e_s[hPa] = 6.1121 exp((B - T/D) * T / (C + T)), T in C.
# Saturation over water is intentional even below freezing: METAR dewpoint, Open-Meteo RH,
# and thermostat RH are all reported relative to liquid water per WMO convention. Switching
# to an ice formula would shift W by up to 10% at -10 C.
_A, _B, _C, _D = 6.1121, 18.678, 257.14, 234.5


def pressure_for_elevation(elevation_m: float | None) -> float:
    """Standard barometric pressure (hPa) at ``elevation_m`` metres above sea level."""
    if elevation_m is None:
        return STANDARD_PRESSURE_HPA
    try:
        h = float(elevation_m)
    except (TypeError, ValueError):
        return STANDARD_PRESSURE_HPA
    if not np.isfinite(h) or h < -500.0 or h >= 44000.0:
        return STANDARD_PRESSURE_HPA
    return float(STANDARD_PRESSURE_HPA * (1.0 - 2.25577e-5 * h) ** 5.25588)


def _c(t_f):
    return (np.asarray(t_f, dtype="float64") - 32.0) * (5.0 / 9.0)


def _f(t_c):
    return t_c * 1.8 + 32.0


def _ret(x):
    return float(x) if np.ndim(x) == 0 else x


def sat_vapor_pressure_pa(t_f):
    """Saturation vapour pressure of water in Pa at ``t_f`` degrees F (Buck 1981)."""
    t = _c(t_f)
    return _ret(100.0 * _A * np.exp((_B - t / _D) * t / (_C + t)))


def humidity_ratio(t_f, rh_pct, pressure_hpa=STANDARD_PRESSURE_HPA):
    """Humidity ratio W in kg of water per kg of dry air. NaN when RH is outside [0, 100],
    pressure is non-positive, the vapour pressure is not below the total pressure (not a physical state),
    or an input is missing."""
    es_hpa = np.asarray(sat_vapor_pressure_pa(t_f), dtype="float64") / 100.0
    p = np.asarray(pressure_hpa, dtype="float64")
    rh = np.asarray(rh_pct, dtype="float64")
    e = (rh / 100.0) * es_hpa
    valid = (rh >= 0.0) & (rh <= 100.0) & (p > 0.0) & ((p - e) > 0.0)
    with np.errstate(all="ignore"):
        w = _EPS * e / (p - e)
    return _ret(np.where(valid, w, np.nan))


def dew_point_f(t_f, rh_pct):
    """Dew point in degrees F: the exact inverse of ``sat_vapor_pressure_pa`` (Buck 1981), so that
    ``sat_vapor_pressure_pa(dew_point_f(t, rh)) == rh/100 * sat_vapor_pressure_pa(t)`` and the dew point equals
    the temperature at 100 % RH. NaN where RH is outside (0, 100] or an input is missing."""
    t = _c(t_f)
    rh_raw = np.asarray(rh_pct, dtype="float64")
    rh = np.where((rh_raw > 0.0) & (rh_raw <= 100.0), rh_raw / 100.0, np.nan)
    with np.errstate(all="ignore"):
        # ln(e / A) = (B - Td/D) Td / (C + Td)  ->  Td^2 / D - (B - L) Td + L C = 0
        # Rationalized lower root avoids catastrophic cancellation near L = 0 (Td = 0 C / 32 F):
        # Td = 2 * L * C / ((B - L) + sqrt((B - L)^2 - 4 * L * C / D))
        lnr = np.log(rh) + (_B - t / _D) * t / (_C + t)
        disc = (_B - lnr) ** 2 - 4.0 * lnr * _C / _D
        denom = (_B - lnr) + np.sqrt(np.where(disc >= 0.0, disc, np.nan))
        td = np.where(((_C + t) > 0.0) & (denom > 0.0), 2.0 * lnr * _C / denom, np.nan)
    return _ret(_f(td))


def rh_from_dew_point(t_f, td_f):
    """Relative humidity (%) from dry-bulb ``t_f`` and dew-point ``td_f`` (both F) over water.
    Clips ``td_f <= t_f`` and result to ``[0, 100]``. NaN when either input is missing."""
    t = np.asarray(t_f, dtype="float64")
    td = np.asarray(td_f, dtype="float64")
    td_clipped = np.where(np.isfinite(t) & np.isfinite(td), np.minimum(td, t), td)
    es_t = np.asarray(sat_vapor_pressure_pa(t), dtype="float64")
    es_td = np.asarray(sat_vapor_pressure_pa(td_clipped), dtype="float64")
    with np.errstate(all="ignore"):
        rh = 100.0 * es_td / es_t
    rh = np.where(np.isfinite(rh) & (es_t > 0), np.clip(rh, 0.0, 100.0), np.nan)
    return _ret(rh)
