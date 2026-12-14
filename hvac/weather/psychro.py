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
# Buck (1981) over water: e_s[hPa] = 6.1121 exp((B - T/D) * T / (C + T)), T in C
_A, _B, _C, _D = 6.1121, 18.678, 257.14, 234.5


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
    """Humidity ratio W in kg of water per kg of dry air. NaN when the vapour pressure is not below
    the total pressure (not a physical state) or an input is missing."""
    es_hpa = np.asarray(sat_vapor_pressure_pa(t_f), dtype="float64") / 100.0
    p = np.asarray(pressure_hpa, dtype="float64")
    e = np.asarray(rh_pct, dtype="float64") / 100.0 * es_hpa
    with np.errstate(all="ignore"):
        w = _EPS * e / (p - e)
    return _ret(np.where((p - e) > 0, w, np.nan))


def dew_point_f(t_f, rh_pct):
    """Dew point in degrees F: the exact inverse of ``sat_vapor_pressure_pa`` (Buck 1981), so that
    ``sat_vapor_pressure_pa(dew_point_f(t, rh)) == rh/100 * sat_vapor_pressure_pa(t)`` and the dew point equals
    the temperature at 100 % RH. NaN where RH <= 0 or an input is missing."""
    t = _c(t_f)
    rh = np.asarray(rh_pct, dtype="float64") / 100.0
    with np.errstate(all="ignore"):
        # ln(e / A) = (B - Td/D) Td / (C + Td)  ->  Td^2 / D - (B - L) Td + L C = 0, the lower root
        lnr = np.log(np.where(rh > 0, rh, np.nan)) + (_B - t / _D) * t / (_C + t)
        disc = (_B - lnr) ** 2 - 4.0 * lnr * _C / _D
        td = ((_B - lnr) - np.sqrt(np.where(disc >= 0, disc, np.nan))) * _D / 2.0
    return _ret(_f(td))
