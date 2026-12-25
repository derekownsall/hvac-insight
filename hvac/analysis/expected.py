"""What the certified ratings suggest the heat pump should draw while heating, next to what the monitor measured.

An **estimate**, never a measurement of efficiency: heat coming out is not measured. The certified ratings give the heat
output at 47, 17 and 5 degF, HSPF2 and (usually) the COP at 5 degF. The rest (the COP at 47 and 17 degF, and how far a
variable-speed compressor turns down or up) comes from typical-equipment defaults, so a real unit can differ by a fair
amount. A variable-speed unit running gently draws much less than at full output, so a range is given: lowest speed to
highest.

The method and every constant here are adapted from OpenStudio-HPXML, ``HPXMLtoOpenStudio/resources/defaults.rb``
(``set_hvac_heating_performance``, ``interpolate_hspf2`` and ``set_detailed_performance_data_heating``, which follow
RESNET HERS Addendum 82), BSD 3-clause style licence, Copyright (c) 2008-2026 Alliance for Energy Innovation, LLC and
other contributors; see THIRD_PARTY_NOTICES.md. https://github.com/NatLabRockies/OpenStudio-HPXML. Rewritten in Python;
its extrapolation below 5 degF to the lockout temperature is replaced by the straight line through 5 and 17 degF. No
NEEP data is used or included.

"Measured" is the monitor's heat pump circuit (plus the air handler when that is measured) over the minutes it ran while
the thermostat was heating without backup heat. A "non-stop" hour is one it ran at least ``HARD_MINUTES`` of: the hours
it was working hardest, the fairest to set against the ratings.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd

from hvac import config, cost
from hvac.weather.store import load_weather

BTUH_PER_WATT = cost.BTUH_PER_WATT
RATED_F = (47, 17, 5)
HARD_MINUTES = 55          # of an hour
MIN_RUN_MINUTES = 10       # an hour with less running than this is not counted
ABOVE_MARGIN = 1.15        # measured must beat the top of the estimate by this much to be pointed out
MAX_TEMP_F = 65.0          # the ratings say nothing useful about heating in warmer weather
BIN_F = 5
BIN_MIN_HOURS = 3
LOOK_BACK_S = 365 * 86400
RUNNING_MIN_W = 150.0      # below this the compressor is not running (as in the power analysis)

# COP at 47 degF, full output, by HSPF2 (rows) and the 17/47 degF output ratio (columns)
_QM17 = {"variable": [0.5, 0.54, 0.62, 0.78, 1.10], "single": [0.5, 0.533, 0.6, 0.7333, 1.0],
         "two": [0.5, 0.533, 0.6, 0.7333, 1.0]}
_HSPF2 = {"variable": [7.0, 9.25, 11.5, 13.75, 16.0], "single": [5.0, 6.5, 8.0, 9.5, 11.0],
          "two": [5.0, 6.5, 8.0, 9.5, 11.0]}
_COP47 = {
    "variable": [[2.762, 2.696, 2.579, 2.467, 2.345], [4.149, 3.941, 3.627, 3.305, 3.091],
                 [5.934, 5.490, 4.821, 4.167, 3.834], [8.392, 7.463, 6.190, 5.054, 4.573],
                 [11.948, 10.060, 7.779, 5.967, 5.307]],
    "single": [[1.971, 1.963, 1.946, 1.915, 1.904], [2.844, 2.801, 2.720, 2.589, 2.498],
               [3.933, 3.819, 3.622, 3.318, 3.102], [5.327, 5.085, 4.683, 4.111, 3.718],
               [7.178, 6.699, 5.951, 4.975, 4.345]],
    "two": [[1.794, 1.779, 1.757, 1.720, 1.659], [2.592, 2.540, 2.456, 2.325, 2.176],
            [3.583, 3.464, 3.270, 2.980, 2.703], [4.852, 4.611, 4.227, 3.691, 3.239],
            [6.536, 6.073, 5.371, 4.467, 3.785]],
}
_EIRM17 = {"variable": 1.351, "single": 1.356, "two": 1.356}   # (power/heat at 17 F) / (power/heat at 47 F)
# input power at the lowest and highest speed, as a multiple of full output's, at 47, 17 and 5 degF
_TURN = {
    "variable": {47: ((0.272 / 0.908) * (0.730 / 0.939), 1 / (0.908 * 0.939)),
                 17: ((0.341 / 0.817) * (0.798 / 0.902), 1 / (0.817 * 0.902)),
                 5: ((0.321 / 0.988) * 0.866, 1 / 0.988)},
    "two": {t: (0.712 * 0.850, 1.0) for t in RATED_F},
    "single": {t: (1.0, 1.0) for t in RATED_F},
}
# OpenStudio-HPXML / RESNET HERS Addendum 82 COP multipliers relative to full rated output: (low, full, high)
_COP_TURN = {
    "variable": {47: (0.939 / 0.730, 1.0, 0.939),
                 17: (0.902 / 0.798, 1.0, 0.902),
                 5: (1.0 / 0.866, 1.0, 1.0)},
    "two": {t: (1.0 / 0.850, 1.0, 1.0) for t in RATED_F},
    "single": {t: (1.0, 1.0, 1.0) for t in RATED_F},
}


def compressor(staging: str) -> str:
    """"single", "two" or "variable" from ENERGY STAR's wording; variable (the widest range) when not known."""
    text = (staging or "").lower()
    if "variable" in text:
        return "variable"
    if "single" in text:
        return "single"
    if "two" in text or "dual" in text:
        return "two"
    return "variable"


def _cop47(hspf2: float, qm17: float, kind: str) -> float:
    by_ratio = [np.interp(qm17, _QM17[kind], row) for row in _COP47[kind]]
    return float(np.interp(hspf2, _HSPF2[kind], by_ratio))


def draw_points(b47: float, b17: float, b5: float | None, hspf2: float, cop5: float | None,
                kind: str) -> dict[int, tuple[float, float, float]]:
    """Watts at 47, 17 and 5 degF as (lowest speed, full output, highest speed)."""
    cop47 = _cop47(hspf2, b17 / b47, kind)
    cop17 = cop47 / _EIRM17[kind]
    full = {47: b47 / (cop47 * BTUH_PER_WATT), 17: b17 / (cop17 * BTUH_PER_WATT)}
    line = full[17] + (full[17] - full[47]) * (17 - 5) / (47 - 17)
    if cop5:
        cap5 = b5 or (b17 / 0.817 * 0.866 * 0.988 if kind == "variable" else b17 + (b17 - b47) * 0.4)
        full[5] = cap5 / (cop5 * BTUH_PER_WATT)
    elif kind == "variable" and b5:
        full[5] = b5 / (cop17 * 0.902 / 1.164 * BTUH_PER_WATT)
    else:
        full[5] = line
    return {t: (full[t] * _TURN[kind][t][0], full[t], full[t] * _TURN[kind][t][1]) for t in RATED_F}


def rated_cop_points(b47: float, b17: float, b5: float | None, hspf2: float, cop5: float | None,
                     kind: str) -> dict[int, tuple[float, float, float]]:
    """Heating COP at 47, 17 and 5 degF as (lowest speed, full rated output, highest speed).

    Derived directly from the same OpenStudio-HPXML / RESNET ratios as ``draw_points``, so COP is
    invariant to ``units`` and avoids double-penalizing max-speed boost capacity vs. power.
    """
    cop47 = _cop47(hspf2, b17 / b47, kind)
    cop17 = cop47 / _EIRM17[kind]
    if cop5 and cop5 > 0:
        c5 = float(cop5)
    elif kind == "variable":
        c5 = cop17 * 0.902 / 1.164
    else:
        cap5_est = b5 if (b5 and b5 > 0) else max(0.1 * b17, b17 + (b17 - b47) * (17 - 5) / (47 - 17))
        w47 = b47 / (cop47 * BTUH_PER_WATT)
        w17 = b17 / (cop17 * BTUH_PER_WATT)
        w5 = max(50.0, w17 + (w17 - w47) * (17 - 5) / (47 - 17))
        c5 = cap5_est / (w5 * BTUH_PER_WATT)
    base = {47: cop47, 17: cop17, 5: max(1.0, c5)}
    return {t: tuple(max(1.0, base[t] * m) for m in _COP_TURN[kind][t]) for t in RATED_F}


def at(points: dict, temp: float) -> tuple[float, float, float]:
    """(low, full, high) watts or COP at ``temp``: straight lines between the rated temperatures, carried on beyond them."""
    a, b = (5, 17) if temp < 17 else (17, 47)
    share = (temp - a) / (b - a)
    return tuple(max(0.0, lo + (hi - lo) * share) for lo, hi in zip(points[a], points[b]))


def _blend_speed(vals: tuple[float, float, float], temp_f: float, kind: str, tb: float, cold_limit_f: float) -> float:
    """Continuously weight (low, full, high) from low near ``tb`` toward full at ``cold_limit_f`` and high below it."""
    lo, full, hi = vals
    if kind == "single":
        return float(full)
    span = max(10.0, float(tb) - float(cold_limit_f))
    if temp_f >= cold_limit_f:
        u = max(0.0, min(1.0, (float(tb) - float(temp_f)) / span))
        return float(lo + u * (full - lo))
    if kind == "variable":
        u_hi = max(0.0, min(1.0, (float(cold_limit_f) - float(temp_f)) / 10.0))
        return float(full + u_hi * (hi - full))
    return float(full)


def weighted_draw_w(
    points: dict,
    temp_f: float,
    *,
    kind: str = "variable",
    tb: float = 58.0,
    cold_limit_f: float = 25.0,
) -> float:
    """Expected running electrical draw (W) at outdoor ``temp_f`` with continuous inverter speed weighting."""
    return _blend_speed(at(points, temp_f), temp_f, kind, tb, cold_limit_f)


def cop_triplet(conn: sqlite3.Connection, temp_f: float) -> tuple[float, float, float, str]:
    """Return ``(cop_low, cop_full, cop_high, kind)`` at dry-bulb outdoor ``temp_f``."""
    b47, b17, b5, hspf2, cop5 = (config.get_float(conn, k) for k in
                                 ("rated_btuh_47", "rated_btuh_17", "rated_btuh_5", "hspf2", "cop_5f"))
    kind = compressor(config.get_setting(conn, "compressor_staging"))
    if all(v and v > 0 for v in (b47, b17, hspf2)):
        pts = rated_cop_points(b47, b17, b5 if b5 and b5 > 0 else None, hspf2, cop5 if cop5 and cop5 > 0 else None, kind)
        lo, full, hi = at(pts, temp_f)
        return (
            max(1.1, min(6.5, float(lo))),
            max(1.1, min(6.0, float(full))),
            max(1.1, min(6.0, float(hi))),
            kind,
        )
    # Fallback cold-climate variable-speed heat-pump curve
    base = max(1.3, min(4.8, 2.0 + max(0.0, (float(temp_f) - 5.0)) * (1.8 / 42.0)))
    hi_mult = 0.939 if temp_f >= 32.0 else (0.902 if temp_f >= 11.0 else 1.0)
    lo_mult = 1.22 if temp_f >= 32.0 else 1.13
    if kind == "single":
        return base, base, base, kind
    if kind == "two":
        return min(6.0, base / 0.850), base, base, kind
    return min(6.5, base * lo_mult), base, max(1.1, base * hi_mult), kind


def cop_at(
    conn: sqlite3.Connection,
    temp_f: float,
    *,
    speed: str = "normal",
    tb: float = 58.0,
    cold_limit_f: float = 25.0,
) -> float:
    """Estimate heating COP at dry-bulb outdoor ``temp_f``.

    - ``speed="boost"`` uses the true OpenStudio-HPXML max-speed COP (``cop_high``) without double penalty.
    - ``speed="normal"`` interpolates smoothly between part-load ``cop_low`` (near ``tb``) and
      ``cop_full``/``cop_high`` (near/below ``cold_limit_f``).
    - ``speed="low"`` / ``"full"`` return those discrete speed points directly.
    """
    lo, full, hi, kind = cop_triplet(conn, temp_f)
    if speed == "boost" or speed == "high":
        return hi
    if speed == "low":
        return lo
    if speed == "full":
        return full
    return max(1.1, min(6.5, _blend_speed((lo, full, hi), temp_f, kind, tb, cold_limit_f)))


def _ratings(conn: sqlite3.Connection) -> dict | None:
    """The points for this heat pump (all its outdoor units), or None when a needed rating is missing."""
    b47, b17, b5, hspf2, cop5 = (config.get_float(conn, k) for k in
                                 ("rated_btuh_47", "rated_btuh_17", "rated_btuh_5", "hspf2", "cop_5f"))
    if not all(v and v > 0 for v in (b47, b17, hspf2)):
        return None
    units = max(1.0, config.get_float(conn, "units") or 1.0)
    kind = compressor(config.get_setting(conn, "compressor_staging"))
    points = draw_points(b47, b17, b5 if b5 and b5 > 0 else None, hspf2, cop5 if cop5 and cop5 > 0 else None, kind)
    return {"kind": kind, "points": {t: tuple(w * units for w in v) for t, v in points.items()}}


# per UTC hour: running minutes and mean watts of the heat pump, and of the air handler at the same minutes
_HOURS = """
WITH run(a, b) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)),
per(circuit, minute, watts) AS MATERIALIZED (
    SELECT p.circuit, CAST(p.ts AS INTEGER) / 60, AVG(p.watts)
    FROM run CROSS JOIN (SELECT 'heat_pump' AS name UNION ALL SELECT 'air_handler') AS c
    CROSS JOIN power AS p ON p.circuit = c.name AND p.ts >= MAX(run.a, ?) AND p.ts < MIN(run.b, ?)
    WHERE p.watts IS NOT NULL GROUP BY 1, 2)
SELECT o.minute / 60, COUNT(*), AVG(o.watts), AVG(i.watts) FROM per AS o
LEFT JOIN per AS i ON i.circuit = 'air_handler' AND i.minute = o.minute
WHERE o.circuit = 'heat_pump' AND o.watts >= ?
GROUP BY 1
"""


def _measured_hours(conn: sqlite3.Connection, now: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
    """(hour, minutes, watts, temp) of the last year's heating hours, and whether the air handler is in the watts."""
    end = int(now.timestamp())
    since = end - LOOK_BACK_S
    running = [r for r in cost._running(conn, "heat") if r[1] > since]
    rows = conn.execute(_HOURS, (json.dumps(running), since, end, RUNNING_MIN_W)).fetchall() if running else []
    frame = pd.DataFrame([tuple(r) for r in rows], columns=["hour", "minutes", "outdoor", "indoor"])
    frame = frame[frame["minutes"] >= MIN_RUN_MINUTES]
    if frame.empty:
        return frame, False
    fan = bool(frame["indoor"].notna().any())
    if fan:   # an hour without the air handler's readings would read low
        frame = frame[frame["indoor"].notna()]
    frame = frame.assign(watts=frame["outdoor"] + (frame["indoor"].astype("float64") if fan else 0.0))
    start_s = (frame["hour"] * 3600).astype("int64")
    weather = load_weather(conn, pd.Timestamp(int(start_s.min()), unit="s", tz="UTC"),
                           pd.Timestamp(int(start_s.max()) + 3600, unit="s", tz="UTC"))["temp"]
    by_second = {int(t.timestamp()): v for t, v in weather.items() if pd.notna(v)}
    ends = [[by_second[s] for s in (a, a + 3600) if s in by_second] for a in start_s]
    frame = frame.assign(temp=[float(np.mean(v)) if v else np.nan for v in ends])
    return frame[frame["temp"].notna() & (frame["temp"] <= MAX_TEMP_F)], fan


def _weighted(values, weights) -> float:
    return float(np.average(values, weights=weights))


def _row(points: dict, part: pd.DataFrame) -> dict:
    estimates = np.array([at(points, t) for t in part["temp"]])
    low, full, high = (_weighted(estimates[:, i], part["minutes"]) for i in range(3))
    watts = _weighted(part["watts"], part["minutes"])
    hard = part[part["minutes"] >= HARD_MINUTES]
    hard_watts = _weighted(hard["watts"], hard["minutes"]) if len(hard) >= BIN_MIN_HOURS else None
    above = max(watts, hard_watts or 0.0) > high * ABOVE_MARGIN
    return {"low": low, "full": full, "high": high, "watts": watts, "hours": int(len(part)),
            "hard_watts": hard_watts, "hard_hours": int(len(hard)), "above": bool(above)}


def _now(conn: sqlite3.Connection, points: dict, now: pd.Timestamp) -> dict | None:
    """The estimate at the latest outdoor temperature, when there is a fresh one that calls for heat."""
    temps = load_weather(conn, now - pd.Timedelta(hours=3), now)["temp"].dropna()
    if temps.empty or temps.iloc[-1] > MAX_TEMP_F:
        return None
    temp = float(temps.iloc[-1])
    low, full, high = at(points, temp)
    return {"temp": temp, "low": low, "full": full, "high": high}


def build(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    """``{"ok": False, "message"}``, or the estimate by outdoor temperature beside what was measured."""
    now = pd.Timestamp(now)
    rated = _ratings(conn)
    if rated is None:
        return {"ok": False, "message": "No estimate: it needs the certified heat output at 47 and 17 °F and the HSPF2. "
                                        "Look the model up on the Your heat pump page."}
    if conn.execute("SELECT 1 FROM power WHERE circuit = 'heat_pump' LIMIT 1").fetchone() is None:
        return {"ok": False, "message": "No estimate: comparing needs a power monitor on the heat pump's own circuit."}
    points = rated["points"]
    hours, fan = _measured_hours(conn, now)
    rows = []
    if not hours.empty:
        for low_f, part in hours.groupby((np.floor(hours["temp"] / BIN_F) * BIN_F).astype(int)):
            if len(part) >= BIN_MIN_HOURS:
                rows.append({"from_f": int(low_f), "at_f": None, **_row(points, part)})
    measured = bool(rows)
    if not measured:
        rows = [{"from_f": None, "at_f": t, **dict(zip(("low", "full", "high"), points[t])), "watts": None, "hours": 0,
                 "hard_watts": None, "hard_hours": 0, "above": False} for t in RATED_F]
    return {"ok": True, "estimate": True, "compressor": rated["kind"], "includes_fan": fan, "measured": measured,
            "rows": rows, "above": any(r["above"] for r in rows), "now": _now(conn, points, now)}
