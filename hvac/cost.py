"""Dollars from running hours: the price per kWh, the heat pump's power draw and the typical year's heating cost.

A cost is given only when both a price (``hvac.tariff``) and a power draw exist. The power draw is the average of the
power monitor's readings while the heat pump was heating (for the cooling bill: while it was cooling), when there are
enough of them; else it is worked out from the certified ratings and marked ``rough``. Backup (aux) heat is in neither: it draws far more and is not counted.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date

from hvac import config, tariff
from hvac.analysis import engine
from hvac.sources.base import CIRCUITS

MIN_RUNNING_MINUTES = 60           # this much measured heating (or cooling) before the monitor replaces the estimate
FULL_CONFIDENCE_MINUTES = 180      # >= 3 running hours + >= 10 F outdoor temperature range for non-rough status
MIN_RUNNING_TEMP_SPAN_F = 10.0
LOOK_BACK_S = 400 * 86400
BTUH_PER_WATT = 3.412142
RUNNING_MIN_W = 150.0              # below this the compressor is idle/standby (consistent with expected.py)


# one row per minute and circuit while running, then the two averages: all in the database, not reading by reading
_MEASURED = """
WITH run(a, b) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)),
per(circuit, minute, watts) AS MATERIALIZED (
    SELECT p.circuit, CAST(p.ts AS INTEGER) / 60, AVG(p.watts)
    FROM run CROSS JOIN (SELECT 'heat_pump' AS name UNION ALL SELECT 'air_handler') AS c
    CROSS JOIN power AS p ON p.circuit = c.name AND p.ts >= MAX(run.a, ?) AND p.ts < run.b
    WHERE p.watts IS NOT NULL AND p.watts >= 0 GROUP BY 1, 2)
SELECT COUNT(*), AVG(o.watts), AVG(i.watts) FROM per AS o
LEFT JOIN per AS i ON i.circuit = 'air_handler' AND i.minute = o.minute
WHERE o.circuit = 'heat_pump' AND o.watts >= ?
"""


def _running(conn: sqlite3.Connection, mode: str) -> list[list[int]]:
    """The stretches covered by the cycles of ``mode`` without backup heat, overlaps joined."""
    out: list[list[int]] = []
    for start, end in conn.execute("SELECT start_ts, end_ts FROM cycle WHERE mode = ? AND COALESCE(aux, 0) = 0 "
                                   "AND end_ts IS NOT NULL ORDER BY start_ts", (mode,)):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        elif end > start:
            out.append([start, end])
    return out


def _running_temp_span(conn: sqlite3.Connection, mode: str, running: list[list[int]], since: int) -> float | None:
    """Observed outdoor temperature range (degF) across running cycles/weather, or None when no outdoor temps exist."""
    row = conn.execute(
        "SELECT MIN(out_temp), MAX(out_temp), COUNT(out_temp) FROM cycle "
        "WHERE mode = ? AND COALESCE(aux, 0) = 0 AND end_ts IS NOT NULL AND end_ts > ? AND out_temp IS NOT NULL",
        (mode, since),
    ).fetchone()
    if row is not None and row[2] and row[2] >= 1 and row[0] is not None and row[1] is not None:
        return float(row[1] - row[0])
    if not running:
        return None
    w_row = conn.execute(
        "WITH run(a, b) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)) "
        "SELECT MIN(w.temp), MAX(w.temp), COUNT(w.temp) FROM run "
        "JOIN weather AS w ON w.resolution = '1h' AND w.ts >= MAX(run.a, ?) - 3600 AND w.ts <= run.b + 3600 "
        "WHERE w.temp IS NOT NULL",
        (json.dumps(running), since),
    ).fetchone()
    if w_row is not None and w_row[2] and w_row[2] >= 1 and w_row[0] is not None and w_row[1] is not None:
        return float(w_row[1] - w_row[0])
    return None


def _measured(conn: sqlite3.Connection, mode: str = "heat") -> dict | None:
    """Mean kW of the heat pump (plus the air handler at the same minutes) over minutes of ``mode`` ("heat" or "cool")
    without backup heat."""
    newest = [conn.execute("SELECT MAX(ts) FROM power WHERE circuit = ?", (c,)).fetchone()[0]   # the index answers it
              for c in CIRCUITS]
    newest = max((t for t in newest if t is not None), default=None)
    running = _running(conn, mode)
    if newest is None or not running:
        return None
    since = newest - LOOK_BACK_S
    running = [r for r in running if r[1] > since]
    count, outdoor, indoor = conn.execute(_MEASURED, (json.dumps(running), since, RUNNING_MIN_W)).fetchone()
    if count < MIN_RUNNING_MINUTES:
        return None
    watts = outdoor + (indoor or 0.0)
    if watts <= 0:
        return None
    what = "outdoor unit and air handler" if indoor is not None else "heat pump circuit only"
    t_span = _running_temp_span(conn, mode, running, since)
    narrow = t_span is not None and t_span < MIN_RUNNING_TEMP_SPAN_F
    rough = bool(t_span is None or t_span < MIN_RUNNING_TEMP_SPAN_F or count < FULL_CONFIDENCE_MINUTES)
    caveat = ""
    if t_span is None:
        caveat = "; outdoor temperature range unknown"
    elif narrow:
        caveat = f"; narrow {t_span:.0f} °F outdoor temperature range so far"
    elif count < FULL_CONFIDENCE_MINUTES:
        caveat = "; under 3 running hours so far"
    return {"kw": watts / 1000, "rough": rough,
            "source": f"measured by the power monitor over {count / 60:.0f} hours of "
                      f"{'heating' if mode == 'heat' else 'cooling'} ({what}){caveat}"}


def _rated(conn: sqlite3.Connection) -> dict | None:
    b47 = config.get_float(conn, "rated_btuh_47")
    b17 = config.get_float(conn, "rated_btuh_17")
    b5 = config.get_float(conn, "rated_btuh_5")
    hspf2, cop5 = config.get_float(conn, "hspf2"), config.get_float(conn, "cop_5f")
    units = max(1.0, config.get_float(conn, "units") or 1.0)   # outdoor units that switch on together
    blended_var = False
    if b47 and b17 and hspf2 and b47 > 0 and b17 > 0 and hspf2 > 0:
        from hvac.analysis import expected

        kind = expected.compressor(config.get_setting(conn, "compressor_staging"))
        pts = expected.draw_points(
            b47, b17, b5 if b5 and b5 > 0 else None, hspf2, cop5 if cop5 and cop5 > 0 else None, kind
        )
        low_w, full_w, _ = expected.at(pts, 32.0)
        blended_var = (kind == "variable")
        typical_w = (0.5 * (low_w + full_w) if blended_var else full_w) * units
        kw = typical_w / 1000.0
        how = f"RESNET/AHRI performance curve ({b47 * units:,.0f} / {b17 * units:,.0f} BTU/h at 47/17 °F, HSPF2 {hspf2:g}) at 32 °F"
    elif b47 and hspf2 and hspf2 > 0:
        b47_u = b47 * units
        kw, how = b47_u / hspf2 / 1000, f"{b47_u:,.0f} BTU/h at 47 °F divided by HSPF2 {hspf2:g}"
    elif b5 and cop5 and cop5 > 0:
        b5_u = b5 * units
        kw, how = b5_u / (cop5 * BTUH_PER_WATT) / 1000, f"{b5_u:,.0f} BTU/h at 5 °F at a COP of {cop5:g}"
    else:
        return None
    if blended_var:
        caveat = "It blends low- and full-speed inverter draw at 32 °F; actual draw varies with outdoor temperature"
    else:
        caveat = "It assumes full output, and a variable-speed unit often runs lower"
    return {"kw": kw, "rough": True,
            "source": f"a rough estimate from the certified rating: {how}. {caveat}"}


def _utility_estimated(conn: sqlite3.Connection) -> dict | None:
    """Average heating kW regressed from utility daily kWh vs. thermostat heating hours, when stored."""
    kw = config.get_float(conn, "utility_hp_kw")
    if kw is None or not (0.3 <= kw <= 15.0):
        return None
    meta_raw = config.get_setting(conn, "utility_hp_kw_meta")
    n_days, n_hours, r2, kw_se = None, None, None, None
    if meta_raw:
        try:
            meta = json.loads(meta_raw)
            n_days = meta.get("n_days")
            n_hours = meta.get("n_hours")
            r2 = meta.get("r2")
            se_val = meta.get("hp_kw_se")
            if isinstance(se_val, (int, float)) and math.isfinite(se_val) and se_val > 0:
                kw_se = float(se_val)
        except ValueError:
            pass
    if n_hours and r2 is not None:
        detail = f"over {n_hours} hours (R² = {r2:.2f})"
        basis = "whole-home utility hourly kWh"
    elif n_days and r2 is not None:
        detail = f"over {n_days} days (R² = {r2:.2f})"
        basis = "whole-home utility daily kWh"
    else:
        detail = "from utility kWh"
        basis = "whole-home utility kWh"
    out = {
        "kw": kw,
        "rough": True,
        "source": f"estimated from {basis} vs. heating runtime {detail}",
    }
    if kw_se is not None:
        out["kw_se"] = kw_se
    return out


def power_draw(conn: sqlite3.Connection) -> dict | None:
    """``{"kw", "rough", "source"}`` while heating, or None."""
    return _measured(conn) or _utility_estimated(conn) or _rated(conn)


def price(conn: sqlite3.Connection, day: date) -> dict | None:
    """``{"price", "source"}``: dollars per kWh on ``day`` and, in words, where the number came from."""
    value, kind, period = tariff.price_with_source(conn, day)
    if value is None:
        return None
    if kind == "setting":
        source = "typed in Settings (electricity_price); no saved bill has a price"
    else:
        span = f"the bill for {period[0]} to {period[1]}"
        source = f"{span}, which covers today" if kind == "bill" else f"{span}, the latest bill with a price"
    return {"price": value, "source": source}


def per_running_hour(conn: sqlite3.Connection, day: date) -> dict | None:
    """Dollars for one hour of heating, or None without a price and a power draw."""
    p, draw = price(conn, day), power_draw(conn)
    if p is None or draw is None:
        return None
    return {"per_hour": draw["kw"] * p["price"], "price": p["price"], "kw": draw["kw"], "rough": draw["rough"]}


def _cooling_draw(conn: sqlite3.Connection) -> dict | None:
    """kW while cooling: the power monitor's average over cooling, else capacity divided by EER2 (or SEER2) (rough)."""
    measured = _measured(conn, "cool")
    if measured:
        return measured
    btuh = config.get_float(conn, "rated_cooling_btuh")
    if not btuh or btuh <= 0:
        return None
    eer2 = config.get_float(conn, "eer2")
    seer2 = config.get_float(conn, "seer2")
    units = max(1.0, config.get_float(conn, "units") or 1.0)
    if eer2 and eer2 > 0:
        return {"kw": btuh * units / eer2 / 1000, "rough": True,
                "source": f"a rough estimate from the certified rating: {btuh * units:,.0f} BTU/h of cooling divided by EER2 "
                          f"{eer2:g} (full-load 95 °F efficiency)"}
    if not seer2 or seer2 <= 0:
        return None
    return {"kw": btuh * units / seer2 / 1000, "rough": True,
            "source": f"a rough estimate from the certified rating: {btuh * units:,.0f} BTU/h of cooling divided by SEER2 "
                      f"{seer2:g}. It is a season's average, not what it draws at any moment"}


def per_cooling_hour(conn: sqlite3.Connection, day: date) -> dict | None:
    """``per_running_hour`` for cooling."""
    p, draw = price(conn, day), _cooling_draw(conn)
    if p is None or draw is None:
        return None
    return {"per_hour": draw["kw"] * p["price"], "price": p["price"], "kw": draw["kw"], "rough": draw["rough"]}


def cooling_year(conn: sqlite3.Connection, day: date) -> dict:
    """What a typical year's cooling would cost, in the same shape as ``typical_year``."""
    p, draw = price(conn, day), _cooling_draw(conn)
    if p is None:
        return {"ok": False, "reason": "there is no price per kWh yet; add an electric bill below"}
    result = engine.latest(conn, "normal_year")
    hours = result.values.get("cooling_hours") if result is not None and result.ok else None
    if hours is None:
        why = result.details.get("cooling_note") if result is not None and result.ok else None
        return {"ok": False, "reason": why or "how much cooling a typical year needs is not known yet; it takes a spell of summer data"}
    if draw is None:
        return {"ok": False, "reason": "the power draw while cooling is not known: look up the cooling capacity and SEER2 on "
                                       "the Your heat pump page, or connect a power monitor"}
    band = result.intervals.get("cooling_hours")
    per_hour = draw["kw"] * p["price"]
    return {"ok": True, "dollars": hours * per_hour, "hours": hours, "kwh": hours * draw["kw"], "kw": draw["kw"],
            "rough": draw["rough"], "source": draw["source"],
            "interval": None if not band else [band[0] * per_hour, band[1] * per_hour]}


def typical_year(conn: sqlite3.Connection, day: date) -> dict:
    """What a typical year's heating would cost: ``{"ok": True, "dollars", "interval", "hours", "kwh", "rough"}`` or
    ``{"ok": False, "reason"}``."""
    p, draw = price(conn, day), power_draw(conn)
    if p is None:
        return {"ok": False, "reason": "there is no price per kWh yet; add an electric bill below"}
    if draw is None:
        return {"ok": False, "reason": "the heat pump's power draw is not known: look up its ratings on the Your heat pump "
                                       "page, or connect a power monitor"}
    result = engine.latest(conn, "normal_year")
    if result is None or not result.ok:
        why = (result.refusal if result is not None else None) or "the typical-year analysis has not run yet"
        return {"ok": False, "reason": why}
    hours = result.values.get("heating_hours")
    if hours is None:
        return {"ok": False, "reason": result.details.get("heating_note") or "the typical-year analysis has no heating hours"}
    band = result.intervals.get("heating_hours")
    per_hour = draw["kw"] * p["price"]
    dollars = hours * per_hour
    interval_out = None
    if band:
        lo_d, hi_d = band[0] * per_hour, band[1] * per_hour
        kw_se = draw.get("kw_se")
        if kw_se and kw_se > 0 and draw["kw"] > 0 and hours > 0:
            rel_kw_hw = 1.645 * float(kw_se) / float(draw["kw"])
            rel_lo = max(0.0, (hours - band[0]) / hours)
            rel_hi = max(0.0, (band[1] - hours) / hours)
            lo_d = max(0.0, dollars * (1.0 - math.hypot(rel_lo, rel_kw_hw)))
            hi_d = dollars * (1.0 + math.hypot(rel_hi, rel_kw_hw))
        interval_out = [lo_d, hi_d]
    return {"ok": True, "dollars": dollars, "hours": hours, "kwh": hours * draw["kw"], "rough": draw["rough"],
            "interval": interval_out}
