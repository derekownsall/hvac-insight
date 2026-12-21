"""Dollars from running hours: the price per kWh, the heat pump's power draw and the typical year's heating cost.

A cost is given only when both a price (``hvac.tariff``) and a power draw exist. The power draw is the average of the
power monitor's readings while the heat pump was heating (for the cooling bill: while it was cooling), when there are
enough of them; else it is worked out from the certified ratings and marked ``rough``. Backup (aux) heat is in neither: it draws far more and is not counted.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date

from hvac import config, tariff
from hvac.analysis import engine
from hvac.sources.base import CIRCUITS

MIN_RUNNING_MINUTES = 60           # this much measured heating (or cooling) before the monitor replaces the estimate
LOOK_BACK_S = 400 * 86400
BTUH_PER_WATT = 3.412142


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
WHERE o.circuit = 'heat_pump'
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
    count, outdoor, indoor = conn.execute(_MEASURED, (json.dumps(running), since)).fetchone()
    if count < MIN_RUNNING_MINUTES:
        return None
    watts = outdoor + (indoor or 0.0)
    if watts <= 0:
        return None
    what = "outdoor unit and air handler" if indoor is not None else "heat pump circuit only"
    return {"kw": watts / 1000, "rough": False,
            "source": f"measured by the power monitor over {count / 60:.0f} hours of "
                      f"{'heating' if mode == 'heat' else 'cooling'} ({what})"}


def _rated(conn: sqlite3.Connection) -> dict | None:
    b47, b5 = config.get_float(conn, "rated_btuh_47"), config.get_float(conn, "rated_btuh_5")
    hspf2, cop5 = config.get_float(conn, "hspf2"), config.get_float(conn, "cop_5f")
    units = max(1.0, config.get_float(conn, "units") or 1.0)   # outdoor units that switch on together
    b47, b5 = b47 and b47 * units, b5 and b5 * units
    if b47 and hspf2 and hspf2 > 0:
        kw, how = b47 / hspf2 / 1000, f"{b47:,.0f} BTU/h at 47 °F divided by HSPF2 {hspf2:g}"
    elif b5 and cop5 and cop5 > 0:
        kw, how = b5 / (cop5 * BTUH_PER_WATT) / 1000, f"{b5:,.0f} BTU/h at 5 °F at a COP of {cop5:g}"
    else:
        return None
    return {"kw": kw, "rough": True,
            "source": f"a rough estimate from the certified rating: {how}. It assumes full output, and a variable-speed "
                      "unit often runs lower"}


def _utility_estimated(conn: sqlite3.Connection) -> dict | None:
    """Average heating kW regressed from utility daily kWh vs. thermostat heating hours, when stored."""
    kw = config.get_float(conn, "utility_hp_kw")
    if kw is None or not (0.3 <= kw <= 15.0):
        return None
    meta_raw = config.get_setting(conn, "utility_hp_kw_meta")
    n_days, r2 = None, None
    if meta_raw:
        try:
            meta = json.loads(meta_raw)
            n_days = meta.get("n_days")
            r2 = meta.get("r2")
        except ValueError:
            pass
    detail = f"over {n_days} days (R² = {r2:.2f})" if n_days and r2 is not None else "from utility daily kWh"
    return {
        "kw": kw,
        "rough": True,
        "source": f"estimated from whole-home utility daily kWh vs. heating runtime {detail}",
    }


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
    """kW while cooling: the power monitor's average over cooling, else capacity divided by SEER2 (rough)."""
    measured = _measured(conn, "cool")
    if measured:
        return measured
    btuh, seer2 = config.get_float(conn, "rated_cooling_btuh"), config.get_float(conn, "seer2")
    if not btuh or not seer2 or seer2 <= 0:
        return None
    units = max(1.0, config.get_float(conn, "units") or 1.0)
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
    return {"ok": True, "dollars": hours * per_hour, "hours": hours, "kwh": hours * draw["kw"], "rough": draw["rough"],
            "interval": None if not band else [band[0] * per_hour, band[1] * per_hour]}
