"""What a kWh costs, from the owner's confirmed electric bills, else the price typed in Settings."""
from __future__ import annotations

import sqlite3
from datetime import date

from hvac import config


def price_with_source(conn: sqlite3.Connection, day: date) -> tuple[float | None, str | None, tuple[str, str] | None]:
    """(dollars per kWh, where from, the bill's period): "bill" (a confirmed bill covering ``day``), "latest_bill",
    "setting" (the ``electricity_price`` setting, no period) or (None, None, None)."""
    iso = day.isoformat()
    columns = "SELECT price_per_kwh, start_date, end_date FROM bill WHERE confirmed = 1 AND price_per_kwh IS NOT NULL "
    kind, row = "bill", conn.execute(columns + "AND start_date <= ? AND end_date >= ? ORDER BY end_date DESC LIMIT 1",
                                     (iso, iso)).fetchone()
    if row is None:
        kind, row = "latest_bill", conn.execute(columns + "ORDER BY end_date DESC LIMIT 1").fetchone()
    if row is not None:
        return float(row[0]), kind, (row[1], row[2])
    typed = config.get_float(conn, "electricity_price")
    return (None, None, None) if typed is None else (typed, "setting", None)


def price_per_kwh(conn: sqlite3.Connection, day: date) -> float | None:
    """Dollars per kWh on ``day``: the confirmed bill covering it, else the latest confirmed bill, else the
    ``electricity_price`` setting, else None."""
    return price_with_source(conn, day)[0]
