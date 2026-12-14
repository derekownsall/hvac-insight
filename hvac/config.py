"""Paths and settings (stored in the `setting` table, with defaults)."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DEFAULT_DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")   # <project folder>/data

DEFAULTS: dict[str, str] = {
    "tz": "America/New_York",
    "lat": "",
    "lon": "",
    "location_name": "",
    "house_front_bearing": "",
    "rated_btuh_47": "",
    "rated_btuh_17": "",
    "rated_btuh_5": "",
    # the rest of the heat pump's certified ratings (the "Your heat pump" page fills them from ENERGY STAR)
    "rated_cooling_btuh": "",
    "seer2": "",
    "eer2": "",
    "hspf2": "",
    "cop_5f": "",
    "ahri_ref": "",
    "outdoor_model": "",
    "indoor_model": "",
    "heat_pump_name": "",
    "refrigerant": "",
    "specs_source": "",
    "ntfy_server": "https://ntfy.sh",
    "ntfy_topic": "",
    "dashboard_url": "http://localhost:8765",
    "web_host": "127.0.0.1",  # this PC only; the dashboard has no login. Docker sets HVAC_WEB_HOST.
    "web_port": "8765",
    "web_allowed_hosts": "",            # further host names the dashboard answers to (comma separated)
    "alerts_muted": "",
    "device_mac": "",
    # connections (hvac.sources); tokens are files in the data folder, never settings
    "thermostat_source": "smarthvac",   # smarthvac | home_assistant | csv
    "power_source": "none",             # none | home_assistant | shelly
    "ha_url": "",
    "ha_climate_entity": "",
    "ha_power_heat_pump": "",
    "ha_power_air_handler": "",
    "ha_power_whole_home": "",
    "shelly_host": "",
    "shelly_heat_pump_channel": "",
    "shelly_air_handler_channel": "",
    "electricity_price": "",            # $/kWh typed by hand; confirmed bills override it
}


def data_dir() -> Path:
    """Data folder (env HVAC_DATA, else the default); created if missing."""
    path = Path(os.environ.get("HVAC_DATA") or DEFAULT_DATA_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_setting(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
    if row is not None:
        return row[0]
    return DEFAULTS.get(key, "")


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO setting(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()


def get_float(conn: sqlite3.Connection, key: str) -> float | None:
    raw = get_setting(conn, key).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None
