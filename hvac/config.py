"""Paths and settings (stored in the `setting` table, with defaults)."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path


def _user_data_dir() -> Path:
    """This user's own data folder for the app (what platformdirs would pick)."""
    try:
        import platformdirs

        return Path(platformdirs.user_data_dir("hvac-insight", appauthor=False))
    except ImportError:
        pass
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "hvac-insight"


def default_data_dir(module_file: str | Path = __file__) -> Path:
    """<project folder>/data for a checkout. An installed package (in site-packages, which a reinstall may wipe) uses a
    per-user folder instead, unless an earlier install already recorded data beside the package."""
    root = Path(module_file).resolve().parent.parent
    if root.name not in ("site-packages", "dist-packages") or (root / "data" / "hvac.sqlite3").exists():
        return root / "data"
    return _user_data_dir()


DEFAULT_DATA_DIR = str(default_data_dir())

DEFAULTS: dict[str, str] = {
    "tz": "America/New_York",
    "lat": "",
    "lon": "",
    "elevation_m": "",
    "floor_area_sqft": "",
    "housing_type": "site_built",       # site_built | manufactured_hud
    "duct_efficiency": "0.85",          # assumed duct delivery efficiency for RC BTU/h anchoring (0.50-1.00)
    "location_name": "",
    "nws_station": "",
    "nws_station_name": "",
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
    "compressor_staging": "",
    "ntfy_server": "https://ntfy.sh",
    "ntfy_topic": "",
    "digest_hour": "7",
    "dashboard_url": "http://localhost:8765",
    "web_host": "127.0.0.1",  # this PC only; the dashboard has no login. Docker sets HVAC_WEB_HOST.
    "web_port": "8765",
    "web_allowed_hosts": "",            # further host names the dashboard answers to (comma separated)
    "alerts_muted": "",
    "indoor_freeze_f": "52",            # safety alert if indoor temp stays at or below this (°F)
    "indoor_overheat_f": "88",          # safety alert if indoor temp stays at or above this (°F)
    "filter_interval_run_hours": "350", # runtime hours between filter-change reminders
    "filter_interval_days": "90",       # max calendar days between filter-change reminders
    "heartbeat_url": "",                # optional dead-man's switch URL pinged when healthy
    "sensor_token": "",                 # optional bearer token for stateless /api/sensors/reading pushes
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
    # thermostat control & physics-driven Thermal Autopilot
    "control_enabled": "1",             # "1" allows manual/autopilot commands when signed into SmartHVAC
    "autopilot_mode": "dry_run",        # off | dry_run | live
    "autopilot_home_heat": "68",        # daytime comfort heating target (°F)
    "autopilot_sleep_heat": "66",       # overnight heating target (°F; skipped during cold snaps)
    "autopilot_home_cool": "73",        # daytime comfort cooling target (°F)
    "autopilot_sleep_cool": "72",       # overnight cooling target (°F)
    "autopilot_sleep_start": "22",      # local hour sleep schedule begins (0-23)
    "autopilot_sleep_end": "6",         # local hour home schedule resumes (0-23)
    "autopilot_override_hours": "3",    # hours to yield after any manual thermostat change
    "autopilot_max_boost_f": "2",       # max afternoon pre-heat boost before a freeze (°F)
    "autopilot_override_until": "",     # epoch seconds until which Autopilot yields to manual override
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
