"""SQLite connection and schema (spec section 9). Timestamps are UTC Unix seconds."""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from hvac import config

SCHEMA_VERSION = 1

# Value columns shared by `weather` and `typical_year` (units: see plan Global Constraints).
WEATHER_COLUMNS = (
    "temp rh dew_point pressure wind gust wind_dir cloud precip snowfall snow_depth "
    "ghi direct diffuse dni sunshine_s wall_n wall_e wall_s wall_w sun_elevation sun_azimuth"
).split()
_WEATHER_SQL = ",\n    ".join(f"{c} REAL" for c in WEATHER_COLUMNS)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS raw_event (
    id INTEGER PRIMARY KEY,
    received_at INTEGER NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('live', 'record', 'import')),
    payload_json TEXT NOT NULL
);
-- created on every open, so databases made before these indexes (and every heat pump's) get them
CREATE INDEX IF NOT EXISTS idx_raw_event_received ON raw_event(received_at);
CREATE INDEX IF NOT EXISTS idx_raw_event_live_rec ON raw_event(received_at DESC, id DESC) WHERE source IN ('live', 'record');
CREATE INDEX IF NOT EXISTS idx_raw_event_device ON raw_event(id) WHERE source IN ('record', 'import');

-- websocket messages that are not thermostat updates: kept, but apart, so nothing counts them as news from it
CREATE TABLE IF NOT EXISTS unrecognized_message (
    received_at INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_unrec_rec ON unrecognized_message(received_at);

CREATE TABLE IF NOT EXISTS sample (
    ts INTEGER NOT NULL,
    indoor_temp REAL,
    indoor_rh REAL,
    mode INTEGER,
    heat_sp REAL,
    cool_sp REAL,
    equipment_status INTEGER,
    stage INTEGER,
    fan_running INTEGER,
    aux_power INTEGER,
    preset_id INTEGER,
    hold_active INTEGER,
    action_source TEXT,
    status_changed_ts INTEGER,
    raw_event_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_sample_ts ON sample(ts);

CREATE TABLE IF NOT EXISTS cycle (
    id INTEGER PRIMARY KEY,
    start_ts INTEGER NOT NULL,
    end_ts INTEGER,
    mode TEXT,
    stage INTEGER,
    aux INTEGER,
    indoor_start REAL,
    indoor_end REAL,
    setpoint REAL,
    off_before_s INTEGER,
    out_temp REAL,
    complete INTEGER,
    defrost_suspected INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_cycle_start ON cycle(start_ts);

CREATE TABLE IF NOT EXISTS weather (
    ts INTEGER NOT NULL,
    resolution TEXT NOT NULL CHECK (resolution IN ('15m', '1h')),
    source TEXT NOT NULL CHECK (source IN ('obs', 'archive', 'forecast', 'station')),
    @W@,
    fetched_at INTEGER,
    PRIMARY KEY (ts, resolution, source)
);

CREATE TABLE IF NOT EXISTS typical_year (
    ts INTEGER PRIMARY KEY,
    @W@,
    source_year INTEGER
);

CREATE TABLE IF NOT EXISTS day (
    date TEXT PRIMARY KEY,
    data_json TEXT,
    coverage_pct REAL,
    excluded_reason TEXT
);

CREATE TABLE IF NOT EXISTS model_fit (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    window_start INTEGER,
    window_end INTEGER,
    params_json TEXT,
    cov_json TEXT,
    metrics_json TEXT,
    grade TEXT,
    created_at INTEGER
);
CREATE INDEX IF NOT EXISTS idx_model_fit_kind_end ON model_fit(kind, window_end);

CREATE TABLE IF NOT EXISTS alert (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    ts INTEGER NOT NULL,
    message TEXT,
    sent INTEGER DEFAULT 0,
    muted INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS log_entry (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    category TEXT,
    title TEXT,
    details TEXT,
    auto INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS attachment (
    id INTEGER PRIMARY KEY,
    log_entry_id INTEGER NOT NULL REFERENCES log_entry(id) ON DELETE CASCADE,
    filename TEXT,
    path TEXT,
    content_type TEXT,
    size INTEGER,
    uploaded_at INTEGER
);

CREATE TABLE IF NOT EXISTS day_tag (
    date TEXT NOT NULL,
    tag TEXT NOT NULL,
    note TEXT,
    suggested INTEGER,
    accepted INTEGER,
    PRIMARY KEY (date, tag)
);

CREATE TABLE IF NOT EXISTS gap (
    id INTEGER PRIMARY KEY,
    start_ts INTEGER NOT NULL,
    end_ts INTEGER,
    cause TEXT
);

CREATE TABLE IF NOT EXISTS config_change (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    field TEXT,
    old TEXT,
    new TEXT
);

CREATE TABLE IF NOT EXISTS setting (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS room_sample (
    ts INTEGER NOT NULL,
    sensor_id TEXT,
    temp REAL,
    rh REAL
);

CREATE INDEX IF NOT EXISTS idx_room_sample ON room_sample(sensor_id, ts);

CREATE TABLE IF NOT EXISTS room_sensor (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    place TEXT NOT NULL,
    source TEXT NOT NULL,
    entity TEXT,
    humidity_entity TEXT,
    zone TEXT NOT NULL DEFAULT '',
    target_heat REAL NOT NULL DEFAULT 68,
    target_cool REAL NOT NULL DEFAULT 76,
    system INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS heat_system (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    entities TEXT NOT NULL DEFAULT '',
    device_mac TEXT NOT NULL DEFAULT '',
    power_entity TEXT NOT NULL DEFAULT '',
    units INTEGER NOT NULL DEFAULT 1,
    tons REAL,
    backup TEXT NOT NULL DEFAULT 'none'
);

CREATE TABLE IF NOT EXISTS bill (
    id INTEGER PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    kwh REAL,
    total REAL,
    energy_charges REAL,
    fixed_charges REAL,
    price_per_kwh REAL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    added_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS power (
    ts INTEGER NOT NULL,
    circuit TEXT,
    watts REAL
);

CREATE TABLE IF NOT EXISTS control_log (
    id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    source TEXT NOT NULL,
    mode TEXT,
    heat_sp REAL,
    cool_sp REAL,
    preset_id INTEGER,
    reason TEXT,
    dry_run INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_control_log_ts ON control_log(ts);
CREATE INDEX IF NOT EXISTS idx_power_circuit_ts ON power(circuit, ts);
CREATE INDEX IF NOT EXISTS idx_gap_start ON gap(start_ts);
CREATE INDEX IF NOT EXISTS idx_gap_open ON gap(cause, start_ts) WHERE end_ts IS NULL;
CREATE INDEX IF NOT EXISTS idx_model_fit_kind_id ON model_fit(kind, id);
CREATE INDEX IF NOT EXISTS idx_weather_src_res_ts ON weather(source, resolution, ts);
CREATE INDEX IF NOT EXISTS idx_weather_src_ts ON weather(source, ts);
CREATE INDEX IF NOT EXISTS idx_alert_kind_ts ON alert(kind, ts);
CREATE INDEX IF NOT EXISTS idx_alert_ts_id ON alert(ts DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_config_change_ts ON config_change(ts);
CREATE INDEX IF NOT EXISTS idx_attachment_entry ON attachment(log_entry_id);
CREATE INDEX IF NOT EXISTS idx_sample_raw ON sample(raw_event_id);
""".replace("@W@", _WEATHER_SQL)


_ADDED_SENSOR_COLUMNS = (("zone", "TEXT NOT NULL DEFAULT ''"), ("target_heat", "REAL NOT NULL DEFAULT 68"),
                         ("target_cool", "REAL NOT NULL DEFAULT 76"),
                         ("system", "INTEGER NOT NULL DEFAULT 1"))


def migrate(conn: sqlite3.Connection) -> None:
    """Create all tables and indexes if missing, and enable WAL mode. Idempotent."""
    if conn.in_transaction:
        conn.commit()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_raw_event_src_rec_id'"
        ).fetchone() is not None:
            conn.execute("DROP INDEX idx_raw_event_src_rec_id")
        for statement in _split(_SCHEMA):
            conn.execute(statement)
        have = {r[1] for r in conn.execute("PRAGMA table_info(room_sensor)")}
        for column, definition in _ADDED_SENSOR_COLUMNS:
            if column not in have:   # a table made before this column existed
                conn.execute(f"ALTER TABLE room_sensor ADD COLUMN {column} {definition}")
        w_row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'weather'").fetchone()
        if w_row is not None and "'station'" not in (w_row[0] or ""):
            cols = ", ".join(["ts", "resolution", "source", *WEATHER_COLUMNS, "fetched_at"])
            conn.execute(
                f"CREATE TABLE weather_new ("
                f"ts INTEGER NOT NULL, "
                f"resolution TEXT NOT NULL CHECK (resolution IN ('15m', '1h')), "
                f"source TEXT NOT NULL CHECK (source IN ('obs', 'archive', 'forecast', 'station')), "
                f"{_WEATHER_SQL}, fetched_at INTEGER, PRIMARY KEY (ts, resolution, source))"
            )
            conn.execute(f"INSERT INTO weather_new({cols}) SELECT {cols} FROM weather")
            conn.execute("DROP TABLE weather")
            conn.execute("ALTER TABLE weather_new RENAME TO weather")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_weather_src_res_ts ON weather(source, resolution, ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_weather_src_ts ON weather(source, ts)")
        if conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
            conn.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
        # One-time migration (C1): clear wind/gust/wind_dir from existing station rows so Open-Meteo
        # supplies wind consistently across fits, TMY, and forecasts. Rows are never deleted.
        cleared = conn.execute("SELECT value FROM setting WHERE key = 'station_wind_cleared'").fetchone()
        if cleared is None or cleared[0] != "1":
            conn.execute(
                "UPDATE weather SET wind = NULL, gust = NULL, wind_dir = NULL WHERE source = 'station'"
            )
            conn.execute(
                "INSERT INTO setting(key, value) VALUES ('station_wind_cleared', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = '1'"
            )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _split(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip()]


_MIGRATED_LOCK = threading.Lock()
_MIGRATED_PATHS: set[tuple[str, int, int, int, int, int]] = set()


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open the database (WAL via migrate, foreign keys on, Row factory) and migrate it."""
    if path is None:
        path = config.data_dir() / "hvac.sqlite3"
    is_mem = str(path) == ":memory:"
    resolved = ":memory:" if is_mem else str(Path(path).resolve())
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-4000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA journal_size_limit=67108864")
    conn.execute("PRAGMA foreign_keys=ON")
    if is_mem:
        migrate(conn)
    else:
        with _MIGRATED_LOCK:
            st = os.stat(resolved)
            schema_ver = int(conn.execute("PRAGMA schema_version").fetchone()[0])
            key = (resolved, SCHEMA_VERSION, st.st_dev, st.st_ino, st.st_ctime_ns, schema_ver)
            if key not in _MIGRATED_PATHS or st.st_size < 4096:
                migrate(conn)
                st2 = os.stat(resolved)
                schema_ver2 = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                _MIGRATED_PATHS.add((resolved, SCHEMA_VERSION, st2.st_dev, st2.st_ino, st2.st_ctime_ns, schema_ver2))
    return conn
