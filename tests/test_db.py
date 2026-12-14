from hvac import db

EXPECTED_TABLES = {
    "raw_event", "sample", "cycle", "weather", "typical_year", "day", "model_fit",
    "alert", "log_entry", "attachment", "day_tag", "gap", "config_change", "setting",
    "room_sample", "power", "schema_version",
}


def _tables(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(conn, table):
    return [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]


def test_migrate_creates_all_tables(tmp_path):
    conn = db.connect(tmp_path / "x.sqlite3")
    assert EXPECTED_TABLES <= _tables(conn)


def test_migrate_idempotent(tmp_path):
    conn = db.connect(tmp_path / "x.sqlite3")
    db.migrate(conn)
    db.migrate(conn)
    rows = conn.execute("SELECT version FROM schema_version").fetchall()
    assert [r["version"] for r in rows] == [1]


def test_wal_mode(tmp_path):
    conn = db.connect(tmp_path / "x.sqlite3")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_connect_default_path_uses_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path / "d"))
    conn = db.connect()
    assert (tmp_path / "d" / "hvac.sqlite3").exists()
    conn.close()


def test_column_layouts(conn):
    assert _columns(conn, "sample") == [
        "ts", "indoor_temp", "indoor_rh", "mode", "heat_sp", "cool_sp", "equipment_status",
        "stage", "fan_running", "aux_power", "preset_id", "hold_active", "action_source",
        "status_changed_ts", "raw_event_id",
    ]
    weather = _columns(conn, "weather")
    assert weather[:2] == ["ts", "resolution"] and weather[-1] == "fetched_at"
    for col in ("wall_n", "wall_w", "sun_elevation", "sun_azimuth", "sunshine_s", "snow_depth"):
        assert col in weather
    ty = _columns(conn, "typical_year")
    assert ty[0] == "ts" and ty[-1] == "source_year" and "ghi" in ty
    assert "defrost_suspected" in _columns(conn, "cycle")


def test_checks_and_cascade(conn):
    import sqlite3

    import pytest

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (1,'bogus','{}')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO weather(ts, resolution, source) VALUES (1,'5m','obs')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO weather(ts, resolution, source) VALUES (1,'1h','bogus')")
    conn.execute("INSERT INTO log_entry(date, category, title) VALUES ('2026-01-01','x','t')")
    conn.execute(
        "INSERT INTO attachment(log_entry_id, filename, path, content_type, size, uploaded_at)"
        " VALUES (1,'a','p','text/plain',1,1)"
    )
    conn.execute("DELETE FROM log_entry WHERE id = 1")
    assert conn.execute("SELECT COUNT(*) FROM attachment").fetchone()[0] == 0
