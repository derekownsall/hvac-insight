"""Regression test suite covering Waves 1-3 audit fixes across web APIs, security,
multi-system sync, imports, Thermal Autopilot physics/MPC, scorecard ratings, and math guards.
"""
from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from hvac import alerts, backup, config, db, runner, systems
from hvac.analysis import autopilot, changepoint, humidity, ratings, rc_model, stats
from hvac.sources import csv_import, home_assistant, rooms, shelly, smarthub
from hvac.weather import fetcher as wx_fetcher
from hvac.weather import psychro
from hvac.web import api_core
from hvac.web.app import create_app

NOW_DT = datetime(2027, 1, 20, 18, 0, tzinfo=timezone.utc)
NOW_S = int(NOW_DT.timestamp())


def _make_client(db_path, *, collector=None, http=None, demo: bool = False, now_dt: datetime = NOW_DT) -> TestClient:
    ctx = runner.AppContext(
        conn_factory=lambda: db.connect(db_path),
        http=http,
        collector=collector,
        stop=asyncio.Event(),
    )
    app = create_app(ctx, now=lambda: now_dt)
    app.state.demo = demo
    return TestClient(app, raise_server_exceptions=False)


def _seed_autopilot_device(
    conn: sqlite3.Connection,
    *,
    now_ts: int,
    mode: int = 1,
    heat_sp: float = 68.0,
    cool_sp: float = 73.0,
    indoor: float = 68.0,
    rh: float = 48.0,
    action_source: str = "iOS",
    sample_age_s: int = 30,
) -> None:
    rec = {
        "macAddress": "AA11BB22CC33",
        "userId": "u123",
        "ownerId": "owner999",
        "fwVersion": "1.0.1,1.0.1",
        "deviceTypeVersion": "MST04",
        "deviceType": "THERMOSTAT-ECO",
        "connectionSource": 1,
        "presets": json.dumps([
            {"id": 1, "title": "Home", "heatSetPoint": "68.0", "coolSetPoint": "73.0"},
            {"id": 2, "title": "Away", "heatSetPoint": "62.0", "coolSetPoint": "80.0"},
            {"id": 3, "title": "Sleep", "heatSetPoint": "66.0", "coolSetPoint": "72.0"},
        ]),
    }
    live = {
        "message_type": "StateUpdate",
        "mac_address": "AA11BB22CC33",
        "action": {
            "mode": mode,
            "fan": 2,
            "active_preset_id": 0,
            "action_source": action_source,
            "custom_fan_duration": 0,
            "fan_timer_duration": 15,
            "hold_settings_active": 0,
            "hold_time_hours": 2,
            "equipment_status": 0,
            "manual_settings": {
                "heat_set_point": f"{heat_sp:.1f}",
                "cool_set_point": f"{cool_sp:.1f}",
                "auto_heat_set_point": f"{heat_sp:.1f}",
                "auto_cool_set_point": f"{cool_sp:.1f}",
            },
        },
    }
    with conn:
        conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)",
            (now_ts - 60, "record", json.dumps(rec)),
        )
        conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)",
            (now_ts - sample_age_s, "live", json.dumps(live)),
        )
        conn.execute(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, heat_sp, cool_sp, mode, preset_id, equipment_status, action_source) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (now_ts - sample_age_s, indoor, rh, heat_sp, cool_sp, mode, 0, 0, action_source),
        )


def _seed_rc_heat_fit(
    conn: sqlite3.Connection,
    now_ts: int,
    *,
    structure: str = "2R2C_wind",
    k_ua: float = 0.08,
    k_inf: float = 0.002,
    a_s: float = 0.004,
    tau_h: float = 8.5,
    q0: float = 4.2,
    q1: float = 0.06,
) -> None:
    base = rc_model.default_params("heat")
    params = {name: float(base[i]) for i, name in enumerate(rc_model.PARAM_NAMES)}
    params.update({
        "k_ua": k_ua,
        "k_inf": k_inf,
        "r_m": 2.8,
        "k_m": 0.14,
        "a_s": a_s,
        "q0": q0,
        "q1": q1,
        "c_off": 0.0,
        "tau_h": tau_h,
    })
    metrics = {
        "ok": True,
        "n": 2400,
        "refusal": None,
        "details": {"structure": structure, "log_qproc": -5.0},
    }
    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("rc_heat", now_ts - 14 * 86400, now_ts, json.dumps(params), "{}", json.dumps(metrics), "B", now_ts - 60),
        )


# ---- 1. /api/weather/refresh --------------------------------------------------------------------------
def test_weather_refresh_demo_and_live_weatherjobs(tmp_path, monkeypatch):
    db_path = tmp_path / "hvac.sqlite3"
    db.connect(db_path).close()

    # Demo mode returns clean JSON without calling WeatherJobs
    demo_client = _make_client(db_path, demo=True)
    r_demo = demo_client.post("/api/weather/refresh")
    assert r_demo.status_code == 200
    body_demo = r_demo.json()
    assert body_demo["ok"] is False
    assert "demo" in body_demo["message"].lower()

    # Non-demo mode instantiates WeatherJobs cleanly (no ImportError) and runs guarded fetches
    called = []

    async def fake_recent(self):
        called.append("recent")

    async def fake_station(self):
        called.append("station")

    monkeypatch.setattr(wx_fetcher.WeatherJobs, "refresh_recent", fake_recent)
    monkeypatch.setattr(wx_fetcher.WeatherJobs, "refresh_station", fake_station)

    live_client = _make_client(db_path, http=object(), demo=False)
    r_live = live_client.post("/api/weather/refresh")
    assert r_live.status_code == 200
    body_live = r_live.json()
    assert body_live["ok"] is True
    assert called == ["recent", "station"]

    # Second immediate call hits the 60s cooldown cleanly
    r_cool = live_client.post("/api/weather/refresh")
    assert r_cool.status_code == 200
    assert r_cool.json()["ok"] is False


# ---- 2. /api/alerts/check with non-None collector having empty status dict ----------------------------
def test_alerts_check_with_empty_collector_status_dict(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    db.connect(db_path).close()
    collector = SimpleNamespace(status={})
    client = _make_client(db_path, collector=collector, http=None, demo=False)
    r = client.post("/api/alerts/check")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert isinstance(body["announced"], int)


# ---- 3. /healthz --------------------------------------------------------------------------------------
def test_healthz_endpoint(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    db.connect(db_path).close()
    client = _make_client(db_path)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"ok": True}


# ---- 4. /api/events?once=1 (live SSE + demo 204) ------------------------------------------------------
def test_events_sse_live_and_demo_204(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    conn = db.connect(db_path)
    _seed_autopilot_device(conn, now_ts=NOW_S, mode=1, heat_sp=68.0, cool_sp=73.0, indoor=68.0)
    conn.close()

    live_client = _make_client(db_path, demo=False)
    r_live = live_client.get("/api/events?once=1")
    assert r_live.status_code == 200
    assert "text/event-stream" in r_live.headers["content-type"]
    data_lines = [ln for ln in r_live.text.splitlines() if ln.startswith("data: ")]
    assert len(data_lines) >= 1
    payload = json.loads(data_lines[0].removeprefix("data: "))
    assert payload["sample"]["indoor_temp"] == 68.0

    demo_client = _make_client(db_path, demo=True)
    r_demo = demo_client.get("/api/events?once=1")
    assert r_demo.status_code == 204


# ---- 5. alerts.indoor_extreme() single deduplicated sample held >= 10 min -----------------------------
def test_indoor_extreme_deduplicated_sample_and_offline_stale_guards(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    # Single deduplicated sample 15 min ago at 49 F (<= default 52 F freeze threshold),
    # while a fresh heartbeat raw_event arrived 2 min ago so telemetry is online & fresh.
    with conn:
        conn.execute(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status) VALUES (?,?,?,?,?,?,?)",
            (NOW_S - 15 * 60, 49.0, 45.0, 1, 68.0, 73.0, 1),
        )
        conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)",
            (NOW_S - 120, "record", json.dumps({"heartbeat": True})),
        )

    ctx_online = alerts.build_context(conn, NOW_DT, {"last_event_ts": NOW_S - 120})
    fired = alerts.indoor_extreme(ctx_online)
    assert len(fired) == 1
    assert fired[0].kind == "indoor_extreme"
    assert fired[0].priority == 5

    # Stays quiet when offline gap is open
    with conn:
        conn.execute(
            "INSERT INTO gap(start_ts, end_ts, cause) VALUES (?, NULL, 'thermostat offline')",
            (NOW_S - 600,),
        )
    ctx_offline = alerts.build_context(conn, NOW_DT, {"last_event_ts": NOW_S - 120})
    assert alerts.indoor_extreme(ctx_offline) == []

    # Remove offline gap, make telemetry stale (> 30 min since last heard) -> stays quiet
    with conn:
        conn.execute("DELETE FROM gap")
        conn.execute("UPDATE raw_event SET received_at = ?", (NOW_S - 45 * 60,))
    ctx_stale = alerts.build_context(conn, NOW_DT, {"last_event_ts": NOW_S - 45 * 60})
    assert alerts.indoor_extreme(ctx_stale) == []
    conn.close()


# ---- 6. POST /api/control/set strict 422 validation ---------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "heat", "heat_sp": "NaN"},
        {"mode": "heat", "heat_sp": "Infinity"},
        {"mode": "heat", "heat_sp": "-Infinity"},
        {"mode": "heat", "heat_sp": True},
        {"mode": "cool", "cool_sp": False},
        {"mode": "heat", "heat_sp": 40.0},      # below 55 F: must 422, never silently clamp to 55 F
        {"mode": "cool", "cool_sp": 50.0},      # below 62 F: must 422, never silently clamp to 62 F
        {"preset_id": -1},
        {"preset_id": 1000},
        {"preset_id": "bad"},
        {"preset_id": True},
        {"preset_id": 1.5},
        {"mode": "auto", "heat_sp": 72.0, "cool_sp": 73.0},
    ],
)
def test_control_set_rejects_invalid_values_with_422(tmp_path, payload):
    db_path = tmp_path / "hvac.sqlite3"
    conn = db.connect(db_path)
    config.set_setting(conn, "control_enabled", "1")
    _seed_autopilot_device(conn, now_ts=NOW_S, mode=1, heat_sp=68.0, cool_sp=73.0)
    conn.close()

    client = _make_client(db_path, demo=False)
    r = client.post("/api/control/set", json=payload)
    assert r.status_code == 422, f"Expected 422 for {payload!r}, got {r.status_code}: {r.text}"

    check_conn = db.connect(db_path)
    assert check_conn.execute("SELECT COUNT(*) FROM control_log").fetchone()[0] == 0
    check_conn.close()


# ---- 7. POST /api/control/autopilot strict 422 validation ---------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"home_heat": True},
        {"home_cool": False},
        {"sleep_start": True},
        {"clear_override": "yes"},
        {"home_heat": "NaN"},
        {"home_cool": "inf"},
        {"home_heat": 72.0, "home_cool": 73.0},   # home_cool < home_heat + 2
        {"sleep_heat": 71.0, "sleep_cool": 72.0}, # sleep_cool < sleep_heat + 2
    ],
)
def test_control_autopilot_rejects_invalid_values_with_422(tmp_path, payload):
    db_path = tmp_path / "hvac.sqlite3"
    db.connect(db_path).close()
    client = _make_client(db_path, demo=False)
    r = client.post("/api/control/autopilot", json=payload)
    assert r.status_code == 422, f"Expected 422 for {payload!r}, got {r.status_code}: {r.text}"


# ---- 8. Settings heartbeat_url masking & backup share-safe scrub + verify_zip -------------------------
def test_settings_masks_heartbeat_url_and_backup_scrubs_and_verifies(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    secret_hb = "https://hc-ping.example.com/ultra-secret-heartbeat-987654"
    secret_uid = "user-secret-id-445566"

    conn = db.connect(db_path)
    config.set_setting(conn, "heartbeat_url", secret_hb)
    with conn:
        conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)",
            (NOW_S - 60, "record", json.dumps({"user_id": secret_uid, "macAddress": "AA11BB22CC33"})),
        )
    conn.close()

    client = _make_client(db_path, demo=False)
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert body["heartbeat_url_set"] is True
    assert body["settings"]["heartbeat_url"] == ""
    assert secret_hb not in r.text

    zip_path = tmp_path / "share-safe.zip"
    backup.write_backup(tmp_path, zip_path, full=False)
    assert backup.verify_zip(zip_path) is True

    # Inspect backed-up DB inside archive: heartbeat_url and user_id must be scrubbed
    extracted_db = tmp_path / "inspected.sqlite3"
    with zipfile.ZipFile(zip_path) as z:
        extracted_db.write_bytes(z.read("hvac.sqlite3"))
    c_chk = sqlite3.connect(extracted_db)
    try:
        hb_row = c_chk.execute("SELECT value FROM setting WHERE key = 'heartbeat_url'").fetchone()
        assert hb_row is None
        raw_payload = c_chk.execute("SELECT payload_json FROM raw_event LIMIT 1").fetchone()[0]
        assert secret_uid not in raw_payload
        assert json.loads(raw_payload)["user_id"] == backup.REMOVED
    finally:
        c_chk.close()

    # Tampering with archived database bytes must fail verify_zip()
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.orig_filename)
            if info.orig_filename == "hvac.sqlite3":
                data = data[:-1] + bytes([data[-1] ^ 0xFF])
            zout.writestr(info, data)
    assert backup.verify_zip(tampered) is False


# ---- 9. SSRF checks for Shelly, Home Assistant, and settings URL validation ---------------------------
@pytest.mark.parametrize("bad_host", ["[fe80::1]:80", "[fd00:ec2::254]:80", "[::ffff:169.254.169.254]:80"])
def test_ssrf_shelly_clean_host_blocks_link_local_and_metadata(bad_host):
    with pytest.raises(ValueError):
        shelly.clean_host(bad_host)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://[::ffff:169.254.169.254]/",
        "http://[fe80::1]:8123/",
        "http://[fd00:ec2::254]/",
    ],
)
def test_ssrf_home_assistant_clean_url_blocks_link_local_and_metadata(bad_url):
    with pytest.raises(ValueError):
        home_assistant.clean_url(bad_url)


def test_ssrf_settings_heartbeat_url_blocks_metadata_ipv6():
    with pytest.raises(HTTPException) as exc:
        api_core.validate_setting("heartbeat_url", "https://[fd00:ec2::254]/ping")
    assert exc.value.status_code == 422


# ---- 10. Multi-system GET /api/health with system=2 cookie --------------------------------------------
def test_multisystem_health_uses_system_2_cookie(tmp_path):
    main_path = tmp_path / "hvac.sqlite3"
    main = db.connect(main_path)
    systems.add(main, "Upstairs", "csv")
    with main:
        for i in range(5):
            main.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, ?)", (NOW_S - 600 + i * 60, 68.0))
    sys2 = systems.open_system(main, 2)
    with sys2:
        for i in range(12):
            sys2.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, ?)", (NOW_S - 1200 + i * 60, 70.0))
    sys2.close()
    main.close()

    client = _make_client(main_path)
    r1 = client.get("/api/health")
    assert r1.status_code == 200
    assert r1.json()["samples"]["count"] == 5

    client.cookies.set("system", "2")
    r2 = client.get("/api/health")
    assert r2.status_code == 200
    assert r2.json()["samples"]["count"] == 12


# ---- 11. systems.sync() preserves attachments on colliding log_entry IDs + shared settings ------------
def test_systems_sync_preserves_colliding_log_attachments_and_setting_deletions(tmp_path):
    main = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(main, "tz", "UTC")
    config.set_setting(main, "floor_area_sqft", "2100")
    sys2_info = systems.add(main, "Upstairs", "csv")

    other = systems.open_system(main, 2)
    # Create an auto=1 log_entry at id=1 in system-2 with an attachment
    with other:
        other.execute(
            "INSERT INTO log_entry(id, date, category, title, details, auto) VALUES (1, '2027-01-10', 'config', 'Auto note', '', 1)"
        )
        other.execute(
            "INSERT INTO attachment(log_entry_id, filename, path, content_type, size, uploaded_at) "
            "VALUES (1, 'note.txt', 'attachments/1/note.txt', 'text/plain', 12, ?)",
            (NOW_S - 1000,),
        )

    # Create a colliding auto=0 log_entry at id=1 in main
    with main:
        main.execute(
            "INSERT INTO log_entry(id, date, category, title, details, auto) VALUES (1, '2027-01-12', 'filter_change', 'Home filter', '', 0)"
        )

    # Sync must NOT raise IntegrityError, must keep Home filter at id=1, renumber Auto note, and re-point attachment
    systems.sync(main, other, sys2_info)
    assert other.execute("PRAGMA foreign_key_check").fetchall() == []
    home_row = other.execute("SELECT id, title, auto FROM log_entry WHERE id = 1").fetchone()
    assert home_row["title"] == "Home filter" and home_row["auto"] == 0
    auto_row = other.execute("SELECT id, title FROM log_entry WHERE auto = 1").fetchone()
    assert auto_row is not None and auto_row["id"] != 1
    att_row = other.execute("SELECT log_entry_id, filename FROM attachment").fetchone()
    assert att_row["log_entry_id"] == auto_row["id"] and att_row["filename"] == "note.txt"
    assert config.get_setting(other, "floor_area_sqft") == "2100"

    # Deleting a shared setting in main must propagate to other on sync
    with main:
        main.execute("DELETE FROM setting WHERE key = 'floor_area_sqft'")
    systems.sync(main, other, sys2_info)
    assert other.execute("SELECT value FROM setting WHERE key = 'floor_area_sqft'").fetchone() is None

    other.close()
    main.close()


# ---- 12. csv_import._restore_live() skips heartbeat and offline records -------------------------------
def test_csv_import_restore_live_skips_heartbeat_and_offline_records(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "device_mac", "AA11BB22CC33")
    t_removed = NOW_S - 1000
    t_hb = NOW_S - 900
    t_offline = NOW_S - 800
    t_online = NOW_S - 700

    offline_rec = {
        "macAddress": "AA11BB22CC33",
        "deviceStatus": 0,
        "latEnv": {"temp": "40.0", "humidity": "50"},
        "preferences": {"mode": 1, "equipmentStatus": 1, "manualSettings": {"heatSetPoint": "68.0"}},
    }
    online_rec = {
        "macAddress": "AA11BB22CC33",
        "deviceStatus": 1,
        "latEnv": {"temp": "69.0", "humidity": "46"},
        "preferences": {"mode": 1, "equipmentStatus": 0, "manualSettings": {"heatSetPoint": "68.0", "coolSetPoint": "73.0"}},
    }
    with conn:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (t_hb, "record", json.dumps({"heartbeat": True})))
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (t_offline, "record", json.dumps(offline_rec)))
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (t_online, "record", json.dumps(online_rec)))

    # Calling _restore_live across timestamps right before each record: heartbeat & offline are skipped, online is restored
    csv_import._restore_live(conn, [t_removed, t_hb + 1, t_offline + 1])
    rows = conn.execute("SELECT ts, indoor_temp FROM sample ORDER BY ts").fetchall()
    assert [(r["ts"], r["indoor_temp"]) for r in rows] == [(t_online, 69.0)]
    conn.close()


# ---- 13. smarthub.parse_hourly_csv() separate Date + integer Hour (1..24) -----------------------------
def test_smarthub_parse_hourly_csv_date_and_1_to_24_hour():
    lines = ["Date,Hour,Usage (kWh)"]
    for h in range(1, 25):
        lines.append(f"2026-01-15,{h},{1.0 + h * 0.1:.2f}")
    df = smarthub.parse_hourly_csv("\n".join(lines), tz="America/New_York", now=pd.Timestamp("2026-02-01", tz="UTC"))
    assert len(df) == 24
    # Hour 1 -> 00:00 EST (05:00 UTC), Hour 24 -> 23:00 EST (next day 04:00 UTC)
    assert df.index[0] == pd.Timestamp("2026-01-15 05:00:00", tz="UTC")
    assert df.index[-1] == pd.Timestamp("2026-01-16 04:00:00", tz="UTC")
    assert abs(float(df["kwh"].iloc[0]) - 1.1) < 1e-6
    assert abs(float(df["kwh"].iloc[-1]) - 3.4) < 1e-6


# ---- 14. autopilot.py physics, units=2 COP scaling, dry-bulb low_18, 2R2C MPC, ap_echo ----------------
def test_autopilot_rcfit_wind_solar_and_units2_cop_scaling(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "rated_btuh_47", "24000")
    config.set_setting(conn, "rated_btuh_17", "19000")
    config.set_setting(conn, "rated_btuh_5", "18000")
    config.set_setting(conn, "hspf2", "9.5")
    config.set_setting(conn, "cop_5f", "1.9")
    config.set_setting(conn, "compressor_staging", "Variable speed")

    config.set_setting(conn, "units", "1")
    cop_u1 = autopilot._heating_cop_at(conn, 35.0)
    config.set_setting(conn, "units", "2")
    cop_u2 = autopilot._heating_cop_at(conn, 35.0)
    # COP is intensive (invariant to twinned units=2, never erroneously halved)
    assert cop_u1 > 2.5
    assert math.isclose(cop_u1, cop_u2, rel_tol=1e-6)

    # RCFit.params wind reading via _wind_slope_and_ref
    _seed_rc_heat_fit(conn, NOW_S, structure="2R2C_wind", k_ua=0.08, k_inf=0.004, a_s=0.005)
    rc_usable = rc_model.usable_fit(rc_model.AnalysisResult(
        kind="rc_heat", ok=True, n=2400, grade="B",
        values={"k_ua": 0.08, "k_inf": 0.004, "r_m": 2.8, "k_m": 0.14, "a_s": 0.005, "q0": 4.2, "q1": 0.06, "tau_h": 8.5},
        details={"structure": "2R2C_wind", "log_qproc": -5.0},
    ), "heat")
    assert rc_usable is not None
    slope, wref = autopilot._wind_slope_and_ref(None, rc_usable, is_hud=False)
    expected_slope = 0.004 / (0.08 + 0.004 * 8.0)
    assert math.isclose(slope, expected_slope, rel_tol=1e-6)
    assert wref == 8.0

    # RCFit.params south-wall solar aperture a_s triggers solar_coast even with GHI < 350 W/m2
    local_morning = datetime(2027, 1, 20, 15, 0, tzinfo=timezone.utc)  # 10:00 AM America/New_York
    t_m = int(local_morning.timestamp())
    config.set_setting(conn, "tz", "America/New_York")
    _seed_autopilot_device(conn, now_ts=t_m, mode=1, heat_sp=68.0, cool_sp=73.0, indoor=68.0)
    with conn:
        conn.execute("DELETE FROM model_fit WHERE kind = 'rc_heat'")
        _seed_rc_heat_fit(conn, t_m, structure="2R2C_wind", k_ua=0.08, k_inf=0.002, a_s=0.005)
        conn.execute(
            "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh, wall_s) VALUES (?,?,?,?,?,?,?,?)",
            (t_m - 300, "station", "15m", 52.0, 200.0, 5.0, 45.0, 120.0),
        )
        # Only 3 forecast hours (< 6) so rule Layer 3 runs directly without MPC
        for h_off in (1, 2, 3):
            conn.execute(
                "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh, wall_s) VALUES (?,?,?,?,?,?,?,?)",
                (t_m + h_off * 3600, "forecast", "1h", 57.0, 280.0, 5.0, 45.0, 220.0),
            )
    d_sol = autopilot.decide(conn, local_morning)
    assert d_sol.strategy == "solar_coast"
    assert d_sol.target_heat_sp == 67.0
    conn.close()


def test_autopilot_preheat_uses_dry_bulb_low18(tmp_path, monkeypatch):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "housing_type", "manufactured_hud")
    now_dt = datetime(2027, 1, 20, 19, 0, tzinfo=timezone.utc)  # 14:00 local (daytime)
    now_ts = int(now_dt.timestamp())
    _seed_autopilot_device(conn, now_ts=now_ts, mode=1, heat_sp=68.0, cool_sp=73.0, indoor=68.0)
    with conn:
        # Mild dry-bulb 45 F now, dry-bulb 26 F forecast with heavy 30 mph wind (so wind-chilled cold_eff << 26 F)
        conn.execute(
            "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
            (now_ts - 300, "station", "15m", 45.0, 200.0, 5.0, 50.0),
        )
        for h_off in range(1, 13):
            conn.execute(
                "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
                (now_ts + h_off * 3600, "forecast", "1h", 26.0, 0.0, 30.0, 60.0),
            )

    seen_troughs: list[float] = []
    real_fn = autopilot._preheat_saves_energy

    def spy_preheat(c, out_now, trough_f, *args, **kwargs):
        seen_troughs.append(float(trough_f))
        return real_fn(c, out_now, trough_f, *args, **kwargs)

    monkeypatch.setattr(autopilot, "_preheat_saves_energy", spy_preheat)
    d = autopilot.decide(conn, now_dt)
    assert seen_troughs, "_preheat_saves_energy was not invoked"
    assert math.isclose(seen_troughs[0], 26.0, abs_tol=1e-6)
    assert d.signals["low_18_f"] == 26.0
    assert d.signals["low_18_eff_f"] < 26.0
    conn.close()


def test_autopilot_2r2c_mpc_runs_when_rc_usable_present(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2027, 1, 20, 19, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_autopilot_device(conn, now_ts=now_ts, mode=1, heat_sp=68.0, cool_sp=73.0, indoor=68.0)
    _seed_rc_heat_fit(conn, now_ts, structure="2R2C_wind", k_ua=0.08, k_inf=0.002, a_s=0.003, q0=4.0, q1=0.05)
    with conn:
        conn.execute(
            "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh, wall_n, wall_e, wall_s, wall_w) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (now_ts - 300, "station", "15m", 44.0, 220.0, 6.0, 48.0, 20.0, 40.0, 180.0, 60.0),
        )
        for h_off in range(1, 13):
            t_fc = 44.0 - 2.5 * h_off
            conn.execute(
                "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh, wall_n, wall_e, wall_s, wall_w) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (now_ts + h_off * 3600, "forecast", "1h", t_fc, 0.0, 8.0, 55.0, 0.0, 0.0, 0.0, 0.0),
            )
    d = autopilot.decide(conn, now_dt)
    assert d.signals["mpc_used"] is True
    assert "2R2C MPC" in d.tech
    conn.close()


def test_autopilot_echo_detects_immediate_manual_reversal_within_90s(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    t0 = NOW_S - 120

    def _state_update(ts: int, heat_sp: float, src: str = "Device") -> None:
        msg = {
            "message_type": "StateUpdate",
            "mac_address": "AA11BB22CC33",
            "action": {
                "mode": 1,
                "action_source": src,
                "manual_settings": {
                    "heat_set_point": f"{heat_sp:.1f}",
                    "cool_set_point": "73.0",
                    "auto_heat_set_point": f"{heat_sp:.1f}",
                    "auto_cool_set_point": "73.0",
                },
            },
        }
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (ts, "live", json.dumps(msg)))

    with conn:
        _state_update(t0, 68.0, "iOS")
        # Autopilot sends live adjustment to 69 F at t0 + 30
        conn.execute(
            "INSERT INTO control_log(ts, source, mode, heat_sp, cool_sp, reason, dry_run, status) "
            "VALUES (?, 'autopilot', 'heat', 69.0, 73.0, 'Pre-heat', 0, 'sent_ack')",
            (t0 + 30,),
        )
        # Echo of Autopilot's own command arrives 5 s later (69 F -> NOT an override)
        _state_update(t0 + 35, 69.0, "Device")
    ovr_echo, _ = autopilot._detect_external_override(conn, NOW_S, 3.0, device_mac="AA11BB22CC33")
    assert ovr_echo is None

    # 20 s later (still within 90 s of Autopilot's command!), homeowner reverses back to 67 F -> MUST detect override!
    with conn:
        _state_update(t0 + 55, 67.0, "Device")
    ovr_rev, src_rev = autopilot._detect_external_override(conn, NOW_S, 3.0, device_mac="AA11BB22CC33")
    assert ovr_rev is not None and ovr_rev > NOW_S
    assert src_rev == "Device"
    conn.close()


# ---- 15. ratings.scorecard() HUD Zone II (KY coords + hdd=4650), variable-speed cycling, EER2 >= 10 --
def test_ratings_scorecard_hud_zone_ii_inverter_cycling_and_eer2():
    conn = db.connect(":memory:")
    config.set_setting(conn, "lat", "38.0")
    config.set_setting(conn, "lon", "-84.5")
    config.set_setting(conn, "housing_type", "manufactured_hud")
    config.set_setting(conn, "floor_area_sqft", "1600")
    config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 12.0, "hdd65_annual": 4650.0}))
    config.set_setting(conn, "compressor_staging", "Variable speed")
    config.set_setting(conn, "seer2", "16.0")
    config.set_setting(conn, "eer2", "12.2")
    config.set_setting(conn, "hspf2", "9.2")
    config.set_setting(conn, "cop_5f", "1.9")
    config.set_setting(conn, "rated_btuh_47", "24000")
    config.set_setting(conn, "rated_btuh_5", "19000")

    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES ('rc_heat', 1000, 2000, ?, '{}', ?, 'B', 2000)",
            (json.dumps({"ua_btuh_per_f": 520.0}), json.dumps({"ok": True, "n": 24, "details": {}})),
        )
        # 2.5 starts/hr is healthy under ACCA Manual S (<=3.0) but borderline under Variable-speed inverter (<=2.0)
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES ('equipment', 1000, 2000, ?, '{}', ?, 'B', 2000)",
            (json.dumps({"cycles_per_active_hour": 2.5, "share_under_10min": 0.15}), json.dumps({"ok": True, "n": 24, "details": {}})),
        )

    card = ratings.scorecard(conn)
    assert "HUD 24 CFR 3280 (Zone II)" in card["standards"]
    assert "Variable-speed inverter" in card["standards"]
    env = card["house"][0]
    assert "HUD Zone II" in env["label_tech"]
    assert "Zone III" not in env["label_tech"]

    cyc = next(x for x in card["equipment"] if x["id"] == "cycling")
    assert cyc["status"] == "caution"
    assert "Variable-speed inverter" in cyc["label_tech"]

    eff = next(x for x in card["equipment"] if x["id"] == "efficiency")
    assert eff["status"] == "ok"
    assert "EER2 12.2" in eff["detail_tech"] and "✓" in eff["detail_tech"]

    # Failing EER2 (< 10) drops efficiency rating out of ok even when SEER2 & HSPF2 pass
    config.set_setting(conn, "eer2", "8.8")
    card_low_eer = ratings.scorecard(conn)
    eff_low = next(x for x in card_low_eer["equipment"] if x["id"] == "efficiency")
    assert eff_low["status"] == "caution"
    assert "EER2 8.8" in eff_low["detail_tech"] and "✗" in eff_low["detail_tech"]
    conn.close()


# ---- 16. Math & psychrometric edge cases + fit_cooling setpoint_coef ----------------------------------
def test_stats_psychro_humidity_and_cooling_setpoint_coef():
    # lag1_autocorr bounded in [-1, 1] on gapped date series
    gapped_dates = pd.to_datetime([
        "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-12", "2026-01-13",
    ])
    gapped_resid = np.array([10.0, 9.5, -10.0, -9.8, 12.0, 11.5])
    rho = stats.lag1_autocorr(gapped_resid, dates=gapped_dates)
    assert -1.0 <= rho <= 1.0

    # psychro out-of-range RH returns NaN
    assert math.isnan(psychro.humidity_ratio(70.0, -5.0))
    assert math.isnan(psychro.humidity_ratio(70.0, 105.0))
    assert math.isnan(psychro.dew_point_f(70.0, -5.0))
    assert math.isnan(psychro.dew_point_f(70.0, 105.0))
    assert math.isnan(psychro.dew_point_f(70.0, 0.0))

    # humidity.dew_point_of_moisture(0.0) returns NaN
    assert math.isnan(humidity.dew_point_of_moisture(0.0))
    assert math.isnan(humidity.dew_point_of_moisture(-2.0))

    # changepoint.fit_cooling has negative setpoint_coef (raising cool setpoint reduces cooling runtime)
    idx = pd.date_range("2026-07-01", periods=35, freq="D")
    rng = np.random.default_rng(7)
    out = np.linspace(64.0, 92.0, len(idx))
    indoor = 73.0 + rng.uniform(-1.5, 1.5, len(idx))
    out_eff = out - (indoor - float(np.median(indoor)))
    runtime = 10.0 + 18.0 * np.maximum(0.0, out_eff - 68.0) + rng.normal(0, 2.0, len(idx))
    days = pd.DataFrame(
        {
            "season": "cooling",
            "out_mean": out,
            "indoor_mean": indoor,
            "runtime_cool_min": np.clip(runtime, 0.0, 1440.0),
            "runtime_heat_min": 0.0,
            "excluded_reason": None,
        },
        index=idx,
    )
    res = changepoint.fit_cooling(days, extended=False)
    assert res.ok
    assert res.values["heat_gain_index"] > 0
    assert res.values["setpoint_coef"] < 0
    assert math.isclose(res.values["setpoint_coef"], -res.values["heat_gain_index"], rel_tol=1e-6)


# ---- 17. POST /api/sensors/reading pre-1970 timestamp -> 422 ------------------------------------------
def test_sensors_reading_pre_1970_returns_422(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    conn = db.connect(db_path)
    sensor = rooms.add(conn, "Basement", "inside", "push")
    conn.close()

    client = _make_client(db_path)
    for bad_time in ("1900-01-01T00:00:00Z", "1969-12-31T23:59:59Z"):
        r = client.post(
            "/api/sensors/reading",
            json={"sensor": sensor["id"], "temperature": 68.0, "time": bad_time},
        )
        assert r.status_code == 422, f"Expected 422 for {bad_time}, got {r.status_code}: {r.text}"


def test_mpc_handles_sleep_heat_above_home_heat_without_crashing(tmp_path):
    """Release-gate regression: sleep_heat > home_heat must never produce empty MPC action set."""
    from datetime import datetime, timezone
    from hvac import config, db
    from hvac.analysis import autopilot
    from tests.test_control_and_autopilot import _seed_device, _seed_weather

    conn = db.connect(tmp_path / "mpc_sleep_gt_home.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "autopilot_home_heat", "66")
    config.set_setting(conn, "autopilot_sleep_heat", "68")
    now_dt = datetime(2026, 12, 24, 23, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=66.0, cool_sp=73.0, indoor=66.0)
    _seed_weather(
        conn, now_ts, temp=36.0, ghi=0.0, wind=5.0, rh=50.0,
        forecast=tuple((h, 35.0 - 0.5 * h, 0.0, 5.0, 50.0) for h in range(1, 16)),
    )
    # Seed a Grade-B rc_heat model so _mpc_heating_target() executes
    params = {
        "k_ua": 0.08, "k_inf": 0.002, "r_m": 4.0, "k_m": 0.5,
        "a_n": 0.0, "a_e": 0.0, "a_s": 0.002, "a_w": 0.0, "a_roof": 0.0,
        "g_night": 0.3, "g_morning": 0.4, "g_day": 0.5, "g_evening": 0.5,
        "q0": 4.2, "q1": 0.05, "c_off": 0.0, "log_qproc": -2.0, "q_w": 0.0, "tau_h": 12.5,
    }
    metrics = {"ok": True, "n": 4000, "refusal": None, "details": {"model_form": "2R2C_wind", "run_lag": 0}}
    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("rc_heat", now_ts - 30 * 86400, now_ts, json.dumps(params), "{}", json.dumps(metrics), "B", now_ts - 60),
        )
    d = autopilot.decide(conn, now_dt, persist=False)
    assert d.action in ("hold", "adjust")
    assert 66.0 <= d.target_heat_sp <= 70.0
    conn.close()


def test_runner_autopilot_live_error_backoff_active(tmp_path):
    """Release-gate regression: consecutive live error rows engage exponential backoff in daemon."""
    import time
    from hvac import db
    from hvac.analysis import autopilot
    from hvac.cloud import control

    conn = db.connect(tmp_path / "backoff.sqlite3")
    now_ts = int(time.time())
    control.record_control_log(
        conn, ts=now_ts - 60, source="autopilot", mode="auto", heat_sp=68.0, cool_sp=72.0,
        preset_id=0, reason="err", dry_run=False, status="error", error="cloud down",
    )
    assert autopilot._live_error_backoff_active(conn, now_ts) is True
    assert autopilot._live_error_backoff_active(conn, now_ts + 400) is False
    conn.close()
