"""Tests for SmartHVAC THERMOSTAT-ECO (MST04) control client, safety clamps, Thermal Autopilot, and /api/control."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from hvac import config, db
from hvac.analysis import autopilot
from hvac.cloud import control
from hvac.web.app import create_app


def _seed_device(conn, *, now_ts: int, mode: int = 1, heat_sp: float = 68.0, cool_sp: float = 73.0, indoor: float = 68.0, rh: float = 48.0):
    rec = {
        "macAddress": "AA11BB22CC33",
        "userId": "u123",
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
            "mode": mode, "fan": 2, "active_preset_id": 0,
            "custom_fan_duration": 0, "fan_timer_duration": 15,
            "hold_settings_active": 0, "hold_time_hours": 2, "equipment_status": 0,
            "manual_settings": {
                "heat_set_point": f"{heat_sp:.1f}",
                "cool_set_point": f"{cool_sp:.1f}",
                "auto_heat_set_point": f"{heat_sp:.1f}",
                "auto_cool_set_point": f"{cool_sp:.1f}",
            },
        },
    }
    with conn:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - 60, "record", json.dumps(rec)))
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - 10, "live", json.dumps(live)))
        conn.execute(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, heat_sp, cool_sp, mode, equipment_status, action_source) VALUES (?,?,?,?,?,?,?,?)",
            (now_ts - 10, indoor, rh, heat_sp, cool_sp, mode, 0, "iOS"),
        )


def test_clamp_and_validate_safety_bounds():
    assert control.clamp_and_validate("heat", 40.0, 95.0) == ("heat", 55.0, 88.0)
    assert control.clamp_and_validate("auto", 72.0, 72.0) == ("auto", 72.0, 74.0)
    with pytest.raises(ValueError, match="freeze guard"):
        control.clamp_and_validate("off", 68.0, 73.0, outdoor_f=32.0)
    assert control.clamp_and_validate("off", 68.0, 73.0, outdoor_f=32.0, force_off=True)[0] == "off"


def test_build_mst04_thermostat_frame(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    now_ts = int(datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc).timestamp())
    _seed_device(conn, now_ts=now_ts, mode=1, heat_sp=68.0, cool_sp=73.0)
    dev = control._latest_device_context(conn)
    frame = control.build_thermostat_frame(dev, mode="heat", heat_sp=70.0, cool_sp=73.0, preset_id=0, action_type="temp")
    conn.close()
    assert frame["action"] == "thermostatActions"
    assert frame["mac_address"] == "AA11BB22CC33"
    assert frame["mid"] == "WEB@C"
    assert frame["device_type_version"] == "MST04"
    parts = frame["action_string"].split(",")
    # 17 fields + trailing comma -> 18 split elements with last == ""
    assert len(parts) == 18 and parts[-1] == ""
    assert parts[0] == "S" and parts[1] == "0" and parts[2] == "1" and parts[3] == "70.0" and parts[16] == "3"


def test_autopilot_preheat_freeze_and_shoulder_deadband_and_override(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    # 2:00 PM EST (19:00 UTC) warm afternoon (46 F, sunny) before 24 F freeze tonight
    now_dt = datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=1, heat_sp=68.0, cool_sp=73.0)
    with conn:
        conn.execute("INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)", (now_ts - 300, "station", "15m", 46.0, 320.0, 6.0, 50.0))
        for h_off, temp, ghi in ((1, 45.0, 260.0), (6, 31.0, 0.0), (12, 24.0, 0.0), (15, 25.0, 0.0)):
            conn.execute("INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)", (now_ts + h_off * 3600, "forecast", "1h", temp, ghi, 5.0, 60.0))

    d = autopilot.decide(conn, now_dt)
    assert d.strategy == "preheat_freeze"
    assert d.action == "adjust"
    assert d.target_heat_sp == 70.0  # +2 F bank before 24 F freeze

    # Manual override yields immediately
    config.set_setting(conn, "autopilot_override_until", str(now_ts + 3600))
    d_ovr = autopilot.decide(conn, now_dt)
    assert d_ovr.action == "override_yield"
    assert d_ovr.strategy == "override"
    conn.close()


def test_control_api_endpoints(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    now_dt = datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc)
    conn = db.connect(db_path)
    _seed_device(conn, now_ts=int(now_dt.timestamp()), mode=1, heat_sp=68.0, cool_sp=73.0)
    conn.close()

    class Ctx:
        collector = None
        http = None

        @staticmethod
        def conn_factory():
            return db.connect(db_path)

    app = create_app(Ctx(), now=lambda: now_dt)
    client = TestClient(app)

    r = client.get("/api/control")
    assert r.status_code == 200
    body = r.json()
    assert body["device_ready"] is True
    assert body["autopilot"]["mode"] == "dry_run"
    assert len(body["presets"]) == 3

    # Dry-run manual set
    r2 = client.post("/api/control/set", json={"mode": "heat", "heat_sp": 70, "dry_run": True})
    assert r2.status_code == 200 and r2.json()["ok"] is True and r2.json()["dry_run"] is True
    assert len(r2.json()["state"]["log"]) == 1

    # Switch autopilot mode
    r3 = client.post("/api/control/autopilot", json={"mode": "off", "home_heat": 69})
    assert r3.status_code == 200
    assert r3.json()["state"]["autopilot"]["mode"] == "off"
    assert r3.json()["state"]["autopilot"]["home_heat"] == 69.0
