"""Tests for SmartHVAC THERMOSTAT-ECO (MST04) control client, safety clamps, Thermal Autopilot, and /api/control."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from hvac import config, db
from hvac.analysis import autopilot
from hvac.cloud import control
from hvac.web.app import create_app


def _seed_device(
    conn,
    *,
    now_ts: int,
    mode: int = 1,
    heat_sp: float = 68.0,
    cool_sp: float = 73.0,
    auto_heat_sp: float | None = None,
    auto_cool_sp: float | None = None,
    indoor: float = 68.0,
    rh: float = 48.0,
    action_source: str = "iOS",
    preset_id: int = 0,
    hold_settings_active: int = 0,
    owner_id: str = "owner999",
    sample_age_s: int = 10,
):
    ahs = heat_sp if auto_heat_sp is None else auto_heat_sp
    acs = cool_sp if auto_cool_sp is None else auto_cool_sp
    rec = {
        "macAddress": "AA11BB22CC33",
        "userId": "u123",
        "ownerId": owner_id,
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
            "mode": mode, "fan": 2, "active_preset_id": preset_id,
            "action_source": action_source,
            "custom_fan_duration": 0, "fan_timer_duration": 15,
            "hold_settings_active": hold_settings_active, "hold_time_hours": 2, "equipment_status": 0,
            "manual_settings": {
                "heat_set_point": f"{heat_sp:.1f}",
                "cool_set_point": f"{cool_sp:.1f}",
                "auto_heat_set_point": f"{ahs:.1f}",
                "auto_cool_set_point": f"{acs:.1f}",
            },
        },
    }
    with conn:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - 60, "record", json.dumps(rec)))
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - sample_age_s, "live", json.dumps(live)))
        conn.execute(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, heat_sp, cool_sp, mode, preset_id, equipment_status, action_source) VALUES (?,?,?,?,?,?,?,?,?)",
            (now_ts - sample_age_s, indoor, rh, ahs if mode == 3 else heat_sp, acs if mode == 3 else cool_sp, mode, preset_id, 0, action_source),
        )


def _seed_weather(conn, now_ts: int, temp: float = 46.0, ghi: float = 320.0, age_s: int = 300, forecast=None):
    with conn:
        conn.execute(
            "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
            (now_ts - age_s, "station", "15m", temp, ghi, 6.0, 50.0),
        )
        for h_off, f_temp, f_ghi in (forecast or ()):
            conn.execute(
                "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
                (now_ts + h_off * 3600, "forecast", "1h", f_temp, f_ghi, 5.0, 60.0),
            )


def test_clamp_and_validate_safety_bounds():
    assert control.clamp_and_validate("heat", 40.0, 95.0) == ("heat", 55.0, 88.0)
    assert control.clamp_and_validate("auto", 72.0, 72.0) == ("auto", 72.0, 74.0)
    with pytest.raises(ValueError, match="freeze guard"):
        control.clamp_and_validate("off", 68.0, 73.0, outdoor_f=32.0)
    assert control.clamp_and_validate("off", 68.0, 73.0, outdoor_f=32.0, force_off=True)[0] == "off"


def test_build_mst04_thermostat_frame_ts_mid_and_auto_preservation(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    now_ts = int(datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc).timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=65.0, cool_sp=76.0, auto_heat_sp=68.0, auto_cool_sp=73.0, owner_id="owner999")
    dev = control._latest_device_context(conn)

    # Auto mode must preserve manual heat_sp (65.0) & cool_sp (76.0) in fields 3-4, putting auto pair in fields 5-6
    frame_auto = control.build_thermostat_frame(dev, mode="auto", heat_sp=69.0, cool_sp=74.0, preset_id=0, action_type="temp")
    assert frame_auto["action"] == "thermostatActions"
    assert frame_auto["mac_address"] == "AA11BB22CC33"
    assert frame_auto["mid"] == "WEB@C"
    assert isinstance(frame_auto["ts"], int) and frame_auto["ts"] > 1_700_000_000
    parts = frame_auto["action_string"].split(",")
    assert len(parts) == 18 and parts[-1] == ""
    assert parts[0] == "S" and parts[1] == "0" and parts[2] == "3"
    assert parts[3] == "65.0" and parts[4] == "76.0"  # manual pair preserved!
    assert parts[5] == "69.0" and parts[6] == "74.0"  # auto pair updated!
    assert parts[16] == "3"

    # Non-shared device (ownerId == "-1") uses mid == "WEB"
    dev_owner = {**dev, "owner_id": "-1"}
    frame_owner = control.build_thermostat_frame(dev_owner, mode="heat", heat_sp=70.0, cool_sp=76.0)
    assert frame_owner["mid"] == "WEB"
    conn.close()


def test_autopilot_preserves_auto_mode_and_smooth_ramps_1f(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    # 2:30 PM EST (19:30 UTC) warm afternoon (46 F, sunny) before 24 F freeze tonight
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    # mode=3 (Auto) with direction:heat in action_source must stay "auto", never collapse to "heat"!
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0, action_source="direction:heat")
    _seed_weather(conn, now_ts, temp=46.0, ghi=320.0, forecast=((1, 45.0, 260.0), (6, 31.0, 0.0), (12, 24.0, 0.0), (15, 25.0, 0.0)))

    d = autopilot.decide(conn, now_dt)
    assert d.current_mode == "auto"
    assert d.target_mode == "auto"
    assert d.strategy == "preheat_freeze"
    assert d.action == "adjust"
    # Desired +2 F (70 F) is smoothly ramped to +1 F (69 F) on the first step!
    assert d.target_heat_sp == 69.0
    assert "Smooth" in d.tech

    # Applying now via autopilot_apply enforces the 45-min anti-short-cycling cooldown
    control.record_control_log(
        conn, ts=now_ts - 600, source="autopilot_apply", mode="auto", heat_sp=69.0, cool_sp=73.0,
        preset_id=0, reason="Apply now", dry_run=False, status="sent_ack",
    )
    d_cool = autopilot.decide(conn, now_dt)
    assert d_cool.action == "hold"
    assert "rate limit" in d_cool.tech.lower()
    conn.close()


def test_autopilot_detects_external_ios_override_and_clears_cleanly(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    # Initial state at 67/69, then user changes to 69/71 via MRCOOL iOS app 20 min ago
    _seed_device(conn, now_ts=now_ts - 1800, mode=3, heat_sp=67.0, cool_sp=69.0, action_source="iOS")
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=69.0, cool_sp=71.0, action_source="iOS", sample_age_s=60)
    _seed_weather(conn, now_ts, temp=46.0, ghi=200.0)

    d = autopilot.decide(conn, now_dt)
    assert d.action == "override_yield"
    assert d.strategy == "override"
    assert "iOS" in d.headline

    # Clearing override records autopilot_override_cleared_at so past iOS event does not re-latch
    config.set_setting(conn, "autopilot_override_until", "")
    config.set_setting(conn, "autopilot_override_cleared_at", str(now_ts))
    d2 = autopilot.decide(conn, now_dt)
    assert d2.action != "override_yield"
    conn.close()


def test_autopilot_safety_guards_off_away_vacation_and_stale(tmp_path):
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())

    # 1. OFF guard
    c1 = db.connect(tmp_path / "off.sqlite3")
    _seed_device(c1, now_ts=now_ts, mode=0)
    _seed_weather(c1, now_ts)
    d1 = autopilot.decide(c1, now_dt)
    assert d1.action == "hold" and d1.strategy == "off_hold" and d1.target_mode == "off"
    c1.close()

    # 2. Away preset guard
    c2 = db.connect(tmp_path / "away.sqlite3")
    _seed_device(c2, now_ts=now_ts, mode=1, preset_id=2)
    _seed_weather(c2, now_ts)
    d2 = autopilot.decide(c2, now_dt)
    assert d2.action == "hold" and d2.strategy == "away_hold"
    c2.close()

    # 3. Vacation hold guard
    c3 = db.connect(tmp_path / "vac.sqlite3")
    _seed_device(c3, now_ts=now_ts, mode=1, hold_settings_active=4)
    _seed_weather(c3, now_ts)
    d3 = autopilot.decide(c3, now_dt)
    assert d3.action == "hold" and d3.strategy == "away_hold"
    c3.close()

    # 4. Stale telemetry (> 15 min since last raw_event AND sample)
    c4 = db.connect(tmp_path / "stale_sample.sqlite3")
    _seed_device(c4, now_ts=now_ts, mode=1, sample_age_s=1200)
    with c4:
        c4.execute("UPDATE raw_event SET received_at = ?", (now_ts - 1200,))
    _seed_weather(c4, now_ts)
    d4 = autopilot.decide(c4, now_dt)
    assert d4.action == "no_data" and d4.strategy == "stale_data"
    # Fresh heartbeat in raw_event keeps a steady (deduplicated) sample fresh!
    with c4:
        c4.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - 120, "record", json.dumps({"heartbeat": True})))
    d4_fresh = autopilot.decide(c4, now_dt)
    assert d4_fresh.strategy != "stale_data"
    c4.close()

    # 5. Stale weather (> 2 h)
    c5 = db.connect(tmp_path / "stale_wx.sqlite3")
    _seed_device(c5, now_ts=now_ts, mode=1)
    _seed_weather(c5, now_ts, age_s=9000)
    d5 = autopilot.decide(c5, now_dt)
    assert d5.action == "no_data" and d5.strategy == "stale_weather"
    c5.close()


def test_autopilot_humidity_hysteresis_and_regime_guard(tmp_path):
    conn = db.connect(tmp_path / "hum.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 7, 15, 18, 0, tzinfo=timezone.utc)  # 2:00 PM EDT summer
    now_ts = int(now_dt.timestamp())
    _seed_weather(conn, now_ts, temp=78.0, ghi=400.0, forecast=((2, 82.0, 500.0),))

    # Damp 64% RH in COOL mode latches humidity_guard when persisted by step()
    _seed_device(conn, now_ts=now_ts, mode=2, heat_sp=68.0, cool_sp=73.0, indoor=73.0, rh=64.0)
    d_on = autopilot.decide(conn, now_dt, persist=True)
    assert d_on.strategy == "humidity_guard" and d_on.target_cool_sp == 72.0

    # At 59% RH (between 57% and 62%), hysteresis keeps it latched
    with conn:
        conn.execute("UPDATE sample SET indoor_rh = 59.0")
    d_hold = autopilot.decide(conn, now_dt, persist=True)
    assert d_hold.strategy == "humidity_guard" and d_hold.target_cool_sp == 72.0

    # At 56% RH (<= 57%), releases cleanly
    with conn:
        conn.execute("UPDATE sample SET indoor_rh = 56.0")
    d_off = autopilot.decide(conn, now_dt, persist=True)
    assert d_off.strategy != "humidity_guard" and d_off.target_cool_sp == 73.0
    conn.close()


def test_external_override_survives_350_ws_frames_and_decide_is_readonly(tmp_path):
    conn = db.connect(tmp_path / "many.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts - 7200, mode=3, heat_sp=67.0, cool_sp=69.0, action_source="iOS")
    # Insert 350 unchanged live frames (exceeding old LIMIT 300), then an iOS setpoint change at the end
    unchanged = json.dumps({
        "message_type": "StateUpdate", "mac_address": "AA11BB22CC33",
        "action": {"mode": 3, "action_source": "iOS", "manual_settings": {
            "heat_set_point": "67.0", "cool_set_point": "69.0",
            "auto_heat_set_point": "67.0", "auto_cool_set_point": "69.0",
        }},
    })
    with conn:
        for i in range(350):
            conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (now_ts - 4000 + i * 10, "live", unchanged))
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=69.0, cool_sp=71.0, action_source="iOS", sample_age_s=60)
    _seed_weather(conn, now_ts, temp=46.0, ghi=200.0)

    # Read-only decide() detects the newest iOS override without writing to SQLite setting table
    d = autopilot.decide(conn, now_dt, persist=False)
    assert d.action == "override_yield" and "iOS" in d.headline
    assert (config.get_setting(conn, "autopilot_override_until") or "") == ""
    conn.close()


def test_send_thermostat_command_reuses_collector_ws(tmp_path):
    conn = db.connect(tmp_path / "ws.sqlite3")
    now_ts = int(datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc).timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    config.set_setting(conn, "control_enabled", "1")

    sent = []

    class FakeCollector:
        async def send_frame(self, payload, ack_timeout=6.0):
            sent.append(payload)
            return True

    res = asyncio.run(
        control.send_thermostat_command(
            conn, None, mode="auto", heat_sp=69.0, cool_sp=73.0, source="manual", reason="test",
            dry_run=False, collector=FakeCollector(),
        )
    )
    assert res.ok is True and res.ack is True
    assert len(sent) == 1 and sent[0]["action"] == "thermostatActions"
    conn.close()


def test_control_api_endpoints(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    now_dt = datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    conn = db.connect(db_path)
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    _seed_weather(conn, now_ts, temp=46.0, ghi=200.0)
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
    assert body["decision"]["current_mode"] == "auto"
    assert len(body["presets"]) == 3

    # Dry-run manual set
    r2 = client.post("/api/control/set", json={"mode": "auto", "heat_sp": 69, "cool_sp": 73, "dry_run": True})
    assert r2.status_code == 200 and r2.json()["ok"] is True and r2.json()["dry_run"] is True
    assert len(r2.json()["state"]["log"]) == 1

    # Switch autopilot mode & update schedule targets including 0 values (midnight / 0 boost)
    r3 = client.post("/api/control/autopilot", json={"mode": "off", "home_heat": 69, "sleep_start": 0, "max_boost_f": 0})
    assert r3.status_code == 200
    assert r3.json()["state"]["autopilot"]["mode"] == "off"
    assert r3.json()["state"]["autopilot"]["home_heat"] == 69.0
    assert r3.json()["state"]["autopilot"]["sleep_start"] == 0
    assert r3.json()["state"]["autopilot"]["max_boost_f"] == 0.0

    # POST /api/control/apply refuses to act when thermostat is Away (non-adjust)
    conn2 = db.connect(db_path)
    with conn2:
        conn2.execute("UPDATE sample SET preset_id = 2")
    conn2.close()
    r4 = client.post("/api/control/apply")
    assert r4.status_code == 200 and r4.json()["ok"] is False and "Away" in r4.json()["message"]
