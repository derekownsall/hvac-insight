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


def _seed_weather(
    conn,
    now_ts: int,
    temp: float = 46.0,
    ghi: float = 320.0,
    wind: float = 6.0,
    rh: float = 50.0,
    age_s: int = 300,
    forecast=None,
):
    with conn:
        conn.execute(
            "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
            (now_ts - age_s, "station", "15m", temp, ghi, wind, rh),
        )
        for row in (forecast or ()):
            h_off, f_temp, f_ghi = row[0], row[1], row[2]
            f_wind = row[3] if len(row) > 3 else 5.0
            f_rh = row[4] if len(row) > 4 else 60.0
            conn.execute(
                "INSERT INTO weather(ts, source, resolution, temp, ghi, wind, rh) VALUES (?,?,?,?,?,?,?)",
                (now_ts + int(h_off * 3600), "forecast", "1h", f_temp, f_ghi, f_wind, f_rh),
            )


def _seed_cp_heat(conn, now_ts: int, *, tb: float = 58.5, hli: float = 31.6, wind_coef: float = 21.4, wind_ref: float = 8.0, sun_coef: float = -33.0):
    params = {"balance_point": tb, "heat_loss_index": hli, "wind_coef": wind_coef, "sun_coef": sun_coef}
    metrics = {"ok": True, "n": 30, "refusal": None, "details": {"wind_ref": wind_ref}}
    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("cp_heat", now_ts - 30 * 86400, now_ts, json.dumps(params), "{}", json.dumps(metrics), "B", now_ts - 60),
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


def test_autopilot_capacity_preheat_preserves_auto_and_smooth_ramps_1f(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    # 5:00 PM EST (22:00 UTC): 36 F outside, crossing below 29 F cold_limit in 1.5h down to 22 F -> capacity-protection pre-heat!
    now_dt = datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0, action_source="direction:heat")
    _seed_weather(conn, now_ts, temp=36.0, ghi=40.0, wind=6.0, rh=55.0, forecast=((1.5, 27.0, 0.0), (4, 23.0, 0.0), (8, 22.0, 0.0)))

    d = autopilot.decide(conn, now_dt)
    assert d.current_mode == "auto"
    assert d.target_mode == "auto"
    assert d.strategy == "preheat_freeze"
    assert d.action == "adjust"
    # Desired +2 F (70 F) is smoothly ramped to +1 F (69 F) on the first load-increasing step!
    assert d.target_heat_sp == 69.0
    assert "inverter ramp" in d.tech.lower()

    # Applying now via autopilot_apply enforces the 45-min anti-short-cycling cooldown
    control.record_control_log(
        conn, ts=now_ts - 600, source="autopilot_apply", mode="auto", heat_sp=69.0, cool_sp=73.0,
        preset_id=0, reason="Apply now", dry_run=False, status="sent_ack",
    )
    d_cool = autopilot.decide(conn, now_dt)
    assert d_cool.action == "hold"
    assert "rate limit" in d_cool.tech.lower()
    conn.close()


def test_flat_rate_skips_wasteful_early_preheat_and_cold_sunny_preheat(tmp_path):
    conn = db.connect(tmp_path / "flat.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "housing_type", "manufactured_hud")
    # 2:00 PM EST: 40 F outside, freeze doesn't cross T_limit for 10h -> banking heat now leaks out before dawn!
    now_dt = datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    _seed_weather(conn, now_ts, temp=40.0, ghi=350.0, wind=5.0, rh=50.0, forecast=((2, 38.0, 200.0), (6, 33.0, 0.0), (10, 26.0, 0.0)))
    d_early = autopilot.decide(conn, now_dt)
    assert d_early.strategy != "preheat_freeze"
    assert d_early.target_heat_sp == 68.0
    conn.close()

    # Frigid sunny afternoon (22 F, GHI=350, low=20 F): never falsely triggers pre-heat!
    conn2 = db.connect(tmp_path / "frigid.sqlite3")
    config.set_setting(conn2, "tz", "America/New_York")
    _seed_device(conn2, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    _seed_weather(conn2, now_ts, temp=22.0, ghi=350.0, wind=5.0, rh=45.0, forecast=((2, 21.0, 100.0), (8, 20.0, 0.0)))
    d_frigid = autopilot.decide(conn2, now_dt)
    assert d_frigid.strategy != "preheat_freeze"
    assert d_frigid.target_heat_sp == 68.0
    conn2.close()


def test_inactive_rail_pinning_kills_winter_cool_and_summer_heat_churn(tmp_path):
    # Dead winter (10:05 PM, 30 F outside, tonight 28 F, high 36 F): freeze_hold keeps 68 F AND pins cool_sp at 73 F!
    conn = db.connect(tmp_path / "winter_pin.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 25, 3, 5, tzinfo=timezone.utc)  # 10:05 PM EST
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0, action_source="direction:heat")
    _seed_weather(conn, now_ts, temp=30.0, ghi=0.0, wind=10.0, rh=55.0, forecast=((4, 28.0, 0.0), (14, 36.0, 150.0)))

    d_win = autopilot.decide(conn, now_dt)
    assert d_win.strategy == "freeze_hold"
    assert d_win.target_heat_sp == 68.0
    assert d_win.target_cool_sp == 73.0  # pinned! Not nudged to 72 F!
    assert d_win.action == "hold" and d_win.changed is False
    conn.close()

    # Dead summer (10:05 PM, 82 F outside, low 74 F, high 92 F): pins unused heat_sp at 68 F while setting cool_sp to 72 F!
    conn2 = db.connect(tmp_path / "summer_pin.sqlite3")
    config.set_setting(conn2, "tz", "America/New_York")
    sum_dt = datetime(2026, 7, 15, 2, 5, tzinfo=timezone.utc)  # 10:05 PM EDT
    sum_ts = int(sum_dt.timestamp())
    _seed_device(conn2, now_ts=sum_ts, mode=3, heat_sp=68.0, cool_sp=72.0, indoor=72.0, rh=48.0, action_source="direction:cool")
    _seed_weather(conn2, sum_ts, temp=82.0, ghi=0.0, wind=5.0, rh=60.0, forecast=((6, 74.0, 0.0), (16, 92.0, 700.0)))

    d_sum = autopilot.decide(conn2, sum_dt)
    assert d_sum.target_heat_sp == 68.0  # pinned! Not nudged to 66 F!
    assert d_sum.target_cool_sp == 72.0
    assert d_sum.action == "hold" and d_sum.changed is False
    conn2.close()


def test_direction_aware_ramp_drops_into_sleep_in_one_step(tmp_path):
    # Mild night (48 F outside, 46 F low): entering sleep at 10:05 PM drops 68 -> 66 F directly in ONE step (no pointless 67 F step)
    conn = db.connect(tmp_path / "sleep_drop.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 11, 10, 3, 5, tzinfo=timezone.utc)  # 10:05 PM EST
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    _seed_weather(conn, now_ts, temp=48.0, ghi=0.0, wind=4.0, rh=50.0, forecast=((4, 46.0, 0.0), (8, 45.0, 0.0)))

    d = autopilot.decide(conn, now_dt)
    assert d.action == "adjust"
    assert d.target_heat_sp == 66.0  # load-decreasing move steps straight from 68 -> 66 F!
    assert d.target_cool_sp == 73.0  # pinned in heating-only weather!
    conn.close()


def test_wind_adjusted_effective_temp_triggers_freeze_hold_on_windy_33f_night(tmp_path):
    conn = db.connect(tmp_path / "wind.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 25, 4, 0, tzinfo=timezone.utc)  # 11:00 PM EST
    now_ts = int(now_dt.timestamp())
    _seed_cp_heat(conn, now_ts, tb=58.5, hli=31.6, wind_coef=21.4, wind_ref=8.0)
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=73.0)
    # Dry-bulb 33 F is above 29 F T_limit, but 18 mph wind drops T_eff to ~25.8 F -> triggers freeze_hold!
    _seed_weather(conn, now_ts, temp=34.0, ghi=0.0, wind=18.0, rh=55.0, forecast=((3, 33.0, 0.0, 18.0), (6, 33.0, 0.0, 18.0)))

    d = autopilot.decide(conn, now_dt)
    assert d.strategy == "freeze_hold"
    assert d.target_heat_sp == 68.0
    assert d.signals["low_18_eff_f"] < 29.0
    conn.close()


def test_defrost_zone_suppresses_boost_and_extends_cooldown_to_60m(tmp_path):
    conn = db.connect(tmp_path / "defrost.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)  # 5:00 PM EST
    now_ts = int(now_dt.timestamp())
    # 35 F + 85% RH outside = peak frost/defrost zone
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=67.0, cool_sp=73.0)
    _seed_weather(conn, now_ts, temp=35.0, ghi=10.0, wind=6.0, rh=85.0, forecast=((1.5, 27.0, 0.0, 6.0, 82.0), (6, 25.0, 0.0, 6.0, 80.0)))

    d = autopilot.decide(conn, now_dt)
    assert d.signals["defrost_zone"] is True
    assert d.strategy != "preheat_freeze"  # boost suppressed in defrost zone!
    assert d.target_heat_sp == 68.0

    # Last command 50 min ago: normally allowed (>45m), but defrost zone requires 60m on heating increases!
    control.record_control_log(
        conn, ts=now_ts - 50 * 60, source="autopilot", mode="auto", heat_sp=67.0, cool_sp=73.0,
        preset_id=0, reason="prior step", dry_run=False, status="sent_ack",
    )
    d_wait = autopilot.decide(conn, now_dt)
    assert d_wait.action == "hold"
    assert "60m" in d_wait.tech
    conn.close()


def test_adaptive_prewake_staged_recovery(tmp_path):
    conn = db.connect(tmp_path / "prewake.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    # Mild 48 F morning: sleep_end = 6:00 AM EST (11:00 UTC)
    # 1) At 4:45 AM EST (75 min before wake): stage 66 -> 67 F
    dt_75 = datetime(2026, 11, 10, 9, 45, tzinfo=timezone.utc)
    ts_75 = int(dt_75.timestamp())
    _seed_device(conn, now_ts=ts_75, mode=3, heat_sp=66.0, cool_sp=73.0)
    _seed_weather(conn, ts_75, temp=48.0, ghi=0.0, wind=4.0, rh=50.0, forecast=((1, 47.0, 0.0), (2, 48.0, 20.0)))
    d1 = autopilot.decide(conn, dt_75)
    assert d1.strategy == "prewake_recovery" and d1.target_heat_sp == 67.0 and d1.action == "adjust"

    # 2) At 5:30 AM EST (30 min before wake, cur_heat now 67 F applied by Autopilot via WEB@C): step 67 -> 68 F
    dt_30 = datetime(2026, 11, 10, 10, 30, tzinfo=timezone.utc)
    ts_30 = int(dt_30.timestamp())
    _seed_device(conn, now_ts=ts_30, mode=3, heat_sp=67.0, cool_sp=73.0, action_source="WEB@C")
    _seed_weather(conn, ts_30, temp=47.0, ghi=0.0, wind=4.0, rh=50.0, forecast=((1, 48.0, 20.0),))
    d2 = autopilot.decide(conn, dt_30)
    assert d2.strategy == "prewake_recovery" and d2.target_heat_sp == 68.0 and d2.action == "adjust"
    conn.close()


def test_autopilot_detects_external_ios_override_and_clears_cleanly(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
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


def test_autopilot_dewpoint_humidity_hysteresis_works_on_hot_summer_afternoon(tmp_path):
    conn = db.connect(tmp_path / "hum.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    # 3:30 PM EDT (19:30 UTC) on a 90 F hot summer afternoon (outside 12-15 precool window -> humidity_guard MUST still run!)
    now_dt = datetime(2026, 7, 15, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_weather(conn, now_ts, temp=88.0, ghi=500.0, forecast=((1, 90.0, 450.0), (12, 74.0, 0.0)))

    # 73 F / 65% RH -> ~60.5 F dew point (>= 60 F) latches humidity_guard even when high_18 >= 86 F!
    _seed_device(conn, now_ts=now_ts, mode=2, heat_sp=68.0, cool_sp=73.0, indoor=73.0, rh=65.0)
    d_on = autopilot.decide(conn, now_dt, persist=True)
    assert d_on.strategy == "humidity_guard" and d_on.target_cool_sp == 72.0
    assert d_on.signals["indoor_dp_f"] >= 60.0

    # 73 F / 59% RH -> ~57.9 F dew point (between 56.5 and 60 F): hysteresis keeps it latched
    with conn:
        conn.execute("UPDATE sample SET indoor_rh = 59.0")
    d_hold = autopilot.decide(conn, now_dt, persist=True)
    assert d_hold.strategy == "humidity_guard" and d_hold.target_cool_sp == 72.0

    # 73 F / 54% RH -> ~55.5 F dew point (<= 56.5 F): releases cleanly
    with conn:
        conn.execute("UPDATE sample SET indoor_rh = 54.0")
    d_off = autopilot.decide(conn, now_dt, persist=True)
    assert d_off.strategy != "humidity_guard" and d_off.target_cool_sp == 73.0
    conn.close()


def test_external_override_survives_350_ws_frames_and_decide_is_readonly(tmp_path):
    conn = db.connect(tmp_path / "many.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    now_dt = datetime(2026, 12, 24, 19, 30, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    _seed_device(conn, now_ts=now_ts - 7200, mode=3, heat_sp=67.0, cool_sp=69.0, action_source="iOS")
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


def _seed_cold_limit(conn, now_ts: int, *, limit_f: float = 29.1, limit_kind: str = "continuous_run"):
    params = {"limit_f": limit_f}
    metrics = {"ok": True, "n": 120, "refusal": None, "details": {"limit_kind": limit_kind}}
    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("cold_limit_emp", now_ts - 30 * 86400, now_ts, json.dumps(params), "{}", json.dumps(metrics), "B", now_ts - 60),
        )


def test_continuous_run_skips_mild_freeze_preheat_but_keeps_cannot_hold_and_deep_freeze(tmp_path):
    now_dt = datetime(2026, 12, 26, 1, 30, tzinfo=timezone.utc)  # 8:30 PM EST (home, 1.5h before sleep)
    now_ts = int(now_dt.timestamp())

    # 1) continuous_run at 29.1 F, forecast dips only to 27 F (above droop_limit 24.1 F) -> skip wasteful pre-heat!
    c1 = db.connect(tmp_path / "mild_freeze.sqlite3")
    config.set_setting(c1, "tz", "America/New_York")
    _seed_cold_limit(c1, now_ts, limit_f=29.1, limit_kind="continuous_run")
    _seed_device(c1, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=72.0)
    _seed_weather(c1, now_ts, temp=31.0, ghi=0.0, wind=6.0, rh=50.0, forecast=((1.5, 28.0, 0.0), (4, 27.0, 0.0), (8, 27.0, 0.0)))
    d1 = autopilot.decide(c1, now_dt)
    assert d1.strategy != "preheat_freeze"
    assert d1.target_heat_sp == 68.0
    assert d1.signals["droop_limit_f"] == 24.1
    # At 10:05 PM EST sleep, freeze_hold STILL suppresses the 66 F setback and holds 68 F steady!
    sleep_dt = datetime(2026, 12, 26, 3, 5, tzinfo=timezone.utc)
    sleep_ts = int(sleep_dt.timestamp())
    _seed_device(c1, now_ts=sleep_ts, mode=3, heat_sp=68.0, cool_sp=72.0)
    _seed_weather(c1, sleep_ts, temp=28.0, ghi=0.0, wind=6.0, rh=50.0, forecast=((3, 27.0, 0.0), (6, 27.0, 0.0)))
    d_sleep = autopilot.decide(c1, sleep_dt)
    assert d_sleep.strategy == "freeze_hold" and d_sleep.target_heat_sp == 68.0
    c1.close()

    # 2) Same 31 -> 27 F forecast when learned limit is a true cannot_hold (29.1 F) -> DOES pre-heat!
    c2 = db.connect(tmp_path / "cannot_hold.sqlite3")
    config.set_setting(c2, "tz", "America/New_York")
    _seed_cold_limit(c2, now_ts, limit_f=29.1, limit_kind="cannot_hold")
    _seed_device(c2, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=72.0)
    _seed_weather(c2, now_ts, temp=31.0, ghi=0.0, wind=6.0, rh=50.0, forecast=((1.5, 28.0, 0.0), (4, 27.0, 0.0), (8, 27.0, 0.0)))
    d2 = autopilot.decide(c2, now_dt)
    assert d2.strategy == "preheat_freeze" and d2.target_heat_sp == 69.0
    assert d2.signals["droop_limit_f"] == 29.1
    c2.close()

    # 3) Already between droop_limit (24.1 F) and continuous_run (29.1 F) at 27 F, crossing 24.1 F in 1.5h toward 18 F -> DOES pre-heat!
    c3 = db.connect(tmp_path / "arctic.sqlite3")
    config.set_setting(c3, "tz", "America/New_York")
    _seed_cold_limit(c3, now_ts, limit_f=29.1, limit_kind="continuous_run")
    _seed_device(c3, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=72.0)
    _seed_weather(c3, now_ts, temp=27.0, ghi=0.0, wind=6.0, rh=50.0, forecast=((1.5, 23.0, 0.0), (4, 19.0, 0.0), (8, 18.0, 0.0)))
    d3 = autopilot.decide(c3, now_dt)
    assert d3.strategy == "preheat_freeze" and d3.target_heat_sp == 69.0
    c3.close()


def test_coldlimit_now_summary_cache_hits_isolates_and_invalidates(tmp_path):
    import pandas as pd
    from hvac.analysis import coldlimit

    conn = db.connect(tmp_path / "cache.sqlite3")
    now_dt = datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc)  # 9:00 PM EST, exact hour boundary for load_forecast_hours
    now_ts = int(now_dt.timestamp())
    _seed_cold_limit(conn, now_ts, limit_f=29.1, limit_kind="continuous_run")
    _seed_device(conn, now_ts=now_ts, mode=3, heat_sp=68.0, cool_sp=72.0)
    _seed_weather(
        conn, now_ts, temp=31.0, ghi=0.0, wind=6.0, rh=50.0,
        forecast=((0, 31.0, 0.0), (1, 29.0, 0.0), (2, 28.0, 0.0), (3, 27.0, 0.0), (4, 28.0, 0.0)),
    )

    s1 = coldlimit.now_summary(conn, pd.Timestamp(now_dt), "America/New_York")
    assert s1["tonight"]["ok"] is True and s1["tonight"]["setpoint_f"] == 68.0
    assert s1["tonight"]["low_f"] == 27.5  # hourly average of (28, 27) and (27, 28)
    assert s1["limit"]["limit_f"] == 29.1

    # Mutating caller's dict must not corrupt the cached copy
    s1["tonight"]["setpoint_f"] = 99.0
    s2 = coldlimit.now_summary(conn, pd.Timestamp(now_dt), "America/New_York")
    assert s2["tonight"]["setpoint_f"] == 68.0

    # Changing heat_sp invalidates immediately
    with conn:
        conn.execute("UPDATE sample SET heat_sp = 70.0")
    s3 = coldlimit.now_summary(conn, pd.Timestamp(now_dt), "America/New_York")
    assert s3["tonight"]["setpoint_f"] == 70.0

    # Changing weather forecast invalidates immediately
    with conn:
        conn.execute("UPDATE weather SET temp = 22.0 WHERE source = 'forecast'")
    s3b = coldlimit.now_summary(conn, pd.Timestamp(now_dt), "America/New_York")
    assert s3b["tonight"]["low_f"] == 22.0

    # Changing model_fit invalidates immediately
    _seed_cold_limit(conn, now_ts + 10, limit_f=25.5, limit_kind="cannot_hold")
    s4 = coldlimit.now_summary(conn, pd.Timestamp(now_dt), "America/New_York")
    assert s4["limit"]["limit_f"] == 25.5 and s4["limit"]["limit_kind"] == "cannot_hold"
    conn.close()
