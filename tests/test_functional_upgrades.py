"""Regression tests for functional upgrades: RC usable_fit/lag, alerts, Alert Center, thermostat diagnostics,
filter tracker, bill editing, and cycle CSV export."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
from fastapi.testclient import TestClient

from hvac import alerts, config, db
from hvac.analysis import rc_model
from hvac.analysis.stats import AnalysisResult
from hvac.web.api_equipment import build_equipment
from hvac.web.api_setbacks import _preset_names
from hvac.web.app import create_app


def _make_app(tmp_path):
    db_path = tmp_path / "hvac.sqlite3"
    conn = db.connect(db_path)
    conn.close()

    class Ctx:
        collector = None
        http = None

        @staticmethod
        def conn_factory():
            return db.connect(db_path)

    return db_path, create_app(Ctx(), now=lambda: datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc))


def test_rc_usable_fit_rejects_insufficient_and_preserves_run_lag():
    bad = AnalysisResult(
        kind="rc_heat", ok=True, grade="insufficient", n=20,
        values={"k_ua": 0.06, "q0": 0.2, "q1": -0.34, "tau_h": 66.0},
        details={"structure": "2R2C", "run_lag": 1},
    )
    assert rc_model.fit_from_result(bad, "heat") is not None
    assert rc_model.fit_from_result(bad, "heat").run_lag == 1
    assert rc_model.usable_fit(bad, "heat") is None

    good = AnalysisResult(
        kind="rc_heat", ok=True, grade="B", n=20,
        values={"k_ua": 0.09, "q0": 4.0, "q1": 0.22, "tau_h": 22.0},
        details={"structure": "2R2C", "run_lag": 1},
    )
    fit = rc_model.usable_fit(good, "heat")
    assert fit is not None
    assert fit.run_lag == 1


def test_fmt_exc_never_blank():
    assert alerts.fmt_exc(TimeoutError()) == "TimeoutError"
    assert alerts.fmt_exc(ValueError("bad input")) == "ValueError: bad input"


def test_morning_digest_reports_mixed_day_and_partial_coverage(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "electricity_price", "0.12")
    config.set_setting(conn, "utility_hp_kw", "2.5")
    with conn:
        conn.execute(
            "INSERT INTO day(date, data_json, coverage_pct, excluded_reason) VALUES (?,?,?,?)",
            ("2026-12-22", json.dumps({"runtime_heat_min": 120.0, "runtime_cool_min": 180.0, "out_mean": 50.0}), 76.8, "coverage"),
        )
    now = datetime(2026, 12, 23, 13, 0, tzinfo=timezone.utc)
    a = alerts.morning_digest(conn, now)
    conn.close()
    assert a is not None
    assert "2h 00m heating + 3h 00m cooling" in a.message
    assert "77% data coverage" in a.message


def test_indoor_extreme_requires_two_consecutive_readings(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    t1 = pd.Timestamp(now - timedelta(minutes=10))
    t2 = pd.Timestamp(now - timedelta(minutes=2))
    idx = pd.DatetimeIndex([t1, t2])
    with conn:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,?,?)", (int(t2.timestamp()), "live", "{}"))

    # Single dip glitch -> no alert
    df_glitch = pd.DataFrame({"indoor_temp": [68.0, 49.0]}, index=idx)
    ctx_g = alerts.RuleContext(conn=conn, now=now, settings={"indoor_freeze_f": "52", "indoor_overheat_f": "88"}, collector_status={}, samples_24h=df_glitch)
    assert alerts.indoor_extreme(ctx_g) == []

    # Two consecutive freeze readings -> alert
    df_freeze = pd.DataFrame({"indoor_temp": [51.0, 50.0]}, index=idx)
    ctx_f = alerts.RuleContext(conn=conn, now=now, settings={"indoor_freeze_f": "52", "indoor_overheat_f": "88"}, collector_status={}, samples_24h=df_freeze)
    res = alerts.indoor_extreme(ctx_f)
    conn.close()
    assert len(res) == 1
    assert res[0].kind == "indoor_extreme"
    assert res[0].priority == 5


def test_filter_due_and_thermostat_diagnostics_and_preset_names(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    now = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)  # 10:00 EST (daytime)
    # Without any filter_change log entry, filter_due stays quiet
    ctx = alerts.RuleContext(conn=conn, now=now, settings={"tz": "America/New_York"}, collector_status={}, samples_24h=None)
    assert alerts.filter_due(ctx) == []

    # Log a filter change 100 days ago -> filter_due fires
    old_date = (now - timedelta(days=100)).date().isoformat()
    with conn:
        conn.execute("INSERT INTO log_entry(date, category, title, details) VALUES (?,?,?,?)", (old_date, "filter_change", "Replaced filter", ""))
    res = alerts.filter_due(ctx)
    assert len(res) == 1 and res[0].kind == "filter_due"

    # Thermostat diagnostics parses double-JSON-encoded last_config_json
    cfg = {
        "thresholdSettings": json.dumps({"advancedThresholdSettings": {"heatTemperatureDifference": 0, "compressorMinimumCycleOffTime": 1}}),
        "presets": json.dumps([{"id": 1, "title": "Home", "heatSetPoint": "68.0", "coolSetPoint": "72.0"}]),
    }
    config.set_setting(conn, "last_config_json", json.dumps(cfg))
    eq = build_equipment(conn, now)
    assert eq["filter_status"]["tracked"] is True and eq["filter_status"]["due"] is True
    assert eq["thermostat_config"] is not None
    assert eq["thermostat_config"]["presets"][0]["name"] == "Home"
    assert _preset_names(conn)["1"] == "Home"
    conn.close()


def test_analysis_stale_fires_on_error(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    now = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
    with conn:
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?,?)", (int((now - timedelta(days=5)).timestamp()), 68.0))
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?,?)", (int(now.timestamp()), 68.0))
    config.set_setting(conn, "last_analysis_run", json.dumps({"at": int(now.timestamp()), "error": "boom"}))
    ctx = alerts.RuleContext(conn=conn, now=now, settings={}, collector_status={}, samples_24h=None)
    res = alerts.analysis_stale(ctx)
    conn.close()
    assert len(res) == 1 and "boom" in res[0].message


def test_alert_center_api_and_bill_edit_and_cycles_csv(tmp_path):
    db_path, app = _make_app(tmp_path)
    client = TestClient(app)

    # Alert rules GET + PUT mute toggle
    r = client.get("/api/alerts/rules")
    assert r.status_code == 200
    kinds = [x["kind"] for x in r.json()["rules"]]
    assert "indoor_extreme" in kinds and "filter_due" in kinds and "daily_digest" in kinds

    r = client.put("/api/alerts/rules/humidity", json={"muted": True})
    assert r.status_code == 200 and r.json()["rule"]["muted"] is True
    r = client.put("/api/alerts/rules/humidity", json={"muted": False})
    assert r.status_code == 200 and r.json()["rule"]["muted"] is False

    # Bill POST + PUT edit (residual tax = 137.5 - 100 - 25 = 12.5; prorated energy = 110 -> 0.11 $/kWh)
    r = client.post("/api/bills", json={"start_date": "2026-11-01", "end_date": "2026-12-01", "kwh": 1000, "energy_charges": 100.0, "fixed_charges": 25.0, "total": 137.5})
    assert r.status_code == 201
    bid = r.json()["bill"]["id"]
    # Tax proration: 100 + 12.5 * (100/125) = 110 -> 0.11 $/kWh
    assert abs(r.json()["bill"]["price_per_kwh"] - 0.11) < 1e-4

    r2 = client.put(f"/api/bills/{bid}", json={"start_date": "2026-11-01", "end_date": "2026-12-01", "kwh": 1200, "energy_charges": 120.0})
    assert r2.status_code == 200 and r2.json()["bill"]["kwh"] == 1200

    # Cycles CSV export
    conn = db.connect(db_path)
    with conn:
        conn.execute(
            "INSERT INTO cycle(start_ts, end_ts, mode, aux, indoor_start, indoor_end, out_temp, setpoint, complete) VALUES (?,?,?,?,?,?,?,?,?)",
            (int(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc).timestamp()),
             int(datetime(2026, 12, 23, 12, 20, tzinfo=timezone.utc).timestamp()),
             "heat", 0, 67.0, 68.0, 38.0, 68.0, 1),
        )
    conn.close()
    rc = client.get("/api/export/cycles.csv")
    assert rc.status_code == 200
    assert "start_local,end_local,duration_min" in rc.text
    assert ",20.0,heat,0," in rc.text
