"""Tests for daily SmartHub kW regression, 7-day forecast cost strip, pre-heat advisor, and /report."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hvac import config, cost, db
from hvac.analysis import engine, forecast_strip
from hvac.analysis.stats import AnalysisResult
from hvac.sources import smarthub
from hvac.web.app import create_app


def _mem_conn():
    conn = db.connect(":memory:")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "electricity_price", "0.12")
    config.set_setting(conn, "rated_btuh_47", "26000")
    config.set_setting(conn, "hspf2", "9.7")
    return conn


def test_import_daily_csv_and_cost_fallback():
    conn = _mem_conn()
    # Before daily import, power_draw falls back to rated (~2.68 kW)
    rated = cost.power_draw(conn)
    assert rated is not None and rated["kw"] == pytest.approx(26000 / 9.7 / 1000, rel=1e-3)

    # Seed 20 complete heating days with true baseload = 40 kWh, hp_kw = 1.80 kW
    base = date(2026, 11, 15)
    csv_lines = ["date,kwh"]
    for i in range(20):
        d = (base + timedelta(days=i)).isoformat()
        heat_h = 4.0 + (i % 10) * 1.4
        kwh = 40.0 + 1.80 * heat_h
        data = {"runtime_heat_min": heat_h * 60.0, "runtime_cool_min": 0.0, "out_mean": 35.0}
        conn.execute(
            "INSERT INTO day (date, data_json, coverage_pct) VALUES (?, ?, ?)",
            (d, json.dumps(data), 100.0),
        )
        csv_lines.append(f"{d},{kwh:.2f}")
    conn.commit()

    res = smarthub.import_any_csv(conn, "\n".join(csv_lines))
    assert res["granularity"] == "daily"
    assert res["days"] == 20
    est = res["hp_estimate"]
    assert est is not None
    assert est["n_days"] == 20
    assert est["avg_hp_kw"] == pytest.approx(1.80, abs=0.05)
    assert est["r2"] > 0.99

    # Now cost.power_draw uses utility_hp_kw instead of rated
    draw = cost.power_draw(conn)
    assert draw is not None
    assert draw["kw"] == pytest.approx(1.80, abs=0.05)
    assert "utility daily kWh" in draw["source"]


def test_forecast_7d_and_preheat_advisor():
    conn = _mem_conn()
    config.set_setting(conn, "utility_hp_kw", "1.75")

    # Store a simple cp_heat and cold_limit_emp result
    cp = AnalysisResult(
        kind="cp_heat", ok=True, n=25, grade="B",
        values={"heat_loss_index": 20.0, "balance_point": 60.0, "b0": 10.0},
        intervals={"heat_loss_index": (18.0, 22.0)},
        metrics={"r2": 0.9},
        details={"terms": [], "sun_col": "sun_kwh", "sun_ref": 0.0},
    )
    cl = AnalysisResult(
        kind="cold_limit_emp", ok=True, n=120, grade="B",
        values={"limit_f": 23.0, "cannot_hold_f": 23.0},
        intervals={"limit_f": (21.0, 25.0)},
        metrics={},
        details={"limit_kind": "cannot_hold"},
    )
    now_s = int(datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc).timestamp())
    engine._save(conn, "cp_heat", cp, now_s - 30 * 86400, now_s, now_s)
    engine._save(conn, "cold_limit_emp", cl, now_s - 30 * 86400, now_s, now_s)

    # Seed 7 days of hourly forecast weather starting 2026-12-21 00:00 EST
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    start_ts = int(datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc).timestamp())
    daily_lows = [20.0, 26.0, 35.0, 40.0, 42.0, 38.0, 34.0]
    daily_highs = [42.0, 45.0, 50.0, 55.0, 56.0, 52.0, 48.0]
    for d_idx in range(7):
        lo, hi = daily_lows[d_idx], daily_highs[d_idx]
        for h in range(24):
            ts = start_ts + (d_idx * 24 + h) * 3600
            temp = lo + (hi - lo) * (0.5 - 0.5 * np.cos(2 * np.pi * h / 24.0))
            conn.execute(
                "INSERT INTO weather (ts, resolution, source, temp, wind, ghi) VALUES (?, '1h', 'forecast', ?, 6.0, 100.0)",
                (ts, float(temp)),
            )
    conn.commit()

    fc = forecast_strip.forecast_7d(conn, now, "America/New_York")
    assert fc["ok"] is True
    assert len(fc["days"]) == 7
    assert fc["days"][0]["label"] == "Today"
    assert fc["days"][0]["risk"] == "problem"   # 20°F <= 23°F
    assert fc["days"][1]["risk"] == "caution"   # 26°F <= 28°F
    assert fc["days"][2]["risk"] == "ok"
    assert fc["total_heat_h"] > 0
    assert fc["total_cost"] > 0

    adv = forecast_strip.preheat_advisor(conn, now, "America/New_York", fc)
    assert adv is not None
    assert adv["level"] == "preheat"
    assert adv["status"] == "problem"
    assert "Pre-heat" in adv["headline"]

    # Summer weather -> advisor returns None
    summer_fc = {"ok": True, "days": [{"label": "Today", "low_f": 68.0, "high_f": 88.0}], "cold_limit_f": 23.0}
    assert forecast_strip.preheat_advisor(conn, now, "America/New_York", summer_fc) is None


def test_report_page_and_api(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    conn = db.connect(str(db_path))
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "floor_area_sqft", "2000")
    config.set_setting(conn, "nws_station", "KORD")
    conn.close()

    class Ctx:
        collector = None
        http = None
        @staticmethod
        def conn_factory():
            return db.connect(str(db_path))

    app = create_app(Ctx(), now=lambda: datetime(2026, 12, 21, 17, 0, tzinfo=timezone.utc))
    client = TestClient(app)

    r_api = client.get("/api/report")
    assert r_api.status_code == 200
    body = r_api.json()
    assert body["meta"]["floor_area_sqft"] == 2000.0
    assert body["meta"]["station"] == "KORD"

    r_html = client.get("/report")
    assert r_html.status_code == 200
    assert "House &amp; Heat-Pump Summary Report" in r_html.text
    assert "2000 sq ft" in r_html.text
    assert "/static/report.js" in r_html.text


def test_n1_p14_forecast_bucketing_tb_gate_modulation_and_preheat_tau():
    conn = _mem_conn()
    config.set_setting(conn, "utility_hp_kw", "2.0")
    config.set_setting(conn, "rated_btuh_17", "20000")
    config.set_setting(conn, "rated_btuh_5", "18000")
    config.set_setting(conn, "cop_5f", "2.0")

    cp = AnalysisResult(
        kind="cp_heat", ok=True, n=30, grade="B",
        values={"heat_loss_index": 20.0, "balance_point": 58.0, "b0": 15.0, "sun_coef": -10.0},
        details={"terms": ["sun"], "sun_col": "sun_kwh", "sun_ref": 2.0, "flat_region_observed": False},
    )
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    now_s = int(now.timestamp())
    engine._save(conn, "cp_heat", cp, now_s - 30 * 86400, now_s, now_s)

    # Day 0 (Today, 2026-12-21 EST): cold 15 F; Day 1 (Tomorrow): mild 65 F >= Tb (must gate to 0.0 h, $0.00)
    # Midnight end-of-hour 2026-12-22 05:00 UTC ends Day 0 (23:00-24:00 EST), NOT Day 1!
    day0_start = int(datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc).timestamp())  # 01:00 EST end-of-hour
    for h in range(24):
        conn.execute(
            "INSERT INTO weather (ts, resolution, source, temp, wind, ghi) VALUES (?, '1h', 'forecast', 15.0, 5.0, 0.0)",
            (day0_start + h * 3600,),
        )
    for h in range(24):
        conn.execute(
            "INSERT INTO weather (ts, resolution, source, temp, wind, ghi) VALUES (?, '1h', 'forecast', 65.0, 5.0, 100.0)",
            (day0_start + (24 + h) * 3600,),
        )
    conn.commit()

    fc = forecast_strip.forecast_7d(conn, now, "America/New_York")
    assert fc["ok"] is True
    assert fc["days"][0]["date"] == "2026-12-21" and fc["days"][0]["low_f"] == pytest.approx(15.0)
    assert fc["days"][1]["date"] == "2026-12-22" and fc["days"][1]["low_f"] == pytest.approx(65.0)
    assert fc["days"][1]["heat_h"] == 0.0 and fc["days"][1]["est_cost"] == 0.0
    # Inverter modulation: at 15 F (< 40 F reference), kW factor > 1.0 so cost > flat heat_h * 2.0 * 0.12
    flat_cost = round(fc["days"][0]["heat_h"] * 2.0 * 0.12, 2)
    assert fc["days"][0]["est_cost"] > flat_cost

    # P-14: Low-mass home (tau_h = 3.0 < 5.0) skips afternoon pre-heat banking and advises holding steady instead
    rc_low = AnalysisResult(kind="rc_heat", ok=True, n=20, grade="B", values={"tau_h": 3.0}, details={"structure": "2R2C"})
    engine._save(conn, "rc_heat", rc_low, now_s - 20 * 86400, now_s, now_s)
    snap_fc = {"ok": True, "cold_limit_f": 25.0, "days": [{"label": "Today", "low_f": 18.0, "high_f": 40.0}]}
    adv_low = forecast_strip.preheat_advisor(conn, now, "America/New_York", snap_fc)
    assert adv_low is not None and adv_low["level"] == "hold_steady" and "Hold steady" in adv_low["headline"]

    # Cross-day warm Today (high 52, low 42 -> 10 F swing) followed by cold Tomorrow (high 34, low 27 -> 7 F swing)
    # must NOT falsely trigger a >= 14 F diurnal-swing preheat from crossing Today's 52 F with Tomorrow's 27 F
    rc_high = AnalysisResult(kind="rc_heat", ok=True, n=20, grade="B", values={"tau_h": 12.0}, details={"structure": "2R2C"})
    engine._save(conn, "rc_heat", rc_high, now_s - 10 * 86400, now_s + 1, now_s + 1)
    cross_fc = {
        "ok": True,
        "cold_limit_f": 24.0,
        "days": [
            {"label": "Today", "low_f": 42.0, "high_f": 52.0},
            {"label": "Tomorrow", "low_f": 27.0, "high_f": 34.0},
        ],
    }
    adv_cross = forecast_strip.preheat_advisor(conn, now, "America/New_York", cross_fc)
    assert adv_cross is not None and adv_cross["level"] != "preheat"
