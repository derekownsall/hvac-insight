"""Tests for standards-backed equipment & house envelope scorecard."""
from __future__ import annotations

import json

from hvac import config, db
from hvac.analysis import ratings


def _put_fit(conn, kind: str, grade: str, values: dict, details: dict | None = None):
    conn.execute(
        "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (
            kind, 1794805200, 1797663600,
            json.dumps(values), "{}",
            json.dumps({"ok": True, "n": 26, "details": details or {}}),
            grade, 1797663600,
        ),
    )
    conn.commit()


def test_scorecard_empty_db_reports_waiting_honestly():
    conn = db.connect(":memory:")
    card = ratings.scorecard(conn)
    assert [x["id"] for x in card["equipment"]] == ["efficiency", "cycling", "design_margin"]
    assert [x["id"] for x in card["house"]] == ["envelope"]
    assert all(x["status"] == "waiting" for x in card["equipment"] + card["house"])


def test_scorecard_energy_star_cold_climate_and_cycling():
    conn = db.connect(":memory:")
    config.set_setting(conn, "seer2", "16.5")
    config.set_setting(conn, "hspf2", "9.5")
    config.set_setting(conn, "cop_5f", "1.9")
    config.set_setting(conn, "rated_btuh_47", "26000")
    config.set_setting(conn, "rated_btuh_5", "21600")
    _put_fit(conn, "equipment", "C", {"cycles_per_hour": 0.97, "share_under_10min": 0.28})
    card = ratings.scorecard(conn)
    eff = next(x for x in card["equipment"] if x["id"] == "efficiency")
    cyc = next(x for x in card["equipment"] if x["id"] == "cycling")
    assert eff["status"] == "ok"
    assert "Cold Climate" in eff["label_tech"]
    assert cyc["status"] == "ok"
    assert "0.97" in cyc["detail_tech"]


def test_scorecard_house_envelope_iecc_zone_4_and_design_margin():
    conn = db.connect(":memory:")
    config.set_setting(conn, "floor_area_sqft", "2000")
    config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 16.0}))
    _put_fit(conn, "rc_heat", "B", {"ua_btuh_per_f": 500.0})
    _put_fit(conn, "cold_limit_emp", "C", {"limit_f": 28.0}, {"limit_kind": "continuous_run"})
    card = ratings.scorecard(conn)
    env = card["house"][0]
    dm = next(x for x in card["equipment"] if x["id"] == "design_margin")
    # 500 * (68 - 16) / 2000 = 13.0 BTU/h·ft² -> tight / high-performance
    assert env["status"] == "ok"
    assert "13.0" in env["detail_tech"]
    assert dm["status"] == "caution"
    assert "continuous-run" in dm["label_tech"]


def test_p9_scorecard_active_cph_dynamic_zone_and_manufactured_hud():
    conn = db.connect(":memory:")
    config.set_setting(conn, "floor_area_sqft", "1400")
    config.set_setting(conn, "housing_type", "manufactured_hud")
    config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 8.0, "hdd65_annual": 5800.0}))
    # UA = 750 BTU/(h*F) on 1400 sqft -> 0.536 BTU/(h*F*ft2): typical for HUD (<= 0.68), would be leaky for site-built (> 0.50)
    _put_fit(conn, "rc_heat", "B", {"ua_btuh_per_f": 750.0})
    # cycles_per_active_hour = 2.1 (healthy <= 3.0) preferred over legacy cycles_per_hour = 4.9
    _put_fit(conn, "equipment", "B", {"cycles_per_active_hour": 2.1, "cycles_per_hour": 4.9, "share_under_10min": 0.15})
    card = ratings.scorecard(conn)
    cyc = next(x for x in card["equipment"] if x["id"] == "cycling")
    env = card["house"][0]
    assert cyc["status"] == "ok" and "2.10 starts/hr in part-load weather" in cyc["detail_tech"]
    assert env["status"] == "caution"
    assert "HUD Zone III" in env["label_tech"]
    assert "underbelly wrap, skirting air-sealing, and crossover duct sealing pay off most" in env["detail_plain"]
    assert "HUD 24 CFR 3280 (Zone III)" in card["standards"]

    # Site-built dynamic IECC zone from hdd65_annual = 6200 -> IECC Zone 5
    config.set_setting(conn, "housing_type", "site_built")
    config.set_setting(conn, "normals_json", json.dumps({"design_temp_99": 5.0, "hdd65_annual": 6200.0}))
    card_site = ratings.scorecard(conn)
    assert "IECC Climate Zone 5" in card_site["standards"]
    assert card_site["house"][0]["status"] == "problem"
