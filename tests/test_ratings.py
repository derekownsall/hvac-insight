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
