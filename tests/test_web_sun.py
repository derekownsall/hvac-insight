"""Task 18: the Sun page and its API, and the sun card on Now."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import config, db
from hvac.analysis import engine, solar
from hvac.analysis.frames import load_days
from hvac.analysis.stats import AnalysisResult
from test_solar import ALTERNATING, START, STRONG_SUN
from test_web_core import FakeCollector, make_client

T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
DAYS = 50


@pytest.fixture(scope="module")
def sun_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("sun") / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        house = synth.House(aperture=dict(STRONG_SUN), gains_btuh=3000.0)
        wx = synth.make_weather(DAYS, START, seed=3, mean_f=32.5, swing_f=10, cloudy_days=ALTERNATING, wind_mph=6.0)
        wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        synth.write_to_db(conn, synth.simulate(house, wx, sp), wx)
        engine.run_nightly(conn, T0 + timedelta(days=DAYS))
    finally:
        conn.close()
    return path


@pytest.fixture
def empty_path(tmp_path):
    path = tmp_path / "empty.sqlite3"
    db.connect(path).close()
    return path


def test_sun_page_and_api_with_data(sun_db):
    c = make_client(sun_db, FakeCollector(), now=T0 + timedelta(days=DAYS))
    page = c.get("/sun")
    assert page.status_code == 200 and "NaN" not in page.text and 'href="/sun"' in page.text
    r = c.get("/api/sun")
    assert r.status_code == 200 and "NaN" not in r.text
    j = r.json()
    assert j["solar"]["ok"] and j["solar"]["values"]["sun_coef"] < 0
    assert j["seasons"]["heating"]["ok"] and j["seasons"]["cooling"]["ok"] is False
    assert j["labels"] == {"n": "north", "e": "east", "s": "south", "w": "west"} and j["front_bearing"] is None
    assert j["pairs"]["ok"] and j["pairs"]["values"]["runtime_diff_min"] > 0 and len(j["pair_rows"]) == j["pairs"]["n"]
    assert len(j["profile"]["clear"]) == 24 and j["overshoot_f"]["clear"] is not None
    assert j["night"]["ok"] and j["night"]["values"]["heat_loss_index"] > 0 and j["all_day"]["ok"]
    # rc is stubbed to a refusal in the suite: the walls say why instead of showing nothing
    assert j["walls"]["rows"] == [] and j["walls_reason"]
    assert j["today"]["sun_kwh"] is not None and j["today"]["sun_kwh"] >= 0


def test_sun_api_walls_and_labels_follow_the_settings(sun_db, tmp_path):
    import shutil

    path = tmp_path / "copy.sqlite3"
    shutil.copy(sun_db, path)
    conn = db.connect(path)
    try:
        config.set_setting(conn, "house_front_bearing", "180")
        rc = AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B",
                            values={"a_s": 0.01, "a_e": 0.004, "aperture_ft2_s": 40.0, "aperture_ft2_e": 15.0},
                            intervals={"a_s": (0.008, 0.012), "a_e": (0.003, 0.005)})
        end = T0 + timedelta(days=DAYS)
        fresh = solar.solar_summary(load_days(conn, T0, end), rc, None, None)  # stored without a bearing: labels must still follow the setting
        assert fresh.ok and set(fresh.details["walls"]) == {"s", "e"}
        engine._save(conn, "solar", fresh, int(T0.timestamp()), int(end.timestamp()) + 3600, 0)
    finally:
        conn.close()
    j = make_client(path, FakeCollector(), now=T0 + timedelta(days=DAYS)).get("/api/sun").json()
    assert j["front_bearing"] == 180 and j["labels"]["s"] == "front" and j["labels"]["e"] == "left"
    assert j["walls_reason"] is None
    rows = {r["wall"]: r for r in j["walls"]["rows"]}
    assert j["walls"]["unit"] == "ft²" and rows["s"]["label"] == "front" and rows["s"]["value"] == 40.0 and rows["e"]["label"] == "left"
    assert [r["wall"] for r in j["walls"]["rows"]] == ["e", "s"]  # compass order


def test_sun_api_walls_without_square_feet(sun_db, tmp_path):
    import shutil

    path = tmp_path / "copy2.sqlite3"
    shutil.copy(sun_db, path)
    conn = db.connect(path)
    try:
        rc = AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values={"a_s": 0.01}, intervals={"a_s": (0.008, 0.012)})
        end = T0 + timedelta(days=DAYS)
        engine._save(conn, "solar", solar.solar_summary(load_days(conn, T0, end), rc, None, None), 0, int(end.timestamp()) + 3600, 0)
    finally:
        conn.close()
    j = make_client(path, FakeCollector(), now=T0 + timedelta(days=DAYS)).get("/api/sun").json()
    row = j["walls"]["rows"][0]
    assert "W/m²" in j["walls"]["unit"] and row["value"] == pytest.approx(10.0) and row["lo"] == pytest.approx(8.0)


def test_sun_page_with_empty_db(empty_path):
    c = make_client(empty_path, FakeCollector())
    assert c.get("/sun").status_code == 200
    r = c.get("/api/sun")
    assert r.status_code == 200 and "NaN" not in r.text and "Traceback" not in r.text
    j = r.json()
    for key in ("solar", "pairs", "night"):
        assert j[key]["ok"] is False and j[key]["message"].startswith("not enough data yet")
    assert j["walls"]["rows"] == [] and j["pair_rows"] == [] and j["profile"] == {"clear": None, "cloudy": None}
    assert j["today"] == {"sun_kwh": None, "sun_saved_min": None}


def test_now_has_the_sun_saved_today(sun_db):
    from zoneinfo import ZoneInfo

    now = T0 + timedelta(days=DAYS - 1, hours=21)  # late evening of a sunny day: the day's sun has come in
    j = make_client(sun_db, FakeCollector(), now=now).get("/api/now").json()
    sun = j["sun"]
    assert sun["sun_kwh"] is not None and sun["sun_kwh"] > 0
    conn = db.connect(sun_db)
    try:
        cp = engine.latest(conn, "cp_heat")
        model_sun = solar.sun_for_model_kwh(conn, ZoneInfo("America/New_York"), now, cp)
    finally:
        conn.close()
    coef = cp.values["sun_coef"]
    assert coef < 0 and model_sun is not None and sun["sun_saved_min"] == pytest.approx(-coef * model_sun)
    empty = make_client(sun_db, FakeCollector(), now=T0 - timedelta(days=30)).get("/api/now").json()["sun"]
    assert empty["sun_saved_min"] is None


def test_sun_saved_is_labelled_same_day_only(empty_path):
    """Final review D M5: the daily coefficient only sees the same day's saving; the pages say so."""
    js = make_client(empty_path, FakeCollector()).get("/static/app.js").text
    assert js.count("same-day effect only") >= 2
