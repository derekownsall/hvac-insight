"""Task 25: the what-if planner on a canned thermal fit (the real fit takes minutes) and a synthetic typical year."""
import asyncio
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hvac import db, runner
from hvac.analysis import rc_model, whatif
from hvac.analysis.stats import AnalysisResult
from hvac.web import app as webapp
from hvac.weather.store import WEATHER_COLUMNS
from hvac.weather.typical_year import store_typical_year
from test_coldlimit import canned_fit, canned_result
from test_web_jobs import poll

DRAWS = 6
SP = {"heat_sp": 68.0, "cool_sp": 76.0, "tz": "America/New_York"}


def cool_fit() -> rc_model.RCFit:
    f = canned_fit()
    p = dict(f.params, q0=-8.0, q1=-0.02, g_night=0.1, g_morning=0.1, g_day=0.1, g_evening=0.1)
    return dataclasses.replace(f, params=p, mode="cool")


def typical_year(mean=48.0, annual=28.0) -> pd.DataFrame:
    idx = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    h = np.arange(8760)
    frame = pd.DataFrame(0.0, index=idx, columns=WEATHER_COLUMNS)
    frame["temp"] = mean - annual * np.cos((h - 400) / 8760 * 2 * np.pi) + 7 * np.sin((h % 24 - 9) / 24 * 2 * np.pi)
    frame["wind"] = 6.0
    return frame


@pytest.fixture(scope="module")
def year():
    return typical_year()


@pytest.fixture(scope="module")
def insulation(year):
    return whatif.whatif(canned_fit(), cool_fit(), year, whatif.PRESETS["attic_insulation"], SP, n_draws=DRAWS)


def test_presets_match_the_plan():
    assert whatif.PRESETS["attic_insulation"] == {"k_ua": -0.15}
    assert whatif.PRESETS["new_windows"]["k_inf"] == -0.10 and len(whatif.PRESETS["new_windows"]) == 6
    assert whatif.PRESETS["heat_pump_capacity_plus_10"] == {"q0": 0.10, "q1": 0.10}


def test_whatif_insulation_reduces_heating(insulation):
    r = insulation
    assert r.ok and r.kind == "whatif"
    v = r.values
    assert v["heating_change_pct"] < -3 and v["heating_hours_new"] < v["heating_hours_base"]
    assert 500 < v["heating_hours_base"] < 6000
    assert "estimate" in r.details["note"].lower() and "independent" in r.details["note"]
    lo, hi = r.intervals["heating_change_pct"]
    assert lo <= v["heating_change_pct"] <= hi
    # less loss: a colder cold limit and a longer hold time
    assert v["cold_limit_new"] < v["cold_limit_base"]
    assert v["hold_time_new"] > v["hold_time_base"] > 0
    # cooling is simulated too, and the summer peak is a busy day
    assert v["cooling_hours_base"] > 0 and 0 < v["summer_peak_runtime_base"] <= 24
    assert v["cooling_change_pct"] < 0 and v["summer_peak_runtime_new"] <= v["summer_peak_runtime_base"]


def test_whatif_zero_change_is_zero(year):
    r = whatif.whatif(canned_fit(), None, year, {"k_ua": 0.0, "q0": 0.0}, SP, n_draws=3)
    assert r.ok and abs(r.values["heating_change_pct"]) < 0.5
    assert r.values["cold_limit_new"] == pytest.approx(r.values["cold_limit_base"])
    assert r.values["hold_time_new"] == pytest.approx(r.values["hold_time_base"])


def test_whatif_without_cooling_fit_says_why(year):
    r = whatif.whatif(canned_fit(), None, year, {"k_ua": -0.1}, SP, n_draws=3)
    assert r.ok and r.values["cooling_hours_base"] is None and r.values["summer_peak_runtime_new"] is None
    assert "rc_cool" in r.details["cooling_reason"]
    assert r.values["heating_change_pct"] < 0


def test_whatif_more_capacity_lowers_the_cold_limit(year):
    r = whatif.whatif(canned_fit(), None, year, whatif.PRESETS["heat_pump_capacity_plus_10"], SP, n_draws=3)
    assert r.values["cold_limit_new"] < r.values["cold_limit_base"]


def test_whatif_refuses_without_rc_fit(year):
    r = whatif.whatif(None, None, year, {"k_ua": -0.1}, SP)
    assert not r.ok and "heating thermal model" in r.refusal and r.grade == "insufficient"


def test_whatif_refuses_without_typical_year_or_with_bad_changes(year):
    empty = year.iloc[0:0]
    assert "typical weather year" in whatif.whatif(canned_fit(), None, empty, {"k_ua": -0.1}, SP).refusal
    assert "cannot be changed" in whatif.whatif(canned_fit(), None, year, {"c_off": 0.1}, SP).refusal
    assert "above -1" in whatif.whatif(canned_fit(), None, year, {"k_ua": -1.0}, SP).refusal


def test_change_of_a_zero_parameter_is_flagged(year):
    fit = canned_fit()
    fit = dataclasses.replace(fit, params=dict(fit.params, k_inf=0.0))  # what a fit without a wind term stores
    r = whatif.whatif(fit, None, year, whatif.PRESETS["air_sealing"], SP, n_draws=3)
    assert r.details["no_effect"] and abs(r.values["heating_change_pct"]) < 0.5


def test_merge_changes():
    assert whatif.merge_changes("air_sealing", {"k_ua": -0.05}) == {"k_inf": -0.25, "k_ua": -0.05}
    with pytest.raises(ValueError):
        whatif.merge_changes("nope", None)


# ---- the API and page ---------------------------------------------------------------------------------------
def client(path):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx, now=lambda: pd.Timestamp("2027-03-01", tz="UTC").to_pydatetime()), raise_server_exceptions=False)


def test_api_and_page_with_empty_db(tmp_path):
    path = tmp_path / "empty.sqlite3"
    db.connect(path).close()
    c = client(path)
    g = c.get("/api/whatif").json()
    assert g["ready"] is False and g["message"].startswith("not enough data yet") and "attic_insulation" in g["presets"]
    status, j = poll(c, "/api/whatif", {"preset": "attic_insulation"})
    assert status == 200 and j["ok"] is False and j["message"].startswith("not enough data yet")
    page = c.get("/whatif")
    assert page.status_code == 200 and "NaN" not in page.text
    assert ("/whatif", "What-if") in webapp.registered_pages()
    assert c.post("/api/whatif", json={"preset": "nope"}).status_code == 422
    assert c.post("/api/whatif", json={"changes": {"k_ua": "x"}}).status_code == 422


def test_api_post_runs_the_planner(tmp_path, monkeypatch, year):
    from hvac.analysis import engine

    path = tmp_path / "w.sqlite3"
    conn = db.connect(path)
    store_typical_year(conn, year, {})
    conn.close()
    stored = canned_result()
    monkeypatch.setattr(engine, "latest", lambda c, kind: stored if kind == "rc_heat" else None)
    monkeypatch.setattr(whatif, "N_DRAWS", 4)
    c = client(path)
    assert c.get("/api/whatif").json()["ready"] is True
    first = c.post("/api/whatif", json={"preset": "attic_insulation", "heat_sp": 70, "cool_sp": 75})
    assert first.status_code in (200, 202) and first.json()["job"]       # runs as a background job
    status, j = poll(c, "/api/whatif", {"preset": "attic_insulation", "heat_sp": 70, "cool_sp": 75})
    assert status == 200 and j["ok"] and j["job"] == first.json()["job"], j
    assert j["values"]["heating_change_pct"] < 0 and j["values"]["cooling_hours_base"] is None
    assert j["details"]["setpoints"]["heat_sp"] == 70 and "cooling_reason" in j["details"]
    json.loads(json.dumps(j, allow_nan=False))


# ---- final review C, M1: draws follow the full covariance ---------------------------------------------------
def test_draws_follow_the_stored_correlations(year):
    f = canned_fit()
    i, j = rc_model.P["k_ua"], rc_model.P["q0"]
    cov = np.zeros((len(rc_model.PARAM_NAMES),) * 2)
    sd_k, sd_q = 0.05 * f.params["k_ua"], 0.05 * f.params["q0"]
    cov[i, i], cov[j, j] = sd_k**2, sd_q**2
    cov[i, j] = cov[j, i] = 0.9 * sd_k * sd_q
    g = dataclasses.replace(f, cov=cov)
    d = whatif._draws(g, 2000, 0)
    assert np.corrcoef(d[:, i], d[:, j])[0, 1] == pytest.approx(0.9, abs=0.05)
    assert whatif._has_correlations(g) and not whatif._has_correlations(f)
    r = whatif.whatif(g, None, year, {"k_ua": -0.1}, SP, n_draws=3)
    assert "covariance" in r.details["note"]
