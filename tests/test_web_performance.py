"""Task 13: the house performance page and its API."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import synth
from hvac import db
from hvac.analysis import engine, equipment
from hvac.analysis.stats import AnalysisResult
from hvac.web import api_performance
from test_equipment import save_window
from test_web_core import FakeCollector, make_client

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)


def build_db(path, days):
    conn = db.connect(path)
    try:
        wx = synth.make_weather(days, START, seed=1, mean_f=30, swing_f=12, noise_f=8.0)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        synth.write_to_db(conn, synth.simulate(synth.House(), wx, sp), wx)
        engine.run_nightly(conn, T0 + timedelta(days=days))
    finally:
        conn.close()


@pytest.fixture(scope="module")
def db10(tmp_path_factory):
    path = tmp_path_factory.mktemp("p10") / "hvac.sqlite3"
    build_db(path, 10)
    return path


@pytest.fixture(scope="module")
def db45(tmp_path_factory):
    path = tmp_path_factory.mktemp("p45") / "hvac.sqlite3"
    build_db(path, 45)
    return path


def client_for(path, days):
    return make_client(path, FakeCollector(), now=T0 + timedelta(days=days))


def card(j, kind):
    return next(c for c in j["cards"] if c["kind"] == kind)


def test_performance_cards_and_refusals(db10, db45):
    r = client_for(db10, 10).get("/api/performance")
    assert r.status_code == 200 and "NaN" not in r.text
    heat = card(r.json(), "cp_heat")["result"]
    # 10 days: an early estimate (details.early), not a refusal; the cooling card still refuses with a readable reason
    assert heat["ok"] is True and heat["grade"] in ("C", "insufficient") and heat["values"]["heat_loss_index"] > 0
    cool = card(r.json(), "cp_cool")["result"]
    assert cool["ok"] is False and "21" in cool["refusal"] and cool["message"].startswith("not enough data")
    j = client_for(db45, 45).get("/api/performance").json()
    heat = card(j, "cp_heat")["result"]
    assert heat["ok"] is True and heat["values"]["heat_loss_index"] > 0
    assert heat["grade"] in "ABC" and heat["intervals"]["heat_loss_index"][0] < heat["intervals"]["heat_loss_index"][1]
    assert [c["kind"] for c in j["cards"]][:3] == ["cp_heat", "cp_cool", "cp_5p"]
    for c in j["cards"]:  # every card is either numbers or a readable reason, never both missing
        assert c["result"]["ok"] or c["result"]["message"].startswith("not enough data")


def test_scatter_fit_line_and_trend(db45):
    j = client_for(db45, 45).get("/api/performance").json()
    days = j["scatter"]["days"]
    assert 40 <= len(days) <= 46 and all(d["out_mean"] is not None for d in days)
    assert any(d["runtime_heat_min"] for d in days)
    line = next(f for f in j["scatter"]["fit_lines"] if f["kind"] == "cp_heat")
    xs = [p[0] for p in line["points"]]
    assert xs == sorted(xs) and len(xs) > 10
    # the line follows the days: colder is more runtime
    assert line["points"][0][1] > line["points"][-1][1]
    trend = j["trends"]["cp_heat"]
    assert len(trend) >= 1 and trend[-1]["value"] > 0 and trend[-1]["lo"] <= trend[-1]["value"] <= trend[-1]["hi"]
    assert j["trends"]["cp_cool"] == []  # refused, so no points


def test_trend_is_monthly_in_local_time(tmp_path, monkeypatch):
    path = tmp_path / "t.sqlite3"
    conn = db.connect(path)
    conn.execute("INSERT INTO setting(key, value) VALUES ('tz', 'America/New_York')")
    conn.commit()
    ok = lambda v: AnalysisResult(  # noqa: E731
        kind="cp_heat", ok=True, n=30, grade="B", values={"heat_loss_index": v}, intervals={"heat_loss_index": (v - 1, v + 1)}
    )
    # 01:00 UTC on 1 March is still 28 February in New York; both February windows collapse to the later one
    for end, v in [("2027-02-10T12:00:00Z", 10.0), ("2027-03-01T01:00:00Z", 11.0), ("2027-03-20T12:00:00Z", 12.0)]:
        t = int(pd.Timestamp(end).timestamp())
        save_window(conn, "cp_heat", ok(v), t - 60 * 86400, t, t)
    trend = api_performance._trend(conn, "cp_heat", "heat_loss_index", api_performance.get_tz(conn))
    conn.close()
    assert [(p["date"], p["value"]) for p in trend] == [("2027-02-28", 11.0), ("2027-03-20", 12.0)]


def test_only_registered_kinds_get_cards(db45, monkeypatch):
    kinds = [c["kind"] for c in client_for(db45, 45).get("/api/performance").json()["cards"]]
    assert "rc_heat" in kinds and "normal_year" in kinds
    c = card(client_for(db45, 45).get("/api/performance").json(), "normal_year")
    assert c["title"] == "Normal year" and c["result"]["ok"] is False  # no typical year in this database: a reason, not an error
    assert "python -m hvac weather normals" in c["result"]["message"] and c["result"]["message"].startswith("not enough data yet")
    monkeypatch.delitem(engine.ANALYSES, "normal_year")
    kinds = [c["kind"] for c in client_for(db45, 45).get("/api/performance").json()["cards"]]
    assert "normal_year" not in kinds  # cards follow what is registered
    monkeypatch.setitem(engine.ANALYSES, "fresh_kind", lambda inp: AnalysisResult.refuse("fresh_kind", "no model yet"))
    c = card(client_for(db45, 45).get("/api/performance").json(), "fresh_kind")
    assert c["result"]["message"] == "not enough data yet: this analysis has not run yet"  # registered but never run


def test_never_run_kind_shows_a_reason(tmp_path, monkeypatch):
    path = tmp_path / "e.sqlite3"
    db.connect(path).close()
    c = make_client(path, FakeCollector(last_event_ts=None, connected=False))
    j = c.get("/api/performance").json()
    assert j["scatter"] == {"days": [], "fit_lines": []}
    assert all(not x["result"]["ok"] and x["result"]["message"] for x in j["cards"])
    r = c.get("/performance")
    assert r.status_code == 200 and "NaN" not in r.text and "Traceback" not in r.text
    assert ("/performance", "Performance") in __import__("hvac.web.app", fromlist=["x"]).registered_pages()


# ---- Task 17: thermal-model cards and the timeline overlay ------------------------------------------------
import shutil

import numpy as np

from hvac.analysis import rc_model as rc
from hvac.analysis.frames import load_samples
from hvac.weather.store import load_weather

RC_DAYS = 12
RC_NOW = T0 + timedelta(days=RC_DAYS)


def _setpoints(days: int) -> pd.Series:
    t0 = pd.Timestamp(START, tz="UTC")
    times, vals = [t0], [70.0]
    for d in range(days + 1):  # 66 F from 06:00 to 16:00 local (UTC-5): the daily swing separates the mass from the air
        base = t0 + pd.Timedelta(days=d)
        times += [base + pd.Timedelta(hours=11), base + pd.Timedelta(hours=21)]
        vals += [66.0, 70.0]
    return pd.Series(vals, index=pd.DatetimeIndex(times))


def _truth_fit(house: synth.House) -> rc.RCFit:
    """The synthetic house in the model's normalised form, with a diagonal 5% covariance, as if just fitted."""
    th = rc.default_params("heat")
    P, ca = rc.P, house.ca
    th[P["k_ua"]], th[P["k_inf"]] = house.ua / ca, house.ua_inf_per_mph / ca
    th[P["r_m"]], th[P["k_m"]] = house.cm / ca, 1 / (house.rm * ca)
    for w in "nesw":
        th[P[f"a_{w}"]] = synth.BTUH_PER_FT2_PER_WM2 * house.aperture[w] / ca
    th[P["a_roof"]] = synth.BTUH_PER_FT2_PER_WM2 * house.aperture["roof"] / ca
    for g in rc.GAIN_PARAMS:
        th[P[g]] = house.gains_btuh / ca
    q32 = house.q_hp(32.0)
    th[P["q0"]], th[P["q1"]] = q32 / ca, (house.q_hp(33.0) - q32) / ca
    th[P["c_off"]] = 0.0
    cov = np.diag((0.05 * np.abs(th) + 1e-4) ** 2)
    return rc.RCFit("2R2C_wind", {n: float(th[i]) for i, n in enumerate(rc.PARAM_NAMES)}, cov, 0.0, 0.0, 0, float("nan"), float("nan"),
                    rc._tau(th, "2R2C_wind"), True, "heat")


@pytest.fixture(scope="module")
def rc_world(tmp_path_factory):
    """A cold 12-day synthetic window, and the thermal-model result the engine would store for it: once with the
    rated capacities entered (anchored, absolute) and once without (relative). The optimiser is replaced by the true
    parameters, so everything else (inputs, anchoring, intervals, storage) is the real code and runs in a second."""
    house = synth.House()
    wx = synth.make_weather(RC_DAYS, START, seed=3, mean_f=8, swing_f=10)
    folder = tmp_path_factory.mktemp("rcweb")
    base = folder / "base.sqlite3"
    conn = db.connect(base)
    synth.write_to_db(conn, synth.simulate(house, wx, _setpoints(RC_DAYS)), wx)
    start, end = wx.index[0], wx.index[-1]
    x = rc.build_inputs(load_samples(conn, start, end), load_weather(conn, start - pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), "5min"),
                        start, end, "America/New_York", "heat")
    conn.close()
    fit = _truth_fit(house)
    rated = {f"rated_btuh_{t}": str(house.q_hp(t)) for t in (47, 17, 5)}
    mp = pytest.MonkeyPatch()
    mp.setattr(rc, "select_structure", lambda x_, n_starts=8, seed=0, structures=None: fit)
    mp.setattr(rc, "MIN_IDLE_STRETCHES", 1)
    try:
        absolute, relative = rc._analyse("rc_heat", x, rated, RC_DAYS), rc._analyse("rc_heat", x, {}, RC_DAYS)
    finally:
        mp.undo()
    paths = {"abs": folder / "abs.sqlite3", "rel": folder / "rel.sqlite3"}
    t = int(RC_NOW.timestamp())
    for key, result in (("abs", absolute), ("rel", relative)):
        shutil.copy(base, paths[key])
        c = db.connect(paths[key])
        engine._save(c, "rc_heat", result, t - 12 * 86400, t, t)
        c.close()
    return {"house": house, "fit": fit, "x": x, "rated": rated, "paths": paths, "abs": absolute, "rel": relative}


def rc_card(world, key):
    j = make_client(world["paths"][key], FakeCollector(), now=RC_NOW).get("/api/performance")
    assert j.status_code == 200 and "NaN" not in j.text
    return card(j.json(), "rc_heat")


def test_rc_cards_relative_vs_absolute(rc_world):
    house = rc_world["house"]
    assert rc_world["abs"].ok and rc_world["rel"].ok
    a, r = rc_card(rc_world, "abs"), rc_card(rc_world, "rel")
    for c in (a, r):
        assert c["title"] == "Thermal model (heating)" and c["result"]["ok"]
        tau = c["fields"][0]
        assert (tau["key"], tau["unit"]) == ("tau_h", "hours")
        assert c["result"]["values"]["tau_h"] == pytest.approx(rc._tau(rc_world["fit"].theta(), "2R2C_wind"))
        assert c["rc"]["structure"]["id"] == "2R2C_wind" and "wind" in c["rc"]["structure"]["label"]
        assert c["rc"]["structure"]["grade"] == c["result"]["grade"]
    # rated capacities entered: BTU/h
    ab = a["rc"]
    assert ab["absolute"] is True and ab["reason"] is None
    assert ab["ua"]["unit"] == "BTU/h per °F" and ab["ua"]["value"] == pytest.approx(house.ua, rel=0.25)
    assert ab["infiltration"]["unit"] == "BTU/h per °F per mph" and ab["infiltration"]["value"] > 0
    assert [g["label"] for g in ab["gains"]] == ["night", "morning", "day", "evening"] and all(g["unit"] == "BTU/h" for g in ab["gains"])
    assert ab["gains"][0]["value"] == pytest.approx(house.gains_btuh, rel=0.4)
    curve = ab["delivered"]
    assert curve["unit"] == "BTU/h" and curve["has_band"] and len(curve["points"]) == 25
    cold, mild = curve["points"][0], curve["points"][-1]
    assert cold[2] < cold[1] < cold[3] and mild[1] > cold[1]  # more heat at 60 F than at 0 F, each with a band around it
    assert curve["points"][13][1] == pytest.approx(house.q_hp(32.5), rel=0.2)  # To = 32.5
    # no ratings: relative numbers and the reason
    re = r["rc"]
    assert re["absolute"] is False and re["reason"] == "enter rated capacities in Settings" and "rated" in re["reason_detail"]
    assert "per hour" in re["ua"]["unit"] and re["ua"]["value"] == pytest.approx(rc_world["fit"].params["k_ua"], rel=1e-6)
    assert re["ua"]["lo"] < re["ua"]["value"] < re["ua"]["hi"]
    assert re["infiltration"]["value"] > 0 and all(g["unit"] == "°F per hour" for g in re["gains"]) and len(re["gains"]) == 4
    assert re["delivered"]["unit"].startswith("°F per hour") and re["delivered"]["points"][0][1] > 0
    assert "BTU" not in json.dumps(r["rc"]["delivered"]) and "ua_btuh_per_f" not in r["result"]["values"]


def test_rc_absolute_reasons_are_short_and_plain(rc_world):
    x, fit, rated = rc_world["x"], rc_world["fit"], {47.0: 24000.0, 17.0: 17000.0, 5.0: 14000.0}
    warm = rc.RCInputs(**{**x.__dict__, "to": x.to + 40.0, "_cache": {}})  # nothing below 25 F
    why = {
        "no ratings": rc.anchor(fit, x, {})[1],
        "no cold runs": rc.anchor(fit, warm, rated)[1],
        "cooling": rc.anchor(rc.RCFit(**{**fit.__dict__, "mode": "cool"}), x, rated)[1],
    }
    short = {k: api_performance._absolute_reason(v) for k, v in why.items()}
    assert short == {
        "no ratings": "enter rated capacities in Settings",
        "no cold runs": "need continuous runs below 25 °F",
        "cooling": "absolute values are only available for heating",
    }


def test_model_warnings_handles_none_interval_and_day_night_note():
    from hvac.analysis.stats import AnalysisResult

    cp = AnalysisResult(
        kind="cp_heat", ok=True, grade="B", n=25,
        values={"heat_loss_index": 26.0, "balance_point": 58.0, "setpoint_coef": -12.0, "sun_coef": -50.0},
        intervals={"sun_coef": (None, 100.0)},
        details={"balance_point_observed": False},
    )
    warns = api_performance._model_warnings("cp_heat", cp)
    assert len(warns) == 2  # inverted setpoint + unobserved balance point; None interval does not raise
    cp_night = AnalysisResult(
        kind="cp_heat_night", ok=True, grade="C", n=22,
        values={"heat_loss_index": 52.0, "balance_point": 49.0},
    )
    note = api_performance._day_night_note({"cp_heat": cp, "cp_heat_night": cp_night}, heat=True)
    assert note is not None and note["wide"] is True and "26.0" in note["text"] and "52.0" in note["text"]


def test_rc_card_without_a_fit_is_a_reason(db10):
    c = card(client_for(db10, 10).get("/api/performance").json(), "rc_heat")
    assert c["result"]["ok"] is False and c["result"]["message"].startswith("not enough data") and c["rc"] is None


def timeline(world, key, query):
    r = make_client(world["paths"][key], FakeCollector(), now=RC_NOW).get("/api/timeline?" + query)
    assert r.status_code == 200 and "NaN" not in r.text
    return r.json()


def test_timeline_model_overlay(rc_world, tmp_path):
    q = "start=2027-01-08&end=2027-01-10"
    plain = timeline(rc_world, "abs", q)
    assert "model" not in plain and "model" not in plain["series"]
    j = timeline(rc_world, "abs", q + "&model=1")
    s = j["series"]
    assert j["model"]["ok"] is True and j["model"]["modes"] == ["heat"] and j["model"]["structure"] == "2R2C_wind"
    assert len(s["model"]) == len(s["ts"]) == len(s["indoor"])
    both = [(m, i) for m, i in zip(s["model"], s["indoor"]) if m is not None and i is not None]
    assert len(both) > 0.8 * sum(i is not None for i in s["indoor"])  # unknown only at the very start and after gaps
    err = np.array([m - i for m, i in both])
    assert abs(err.mean()) < 0.6 and np.abs(err).mean() < 0.8  # a one-step prediction by the true model stays within the reading's rounding
    assert j["model"]["points"] == sum(m is not None for m in s["model"])
    # a window that is too long is a reason, not an error or a minute of computing
    far = timeline(rc_world, "abs", "start=2026-10-01&end=2027-01-10&model=1")
    assert far["model"]["ok"] is False and "45 days" in far["model"]["message"] and "model" not in far["series"]
    # no fitted model yet
    empty = tmp_path / "e.sqlite3"
    db.connect(empty).close()
    r = make_client(empty, FakeCollector(), now=RC_NOW).get("/api/timeline?start=2027-01-08&end=2027-01-09&model=1")
    assert r.status_code == 200 and r.json()["model"]["ok"] is False and r.json()["model"]["message"].startswith("not enough data")
    assert "model" not in r.json()["series"]


def test_normal_year_card_shows_hours_with_intervals(db10, tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(engine, "_future", lambda: 2**62)  # the stored dates are this test's "now"

    path = tmp_path / "n.sqlite3"
    shutil.copy(db10, path)
    conn = db.connect(path)
    t = int((T0 + timedelta(days=10)).timestamp()) + 1  # newer than the refusal the nightly run stored
    result = AnalysisResult(kind="normal_year", ok=True, n=50, grade="B",
                            values={"heating_hours": 2100.4, "cooling_hours": None, "full_capacity_share": 0.24, "heating_hours_rc": 2300.0},
                            intervals={"heating_hours": (1900.0, 2300.0)})
    engine._save(conn, "normal_year", result, t - 60 * 86400, t, t)
    conn.close()
    j = client_for(path, 10).get("/api/performance").json()
    c = card(j, "normal_year")
    assert c["result"]["ok"] and c["result"]["values"]["heating_hours"] == 2100.4 and c["result"]["intervals"]["heating_hours"] == [1900.0, 2300.0]
    assert [f["key"] for f in c["fields"]] == ["heating_hours", "cooling_hours", "runtime_share", "heating_hours_rc", "cooling_hours_rc"]
    assert j["trends"]["normal_year"][0]["value"] == 2100.4


def test_heat_loss_trend_is_the_thermal_model_and_the_baseline_trend_is_labelled(db45):
    """Final review D I6: the change-point heat-loss index moves with the season's sun, so its monthly trend can look like an
    insulation change. The thermal model's UA (sun handled physically) is the headline trend; the baseline trend says so."""
    j = client_for(db45, 45).get("/api/performance").json()
    info = j["trend_info"]
    assert info["rc_heat"]["key"] == "k_ua" and "sun" in info["rc_heat"]["note"]
    assert info["rc_heat"]["headline"] is True and info["cp_heat"]["headline"] is False
    assert "not corrected for the season's sun; compare the same months year to year" in info["cp_heat"]["note"]
    page = client_for(db45, 45).get("/static/app.js").text
    assert "trend_info" in page


def test_rc_trend_follows_k_ua(tmp_path):
    conn = db.connect(tmp_path / "t.sqlite3")
    conn.execute("INSERT INTO setting(key, value) VALUES ('tz', 'America/New_York')")
    conn.commit()
    for end, k in [("2027-01-20T12:00:00Z", 0.12), ("2027-02-20T12:00:00Z", 0.10)]:
        t = int(pd.Timestamp(end).timestamp())
        res = AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values={"k_ua": k, "tau_h": 30.0},
                             intervals={"k_ua": (k - 0.01, k + 0.01)})
        save_window(conn, "rc_heat", res, t - 30 * 86400, t, t)
    info = api_performance._trend_info("rc_heat", [])
    trend = api_performance._trend(conn, "rc_heat", info["key"], api_performance.get_tz(conn))
    conn.close()
    assert [p["value"] for p in trend] == [0.12, 0.10]


def test_trend_leaves_out_the_overlapping_nightly_windows(tmp_path, monkeypatch):
    """Final review B I2: one trailing window per night must not become one trend point per night."""
    monkeypatch.setattr(engine, "_future", lambda: 2**62)  # the stored dates are this test's "now"
    conn = db.connect(tmp_path / "t.sqlite3")
    conn.execute("INSERT INTO setting(key, value) VALUES ('tz', 'America/New_York')")
    conn.commit()
    ok = lambda v: AnalysisResult(kind="cp_heat", ok=True, n=30, grade="B", values={"heat_loss_index": v},  # noqa: E731
                                  intervals={"heat_loss_index": (v - 1, v + 1)})
    conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 68)", (int(pd.Timestamp("2027-01-02T15:00Z").timestamp()),))
    rolling_end = pd.Timestamp("2027-01-02T05:00Z") + pd.Timedelta(days=60)   # local midnight of the first day + 60 days
    save_window(conn, "cp_heat", ok(10.0), int(rolling_end.timestamp()) - 60 * 86400, int(rolling_end.timestamp()), 1, rolling=True)
    for k, v in enumerate((20.0, 21.0, 22.0)):   # three nights of trailing windows in March; only the newest is kept
        t = int(pd.Timestamp("2027-03-10T07:00Z").timestamp()) + k * 86400
        save_window(conn, "cp_heat", ok(v), t - 60 * 86400, t, t, rolling=False)
    got = [h[2].values["heat_loss_index"] for h in equipment.trend_history(conn, "cp_heat")]
    conn.close()
    assert got == [10.0, 22.0]
