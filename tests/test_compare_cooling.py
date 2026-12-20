"""The before/after comparison on the cooling side, mirroring tests/test_compare.py.

A synthetic summer house (its own small cooling simulation: tests/synth.py only heats) gets attic insulation and air
sealing at day 45 of 90. As in test_compare, the slow thermal fits are replaced by a double that answers with the true
house parameters.
"""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import db
from hvac.analysis import compare, engine
from hvac.analysis.daily import save_days
from hvac.analysis.frames import local_day_bounds, samples_frame
from hvac.analysis.stats import AnalysisResult
from test_compare import house_rc
from test_web_core import FakeCollector, make_client
from test_web_jobs import poll

START = "2027-06-01"
T0 = datetime(2027, 6, 1, tzinfo=timezone.utc)
N_DAYS, CHANGE_DAY = 90, 45
CHANGE = pd.Timestamp(START, tz="UTC") + pd.Timedelta(days=CHANGE_DAY)
NOW = T0 + timedelta(days=N_DAYS)
LOG_DATE = "2027-07-15"
BEFORE = ("2027-06-03", "2027-07-14")
AFTER = ("2027-07-17", "2027-08-28")
SP_F = 74.0


def _house(ua, inf):
    return synth.House(ua=ua, ua_inf_per_mph=inf, q_hp=lambda to: -24000.0)   # negative: the heat pump takes heat out


OLD, NEW = _house(350.0, 15.0), _house(200.0, 9.0)


def summer_weather():
    wx = synth.make_weather(N_DAYS, START, seed=5, mean_f=80.0, swing_f=14, noise_f=2.0)
    wx["temp"] = wx["temp"] + 9.0 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 21)
    wx["dew_point"] = 62.0
    return wx


def simulate_cooling(house, wx, sp: float, seed: int = 0):
    """(samples, runtime flag per minute): the cooling mirror of ``synth.simulate``."""
    rng = np.random.default_rng(seed)
    minutes = pd.date_range(wx.index[0] - pd.Timedelta(hours=1), wx.index[-1], freq="1min", name="ts")
    n = len(minutes)
    both = wx.index.union(minutes)
    temp = wx["temp"].reindex(both).interpolate(method="time").bfill().reindex(minutes).to_numpy()
    wind = wx["wind"].reindex(both).interpolate(method="time").bfill().reindex(minutes).to_numpy()
    held = wx.reindex(minutes, method="bfill")
    ap = house.aperture
    solar = synth.BTUH_PER_FT2_PER_WM2 * sum(
        ap[k] * held[c].fillna(0) for k, c in (("n", "wall_n"), ("e", "wall_e"), ("s", "wall_s"), ("w", "wall_w"), ("roof", "ghi"))
    ).to_numpy()
    noise = rng.normal(0, 0.05, n)
    ti, tm, on = np.empty(n), np.empty(n), np.zeros(n, dtype=bool)
    a = m = sp
    running = False
    for i in range(n):
        reading = a + noise[i]
        if running and reading <= sp - house.deadband_f:
            running = False
        elif not running and reading >= sp + house.deadband_f:
            running = True
        ti[i], tm[i], on[i] = a, m, running
        q = house.q_hp(temp[i]) if running else 0.0
        ua = house.ua + house.ua_inf_per_mph * wind[i]
        da = (ua * (temp[i] - a) + (m - a) / house.rm + house.gains_btuh + solar[i] + q) / house.ca
        dm = (a - m) / house.rm / house.cm
        a, m = a + da / 60, m + dm / 60
    reading = np.floor(ti + noise + 0.5)
    secs = ((minutes - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    changed = np.ones(n, dtype=bool)
    changed[1:] = (reading[1:] != reading[:-1]) | (on[1:] != on[:-1])
    toggled = np.ones(n, dtype=bool)
    toggled[1:] = on[1:] != on[:-1]
    last = np.maximum.accumulate(np.where(toggled, secs, 0))
    at = np.nonzero(changed)[0].tolist()
    if at[-1] != n - 1:
        at.append(n - 1)
    rows = [(float(reading[i]), 50.0, 2, 65.0, sp, int(on[i]), int(on[i]), bool(on[i]), False, 1, False, "synth", int(last[i])) for i in at]
    return samples_frame([int(secs[i]) + synth.REPORT_LATENCY_S for i in at], rows), pd.Series(on, index=minutes)


def build_db(path, houses=(OLD, NEW), setpoints=(SP_F, SP_F)):
    conn = db.connect(path)
    try:
        wx = summer_weather()
        k = CHANGE_DAY * 24
        a, _ = simulate_cooling(houses[0], wx.iloc[:k], setpoints[0])
        b, _ = simulate_cooling(houses[1], wx.iloc[k:], setpoints[1])
        samples = pd.concat([a.iloc[:-1], b])
        synth.write_to_db(conn, synth.SynthResult(samples=samples, truth=None, cycles_truth=None), wx)
        with conn:
            conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,0)",
                         (LOG_DATE, "insulation", "Blew in attic insulation", ""))
        engine.run_nightly(conn, NOW)
    finally:
        conn.close()


def true_saving_pct() -> float:
    wx = summer_weather().iloc[CHANGE_DAY * 24:]
    old, new = simulate_cooling(OLD, wx, SP_F)[1], simulate_cooling(NEW, wx, SP_F)[1]
    a = local_day_bounds(pd.Timestamp(AFTER[0]).date(), synth.TZ)[0]
    b = local_day_bounds(pd.Timestamp(AFTER[1]).date(), synth.TZ)[1]
    o, n = old[(old.index >= a) & (old.index < b)].sum(), new[(new.index >= a) & (new.index < b)].sum()
    return float((o - n) / o * 100.0)


def cool_rc(house) -> AnalysisResult:
    r = house_rc(house)
    ivs = {k: (min(v), max(v)) for k, v in r.intervals.items()}   # q0 is negative in cooling
    return replace(r, kind="rc_cool", intervals=ivs)


@pytest.fixture(scope="module")
def cool_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("cool") / "hvac.sqlite3"
    build_db(path)
    return path


@pytest.fixture
def cool(cool_db):
    c = db.connect(cool_db)
    yield c
    c.close()


@pytest.fixture
def with_true_rc(monkeypatch):
    monkeypatch.setitem(engine.ANALYSES, "rc_cool", lambda inp: cool_rc(NEW if pd.Timestamp(inp.start) >= CHANGE else OLD))
    monkeypatch.setattr(compare, "N_MODEL_DRAWS", 30)


def cool_days(n, seed, *, start="2027-06-01", factor=1.0, lo=66.0, hi=90.0, noise=4.0):
    """Daily cooling rows straight from the model: base + slope above 62 F + sun."""
    rng = np.random.default_rng(seed)
    out, sun = rng.uniform(lo, hi, n), rng.uniform(2.0, 7.0, n)
    y = factor * (20.0 + 12.0 * np.maximum(0, out - 62.0) + 15.0 * sun) + rng.normal(0, noise, n)
    return pd.DataFrame(
        {
            "runtime_heat_min": 0.0, "runtime_cool_min": y, "out_mean": out, "wind_mean": rng.uniform(2, 10, n),
            "sun_kwh": sun, "snow_depth_mean": 0.0, "setpoint_mean": 74.0, "season": "cooling",
            "excluded_reason": pd.Series([None] * n, dtype="object"), "coverage_pct": 100.0,
        },
        index=pd.date_range(start, periods=n, freq="D", name="date"),
    )


HAND = (("2027-06-01", "2027-07-10"), ("2027-08-01", "2027-08-30"))


def put(conn, before, after):
    save_days(conn, before)
    save_days(conn, after)


def typical_year(mean=62.0, swing=22.0):
    from hvac.db import WEATHER_COLUMNS
    idx = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    typical = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    typical["temp"] = mean + swing * np.sin(2 * np.pi * (np.arange(8760) - 2600) / 8760)
    typical["wind"], typical["ghi"], typical["wall_s"], typical["snow_depth"] = 6.0, 180.0, 180.0, 0.0
    typical["rh"], typical["dew_point"], typical["pressure"] = 60.0, typical["temp"] - 12, 1013.0
    return typical


def with_typical(cool_db, tmp_path, typical):
    import shutil
    from hvac.weather.typical_year import store_typical_year
    path = tmp_path / "typical.sqlite3"
    shutil.copy(cool_db, path)
    c = db.connect(path)
    store_typical_year(c, typical, {})
    return c


# ---- the four views -----------------------------------------------------------------------------------------------
def test_cooling_saving_against_the_truth(cool, with_true_rc):
    truth = true_saving_pct()
    assert truth > 8
    r = compare.compare(cool, BEFORE, AFTER, "cooling")
    assert r.ok, r.refusal
    d = r.details
    assert d["season"] == "cooling" and d["method"] == "thermal model" and r.grade in ("A", "B")
    s = r.values["savings_pct"]
    lo, hi = r.intervals["savings_pct"]
    assert abs(s - truth) < 4 and 0 < lo < s < hi
    st_lo, st_hi = r.intervals["savings_pct_statistical"]
    assert 0 < r.values["savings_pct_statistical"] and st_lo < r.values["savings_pct_statistical"] < st_hi
    assert d["before_model"]["heat_gain_index"] > 0 and "heat_loss_index" not in d["before_model"]
    assert "normal_year_cooling_hours_change" in r.values and "normal_year_heating_hours_change" not in r.values
    pc = d["param_changes"]
    assert pc["k_ua"]["change_pct"] == pytest.approx((200 - 350) / 350 * 100, abs=0.1) and pc["k_ua"]["interval"][1] < 0
    assert pc["q0"]["before"] > 0 and pc["q0"]["change_pct"] == pytest.approx(0, abs=0.1) and pc["q0"]["interval"] is not None
    assert "conduction down" in d["headline"]
    rows = d["days"]
    assert all(row["actual"] > 0 for row in rows)
    after_rows = [row for row in rows if row["period"] == "after"]
    assert sum(row["model"] is not None for row in after_rows) > 0.8 * len(after_rows)
    assert not any("muggier" in c or "drier" in c for c in d["caveats"])
    r.to_json()


def test_cooling_statistical_stands_in_without_the_thermal_model(cool):
    r = compare.compare(cool, BEFORE, AFTER, "cooling")     # the suite's stub refuses rc_cool
    assert r.ok, r.refusal
    assert r.details["method"] == "statistical" and r.values["savings_pct_model"] is None and r.values["savings_pct"] > 0
    assert "thermal model could not be fitted to the before period" in r.details["physical_note"]


def test_a_raised_setpoint_is_not_counted_as_a_better_house(tmp_path, monkeypatch):
    path = tmp_path / "setback.sqlite3"
    build_db(path, houses=(OLD, OLD), setpoints=(SP_F, 77.0))
    monkeypatch.setitem(engine.ANALYSES, "rc_cool", lambda inp: cool_rc(OLD))
    monkeypatch.setattr(compare, "N_MODEL_DRAWS", 30)
    c = db.connect(path)
    try:
        r = compare.compare(c, BEFORE, AFTER, "cooling")
    finally:
        c.close()
    assert r.ok, r.refusal
    assert abs(r.values["savings_pct"]) < 4 and abs(r.values["savings_pct_statistical"]) < 6   # H1: T_eff accounts for setpoint shift too
    lo, hi = r.intervals["savings_pct"]
    assert lo <= 0 <= hi


def test_muggier_weather_is_pointed_out(cool_db, tmp_path, with_true_rc):
    import shutil
    path = tmp_path / "muggy.sqlite3"
    shutil.copy(cool_db, path)
    c = db.connect(path)
    with c:
        c.execute("UPDATE weather SET dew_point = 70 WHERE ts >= ?", (int(CHANGE.timestamp()),))
    r = compare.compare(c, BEFORE, AFTER, "cooling")
    c.close()
    assert r.ok, r.refusal
    assert r.details["weather"]["dew_point"]["after"] == pytest.approx(70, abs=0.5)
    assert any("muggier" in x and "does not account for humidity" in x for x in r.details["caveats"])


def moist_rc(house, w_ref, q0_shift=0.0) -> AnalysisResult:
    """``cool_rc`` with the thermal model's moisture term: each g/kg above ``w_ref`` costs some cooling output."""
    r = cool_rc(house)
    q_w, q0 = 0.2, r.values["q0"] + q0_shift
    values = {**r.values, "q_w": q_w, "q0": q0}
    ivs = {**r.intervals, "q0": (q0 - 0.1, q0 + 0.1)}
    return replace(r, values=values, intervals=ivs, details={**r.details, "w_ref_gkg": w_ref})


def test_the_counterfactual_and_the_parameters_allow_for_moisture(cool, monkeypatch):
    monkeypatch.setattr(compare, "N_MODEL_DRAWS", 0)
    seen = []
    real = compare.rc_model.simulate
    monkeypatch.setattr(compare.rc_model, "simulate", lambda *a, **kw: seen.append(kw.get("out_w")) or real(*a, **kw))
    # the same pump seen in drier and muggier windows: its q0 differs by q_w * (difference), which is no change
    monkeypatch.setitem(engine.ANALYSES, "rc_cool",
                        lambda inp: moist_rc(NEW, 14.0, 0.2 * 2.0) if pd.Timestamp(inp.start) >= CHANGE else moist_rc(OLD, 12.0))
    r = compare.compare(cool, BEFORE, AFTER, "cooling")
    assert r.ok and r.details["method"] == "thermal model", r.details.get("model_note")
    assert seen and seen[0] is not None and np.isfinite(seen[0]).any()
    assert r.details["param_changes"]["q0"]["change_pct"] == pytest.approx(0, abs=0.1)
    assert not any("does not account for humidity" in c for c in r.details["caveats"])


def test_typical_year_cooling_hours(cool_db, tmp_path, with_true_rc, monkeypatch):
    monkeypatch.setattr(compare, "N_NORMAL_YEAR_DRAWS", 10)
    c = with_typical(cool_db, tmp_path, typical_year())
    r = compare.compare(c, BEFORE, AFTER, "cooling")
    c.close()
    ny = r.details["normal_year"]
    assert ny["method"] == "thermal model" and ny["cooling_hours_after"] < ny["cooling_hours_before"]
    change = r.values["normal_year_cooling_hours_change"]
    lo, hi = r.intervals["normal_year_cooling_hours_change"]
    assert change < 0 and lo < change < hi


def test_typical_year_from_the_baselines_and_its_refusal(cool_db, tmp_path):
    c = with_typical(cool_db, tmp_path, typical_year())
    r = compare.compare(c, BEFORE, AFTER, "cooling")
    c.close()
    assert r.values["normal_year_cooling_hours_change"] < 0, r.details.get("normal_year_note")
    assert "method" not in r.details["normal_year"]
    (tmp_path / "hot").mkdir()
    c = with_typical(cool_db, tmp_path / "hot", typical_year(mean=85.0, swing=30.0))   # far hotter than the fits saw
    r = compare.compare(c, BEFORE, AFTER, "cooling")
    c.close()
    assert r.ok and r.values["normal_year_cooling_hours_change"] is None
    assert "normal_year_cooling_hours_change" not in r.intervals and "guesswork" in r.details["normal_year_note"]


# ---- refusals -----------------------------------------------------------------------------------------------------
def test_cooling_refusals(conn):
    put(conn, cool_days(10, 1), cool_days(30, 2, start="2027-08-01"))
    r = compare.compare(conn, *HAND, "cooling")
    assert not r.ok and r.refusal == compare.REFUSE_FEW_DAYS and r.details["season"] == "cooling"
    put(conn, cool_days(16, 1), cool_days(30, 2, start="2027-08-01"))
    r = compare.compare(conn, ("2027-06-01", "2027-06-16"), HAND[1], "cooling")
    assert not r.ok and r.refusal == compare.REFUSE_EARLY_COOL.format(period="before", n=16)
    heating = compare.compare(conn, *HAND)               # no heating days at all
    assert not heating.ok and heating.refusal == compare.REFUSE_FEW_DAYS


def test_cooling_saving_on_hand_days(conn):
    put(conn, cool_days(40, 1), cool_days(30, 2, start="2027-08-01", factor=0.8))
    r = compare.compare(conn, *HAND, "cooling")
    assert r.ok, r.refusal
    assert 10 < r.values["savings_pct"] < 30 and 0 < r.intervals["savings_pct"][0]


# ---- which season -------------------------------------------------------------------------------------------------
def heat_days(n, seed, start):
    from test_compare import calm
    d = calm(n, seed)
    d.index = pd.date_range(start, periods=n, freq="D", name="date")
    return d


def test_seasons_to_compare(conn):
    assert compare.seasons_to_compare(conn, *HAND) == ["heating"]           # nothing stored
    put(conn, cool_days(40, 1), cool_days(30, 2, start="2027-08-01"))
    assert compare.seasons_to_compare(conn, *HAND) == ["cooling"]
    assert compare.seasons_to_compare(conn, ("2027-06-01", "2027-06-05"), HAND[1]) == ["cooling"]   # too short: still cooling's refusal
    put(conn, heat_days(20, 3, "2027-03-01"), heat_days(20, 4, "2027-09-01"))
    both = (("2027-03-01", "2027-07-10"), ("2027-08-01", "2027-09-20"))
    assert compare.seasons_to_compare(conn, *both) == ["cooling", "heating"]
    # mild days with no running at all are filed under cooling; they are not a cooling season
    idle = cool_days(30, 5, start="2027-04-01")
    idle["runtime_cool_min"] = 0.0
    put(conn, idle, idle.set_axis(pd.date_range("2027-10-01", periods=30, freq="D", name="date")))
    assert compare.seasons_to_compare(conn, ("2027-03-01", "2027-04-30"), ("2027-09-01", "2027-10-30")) == ["heating"]


# ---- API and page -------------------------------------------------------------------------------------------------
def test_api_cooling_log_entry(cool_db, with_true_rc):
    client = make_client(cool_db, FakeCollector(), now=NOW)
    _, j = poll(client, "/api/compare", {"log_id": 1, "days_each_side": 40})
    assert j["ok"], j
    assert j["season"] == "cooling" and "other" not in j and j["rate"] is None and j["values"]["savings_pct"] > 0
    _, j = poll(client, "/api/compare", {"log_id": 1, "days_each_side": 40, "season": "heating"})
    assert j["season"] == "heating" and not j["ok"] and j["refusal"] == compare.REFUSE_FEW_DAYS
    assert client.post("/api/compare", json={"log_id": 1, "season": "winter"}).status_code == 422


def test_api_both_seasons_and_the_cooling_rate(tmp_path):
    from hvac import config
    path = tmp_path / "both.sqlite3"
    c = db.connect(path)
    put(c, cool_days(40, 1), cool_days(30, 2, start="2027-08-01", factor=0.8))
    put(c, heat_days(30, 3, "2027-03-01"), heat_days(20, 4, "2027-09-01"))
    with c:
        for key, value in (("electricity_price", "0.2"), ("rated_cooling_btuh", "24000"), ("seer2", "16")):
            config.set_setting(c, key, value)
    c.close()
    client = make_client(path, FakeCollector(), now=NOW)
    body = {"before_start": "2027-03-01", "before_end": "2027-07-10", "after_start": "2027-08-01", "after_end": "2027-09-20"}
    _, j = poll(client, "/api/compare", body)
    assert j["ok"] and j["season"] == "cooling" and j["other"]["season"] == "heating"
    assert j["rate"]["per_hour"] == pytest.approx(0.3) and "rate" not in j["other"]


def test_compare_page_offers_both_seasons(cool_db):
    client = make_client(cool_db, FakeCollector(), now=NOW)
    page = client.get("/compare").text
    assert 'id="cmp-season"' in page and "heating or cooling" in page
    js = client.get("/static/compare.js").text
    assert "j.other" in js and "season: $('cmp-season').value" in js
