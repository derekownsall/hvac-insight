"""Task 24: before/after comparison (analysis + API + page).

The synthetic house changes at day 45 of 90 (air sealing: infiltration per mph down 40%). The thermal-model fits
(rc_heat) are stubbed for the whole suite (they take minutes), so the tests that look at their output install a test
double through ``engine.ANALYSES`` -- the same registry ``compare`` calls -- that answers with the true house parameters
in the fitted model's own units (``house_rc``), so the counterfactual simulation can run on it.

The weather has sun and the after period (late Feb to early April) is far sunnier than the before period (January):
the season changes under the comparison, which is the case the owner actually meets.
"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import db
from hvac.analysis import compare, engine, rc_model
from hvac.analysis.daily import save_days
from hvac.analysis.frames import local_day_bounds
from hvac.analysis.stats import AnalysisResult
from test_changepoint import hand_days
from test_web_core import FakeCollector, make_client
from test_web_jobs import poll

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
N_DAYS, CHANGE_DAY = 90, 45
CHANGE = pd.Timestamp(START, tz="UTC") + pd.Timedelta(days=CHANGE_DAY)
NOW = T0 + timedelta(days=N_DAYS)
LOG_DATE = "2027-02-17"     # the local day that holds the change (19:00 local): in neither period
BEFORE = ("2027-01-06", "2027-02-16")
AFTER = ("2027-02-19", "2027-04-02")
OLD, NEW = synth.House(ua_inf_per_mph=15.0), synth.House(ua_inf_per_mph=9.0)   # k_inf -40%


def season_weather():
    """90 days from January, sunny with overcast spells (about one day in five), temperature swinging over 30 days."""
    rng = np.random.default_rng(40)
    cloudy = {int(d) for d in np.nonzero(rng.uniform(size=N_DAYS) < 0.2)[0]}
    wx = synth.make_weather(N_DAYS, START, seed=4, mean_f=32.5, swing_f=10, noise_f=2.0, cloudy_days=cloudy)
    wx["temp"] = wx["temp"] + 17.5 * np.sin(2 * np.pi * (np.arange(len(wx)) / 24) / 30)
    return wx


SP = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))


def build_air_sealing_db(path, houses=(OLD, NEW), sun=True):
    conn = db.connect(path)
    try:
        wx = season_weather()
        if not sun:
            for c in ("ghi", "dni", "diffuse", "direct", "wall_n", "wall_e", "wall_s", "wall_w"):
                wx[c] = 0.0
        k = CHANGE_DAY * 24
        a = synth.simulate(houses[0], wx.iloc[:k], SP)
        b = synth.simulate(houses[1], wx.iloc[k:], SP)
        samples = pd.concat([a.samples.iloc[:-1], b.samples])   # the first chunk's closing row is the second chunk's opening one
        synth.write_to_db(conn, synth.SynthResult(samples=samples, truth=a.truth, cycles_truth=a.cycles_truth), wx)
        with conn:
            conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,0)",
                         (LOG_DATE, "air_sealing", "Sealed the attic bypasses", ""))
        engine.run_nightly(conn, NOW)
    finally:
        conn.close()


def true_saving_pct(first=AFTER[0], last=AFTER[1]) -> float:
    """The real saving of the air sealing over the after period: the old and the new house run through the same
    after-period weather (from the synthetic simulation itself, not from any estimator)."""
    wx = season_weather().iloc[CHANGE_DAY * 24:]
    old, new = synth.simulate(OLD, wx, SP).truth["on"], synth.simulate(NEW, wx, SP).truth["on"]
    a, b = local_day_bounds(pd.Timestamp(first).date(), synth.TZ)[0], local_day_bounds(pd.Timestamp(last).date(), synth.TZ)[1]
    o, n = old[(old.index >= a) & (old.index < b)].sum(), new[(new.index >= a) & (new.index < b)].sum()
    return float((o - n) / o * 100.0)


def house_rc(house: synth.House, nmbe: float = 1.0, rel_sd: float = 0.03) -> AnalysisResult:
    """An ok ``rc_heat`` result carrying ``house``'s true parameters in the model's units (per unit of air capacitance),
    with 90% intervals of +-1.645 ``rel_sd`` and a hold-out runtime bias of ``nmbe`` percent: what a good real fit stores."""
    ca = house.ca
    v = {"k_ua": house.ua / ca, "k_inf": house.ua_inf_per_mph / ca, "r_m": house.cm / ca, "k_m": 1 / (house.rm * ca),
         "q0": house.q_hp(32.0) / ca, "q1": (house.q_hp(33.0) - house.q_hp(32.0)) / ca, "c_off": 0.0}
    v.update({f"a_{w}": synth.BTUH_PER_FT2_PER_WM2 * house.aperture[w] / ca for w in ("n", "e", "s", "w", "roof")})
    v.update(dict.fromkeys(rc_model.GAIN_PARAMS, house.gains_btuh / ca))
    v["tau_h"] = (1 + v["r_m"]) / v["k_ua"]
    ivs = {k: (x * (1 - 1.645 * rel_sd), x * (1 + 1.645 * rel_sd)) for k, x in v.items() if x}
    return AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values=v, intervals=ivs,
                          metrics={"runtime_nmbe": nmbe, "runtime_cv_rmse": 20.0}, details={"structure": "2R2C_wind", "log_qproc": -5.0})


@pytest.fixture(scope="module")
def sealed_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("sealed") / "hvac.sqlite3"
    build_air_sealing_db(path)
    return path


@pytest.fixture(scope="module")
def same_house_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("same") / "hvac.sqlite3"
    build_air_sealing_db(path, houses=(OLD, OLD))   # the same house, sun and all: any "saving" is the season
    return path


@pytest.fixture
def same_house(same_house_db):
    c = db.connect(same_house_db)
    yield c
    c.close()


@pytest.fixture
def sealed(sealed_db):
    c = db.connect(sealed_db)
    yield c
    c.close()


def true_rc(inp) -> AnalysisResult:
    """A thermal-model double: the true parameters of whichever house the window falls in."""
    return house_rc(NEW if pd.Timestamp(inp.start) >= CHANGE else OLD)


@pytest.fixture
def with_true_rc(monkeypatch):
    monkeypatch.setitem(engine.ANALYSES, "rc_heat", true_rc)
    monkeypatch.setattr(compare, "N_MODEL_DRAWS", 30)


@pytest.fixture(scope="module")
def truth():
    return true_saving_pct()


# ---- the headline saving: the before thermal model's counterfactual -----------------------------------------------
def test_compare_measures_air_sealing_against_the_truth(sealed, with_true_rc, truth):
    r = compare.compare(sealed, BEFORE, AFTER)
    assert r.ok, r.refusal
    assert r.kind == "compare" and r.grade in ("A", "B") and r.details["method"] == "thermal model"
    s = r.values["savings_pct"]
    lo, hi = r.intervals["savings_pct"]
    assert abs(s - truth) < 4 and lo <= truth <= hi            # the real saving (about 16%), not the season's
    assert 0 < lo < s < hi                                    # clearly a saving
    assert r.values["savings_pct_model"] == s and r.values["model_actual_min_per_day"] < r.values["model_expected_min_per_day"]
    assert r.details["model"]["draws"] == 30 and any("bias" in b for b in r.details["model"]["interval_basis"])
    # the statistical estimate rides along as the cross-check, with an interval that is honest about the sun
    st_lo, st_hi = r.intervals["savings_pct_statistical"]
    assert st_lo < r.values["savings_pct_statistical"] < st_hi and st_hi - st_lo > hi - lo
    assert r.values["actual_min_per_day"] < r.values["predicted_min_per_day"]
    # the physical story: infiltration fell by the 40% that was built in, conduction did not move
    pc = r.details["param_changes"]
    assert pc["k_inf"]["change_pct"] == pytest.approx(-40.0, abs=0.1)
    assert pc["k_inf"]["interval"][1] < 0
    assert "infiltration down 40" in r.details["headline"] and "conduction unchanged" in r.details["headline"]
    assert "physical_note" not in r.details
    # March is sunnier than January: the page is told, and told which figure handles it
    assert any("sunnier" in c and "thermal model" in c for c in r.details["caveats"])
    assert r.details["weather"]["sun_kwh"]["after"] > r.details["weather"]["sun_kwh"]["before"]
    after_rows = [row for row in r.details["days"] if row["period"] == "after"]
    assert sum(row["model"] is not None for row in after_rows) > 0.8 * len(after_rows)   # the chart's model line
    json.loads(r.to_json())                                 # strict JSON, no NaN


def test_compare_log_entry_splits_around_the_entry(sealed, with_true_rc):
    r = compare.compare_log_entry(sealed, 1, days_each_side=40)
    assert r.ok, r.refusal
    assert r.details["periods"]["before"] == ["2027-01-08", "2027-02-16"]     # ends the day before the entry
    assert r.details["periods"]["after"] == ["2027-02-18", "2027-03-29"]      # starts the day after it
    assert r.details["log_id"] == 1 and r.values["savings_pct"] > 0
    # the entry's own day and the day rows of both periods feed the chart
    dates = {row["date"] for row in r.details["days"]}
    assert LOG_DATE not in dates and {row["period"] for row in r.details["days"]} == {"before", "after"}
    # the default is 60 days each side, cut to the days that exist
    wide = compare.compare_log_entry(sealed, 1)
    assert wide.details["periods"]["before"][0] >= "2027-01-03" and wide.details["periods"]["after"][1] <= "2027-04-03"


def test_compare_no_change_over_a_sunny_changing_season(same_house, with_true_rc):
    """The same house in both halves while the season turns from January to spring (65% more sun): no saving."""
    r = compare.compare(same_house, BEFORE, AFTER)
    assert r.ok, r.refusal
    assert r.details["method"] == "thermal model"
    lo, hi = r.intervals["savings_pct"]
    assert lo <= 0 <= hi
    assert abs(r.values["savings_pct"]) < 3
    # the statistical estimate shows part of the season as a saving, but its interval no longer hides that
    st_lo, st_hi = r.intervals["savings_pct_statistical"]
    assert st_lo <= 0 <= st_hi


def test_without_the_thermal_model_the_statistical_interval_is_honest_about_the_season(same_house):
    """The suite's stub refuses rc_heat: the statistical estimate is the headline, and over a sun-changing season its
    interval (bootstrap draws of the baseline + Guideline 14) includes 0 for an unchanged house."""
    r = compare.compare(same_house, BEFORE, AFTER)
    assert r.ok and r.details["method"] == "statistical" and r.values["savings_pct_model"] is None
    assert "before period" in r.details["model_note"]
    lo, hi = r.intervals["savings_pct"]
    assert lo <= 0 <= hi and r.values["savings_pct"] == r.values["savings_pct_statistical"]
    assert r.details["statistical_bootstrap_draws"] >= 20
    assert any("sunnier" in c and "interval is wide because the season changed" in c for c in r.details["caveats"])


def test_compare_no_change_hand_days(conn):
    put_days(conn, calm(40, 1), calm(30, 2), after_start="2027-03-01")
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30"))
    assert r.ok, r.refusal
    lo, hi = r.intervals["savings_pct"]
    assert lo <= 0 <= hi


def test_compare_hand_days_with_real_saving(conn):
    after = calm(30, 2)
    after["runtime_heat_min"] = after["runtime_heat_min"] * 0.8      # 20% less runtime for the same weather
    put_days(conn, calm(40, 1), after, after_start="2027-03-01")
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30"))
    assert r.ok, r.refusal
    assert 10 < r.values["savings_pct"] < 30
    lo, hi = r.intervals["savings_pct"]
    assert 0 < lo < hi
    assert r.values["normal_year_heating_hours_change"] is None and "typical weather year" in r.details["normal_year_note"]


# ---- refusals: one test per text -----------------------------------------------------------------------------
def calm(n, seed):
    """Hand-made days that never ask for negative runtime (no sun term), so the baseline's clipping at 0 is not in play."""
    return hand_days(n, seed=seed, noise=3.0, sp=0.0, sun=0.0, b0=60.0)


def put_days(conn, before, after, after_start="2027-03-01"):
    after = after.copy()
    after.index = pd.date_range(after_start, periods=len(after), freq="D", name="date")
    save_days(conn, before)
    save_days(conn, after)


def test_refuses_few_days(conn):
    put_days(conn, hand_days(10, seed=1), hand_days(40, seed=2))
    r = compare.compare(conn, ("2027-01-01", "2027-01-10"), ("2027-03-01", "2027-04-09"))
    assert not r.ok and r.refusal == "needs at least 14 usable days before and after"
    assert r.grade == "insufficient" and r.details["usable_days"] == {"before": 10, "after": 40}
    # the other side, and excluded days do not count
    put_days(conn, hand_days(40, seed=1), hand_days(40, seed=2))
    conn.execute("UPDATE day SET excluded_reason = 'tag:guests' WHERE date >= '2027-03-05'")
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-04-09"))
    assert not r.ok and r.refusal == compare.REFUSE_FEW_DAYS and r.details["usable_days"]["after"] == 4
    assert not compare.compare(conn, ("2030-01-01", "2030-02-01"), ("2030-03-01", "2030-04-01")).ok   # nothing stored at all


def test_refuses_after_outside_before_range(conn):
    after = hand_days(30, seed=2, lo=-8.0, hi=18.0)                 # a much colder after period
    put_days(conn, hand_days(40, seed=1), after)
    outs = [json.loads(x)["out_mean"] for (x,) in conn.execute("SELECT data_json FROM day WHERE date < '2027-03-01'")]
    lo, hi = min(outs), max(outs)
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30"))
    assert not r.ok
    assert r.refusal == f"the after period has outdoor temperatures outside the before period's range ({lo:.0f}–{hi:.0f} °F)"
    # up to 20% outside is tolerated
    mild = hand_days(30, seed=2)
    mild.iloc[:5, mild.columns.get_loc("out_mean")] = lo - 5.0
    put_days(conn, hand_days(40, seed=1), mild)
    assert compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30")).ok


def test_refuses_poor_before_model(conn):
    put_days(conn, hand_days(40, seed=1, noise=70.0), hand_days(30, seed=2))
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30"))
    assert not r.ok and r.refusal == "the before model's grade is C or worse"
    assert r.details["before_grade"] in ("C", "insufficient")


def test_refuses_configuration_change_inside_a_period(conn):
    put_days(conn, hand_days(40, seed=1), hand_days(30, seed=2))
    ts = lambda s: int(pd.Timestamp(s, tz="America/New_York").timestamp())  # noqa: E731
    args = (("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-30"))
    for when in ("2027-01-20 12:00", "2027-03-15 08:00"):      # inside the before period, inside the after period
        with conn:
            conn.execute("DELETE FROM config_change")
            conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (ts(when), "equipmentSettings", "{\"stages\": 1}", "{\"stages\": 2}"))
        r = compare.compare(conn, *args)
        assert not r.ok and r.refusal == "a thermostat configuration change happened inside the comparison window"
        assert r.details["config_changes"][0]["field"] == "equipmentSettings"
    with conn:     # between the periods (the work itself may have involved one): not inside either
        conn.execute("DELETE FROM config_change")
        conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (ts("2027-02-20 12:00"), "equipmentSettings", "{\"stages\": 1}", "{\"stages\": 2}"))
    assert compare.compare(conn, *args).ok
    with conn:     # a preset edit inside a period is not a configuration change (spec 6.11): no refusal
        conn.execute("DELETE FROM config_change")
        conn.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (ts("2027-01-20 12:00"), "preset_2_heat_sp", "66", "64"))
    assert compare.compare(conn, *args).ok


def test_refuses_bad_ranges_and_unknown_log_entry(conn):
    put_days(conn, hand_days(40, seed=1), hand_days(30, seed=2))
    r = compare.compare(conn, ("2027-02-09", "2027-01-01"), ("2027-03-01", "2027-03-30"))
    assert not r.ok and "end on or after" in r.refusal
    r = compare.compare(conn, ("2027-01-01", "2027-03-05"), ("2027-03-01", "2027-03-30"))
    assert not r.ok and r.refusal == compare.REFUSE_ORDER
    r = compare.compare_log_entry(conn, 99)
    assert not r.ok and "no such house-log entry" in r.refusal
    with conn:
        conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-01-01','note','first day','',0)")
    assert compare.compare_log_entry(conn, 1).refusal == compare.REFUSE_FEW_DAYS     # nothing before the first day


# ---- the thermal-model part and the normal year ----------------------------------------------------------------
def test_param_changes_and_headline():
    before = AnalysisResult(kind="rc_heat", ok=True, values={"k_ua": 0.08, "k_inf": 0.0050, "tau_h": 12.0, "a_s": 0.0, "q0": 8.0},
                            intervals={"k_ua": (0.07, 0.09), "k_inf": (0.0047, 0.0053), "tau_h": (11.0, 13.0), "q0": (7.99, 8.01)})
    after = AnalysisResult(kind="rc_heat", ok=True, values={"k_ua": 0.081, "k_inf": 0.0041, "tau_h": 12.1, "a_s": 0.0, "q0": 8.08},
                           intervals={"k_ua": (0.071, 0.091), "k_inf": (0.0038, 0.0044), "tau_h": (11.1, 13.1), "q0": (8.07, 8.09)})
    pc = compare.param_changes(before, after)
    assert set(pc) == {"k_ua", "k_inf", "tau_h", "q0"}            # a_s is 0 before: no relative change
    assert pc["k_inf"]["change_pct"] == pytest.approx(-18.0)
    lo, hi = pc["k_inf"]["interval"]
    assert lo < -18 < hi < 0                                # excludes 0
    assert pc["k_ua"]["interval"][0] < 0 < pc["k_ua"]["interval"][1]
    h = compare.headline(pc)
    assert h.startswith("infiltration down 18 ± ") and h.endswith("%, conduction unchanged")
    assert pc["q0"]["interval"][0] > 0 and "heat-pump" not in h      # clearly +1%, but too small to mention
    assert compare.headline({}) == "the thermal model found no parameter to compare"
    flat = {"k_inf": pc["k_ua"], "k_ua": pc["k_ua"]}
    assert compare.headline(flat).startswith("no thermal-model parameter changed clearly")
    assert compare.param_change(0.0, 1.0, None, None) is None and compare.param_change(1.0, float("nan"), None, None) is None
    assert compare.param_change(1.0, 2.0, None, None)["interval"] is None


def test_physical_part_is_a_note_when_the_fit_refuses(sealed):
    r = compare.compare(sealed, BEFORE, AFTER)     # the suite's stub refuses rc_heat
    assert r.ok and r.details["param_changes"] == {} and r.details["headline"] is None
    assert "thermal model could not be fitted to the before period" in r.details["physical_note"]
    assert r.details["physical_windows"]["before"][1] == BEFORE[1]
    assert r.details["physical_windows"]["after"][1] <= AFTER[1]


def test_physical_fits_use_at_most_the_days_nearest_the_change(sealed, monkeypatch):
    monkeypatch.setattr(compare, "N_MODEL_DRAWS", 0)
    seen = []
    monkeypatch.setitem(engine.ANALYSES, "rc_heat", lambda inp: seen.append((inp.start, inp.end)) or true_rc(inp))
    compare.compare(sealed, BEFORE, AFTER)
    assert len(seen) == 2
    for start, end in seen:
        assert pd.Timestamp(end) - pd.Timestamp(start) <= pd.Timedelta(days=compare.RC_MAX_DAYS, hours=1)


def test_a_failing_thermal_fit_does_not_lose_the_comparison(sealed, monkeypatch):
    def boom(inp):
        raise RuntimeError("no luck")
    monkeypatch.setitem(engine.ANALYSES, "rc_heat", boom)
    r = compare.compare(sealed, BEFORE, AFTER)
    assert r.ok and "failed unexpectedly" in r.details["physical_note"] and r.details["method"] == "statistical"


def test_the_counterfactual_without_parameter_uncertainty_uses_the_model_bias_alone(sealed, monkeypatch):
    monkeypatch.setitem(engine.ANALYSES, "rc_heat", lambda inp: house_rc(OLD if pd.Timestamp(inp.start) < CHANGE else NEW, nmbe=2.0, rel_sd=0.0))
    r = compare.compare(sealed, BEFORE, AFTER)
    lo, hi = r.intervals["savings_pct"]
    assert r.details["model"]["draws"] == 0 and hi - lo == pytest.approx(2 * compare.CI * 2.0)
    # and with neither, no interval is invented
    monkeypatch.setitem(engine.ANALYSES, "rc_heat", lambda inp: house_rc(OLD, nmbe=float("nan"), rel_sd=0.0))
    r = compare.compare(sealed, BEFORE, AFTER)
    assert "savings_pct" not in r.intervals and "no interval" in r.details["interval_note"]


def typical_year():
    from hvac.db import WEATHER_COLUMNS
    idx = pd.date_range("2001-01-01", periods=8760, freq="1h", tz="UTC", name="ts")
    typical = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
    typical["temp"] = 45.0 + 25.0 * np.sin(2 * np.pi * (np.arange(8760) - 2200) / 8760)
    typical["wind"], typical["ghi"], typical["wall_s"], typical["snow_depth"] = 6.0, 100.0, 100.0, 0.0
    return typical


@pytest.fixture
def sealed_with_typical_year(sealed_db, tmp_path):
    import shutil
    from hvac.weather.typical_year import store_typical_year
    path = tmp_path / "typical.sqlite3"
    shutil.copy(sealed_db, path)
    c = db.connect(path)
    store_typical_year(c, typical_year(), {})
    yield c
    c.close()


def test_normal_year_change_from_the_change_point_models(sealed_with_typical_year):
    r = compare.compare(sealed_with_typical_year, BEFORE, AFTER)     # no thermal model: both periods' change-point fits
    assert r.ok, r.refusal
    change = r.values["normal_year_heating_hours_change"]
    assert change is not None and change < 0                      # the sealed house needs fewer hours in a typical year
    ny = r.details["normal_year"]
    assert ny["heating_hours_after"] < ny["heating_hours_before"] and "method" not in ny
    lo, hi = r.intervals["normal_year_heating_hours_change"]
    assert lo < change < hi
    assert any("typical-year change" in c for c in r.details["caveats"])     # it carries the season's sun


def test_normal_year_change_from_the_thermal_models(sealed_with_typical_year, with_true_rc, monkeypatch):
    monkeypatch.setattr(compare, "N_NORMAL_YEAR_DRAWS", 10)
    r = compare.compare(sealed_with_typical_year, BEFORE, AFTER)
    ny = r.details["normal_year"]
    assert ny["method"] == "thermal model" and ny["draws"] == 10
    change = r.values["normal_year_heating_hours_change"]
    assert change < 0 and ny["heating_hours_after"] < ny["heating_hours_before"]
    lo, hi = r.intervals["normal_year_heating_hours_change"]
    assert lo < change < hi < 0
    assert not any("typical-year change" in c for c in r.details["caveats"])


# ---- API and page --------------------------------------------------------------------------------------------
@pytest.fixture
def client(sealed_db):
    return make_client(sealed_db, FakeCollector(), now=NOW)


def test_api_compare_dates_and_log_entry(client, with_true_rc):
    body = {"before_start": BEFORE[0], "before_end": BEFORE[1], "after_start": AFTER[0], "after_end": AFTER[1]}
    first = client.post("/api/compare", json=body)
    assert first.status_code == 202 and first.json()["status"] == "running"     # the work runs in the background
    status, j = poll(client, "/api/compare", body)
    assert status == 200 and j["status"] == "done" and j["job"] == first.json()["job"]
    assert j["ok"] and j["values"]["savings_pct"] > 0 and j["intervals"]["savings_pct"][0] > 0
    assert j["details"]["method"] == "thermal model" and j["details"]["caveats"]
    assert "infiltration down" in j["details"]["headline"] and j["details"]["days"]
    _, j2 = poll(client, "/api/compare", {"log_id": 1, "days_each_side": 40})
    assert j2["ok"] and j2["details"]["log_id"] == 1


def test_api_compare_refusals_are_readable(client):
    _, j = poll(client, "/api/compare", {"before_start": "2027-01-06", "before_end": "2027-01-10", "after_start": "2027-02-19", "after_end": "2027-04-02"})
    assert not j["ok"] and j["refusal"] == compare.REFUSE_FEW_DAYS
    assert j["message"] == "not enough data yet: needs at least 14 usable days before and after" and j["values"] == {}
    _, j = poll(client, "/api/compare", {"log_id": 12345})
    assert not j["ok"] and j["message"] == "there is no such house-log entry"


def test_api_compare_reports_a_configuration_change(tmp_path):
    path = tmp_path / "cfg.sqlite3"
    c = db.connect(path)
    put_days(c, hand_days(40, seed=1), hand_days(30, seed=2))
    with c:
        c.execute("INSERT INTO config_change(ts, field, old, new) VALUES (?,?,?,?)", (int(pd.Timestamp("2027-01-20 17:00", tz="UTC").timestamp()), "thresholdSettings", "1", "2"))
    c.close()
    _, j = poll(make_client(path, FakeCollector(), now=NOW), "/api/compare",
                {"before_start": "2027-01-01", "before_end": "2027-02-09", "after_start": "2027-03-01", "after_end": "2027-03-30"})
    assert not j["ok"] and j["message"] == compare.REFUSE_CONFIG and j["details"]["config_changes"][0]["date"] == "2027-01-20"


def test_api_compare_validation(client):
    bad = [
        {}, {"before_start": "2027-01-06"}, {"log_id": "7"}, {"log_id": 0}, {"log_id": True}, {"log_id": 1, "days_each_side": 0},
        {"log_id": 1, "days_each_side": 9999},
        {"before_start": "2027-13-01", "before_end": "2027-02-01", "after_start": "2027-03-01", "after_end": "2027-04-01"},
        {"before_start": "0001-01-01", "before_end": "2027-02-01", "after_start": "2027-03-01", "after_end": "2027-04-01"},
    ]
    for body in bad:
        r = client.post("/api/compare", json=body)
        assert r.status_code == 422, body
    assert client.post("/api/compare", content="[1]", headers={"content-type": "application/json"}).status_code == 422


def test_compare_page(client, tmp_path):
    r = client.get("/compare")
    assert r.status_code == 200 and "Before and after" in r.text and "/static/compare.js" in r.text
    assert ('href="/compare"' in r.text) and client.get("/static/compare.js").status_code == 200
    js = client.get("/static/compare.js").text
    assert "d.caveats" in js and "/api/compare/jobs/" in js and "b.disabled = on" in js and "mine !== seq" in js
    empty = make_client(tmp_path / "empty.sqlite3", FakeCollector(), now=NOW)
    assert empty.get("/compare").status_code == 200
    _, j = poll(empty, "/api/compare", {"before_start": "2027-01-01", "before_end": "2027-01-31", "after_start": "2027-02-02", "after_end": "2027-03-01"})
    assert not j["ok"] and j["message"].startswith("not enough data yet")
    assert poll(empty, "/api/compare", {"log_id": 1})[1]["ok"] is False


def test_nothing_is_ever_sent_to_the_thermostat():
    import inspect
    from hvac.web import api_compare
    assert "send_str" not in inspect.getsource(compare) + inspect.getsource(api_compare)


# ---- early change-point estimates never drive a comparison ------------------------------------------------------
def test_refuses_when_the_before_period_has_only_an_early_estimate(conn):
    put_days(conn, calm(16, 1), calm(30, 2))
    r = compare.compare(conn, ("2027-01-01", "2027-01-16"), ("2027-03-01", "2027-03-30"))
    assert not r.ok and r.grade == "insufficient"
    assert r.refusal == compare.REFUSE_EARLY.format(period="before", n=16)
    assert "early estimate" in r.refusal and "21" in r.refusal
    assert r.details["usable_days"] == {"before": 16, "after": 30}


def test_an_after_period_with_only_an_early_estimate_is_not_rated(conn):
    from hvac.weather.typical_year import store_typical_year
    put_days(conn, calm(40, 1), calm(16, 2))
    store_typical_year(conn, typical_year(), {})
    r = compare.compare(conn, ("2027-01-01", "2027-02-09"), ("2027-03-01", "2027-03-16"))
    assert r.ok, r.refusal
    assert r.values["normal_year_heating_hours_change"] is None and "normal_year_heating_hours_change" not in r.intervals
    assert r.details["normal_year_note"] == compare.REFUSE_EARLY.format(period="after", n=16)
