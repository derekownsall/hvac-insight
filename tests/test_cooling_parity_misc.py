"""Cooling beside heating: the sunny/cloudy pairs, the day-tag suggestions, the cooling bill's power draw, the bill
periods' cooling hours, the Now page's meter and the whole-home heat gain."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from hvac import config, cost, db, systems
from hvac.analysis import engine, solar, tags
from hvac.analysis.frames import samples_frame
from hvac.analysis.stats import AnalysisResult
from test_web_core import FakeCollector, make_client

TZ = "America/New_York"
NOW = datetime(2027, 7, 31, 16, tzinfo=timezone.utc)


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    db.connect(p).close()
    return p


@pytest.fixture
def conn(path):
    c = db.connect(path)
    yield c
    c.close()


def add_day(conn, day, coverage=100, **data):
    with conn:
        conn.execute("INSERT OR REPLACE INTO day(date, data_json, coverage_pct) VALUES (?,?,?)", (day, json.dumps(data), coverage))


# ---- sunny against cloudy, cooling ----------------------------------------------------------------------------------------
def summer_days():
    """20 July days, sunny and overcast alternating at the same temperature; the sun adds 60 min of cooling."""
    index = pd.date_range("2027-07-01", periods=20, freq="D", name="date")
    sunny = np.arange(20) % 2 == 0
    return pd.DataFrame({
        "season": "cooling", "excluded_reason": None, "out_mean": 80.0, "sun_kwh": np.where(sunny, 6.0, 2.0),
        "runtime_cool_min": np.where(sunny, 300.0, 240.0), "runtime_heat_min": 0.0,
    }, index=index)


def summer_hours(days):
    stamps = pd.date_range(pd.Timestamp("2027-07-01", tz=TZ), periods=24 * len(days), freq="1h").tz_convert("UTC")
    sunny = np.repeat(days["sun_kwh"].to_numpy() > 4, 24)
    return pd.DataFrame({"run_frac": np.where(sunny, 5 / 24, 4 / 24), "indoor_temp": np.where(sunny, 77.0, 75.5),
                         "cool_sp": 75.0, "heat_sp": 60.0}, index=stamps)


def test_cooling_pairs_show_what_the_sun_adds():
    days = summer_days()
    r = solar.sunny_cloudy_pairs(days, summer_hours(days), season="cooling")
    assert r.ok and r.kind == "sun_pairs_cool" and r.n >= 5
    assert r.values["runtime_diff_min"] == pytest.approx(60) and r.values["runtime_per_kwh"] == pytest.approx(15)
    assert r.values["clear_runtime_min"] == 300 and r.values["cloudy_runtime_min"] == 240
    assert r.details["hourly_profile_clear"][14] == pytest.approx(12.5)
    assert r.details["overshoot_f"]["clear"] == pytest.approx(2.0)     # counted while cooling runs too
    assert r.details["overshoot_f"]["cloudy"] == pytest.approx(0.5)


def test_cooling_pairs_refuse_and_skip_days_without_cooling():
    days = summer_days()
    r = solar.sunny_cloudy_pairs(days.iloc[:6], None, season="cooling")
    assert not r.ok and "usable cooling days" in r.refusal and "pairs" in r.refusal
    switched_off = days.assign(runtime_cool_min=0.0)
    r = solar.sunny_cloudy_pairs(switched_off, None, season="cooling")
    assert not r.ok and "0 usable cooling days" in r.refusal
    assert not solar.sunny_cloudy_pairs(days, None).ok     # the heating comparison takes no cooling day


def test_the_walls_come_from_the_summer_fit_when_there_is_no_winter_one():
    cool_rc = AnalysisResult(kind="rc_cool", ok=True, n=30, values={"a_s": 0.01}, intervals={"a_s": (0.008, 0.012)})
    cp = AnalysisResult(kind="cp_cool", ok=True, n=30, values={"sun_coef": 10.0})
    r = solar.solar_summary(summer_days(), AnalysisResult.refuse("rc_heat", "summer"), AnalysisResult.refuse("cp_heat", "summer"),
                            None, cp_cool=cp, rc_cool=cool_rc)
    assert r.ok and set(r.details["walls"]) == {"s"} and r.details["walls_reason"] is None


def test_the_sun_api_carries_the_cooling_pairs(path, conn):
    days = summer_days()
    for d, row in days.iterrows():
        add_day(conn, d.date().isoformat(), runtime_cool_min=row["runtime_cool_min"])
    result = solar.sunny_cloudy_pairs(days, summer_hours(days), season="cooling")
    engine._save(conn, "sun_pairs_cool", result, 0, int(NOW.timestamp()), 0)
    client = make_client(path, FakeCollector(), now=NOW)
    j = client.get("/api/sun").json()
    assert j["cooling_seen"] and j["pairs_cool"]["ok"] and len(j["cool_pair_rows"]) == result.n
    assert len(j["cool_profile"]["clear"]) == 24 and j["cool_overshoot_f"]["clear"] == pytest.approx(2.0)
    assert 'id="sun-summer"' in client.get("/sun").text
    assert "sun_pairs_cool" in engine.ANALYSES


def test_the_sun_api_without_cooling(path):
    j = make_client(path, FakeCollector(), now=NOW).get("/api/sun").json()
    assert j["cooling_seen"] is False and j["pairs_cool"]["ok"] is False and j["cool_pair_rows"] == []
    assert j["added_today_min"] is None


# ---- day tags on cooling days ---------------------------------------------------------------------------------------------
DAY = pd.Timestamp("2027-07-20")
MIDNIGHT = int(pd.Timestamp("2027-07-20 00:00", tz=TZ).timestamp())
NO_GAPS = pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True), "cause": pd.Series([], dtype="object")})


def at(h, m=0):
    return MIDNIGHT + h * 3600 + m * 60


def history(rows, cool_sp=78.0):
    """rows: (ts, indoor_temp, equipment_status) in cool mode."""
    full = [(t, temp, 50.0, 2, 60.0, cool_sp, eq, eq, bool(eq), False, 1, False, "x", t) for t, temp, eq in rows]
    return samples_frame([r[0] for r in full], [r[1:] for r in full])


def cool_cycle(a, b):
    return pd.DataFrame({"start": pd.to_datetime([a], unit="s", utc=True), "end": pd.to_datetime([b], unit="s", utc=True),
                         "mode": "cool", "spans_gap": False})


NO_CYCLES = pd.DataFrame({"start": pd.to_datetime([], utc=True), "end": pd.to_datetime([], utc=True),
                          "mode": pd.Series([], dtype="object"), "spans_gap": pd.Series([], dtype=bool)})


def weather(temps):
    """temps: {hour of the local day: outdoor temperature}."""
    index = pd.DatetimeIndex([pd.Timestamp(at(h), unit="s", tz="UTC") for h in temps])
    return pd.DataFrame({"temp": list(temps.values()), "ghi": 500.0}, index=index)


def rows_of(season="cooling"):
    return pd.DataFrame({"season": [season], "excluded_reason": [None], "sun_kwh": [5.0]}, index=pd.DatetimeIndex([DAY], name="date"))


HOT = {h: 90.0 for h in range(24)}


def test_windows_open_on_a_cooling_day():
    s = history([(at(13), 76, 1), (at(13, 10), 77, 1), (at(13, 20), 79, 1), (at(14), 78, 0)])
    found = tags.suggest(rows_of(), s, cool_cycle(at(13), at(14)), NO_GAPS, None, weather_1h=weather(HOT))
    assert [t for _, t, _ in found] == ["windows_open"] and "rose 3 F" in found[0][2] and "cooling" in found[0][2]
    colder = weather({h: 65.0 for h in range(24)})     # cooler air outside cannot have warmed the house
    assert tags.suggest(rows_of(), s, cool_cycle(at(13), at(14)), NO_GAPS, None, weather_1h=colder) == []
    assert tags.suggest(rows_of("heating"), s, cool_cycle(at(13), at(14)), NO_GAPS, None, weather_1h=weather(HOT)) == []


def test_something_else_cooling_the_house():
    s = history([(at(13), 73, 0), (at(14), 72, 0), (at(16), 73, 0), (at(17), 78, 0)])
    found = tags.suggest(rows_of(), s, NO_CYCLES, NO_GAPS, None, weather_1h=weather(HOT))
    assert [t for _, t, _ in found] == ["other"] and "below the cooling setting" in found[0][2] and "4.0 h" in found[0][2]
    assert tags.suggest(rows_of(), s, NO_CYCLES, NO_GAPS, None) == []               # no weather: cannot tell
    night = weather({h: 70.0 for h in range(24)})
    assert tags.suggest(rows_of(), s, NO_CYCLES, NO_GAPS, None, weather_1h=night) == []
    warming = history([(at(13), 72, 0), (at(14), 73, 0), (at(16), 75, 0), (at(17), 78, 0)])   # just still cool from the night
    assert tags.suggest(rows_of(), warming, NO_CYCLES, NO_GAPS, None, weather_1h=weather(HOT)) == []


# ---- the cooling bill and the bill periods --------------------------------------------------------------------------------
def measured(conn, mode, minutes, watts, t0):
    with conn:
        conn.execute("INSERT INTO cycle(start_ts, end_ts, mode, aux) VALUES (?,?,?,0)", (t0, t0 + minutes * 60, mode))
        conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?,'heat_pump',?)",
                         [(t0 + i * 60, watts) for i in range(minutes)])


def cooling_year(conn):
    config.set_setting(conn, "electricity_price", "0.10")
    engine._save(conn, "normal_year", AnalysisResult(kind="normal_year", ok=True, n=30, values={"cooling_hours": 500.0}), 0, 1, 1)
    return cost.cooling_year(conn, date(2027, 7, 31))


def test_the_cooling_bill_uses_the_measured_draw(conn):
    for key, value in (("rated_cooling_btuh", "36000"), ("seer2", "18")):
        config.set_setting(conn, key, value)
    measured(conn, "heat", 120, 4000.0, 1_800_000_000)
    measured(conn, "cool", 30, 900.0, 1_801_000_000)       # too little to replace the rating
    out = cooling_year(conn)
    assert out["ok"] and out["rough"] and out["kw"] == pytest.approx(2.0) and "SEER2" in out["source"]
    measured(conn, "cool", 90, 900.0, 1_802_000_000)
    out = cooling_year(conn)
    # 2h of cooling readings without outdoor temperature span wins over ratings but stays rough until >=3h & >=10 F span.
    assert out["rough"] and out["kw"] == pytest.approx(0.9) and out["dollars"] == pytest.approx(500 * 0.9 * 0.10)
    assert "hours of cooling" in out["source"]
    assert cost.power_draw(conn)["kw"] == pytest.approx(4.0)     # heating is still its own minutes


def test_the_cooling_bill_refuses_without_a_draw(conn):
    out = cooling_year(conn)
    assert not out["ok"] and "power draw while cooling" in out["reason"]


def test_bill_periods_show_cooling_hours_only_once_it_has_cooled(path, conn):
    client = make_client(path, FakeCollector(), now=NOW)
    for start, end in (("2027-06-01", "2027-07-01"), ("2027-07-01", "2027-07-31")):
        assert client.post("/api/bills", json={"start_date": start, "end_date": end, "kwh": 900}).status_code == 201
    add_day(conn, "2027-06-02", runtime_heat_min=60, runtime_cool_min=0)
    assert all("cooling_hours" not in u for u in client.get("/api/bills").json()["usage"])
    add_day(conn, "2027-07-02", runtime_heat_min=0, runtime_cool_min=120)
    add_day(conn, "2027-07-03", runtime_heat_min=0, runtime_cool_min=240)
    add_day(conn, "2027-07-04", coverage=40, runtime_heat_min=0, runtime_cool_min=600)    # an incomplete day is not counted
    july, june = client.get("/api/bills").json()["usage"]
    assert july["cooling_hours"] == 6 and july["cooling_hours_per_day"] == 3 and july["heating_hours"] == 0
    assert june["cooling_hours"] == 0 and june["heating_hours"] == 1


# ---- the Now page ---------------------------------------------------------------------------------------------------------
def test_now_counts_down_to_the_first_cooling_estimate(path, conn):
    engine._save(conn, "cp_cool", AnalysisResult.refuse("cp_cool", "only 3 usable cooling days so far", n=3), 0, 1, 1)
    j = make_client(path, FakeCollector(), now=NOW).get("/api/now").json()
    assert j["cooling_weather"] is False and j["cool_progress"] is None              # nothing has cooled: stay quiet
    add_day(conn, "2027-07-30", runtime_cool_min=90)
    client = make_client(path, FakeCollector(), now=NOW)
    j = client.get("/api/now").json()
    assert j["cooling_weather"] is True and j["cool_progress"] == {"have": 3, "early": 5, "full": 21}
    assert 'id="cool-meter"' in client.get("/").text
    engine._save(conn, "cp_cool", AnalysisResult.refuse("cp_cool", "the daily mean outdoor temperature spans only 3 F", n=8), 0, 2, 2)
    j = client.get("/api/now").json()
    assert j["cooling_weather"] is True and j["cool_progress"] is None                # the reason is shown instead


# ---- the whole home -------------------------------------------------------------------------------------------------------
OUTS = [72 + (i * 7) % 20 for i in range(30)]


def summer(conn, per_degree):
    for i, out in enumerate(OUTS):
        add_day(conn, f"2027-07-{i + 1:02d}", runtime_heat_min=0, runtime_cool_min=max(0, (out - 65) * per_degree),
                out_mean=out, indoor_mean=75.0, season="cooling", wind_mean=5.0, sun_kwh=5.0)


def test_the_whole_home_heat_gain(path, conn):
    systems.add(conn, name="Upstairs", source="csv")
    summer(conn, 12)
    other = systems.open_system(conn, 2)
    summer(other, 6)
    other.close()
    home = systems.home(conn, NOW)
    assert home["cooled"] and home["cool"].values["heat_gain_index"] == pytest.approx(9, abs=0.5)
    assert not home["heat"].ok and home["shares"] == {1: pytest.approx(2 / 3), 2: pytest.approx(1 / 3)}
    j = make_client(path, FakeCollector(), now=NOW).get("/api/systems").json()
    assert j["home_cooling"]["heat_gain"] == pytest.approx(9, abs=0.5)
    assert j["systems"][0]["cool_fit"]["heat_gain"] == pytest.approx(12, abs=0.5)


def test_no_summer_block_without_cooling(path, conn):
    add_day(conn, "2027-07-01", runtime_heat_min=100, runtime_cool_min=0, out_mean=40, season="heating")
    j = make_client(path, FakeCollector(), now=NOW).get("/api/systems").json()
    assert j["home_cooling"] is None and j["systems"][0]["cool_fit"] is None
