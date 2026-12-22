"""Task 15: psychrometrics and humidity analysis."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hvac import config, db
from hvac.analysis import engine, humidity
from hvac.analysis.frames import samples_frame
from hvac.weather.psychro import dew_point_f, humidity_ratio, sat_vapor_pressure_pa
from test_web_core import FakeCollector, make_client

TZ = "America/New_York"
N0 = pd.Timestamp("2027-01-10")


def rh_for(w, t_f, p=1013.25):
    """Relative humidity (percent) that gives humidity ratio w at t_f."""
    e_hpa = w * p / (0.62198 + w)
    return e_hpa * 100 / (sat_vapor_pressure_pa(t_f) / 100)


def make_inputs(n, start=N0, scale=1.0, seed=0, a=800.0, b=40.0, c=60.0):
    """Daily rows and hourly weather where 1/dW = scale * (a + b*wind + c*sqrt(dT)) up to 3% noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq="D", name="date")
    out = rng.uniform(15, 40, n)
    wind = rng.uniform(2, 14, n)
    indoor = np.full(n, 68.0)
    dt = indoor - out
    inv = scale * (a + b * wind + c * np.sqrt(dt)) * rng.normal(1, 0.03, n)
    # outdoor air: 60% RH at the day's temperature
    w_out = np.asarray(humidity_ratio(out, 60.0))
    w_in = w_out + 1.0 / inv
    days = pd.DataFrame({
        "season": "heating", "excluded_reason": pd.Series([None] * n, dtype="object", index=dates),
        "out_mean": out, "wind_mean": wind, "dT": dt, "indoor_mean": indoor,
        "indoor_rh_mean": [rh_for(w, 68.0) for w in w_in],
    }, index=dates)
    hours = pd.date_range(pd.Timestamp(start, tz=TZ) - pd.Timedelta(days=2), periods=(n + 4) * 24, freq="1h").tz_convert("UTC")
    day_of = hours.tz_convert(TZ).tz_localize(None).normalize()
    temp = pd.Series(out, index=dates).reindex(day_of).ffill().bfill().to_numpy()
    wx = pd.DataFrame({"temp": temp, "rh": 60.0, "pressure": 1013.25}, index=pd.DatetimeIndex(hours, name="ts"))
    return days, wx


def test_humidity_ratio_reference():
    # 70 F, 50% RH at 1013.25 hPa: W = 0.622*e/(p-e) with e = 0.5*es(21.1 C) = 12.5 hPa, i.e. 0.00778
    # (the 0.00787 in the brief is the value for 50% *saturation*, not relative humidity)
    assert humidity_ratio(70.0, 50.0, 1013.25) == pytest.approx(0.00778, abs=0.00005)
    assert sat_vapor_pressure_pa(32.0) == pytest.approx(611.2, rel=0.002)
    assert humidity_ratio(70.0, 100.0) > humidity_ratio(70.0, 50.0) > humidity_ratio(70.0, 0.0) == 0.0
    assert humidity_ratio(70.0, 50.0, 900.0) > humidity_ratio(70.0, 50.0, 1013.25)  # thinner air carries more per kg
    v = humidity_ratio(np.array([60.0, np.nan]), np.array([40.0, 50.0]))
    assert v.shape == (2,) and np.isnan(v[1]) and v[0] > 0


def test_dew_point_reference():
    assert dew_point_f(70.0, 50.0) == pytest.approx(50.5, abs=0.3)
    assert dew_point_f(70.0, 100.0) == pytest.approx(70.0, abs=0.3)
    assert np.isnan(dew_point_f(70.0, 0.0))


def test_air_exchange_detects_tighter_house():
    # the exchange halves after day 40, so the same moisture generation gives twice the dW: 1/dW halves
    days, wx = make_inputs(80, scale=np.where(np.arange(80) < 40, 1.0, 0.5))
    first = humidity.air_exchange_index(days.iloc[:40], wx)
    assert first.ok and first.values["index"] == pytest.approx(100.0) and first.details["is_reference"]
    second = humidity.air_exchange_index(days.iloc[40:], wx, ref=first.values["raw"], ref_se=first.values["raw_se"])
    assert second.ok and second.values["index"] == pytest.approx(50.0, abs=15)
    assert not second.details["is_reference"]
    lo, hi = second.intervals["index"]
    assert lo < second.values["index"] < hi
    assert second.values["b"] > 0 and second.values["c"] > 0 and second.grade in ("A", "B", "C")


def test_air_exchange_refuses_short():
    days, wx = make_inputs(15)
    r = humidity.air_exchange_index(days, wx)
    assert not r.ok and "21" in r.refusal and r.grade == "insufficient"
    assert not humidity.air_exchange_index(days.iloc[0:0], wx).ok
    # warm or summer days do not count either
    warm = days.assign(out_mean=60.0)
    assert not humidity.air_exchange_index(pd.concat([warm] * 1), wx).ok
    # no outdoor humidity at all: nothing to compare with
    r = humidity.air_exchange_index(make_inputs(40)[0], None)
    assert not r.ok and "humidity" in r.refusal


def test_summer_moisture_refuses_then_reports():
    days, wx = make_inputs(10)
    r = humidity.summer_moisture(days.assign(season="cooling"), samples_frame([], []))
    assert not r.ok and "14" in r.refusal
    days, wx = make_inputs(30)
    cool = days.assign(season="cooling")
    t0 = int(pd.Timestamp(N0, tz=TZ).timestamp())
    # 3 days of samples every 10 min: cooling running all day, RH 70 in the first half, 50 in the second
    ts = list(range(t0, t0 + 3 * 86400, 600))
    rows = [(70.0, 70.0 if t < t0 + 36 * 3600 else 50.0, 2, 80.0, 74.0, 1, 1, 0, 0, 0, 0, "x", None) for t in ts]
    s = samples_frame(ts, rows)
    r = humidity.summer_moisture(cool, s, wx, tz=TZ)
    assert r.ok and r.n == 30
    assert r.values["high_rh_fraction"] == pytest.approx(0.5, abs=0.05)
    assert r.values["indoor_w"] > r.values["outdoor_w"] > 0
    assert r.values["w_difference"] == pytest.approx(r.values["indoor_w"] - r.values["outdoor_w"])
    no_wx = humidity.summer_moisture(cool, s, None, tz=TZ)
    assert no_wx.ok and no_wx.values["outdoor_w"] is None


def test_comfort_hours():
    ts = list(range(0, 10 * 3600 + 1, 600))
    rhs = [70.0 if t < 4 * 3600 else 20.0 if t < 6 * 3600 else 40.0 for t in ts]
    s = samples_frame(ts, [(70.0, rh, 1, 68.0, 78.0, 0, 0, 0, 0, 0, 0, "x", None) for rh in rhs])
    c = humidity.comfort_hours(s, pd.Timestamp(0, unit="s", tz="UTC"), pd.Timestamp(10 * 3600, unit="s", tz="UTC"))
    assert c["mould_risk_h"] == pytest.approx(4.0) and c["dry_h"] == pytest.approx(2.0)
    expected = (4 * dew_point_f(70.0, 70.0) + 2 * dew_point_f(70.0, 20.0) + 4 * dew_point_f(70.0, 40.0)) / 10
    assert c["indoor_dew_point_mean"] == pytest.approx(expected, abs=0.2)
    empty = humidity.comfort_hours(samples_frame([], []), pd.Timestamp(0, unit="s", tz="UTC"), pd.Timestamp(3600, unit="s", tz="UTC"))
    assert empty["mould_risk_h"] == 0 and empty["indoor_dew_point_mean"] is None


def test_engine_wrapper_saves_reference_once(conn):
    days, wx = make_inputs(40)
    inp = SimpleNamespace(conn=conn, settings={"tz": TZ}, days=days, weather_1h=wx, samples=None)
    first = humidity.run_air_exchange(inp)
    assert first.ok and first.values["index"] == pytest.approx(100.0)
    saved = json.loads(config.get_setting(conn, "air_exchange_ref"))["raw"]
    assert saved == pytest.approx(first.values["raw"]) and first.grade in ("A", "B")
    tighter, wx2 = make_inputs(40, scale=0.5, seed=3)
    second = humidity.run_air_exchange(SimpleNamespace(conn=conn, settings={"tz": TZ}, days=tighter, weather_1h=wx2, samples=None))
    assert second.values["index"] == pytest.approx(50.0, abs=15)
    assert json.loads(config.get_setting(conn, "air_exchange_ref"))["raw"] == pytest.approx(saved)


def test_registered_with_engine():
    assert "air_exchange" in engine.ANALYSES and "moisture_summer" in engine.ANALYSES
    assert engine._SPECS["air_exchange"].window_days == 60 and engine._SPECS["air_exchange"].rolling_step_days == 30


def test_pages_with_empty_db(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    c = db.connect(path)
    engine.run_nightly(c, datetime(2027, 1, 4, tzinfo=timezone.utc))
    c.close()
    client = make_client(path, FakeCollector(), now=datetime(2027, 1, 4, tzinfo=timezone.utc))
    page = client.get("/humidity")
    assert page.status_code == 200 and "NaN" not in page.text
    r = client.get("/api/humidity")
    assert r.status_code == 200 and "NaN" not in r.text
    j = r.json()
    assert j["air_exchange"]["ok"] is False and j["air_exchange"]["message"].startswith("not enough data yet")
    assert j["moisture_summer"]["ok"] is False
    assert j["trend"] == [] and j["scatter"]["dT"] == [] and len(j["comfort"]) == 2
    assert j["comfort"][0]["mould_risk_h"] == 0


# ---- final review C, I6: the reference window's uncertainty ------------------------------------------------
def test_index_interval_includes_the_reference_uncertainty():
    days, wx = make_inputs(80, scale=np.where(np.arange(80) < 40, 1.0, 0.5))
    first = humidity.air_exchange_index(days.iloc[:40], wx)
    raw, se = first.values["raw"], first.values["raw_se"]
    assert se > 0 and first.details["ref_se"] == pytest.approx(se)
    exact = humidity.air_exchange_index(days.iloc[40:], wx, ref=raw, ref_se=0.0)
    honest = humidity.air_exchange_index(days.iloc[40:], wx, ref=raw, ref_se=se)
    w0 = exact.intervals["index"][1] - exact.intervals["index"][0]
    w1 = honest.intervals["index"][1] - honest.intervals["index"][0]
    # both windows are about equally uncertain (relative), so the interval widens by roughly sqrt(2)
    assert w1 > 1.2 * w0
    legacy = humidity.air_exchange_index(days.iloc[40:], wx, ref=raw)  # a reference saved as a bare number
    assert "index" not in legacy.intervals and "not saved" in legacy.details["interval_note"]


def test_reference_is_saved_only_from_a_good_window(conn, monkeypatch):
    days, wx = make_inputs(40)
    inp = SimpleNamespace(conn=conn, settings={"tz": TZ}, days=days, weather_1h=wx, samples=None)
    real = humidity.air_exchange_index

    def graded_c(*a, **k):
        r = real(*a, **k)
        r.grade = "C"
        return r

    monkeypatch.setattr(humidity, "air_exchange_index", graded_c)
    r = humidity.run_air_exchange(inp)
    assert r.ok and "not saved" in r.details["reference_note"] and not config.get_setting(conn, "air_exchange_ref")
    monkeypatch.setattr(humidity, "air_exchange_index", real)
    humidity.run_air_exchange(inp)
    assert humidity.load_reference(conn)[0] == pytest.approx(r.values["raw"])
    config.set_setting(conn, "air_exchange_ref", "812.5")  # the old bare-number format still reads, without an se
    assert humidity.load_reference(conn) == (812.5, None)
    config.set_setting(conn, "air_exchange_ref", "garbage")
    assert humidity.load_reference(conn) == (None, None)


def test_air_exchange_refusal_counts_use_unfiltered_series():
    dates = pd.date_range("2026-12-01", periods=5, freq="D").strftime("%Y-%m-%d")
    days = pd.DataFrame(
        {
            "season": ["heating"] * 5,
            "excluded_reason": [None] * 5,
            "out_mean": [35.0, 35.0, 35.0, 35.0, 35.0],
            "indoor_mean": [68.0, 68.0, 68.0, 68.0, 68.0],
            "indoor_rh_mean": [45.0, 45.0, np.nan, 45.0, 10.0],
            "wind_mean": [5.0, np.nan, 5.0, 5.0, 5.0],
            "dT": [33.0, 33.0, 33.0, 33.0, 33.0],
        },
        index=dates,
    )
    idx = pd.date_range("2026-12-01", periods=5 * 24, freq="h", tz="UTC")
    weather = pd.DataFrame({"temp": 35.0, "rh": 60.0, "pressure": 1013.25}, index=idx)
    res = humidity.air_exchange_index(days, weather, tz="UTC")
    assert not res.ok
    assert "1 missing indoor temperature/humidity" in res.refusal
    assert "1 missing outdoor humidity/wind" in res.refusal
    assert "1 with moisture difference" in res.refusal


def test_pressure_for_elevation_and_dew_point_pressure():
    from hvac.weather.psychro import pressure_for_elevation

    # At 300 m (~984 ft), standard barometric pressure is ~977.7 hPa.
    p300 = pressure_for_elevation(300.0)
    assert p300 == pytest.approx(977.7, abs=0.5)
    assert pressure_for_elevation(None) == pytest.approx(1013.25)
    assert pressure_for_elevation(0.0) == pytest.approx(1013.25)

    # Moisture computed at 977 hPa inverted back at 977 hPa recovers original dew point (~60 F).
    w_gkg = float(humidity.moisture_gkg(60.0, 100.0, pressure_hpa=p300))
    assert humidity.dew_point_of_moisture(w_gkg, pressure_hpa=p300) == pytest.approx(60.0, abs=0.05)


def test_air_exchange_sherman_grimsrud_quadrature_model():
    days, wx = make_inputs(60, seed=7)
    res = humidity.air_exchange_index(days, wx)
    assert res.ok
    assert res.details["model"] == "dW = 1 / sqrt(a + b*wind_mph^2 + c*dT)"
    assert res.details["smoothing"] == "3D rolling mean"
    # Verify raw equals sqrt(a + b*U_ref^2 + c*dT_ref)
    a, b, c = res.values["a"], res.values["b"], res.values["c"]
    expected_raw = np.sqrt(a + b * humidity.REF_WIND_MPH**2 + c * humidity.REF_DT_F)
    assert res.values["raw"] == pytest.approx(expected_raw, rel=1e-6)


def test_p13_humidity_hac_and_grade_a_reference_upgrade(conn):
    rng = np.random.default_rng(13)
    n = 50
    dates = pd.date_range(N0, periods=n, freq="D", name="date")
    out = rng.uniform(15.0, 38.0, n)
    wind = rng.uniform(2.0, 14.0, n)
    dt = 68.0 - out
    roll = pd.DataFrame({"u2": wind ** 2, "dt": dt}, index=dates).rolling("3D", min_periods=1).mean()
    dw = (1.0 / np.sqrt(12000.0 + 180.0 * roll["u2"].to_numpy() + 400.0 * roll["dt"].to_numpy())) * rng.normal(1.0, 0.015, n)
    w_out = np.asarray(humidity_ratio(out, 60.0))
    days = pd.DataFrame({
        "season": "heating", "excluded_reason": pd.Series([None] * n, dtype="object", index=dates),
        "out_mean": out, "wind_mean": wind, "dT": dt, "indoor_mean": 68.0,
        "indoor_rh_mean": [rh_for(w, 68.0) for w in (w_out + dw)],
    }, index=dates)
    hours = pd.date_range(pd.Timestamp(N0, tz=TZ) - pd.Timedelta(days=2), periods=(n + 4) * 24, freq="1h").tz_convert("UTC")
    day_of = hours.tz_convert(TZ).tz_localize(None).normalize()
    temp = pd.Series(out, index=dates).reindex(day_of).ffill().bfill().to_numpy()
    wx = pd.DataFrame({"temp": temp, "rh": 60.0, "pressure": 1013.25}, index=pd.DatetimeIndex(hours, name="ts"))

    res = humidity.air_exchange_index(days, wx)
    assert res.ok and res.grade == "A"
    assert "HAC" in res.details["cov_type"]

    # Seed an initial Grade B reference, then confirm a Grade A (n >= 40) fit upgrades air_exchange_ref
    config.set_setting(conn, humidity.REF_SETTING, json.dumps({"raw": 150.0, "se": 12.0, "grade": "B", "n": 25}))
    assert humidity.load_reference_meta(conn)["grade"] == "B"
    inp = SimpleNamespace(conn=conn, days=days, weather_1h=wx, settings={"tz": TZ, "elevation_m": "0"})
    upgraded = humidity.run_air_exchange(inp)
    assert upgraded.ok and upgraded.grade == "A" and upgraded.n >= 40
    assert upgraded.details["is_reference"] is True and upgraded.details["reference_upgraded"] is True
    meta = humidity.load_reference_meta(conn)
    assert meta["grade"] == "A" and meta["raw"] == pytest.approx(upgraded.values["raw"])
