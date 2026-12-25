import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import pytest

from hvac import config
from hvac.db import WEATHER_COLUMNS
from hvac.weather import fetcher, openmeteo, sun
from hvac.weather.store import load_weather, upsert_weather

FIX = Path(__file__).parent / "fixtures"
BASE = 1797163200  # 2026-12-13 12:00 UTC, first row of the fixtures
LAT, LON = 38.45, -84.94


def fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class _Ctx:
    def __init__(self, payload):
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    async def json(self):
        return self.payload


class FakeHttp:
    """Stands in for aiohttp.ClientSession: get(url, params=...) -> async context manager."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, params=None):
        self.calls.append((url, params))
        return _Ctx(self.handler(url, params))


def frame(rows: dict[str, list], start: str = "2026-01-15 12:00", freq: str = "1h") -> pd.DataFrame:
    n = len(next(iter(rows.values())))
    index = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="ts")
    return pd.DataFrame(rows, index=index, dtype="float64")


def stored(conn, ts, resolution, source, column):
    row = conn.execute(
        f"SELECT {column} FROM weather WHERE ts=? AND resolution=? AND source=?", (ts, resolution, source)
    ).fetchone()
    return None if row is None else row[0]


# ---------------------------------------------------------------- parsing

def test_to_frame_renames_and_units():
    payload = fixture("openmeteo_forecast.json")
    hourly = openmeteo.to_frame(payload, "hourly")
    assert set(hourly.columns) == set(openmeteo.RENAME.values())
    assert hourly.index.tz is not None and str(hourly.index.tz) == "UTC"
    assert hourly.index[0] == pd.Timestamp(BASE, unit="s", tz="UTC")
    assert hourly["ghi"].isna().tolist() == [False, False, False, True, False, False]  # null -> NaN
    assert hourly["temp"].iloc[0] == 30.0
    m15 = openmeteo.to_frame(payload, "minutely_15")
    assert len(m15) == 8
    assert not {"pressure", "cloud", "snow_depth"} & set(m15.columns)
    assert math.isnan(m15["ghi"].iloc[2])


def test_variable_lists_and_request_units():
    assert len(openmeteo.HOURLY_VARS) == 16
    assert set(openmeteo.HOURLY_VARS) - set(openmeteo.MINUTELY15_VARS) == {
        "surface_pressure", "cloud_cover", "snow_depth"}


async def test_fetch_recent_and_forecast_splits_at_now():
    payload = fixture("openmeteo_forecast.json")
    http = FakeHttp(lambda url, params: payload)
    now = BASE + 2 * 3600 + 600  # 14:10 UTC
    m15, obs, fc = await openmeteo.fetch_recent_and_forecast(http, LAT, LON, now=now)
    url, params = http.calls[0]
    assert url == "https://api.open-meteo.com/v1/forecast"
    assert params["past_days"] == 3 and params["forecast_days"] == 7
    assert params["temperature_unit"] == "fahrenheit" and params["wind_speed_unit"] == "mph"
    assert params["timezone"] == "GMT" and params["timeformat"] == "unixtime"
    assert len(obs) == 3 and len(fc) == 3  # 12,13,14 vs 15,16,17
    assert obs.index.max() < fc.index.min()
    assert len(m15) == 8 and m15.index.max() <= pd.Timestamp(now, unit="s", tz="UTC")


async def test_fetch_archive_splits_into_year_chunks():
    payload = fixture("openmeteo_archive.json")
    http = FakeHttp(lambda url, params: payload)
    out = await openmeteo.fetch_archive(http, LAT, LON, date(2024, 1, 1), date(2025, 6, 30))
    assert len(http.calls) == 2
    first, second = (c[1] for c in http.calls)
    assert first["start_date"] == "2024-01-01" and first["end_date"] == "2024-12-30"
    assert second["start_date"] == "2024-12-31" and second["end_date"] == "2025-06-30"
    assert http.calls[0][0] == "https://archive-api.open-meteo.com/v1/archive"
    assert not out.index.has_duplicates and len(out) == 6


async def test_geocode_picks_state():
    results = {"results": [
        {"name": "Exampleville", "latitude": 40.0, "longitude": -83.2, "admin1": "Ohio"},
        {"name": "Exampleville", "latitude": 38.4561, "longitude": -84.9433, "admin1": "Kentucky"},
    ]}
    http = FakeHttp(lambda url, params: results if params["name"] == "Exampleville" else {})
    lat, lon, name = await openmeteo.geocode(http, "Exampleville", "KY")
    assert (lat, lon) == (38.4561, -84.9433) and name == "Exampleville, KY"
    assert http.calls[0][1]["country_code"] == "US" and http.calls[0][1]["count"] == 10
    with pytest.raises(LookupError):
        await openmeteo.geocode(http, "Exampleville", "TX")


# ---------------------------------------------------------------- sun geometry

def test_radiation_midpoint_alignment():
    # A 1h row stamped 13:00 UTC is the mean of 12:00-13:00: sun position is that at 12:30.
    df = frame({"ghi": [300.0], "dni": [500.0], "diffuse": [100.0]}, start="2026-03-20 13:00")
    out = sun.add_sun_columns(df, LAT, LON, 60)
    expected = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(["2026-03-20 12:30"], tz="UTC"), LAT, LON)
    assert out["sun_elevation"].iloc[0] == pytest.approx(expected["elevation"].iloc[0], abs=0.01)
    assert out["sun_azimuth"].iloc[0] == pytest.approx(expected["azimuth"].iloc[0], abs=0.01)
    # 15-minute rows use the 7.5 minute offset.
    q = sun.add_sun_columns(df, LAT, LON, 15)
    exp15 = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(["2026-03-20 12:52:30"], tz="UTC"), LAT, LON)
    assert q["sun_elevation"].iloc[0] == pytest.approx(exp15["elevation"].iloc[0], abs=0.01)
    assert out.index.equals(df.index) and "sun_elevation" not in df.columns  # input untouched


def test_wall_irradiance_sanity():
    # Mid-January solar noon at a mid-latitude US longitude is about 17:45 UTC; the row ending 18:15 is centred there.
    df = frame({"ghi": [450.0], "dni": [800.0], "diffuse": [100.0], "snow_depth": [0.0]}, start="2026-01-15 18:15")
    out = sun.add_sun_columns(df, LAT, LON, 60).iloc[0]
    assert 25 < out["sun_elevation"] < 35 and abs(out["sun_azimuth"] - 180) < 6
    assert out["wall_s"] > out["wall_e"]
    assert out["wall_s"] > out["wall_w"]
    assert out["wall_n"] < 0.6 * 100 + 0.2 * 450 * 0.5   # no beam: sky (with the Perez horizon band) and ground
    assert out["wall_n"] > 0  # sky diffuse + ground reflection


def test_snow_raises_ground_reflection_and_nan_propagates():
    base = {"ghi": [450.0, 450.0, np.nan], "dni": [800.0, 800.0, 800.0], "diffuse": [100.0, 100.0, 100.0]}
    df = frame({**base, "snow_depth": [0.0, 0.2, 0.0]}, start="2026-01-15 18:15")
    out = sun.add_sun_columns(df, LAT, LON, 60)
    assert out["wall_n"].iloc[1] > out["wall_n"].iloc[0]
    assert out[["wall_n", "wall_e", "wall_s", "wall_w"]].iloc[2].isna().all()
    assert (out["wall_s"].dropna() >= 0).all()


# ---------------------------------------------------------------- storage

def test_null_values_do_not_overwrite(conn):
    ts = pd.Timestamp("2026-01-15 12:00", tz="UTC")
    upsert_weather(conn, frame({"ghi": [300.0], "temp": [30.0]}), "1h", "obs")
    upsert_weather(conn, frame({"ghi": [np.nan], "temp": [31.0]}), "1h", "obs")
    sec = int(ts.timestamp())
    assert stored(conn, sec, "1h", "obs", "ghi") == 300.0  # NaN did not erase it
    assert stored(conn, sec, "1h", "obs", "temp") == 31.0  # a real value still updates
    # also when the frame lacks the column entirely
    upsert_weather(conn, frame({"temp": [32.0]}), "1h", "obs")
    assert stored(conn, sec, "1h", "obs", "ghi") == 300.0
    assert conn.execute("SELECT COUNT(*) FROM weather").fetchone()[0] == 1


def test_upsert_nan_into_new_row_stores_null(conn):
    n = upsert_weather(conn, frame({"ghi": [np.nan, 5.0]}), "1h", "obs")
    assert n == 2
    sec = int(pd.Timestamp("2026-01-15 12:00", tz="UTC").timestamp())
    assert stored(conn, sec, "1h", "obs", "ghi") is None


def test_precedence_archive_over_obs(conn):
    upsert_weather(conn, frame({"temp": [30.0]}), "1h", "obs")
    upsert_weather(conn, frame({"temp": [31.0]}), "1h", "archive")
    upsert_weather(conn, frame({"temp": [29.0]}), "1h", "forecast")
    start = datetime(2026, 1, 15, 11, tzinfo=timezone.utc)
    end = datetime(2026, 1, 15, 13, tzinfo=timezone.utc)
    out = load_weather(conn, start, end)
    assert out["temp"].tolist() == [31.0]
    assert list(out.columns) == WEATHER_COLUMNS
    assert str(out.index.tz) == "UTC"


def test_precedence_fills_nan_from_lower_source(conn):
    upsert_weather(conn, frame({"temp": [30.0], "ghi": [200.0]}), "1h", "obs")
    upsert_weather(conn, frame({"temp": [31.0], "ghi": [np.nan]}), "1h", "archive")
    out = load_weather(conn, datetime(2026, 1, 15, 11, tzinfo=timezone.utc), datetime(2026, 1, 15, 13, tzinfo=timezone.utc))
    assert out["temp"].iloc[0] == 31.0 and out["ghi"].iloc[0] == 200.0


def test_load_weather_5min_interpolation(conn):
    upsert_weather(conn, frame({"temp": [30.0, 36.0], "ghi": [100.0, 400.0]}), "1h", "obs")
    out = load_weather(
        conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 13, tzinfo=timezone.utc), "5min"
    )
    assert len(out) == 13
    at = lambda hhmm, col: out.loc[pd.Timestamp(f"2026-01-15 {hhmm}", tz="UTC"), col]
    assert at("12:30", "temp") == pytest.approx(33.0)
    assert at("12:30", "ghi") == 400.0  # radiation of the hour ending 13:00, repeated
    assert at("12:05", "ghi") == 400.0
    assert at("12:00", "ghi") == 100.0 and at("13:00", "ghi") == 400.0
    assert at("12:00", "temp") == 30.0


def test_load_weather_15min_prefers_quarter_hour_obs(conn):
    upsert_weather(conn, frame({"temp": [30.0, 36.0]}), "1h", "obs")
    upsert_weather(conn, frame({"temp": [31.0, 32.0]}, start="2026-01-15 12:15", freq="15min"), "15m", "obs")
    out = load_weather(
        conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 13, tzinfo=timezone.utc), "15min"
    )
    t = lambda hhmm: out.loc[pd.Timestamp(f"2026-01-15 {hhmm}", tz="UTC"), "temp"]
    assert t("12:15") == 31.0 and t("12:30") == 32.0  # 15m obs win
    assert t("12:45") == pytest.approx(34.5)  # no 15m row: hourly interpolated
    assert t("12:00") == 30.0 and t("13:00") == 36.0


def test_load_weather_hourly_falls_back_to_quarter_hour_average(conn):
    upsert_weather(conn, frame({"temp": [40.0, 42.0, 44.0, 46.0], "precip": [1.0] * 4, "ghi": [10.0, 20.0, 30.0, 40.0]},
                               start="2026-01-15 12:15", freq="15min"), "15m", "obs")
    out = load_weather(conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 14, tzinfo=timezone.utc))
    assert len(out) == 1
    row = out.iloc[0]
    assert out.index[0] == pd.Timestamp("2026-01-15 13:00", tz="UTC")
    assert row["temp"] == pytest.approx(43.0) and row["ghi"] == pytest.approx(25.0)
    assert row["precip"] == pytest.approx(4.0)  # totals are summed, not averaged


def test_load_weather_empty(conn):
    out = load_weather(conn, datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 2, tzinfo=timezone.utc), "5min")
    assert out.empty and list(out.columns) == WEATHER_COLUMNS


# ---------------------------------------------------------------- location and jobs

async def test_ensure_location_uses_settings_then_geocodes(conn):
    http = FakeHttp(lambda url, params: {"results": [
        {"name": "Exampleville", "latitude": 38.4561, "longitude": -84.9433, "admin1": "Kentucky"}]})
    record = {"deviceWeatherLocation": {"city": "Exampleville", "state": "KY"}}
    assert await fetcher.ensure_location(conn, http, record) == (38.4561, -84.9433)
    assert config.get_float(conn, "lat") == 38.4561 and config.get_setting(conn, "location_name") == "Exampleville, KY"
    http.calls.clear()
    assert await fetcher.ensure_location(conn, http, None) == (38.4561, -84.9433)
    assert http.calls == []  # settings win, no network
    config.set_setting(conn, "lat", "")
    with pytest.raises(LookupError):
        await fetcher.ensure_location(conn, http, None)


def make_jobs(conn, now):
    payload = fixture("openmeteo_forecast.json")
    http = FakeHttp(lambda url, params: fixture("openmeteo_archive.json") if "archive" in url else payload)
    config.set_setting(conn, "lat", str(LAT))
    config.set_setting(conn, "lon", str(LON))
    return fetcher.WeatherJobs(conn, http, now_fn=lambda: now), http


async def test_refresh_recent_stores_obs_forecast_and_drops_old_forecast(conn):
    now = BASE + 2 * 3600 + 600
    # an old forecast row (more than an hour old) must be cleaned up
    upsert_weather(conn, frame({"temp": [20.0]}, start="2026-12-13 09:00"), "1h", "forecast")
    jobs, _ = make_jobs(conn, now)
    counts = await jobs.refresh_recent()
    assert counts == {"obs_15m": 8, "obs_1h": 3, "forecast_1h": 3}
    sources = dict(conn.execute("SELECT source || resolution, COUNT(*) FROM weather GROUP BY 1").fetchall())
    assert sources == {"obs15m": 8, "obs1h": 3, "forecast1h": 3}
    row = conn.execute("SELECT sun_elevation, wall_s, ghi FROM weather WHERE source='obs' AND resolution='1h' ORDER BY ts").fetchall()
    assert row[0]["sun_elevation"] is not None and row[0]["wall_s"] is not None
    # the hourly fixture has a null ghi at index 3 (forecast side): stays null, no wall values
    null_row = conn.execute("SELECT ghi, wall_s FROM weather WHERE source='forecast' AND ts=?", (BASE + 3 * 3600,)).fetchone()
    assert null_row["ghi"] is None and null_row["wall_s"] is None


async def test_refresh_archive_marks_source_archive(conn):
    jobs, http = make_jobs(conn, BASE)
    assert await jobs.refresh_archive(date(2026, 12, 1), date(2026, 12, 3)) == 6
    assert conn.execute("SELECT COUNT(*) FROM weather WHERE source='archive' AND resolution='1h'").fetchone()[0] == 6
    assert http.calls[0][1]["start_date"] == "2026-12-01"


def test_backfill_range_and_archive_schedule(conn):
    now = datetime(2026, 12, 13, 15, 0, tzinfo=timezone.utc).timestamp()  # 10:00 New York
    jobs, _ = make_jobs(conn, now)
    assert jobs._backfill_range() == (date(2026, 11, 13), date(2026, 12, 8))  # no samples: today-30 .. today-5
    first = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc).timestamp()
    conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (?, 70)", (int(first),))
    assert jobs._backfill_range() == (date(2026, 12, 1), date(2026, 12, 8))
    upsert_weather(conn, frame({"temp": [1.0]}), "1h", "archive")
    assert jobs._backfill_range() is None  # not on later runs
    nxt = datetime.fromtimestamp(jobs.next_archive_run(), timezone.utc)
    assert nxt == datetime(2026, 12, 14, 8, 30, tzinfo=timezone.utc)  # 03:30 EST next day


async def test_run_stops_promptly_and_survives_failures(conn):
    import asyncio

    config.set_setting(conn, "lat", str(LAT))
    config.set_setting(conn, "lon", str(LON))

    def boom(url, params):
        raise OSError("offline")

    jobs = fetcher.WeatherJobs(conn, FakeHttp(boom))
    stop = asyncio.Event()
    task = asyncio.create_task(jobs.run(stop))
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, timeout=2)
    assert conn.execute("SELECT COUNT(*) FROM weather").fetchone()[0] == 0


def test_long_gaps_are_nan_short_gaps_interpolate(conn):
    # rows 6 h apart (long gap) then 2 h apart (short gap)
    idx = pd.DatetimeIndex(["2026-01-15 12:00", "2026-01-15 18:00", "2026-01-15 20:00"], tz="UTC", name="ts")
    upsert_weather(conn, pd.DataFrame({"temp": [30.0, 36.0, 38.0]}, index=idx), "1h", "obs")
    for freq in ("5min", "15min"):
        out = load_weather(conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 20, tzinfo=timezone.utc), freq)
        t = out["temp"]
        inside = t[(t.index > pd.Timestamp("2026-01-15 12:00", tz="UTC")) & (t.index < pd.Timestamp("2026-01-15 18:00", tz="UTC"))]
        assert inside.isna().all()  # rows may be absent (all-NaN rows are dropped) but never filled
        assert t.loc[pd.Timestamp("2026-01-15 12:00", tz="UTC")] == 30.0
        assert t.loc[pd.Timestamp("2026-01-15 19:00", tz="UTC")] == pytest.approx(37.0)


def test_long_gap_in_quarter_series_falls_back_to_hourly(conn):
    upsert_weather(conn, frame({"temp": [30.0, 40.0]}), "1h", "obs")
    idx = pd.DatetimeIndex(["2026-01-15 12:00", "2026-01-15 13:00"], tz="UTC", name="ts")
    upsert_weather(conn, pd.DataFrame({"temp": [100.0, 100.0]}, index=idx), "15m", "obs")  # 60 min apart: too far
    out = load_weather(conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 13, tzinfo=timezone.utc), "5min")
    assert out.loc[pd.Timestamp("2026-01-15 12:30", tz="UTC"), "temp"] == pytest.approx(35.0)  # no mixing


async def test_15m_walls_use_snow_albedo_from_hourly(conn, tmp_path):
    from hvac import db

    def walls(snow, database):
        payload = fixture("openmeteo_forecast.json")
        payload["hourly"]["snow_depth"] = [snow] * 6
        http = FakeHttp(lambda url, params: payload)
        config.set_setting(database, "lat", str(LAT))
        config.set_setting(database, "lon", str(LON))
        return fetcher.WeatherJobs(database, http, now_fn=lambda: BASE + 2 * 3600 + 600)

    other = db.connect(tmp_path / "other.sqlite3")
    try:
        await walls(0.5, conn).refresh_recent()
        await walls(0.0, other).refresh_recent()
        q = "SELECT wall_n, snow_depth FROM weather WHERE resolution='15m' AND source='obs' ORDER BY ts"
        snowy, bare = conn.execute(q).fetchall(), other.execute(q).fetchall()
    finally:
        other.close()
    assert all(r["snow_depth"] is None for r in snowy)  # not stored on 15m rows
    assert all(s["wall_n"] > b["wall_n"] for s, b in zip(snowy, bare) if b["wall_n"] is not None and b["wall_n"] > 0)
    assert any((b["wall_n"] or 0) > 0 for b in bare)


# ---- final fix wave ---------------------------------------------------------------------------------------------
def test_dew_point_is_the_exact_inverse_of_the_vapour_pressure_formula():
    from hvac.weather import psychro

    for t_f in (-10.0, 20.0, 50.0, 68.0, 86.0, 104.0):
        for rh in (5.0, 30.0, 55.0, 100.0):
            td = psychro.dew_point_f(t_f, rh)
            assert psychro.sat_vapor_pressure_pa(td) == pytest.approx(rh / 100 * psychro.sat_vapor_pressure_pa(t_f), rel=1e-9)
    assert psychro.dew_point_f(86.0, 100.0) == pytest.approx(86.0, abs=1e-9)  # was 0.4 F low at 30 C
    assert np.isnan(psychro.dew_point_f(60.0, 0.0)) and np.isnan(psychro.dew_point_f(np.nan, 50.0))


def test_a_partial_hour_of_quarter_rows_is_not_an_hourly_value(conn):
    upsert_weather(conn, frame({"temp": [40.0, 42.0, 44.0], "precip": [1.0] * 3},
                               start="2026-01-15 12:15", freq="15min"), "15m", "obs")  # 12:15..12:45, the hour is not complete
    out = load_weather(conn, datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 1, 15, 14, tzinfo=timezone.utc))
    assert out.empty


def test_no_beam_reaches_a_wall_while_the_sun_is_below_the_horizon():
    idx = pd.date_range("2026-12-13 21:00", periods=3, freq="1h", tz="UTC")  # around local sunset at 38N
    df = pd.DataFrame({"dni": 80.0, "ghi": 5.0, "diffuse": 5.0, "snow_depth": 0.0}, index=idx)
    with_sun = sun.add_sun_columns(df, LAT, LON, 60)
    night = with_sun[with_sun["sun_elevation"] < 0]
    assert len(night) >= 1
    # with the sun down a wall gets at most the diffuse and ground parts: no more than ghi + diffuse
    walls = night[["wall_n", "wall_e", "wall_s", "wall_w"]].to_numpy()
    assert (walls <= 10.0 + 1e-9).all()


async def test_openmeteo_retries_transient_503_and_fetcher_scrubs_coords_in_logs(conn, monkeypatch, caplog):
    import logging

    import aiohttp
    from types import SimpleNamespace

    monkeypatch.setattr(openmeteo, "RETRY_BACKOFF_S", 0.01)
    attempts = {"n": 0}

    class RetryResp:
        def __init__(self, status, data):
            self.status = status
            self._data = data
            self.headers = {}

        def raise_for_status(self):
            if self.status >= 400:
                raise aiohttp.ClientResponseError(SimpleNamespace(real_url="http://x"), (), status=self.status)

        async def json(self):
            return self._data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class RetryHTTP:
        def get(self, url, params=None):
            attempts["n"] += 1
            if attempts["n"] < 3:
                return RetryResp(503, {})
            return RetryResp(200, fixture("openmeteo_forecast.json"))

    got = await openmeteo._get_json(RetryHTTP(), openmeteo.FORECAST_URL, {})
    assert attempts["n"] == 3 and "hourly" in got

    # Verify latitude=/longitude= and /points/lat,lon are scrubbed before logging
    err = RuntimeError("GET https://api.open-meteo.com/v1/forecast?latitude=38.45&longitude=-84.94&hourly=temp failed and https://api.weather.gov/points/38.4500,-84.9400")
    scrubbed = fetcher.scrub_location_text(err)
    assert "38.45" not in scrubbed and "-84.94" not in scrubbed
    assert "latitude=[redacted]" in scrubbed and "longitude=[redacted]" in scrubbed and "/points/[redacted]" in scrubbed

    config.set_setting(conn, "lat", "38.45")
    config.set_setting(conn, "lon", "-84.94")
    jobs = fetcher.WeatherJobs(conn, FakeHttp(lambda u, p: (_ for _ in ()).throw(err)))
    with caplog.at_level(logging.WARNING):
        await jobs._guarded("recent", jobs.refresh_recent)
    assert "38.45" not in caplog.text and "-84.94" not in caplog.text
