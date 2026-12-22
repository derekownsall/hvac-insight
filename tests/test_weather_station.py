"""Tests for NWS/NOAA airport station observations and IEM ASOS historical METAR parsing & precedence."""
from __future__ import annotations

import pandas as pd
import pytest

from hvac import config, db
from hvac.weather import station, store
from hvac.web.api_core import _outdoor


def test_clean_station_and_iem_code():
    assert station.clean_station("") == ""
    assert station.clean_station("off") == "off"
    assert station.clean_station(" OFF ") == "off"
    assert station.clean_station("kord") == "KORD"
    assert station.iem_station_code("KORD") == "ORD"
    assert station.iem_station_code("ORD") == "ORD"
    with pytest.raises(ValueError):
        station.clean_station("bad station!")
    with pytest.raises(ValueError):
        station.clean_station("A")


def test_parse_nws_observations_units_and_nulls():
    payload = {
        "features": [
            {
                "properties": {
                    "timestamp": "2026-12-19T21:15:00+00:00",
                    "temperature": {"value": 5.0, "unitCode": "wmoUnit:degC"},
                    "dewpoint": {"value": -3.0, "unitCode": "wmoUnit:degC"},
                    "relativeHumidity": {"value": 56.2},
                    "windSpeed": {"value": 16.0934, "unitCode": "wmoUnit:km_h-1"},
                    "windGust": {"value": 10.0, "unitCode": "wmoUnit:m_s-1"},
                    "windDirection": {"value": 270.0},
                }
            },
            {
                "properties": {
                    "timestamp": "2026-12-19T20:55:00+00:00",
                    "temperature": {"value": None},
                    "windSpeed": {"value": 10.0, "unitCode": "wmoUnit:kn"},
                }
            },
        ]
    }
    df = station.parse_nws_observations(payload)
    assert len(df) == 2
    row = df.iloc[-1]
    assert row["temp"] == pytest.approx(41.0)
    assert row["dew_point"] == pytest.approx(26.6)
    assert row["rh"] == pytest.approx(56.2)
    assert row["wind"] == pytest.approx(10.0, abs=0.05)
    assert row["gust"] == pytest.approx(22.37, abs=0.05)
    assert row["wind_dir"] == pytest.approx(270.0)
    assert pd.isna(df.iloc[0]["temp"])
    assert df.iloc[0]["wind"] == pytest.approx(11.51, abs=0.05)


def test_parse_iem_csv_handles_missing_and_knots():
    csv_text = (
        "station,valid,tmpf,dwpf,relh,drct,sknt,gust,mslp,alti\n"
        "ORD,2026-12-19 20:55,41.00,26.60,56.19,270.00,6.00,M,M,30.09\n"
        "ORD,2026-12-19 21:15,M,26.60,T,0.00,0.00,10.00,M,30.08\n"
    )
    df = station.parse_iem_csv(csv_text)
    assert len(df) == 2
    assert df.iloc[0]["temp"] == pytest.approx(41.0)
    assert df.iloc[0]["wind"] == pytest.approx(6.0 * 1.150779, rel=1e-4)
    assert pd.isna(df.iloc[0]["gust"])
    assert pd.isna(df.iloc[1]["temp"])
    assert pd.isna(df.iloc[1]["rh"])
    assert df.iloc[1]["gust"] == pytest.approx(10.0 * 1.150779, rel=1e-4)


def test_to_weather_frames_alignment_gap_and_wind_dir():
    idx = pd.DatetimeIndex([
        "2026-12-19T12:15:00Z",
        "2026-12-19T12:35:00Z",
        "2026-12-19T12:55:00Z",
        # 3-hour gap (> 90 min) should remain NaN
        "2026-12-19T16:15:00Z",
        "2026-12-19T16:35:00Z",
    ])
    raw = pd.DataFrame({
        "temp": [30.0, 32.0, 34.0, 40.0, 42.0],
        "rh": [60.0, 58.0, 56.0, 50.0, 48.0],
        "dew_point": [20.0, 20.0, 20.0, 22.0, 22.0],
        "wind": [2.0, 4.0, 6.0, 8.0, 10.0],
        "gust": [float("nan"), 12.0, float("nan"), 15.0, float("nan")],
        "wind_dir": [359.0, 1.0, 358.0, 2.0, 4.0],
    }, index=idx)
    raw_aligned = station._align(raw, "15min", pd.Timedelta(minutes=station.MAX_GAP_MIN),
                                 carry_latest=pd.Timedelta(minutes=station.LATEST_CARRY_MIN))
    # wind_dir at 12:30 picks nearest (12:35 -> 1.0), NOT linear midpoint (~180.0)!
    assert raw_aligned.loc[pd.Timestamp("2026-12-19T12:30:00Z"), "wind_dir"] in (359.0, 1.0)

    df_15m, df_1h = station.to_weather_frames(raw)
    # 12:30 interpolated between 12:15 (30) and 12:35 (32) -> 31.5
    assert df_15m.loc[pd.Timestamp("2026-12-19T12:30:00Z"), "temp"] == pytest.approx(31.5)
    # C1: station frames must NOT supply wind, gust, or wind_dir (Open-Meteo fills them consistently).
    for df in (df_15m, df_1h):
        assert df["wind"].isna().all()
        assert df["gust"].isna().all()
        assert df["wind_dir"].isna().all()
    # 14:00 is inside the 3-hour gap -> NaN / absent
    gap_ts = pd.Timestamp("2026-12-19T14:00:00Z")
    assert gap_ts not in df_1h.index or pd.isna(df_1h.loc[gap_ts, "temp"])
    # Latest 16:35 reading carried forward to 16:45 (within 20 min, previous gap 20 min <= 90 min)
    assert df_15m.loc[pd.Timestamp("2026-12-19T16:45:00Z"), "temp"] == pytest.approx(42.0)


def test_station_source_precedence_and_outdoor_15m_freshness():
    conn = db.connect(":memory:")
    t_1h = pd.DatetimeIndex(["2026-12-19T20:00:00Z", "2026-12-19T21:00:00Z"])
    om_1h = pd.DataFrame({
        "temp": [38.0, 38.6],
        "rh": [55.0, 57.0],
        "wind": [8.0, 9.5],
        "pressure": [1015.0, 1014.0],
        "ghi": [300.0, 247.0],
        "snow_depth": [0.0, 0.0],
        "cloud": [10.0, 3.0],
        "sun_elevation": [20.0, 15.8],
    }, index=t_1h)
    store.upsert_weather(conn, om_1h, "1h", "obs")

    t_15m = pd.DatetimeIndex(["2026-12-19T21:00:00Z", "2026-12-19T21:45:00Z"])
    st_15m = pd.DataFrame({
        "temp": [41.0, 39.2],
        "rh": [56.0, 60.0],
        "wind": [0.0, 2.0],
    }, index=t_15m)
    store.upsert_weather(conn, st_15m, "15m", "station")
    config.set_setting(conn, "nws_station", "KORD")

    merged_1h = store.load_weather(conn, t_1h[0], t_1h[-1], "1h")
    assert merged_1h.loc[t_1h[-1], "temp"] == pytest.approx(38.6)  # no 1h station row yet
    store.upsert_weather(conn, pd.DataFrame({"temp": [41.0]}, index=pd.DatetimeIndex(["2026-12-19T21:00:00Z"])), "1h", "station")
    merged_1h = store.load_weather(conn, t_1h[0], t_1h[-1], "1h")
    assert merged_1h.loc[t_1h[-1], "temp"] == pytest.approx(41.0)
    assert merged_1h.loc[t_1h[-1], "ghi"] == pytest.approx(247.0)
    assert merged_1h.loc[t_1h[-1], "pressure"] == pytest.approx(1014.0)

    out = _outdoor(conn, pd.Timestamp("2026-12-19T21:55:00Z"))
    assert out is not None
    assert out["temp"] == pytest.approx(39.2)  # fresher 21:45 station 15m reading, not stale 21:00
    assert out["station"] == "KORD"
    assert out["ghi"] == pytest.approx(247.0)  # filled from 1h Open-Meteo


def test_parse_awc_metar_units_rh_and_vrb():
    payload = [
        {
            "obsTime": 1797720900,
            "temp": 2,
            "dewp": -3,
            "wspd": 0,
            "wdir": 0,
        },
        {
            "reportTime": "2026-12-19T22:35:00.000Z",
            "temp": 3,
            "dewp": -3,
            "wspd": 10,
            "wgst": 18,
            "wdir": "VRB",
        },
    ]
    df = station.parse_awc_metar(payload)
    assert len(df) == 2
    latest = df.iloc[-1]
    assert latest["temp"] == pytest.approx(35.6)
    assert latest["dew_point"] == pytest.approx(26.6)
    assert latest["rh"] == pytest.approx(69.5, abs=0.5)
    assert latest["wind"] == pytest.approx(0.0)
    earlier = df.iloc[0]
    assert earlier["wind"] == pytest.approx(10.0 * 1.150779, rel=1e-4)
    assert earlier["gust"] == pytest.approx(18.0 * 1.150779, rel=1e-4)
    assert pd.isna(earlier["wind_dir"])
    assert station.parse_awc_metar({"not": "a list"}).empty


def test_outdoor_prefers_fresh_station_over_newer_openmeteo_and_falls_back_when_stale():
    conn = db.connect(":memory:")
    t_om = pd.DatetimeIndex(["2026-12-19T22:00:00Z"])
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [34.6],
        "rh": [69.0],
        "wind": [5.9],
        "cloud": [100.0],
        "ghi": [0.0],
    }, index=t_om), "15m", "obs")
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [34.6],
        "snow_depth": [0.0],
        "sun_elevation": [-6.6],
    }, index=t_om), "1h", "obs")
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [35.6],
        "rh": [69.5],
        "wind": [0.0],
    }, index=pd.DatetimeIndex(["2026-12-19T21:45:00Z"])), "15m", "station")
    config.set_setting(conn, "nws_station", "KORD")

    out = _outdoor(conn, pd.Timestamp("2026-12-19T22:05:00Z"))
    assert out is not None
    assert out["temp"] == pytest.approx(35.6)
    assert out["wind"] == pytest.approx(0.0)
    assert out["station"] == "KORD"
    assert out["cloud"] == pytest.approx(100.0)
    assert out["snow_depth"] == pytest.approx(0.0)

    # Once station is older than 60 min, fall back to newer Open-Meteo obs with no station tag
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [33.0],
        "rh": [72.0],
        "wind": [4.0],
    }, index=pd.DatetimeIndex(["2026-12-19T23:00:00Z"])), "15m", "obs")
    stale_out = _outdoor(conn, pd.Timestamp("2026-12-19T23:05:00Z"))
    assert stale_out is not None
    assert stale_out["temp"] == pytest.approx(33.0)
    assert "station" not in stale_out


def test_align_recomputes_rh_from_interpolated_temp_and_dewpoint():
    from hvac.weather import psychro

    idx = pd.DatetimeIndex(["2026-12-19T12:00:00Z", "2026-12-19T13:00:00Z"])
    # Intentionally pass bogus RH values to prove RH is recomputed from interpolated T and Td.
    raw = pd.DataFrame({
        "temp": [30.0, 50.0],
        "dew_point": [30.0, 30.0],
        "rh": [10.0, 10.0],
        "wind": [0.0, 0.0],
        "gust": [float("nan"), float("nan")],
        "wind_dir": [0.0, 0.0],
    }, index=idx)
    df_15m, _ = station.to_weather_frames(raw)
    mid = df_15m.loc[pd.Timestamp("2026-12-19T12:30:00Z")]
    assert mid["temp"] == pytest.approx(40.0)
    assert mid["dew_point"] == pytest.approx(30.0)
    assert mid["rh"] == pytest.approx(psychro.rh_from_dew_point(40.0, 30.0))
    # Td > T is clipped to T and RH becomes 100%.
    raw_bad = pd.DataFrame({
        "temp": [30.0, 30.0],
        "dew_point": [35.0, 35.0],
        "rh": [50.0, 50.0],
        "wind": [0.0, 0.0],
        "gust": [float("nan"), float("nan")],
        "wind_dir": [0.0, 0.0],
    }, index=idx)
    df_bad, _ = station.to_weather_frames(raw_bad)
    assert (df_bad["dew_point"] <= df_bad["temp"]).all()
    assert df_bad["rh"].iloc[0] == pytest.approx(100.0)


def test_align_no_carry_after_long_gap_and_calm_wdir_is_nan():
    idx = pd.DatetimeIndex([
        "2026-12-19T12:00:00Z",
        # 2-hour gap (> 90 min) before the latest obs
        "2026-12-19T14:05:00Z",
    ])
    raw = pd.DataFrame({
        "temp": [30.0, 40.0],
        "dew_point": [20.0, 25.0],
        "rh": [60.0, 50.0],
        "wind": [0.0, 0.0],
        "gust": [float("nan"), float("nan")],
        "wind_dir": [0.0, 0.0],
    }, index=idx)
    df_15m = station._align(raw, "15min", pd.Timedelta(minutes=90), carry_latest=pd.Timedelta(minutes=20))
    # Must NOT carry forward onto 14:15 because the gap preceding 14:05 was > 90 min.
    assert pd.Timestamp("2026-12-19T14:15:00Z") not in df_15m.index or pd.isna(
        df_15m.loc[pd.Timestamp("2026-12-19T14:15:00Z"), "temp"]
    )
    # Calm wind_dir 0 must be masked to NaN.
    assert df_15m["wind_dir"].isna().all()


def test_store_merges_psychro_group_atomically_and_clips_dewpoint():
    from hvac.weather import psychro

    conn = db.connect(":memory:")
    t = pd.DatetimeIndex(["2026-12-19T12:00:00Z"])
    # Open-Meteo obs has warmer temp (33) and dew_point (31)
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [33.0], "dew_point": [31.0], "rh": [92.0], "wind": [8.0],
    }, index=t), "1h", "obs")
    # Station has colder radiative night temp (28) and missing dew_point/rh
    store.upsert_weather(conn, pd.DataFrame({
        "temp": [28.0],
    }, index=t), "1h", "station")
    merged = store.load_weather(conn, t[0], t[0], "1h")
    row = merged.iloc[0]
    assert row["temp"] == pytest.approx(28.0)
    # Borrowed dew_point 31.0 must be clipped to <= 28.0 and RH recomputed to 100%
    assert row["dew_point"] == pytest.approx(28.0)
    assert row["rh"] == pytest.approx(psychro.rh_from_dew_point(28.0, 28.0))
    assert row["wind"] == pytest.approx(8.0)  # wind still comes from Open-Meteo


def test_store_fifteen_to_hourly_masks_calm_wind_dir():
    idx = pd.date_range("2026-12-19T12:15:00Z", periods=4, freq="15min", tz="UTC")
    frame = pd.DataFrame({
        "temp": [40.0] * 4,
        "wind": [0.0, 5.0, 5.0, 5.0],
        "wind_dir": [0.0, 180.0, 180.0, 180.0],
    }, index=idx).reindex(columns=store.WEATHER_COLUMNS)
    out = store._fifteen_to_hourly(frame)
    # Calm quarter excluded, so fewer than 4 valid wind_dir samples -> NaN instead of biased toward north.
    assert pd.isna(out["wind_dir"].iloc[0])


async def test_discover_station_raises_on_503_and_prefers_4_letter_icao():
    from datetime import date

    import aiohttp
    from types import SimpleNamespace

    from hvac.weather import fetcher

    class Resp:
        def __init__(self, status, body):
            self.status = status
            self._body = body

        def raise_for_status(self):
            if self.status >= 400:
                raise aiohttp.ClientResponseError(SimpleNamespace(real_url="https://api.weather.gov"), (), status=self.status)

        async def json(self, content_type=None):
            return self._body

        async def text(self):
            return self._body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class StubHTTP:
        def __init__(self, stations_resp):
            self.stations_resp = stations_resp
            self.iem_calls = []

        def get(self, url, params=None, headers=None, timeout=None):
            if "/points/" in url:
                return Resp(200, {"properties": {"observationStations": "https://api.weather.gov/gridpoints/LOT/65,76/stations"}})
            if url.endswith("/stations"):
                return self.stations_resp
            self.iem_calls.append((params, timeout))
            return Resp(200, "station,valid,tmpf,dwpf,relh,drct,sknt,gust\nORD,2026-06-01 12:00,70.0,55.0,60.0,180,5,M\n")

    conn = db.connect(":memory:")
    config.set_setting(conn, "lat", "41.98")
    config.set_setting(conn, "lon", "-87.90")

    # 1. Transient 503 on stations_url MUST raise rather than permanently writing nws_station = "off"!
    jobs_503 = fetcher.WeatherJobs(conn, StubHTTP(Resp(503, {})))
    with pytest.raises(aiohttp.ClientResponseError):
        await jobs_503._ensure_station()
    assert config.get_setting(conn, "nws_station") == ""

    # 2. Genuine 404 returns None -> writes "off"
    assert await station.discover_station(StubHTTP(Resp(404, {})), 41.98, -87.90) is None

    # 3. Prefers 4-letter ICAO ("KORD") over a closer 5-character mesonet sensor ("IL042")
    features = {
        "features": [
            {"properties": {"stationIdentifier": "IL042", "name": "Highway Mesonet"}},
            {"properties": {"stationIdentifier": "KORD", "name": "Chicago O'Hare"}},
        ]
    }
    http_ok = StubHTTP(Resp(200, features))
    assert await station.discover_station(http_ok, 41.98, -87.90) == ("KORD", "Chicago O'Hare")

    # 4. fetch_history chunks >90-day spans into 90-day requests with 90s timeout
    await station.fetch_history(http_ok, "KORD", date(2026, 1, 1), date(2026, 7, 25))
    assert len(http_ok.iem_calls) == 3
    assert all(t is not None and t.total == 90 for _, t in http_ok.iem_calls)
