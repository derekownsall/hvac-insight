import numpy as np
import pandas as pd
import pytest

from hvac import db
from hvac.db import WEATHER_COLUMNS
from hvac.weather import typical_year as ty


def synth(years, offsets=None, const_temp=None):
    """Hourly frame for `years`: seasonal sinusoid + diurnal swing + per-(year, month) offsets."""
    offsets = offsets or {}
    frames = []
    for year in years:
        idx = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="1h", tz="UTC", inclusive="left")
        doy = idx.day_of_year.to_numpy()
        hour = idx.hour.to_numpy()
        base = 50 - 25 * np.cos(2 * np.pi * (doy - 15) / 365) + 6 * np.sin(2 * np.pi * (hour - 9) / 24)
        shift = np.array([offsets.get((year, m), 0.0) for m in idx.month])
        temp = base + shift if const_temp is None else np.full(len(idx), float(const_temp))
        frame = pd.DataFrame(np.nan, index=idx, columns=WEATHER_COLUMNS)
        frame["temp"] = temp
        frame["dew_point"] = temp - 10
        frame["wind"] = 8 + 3 * np.sin(2 * np.pi * doy / 30) + shift / 5
        cloud = 0.6 + 0.4 * np.abs(np.sin(doy * 1.7))  # day-to-day variation, so daily totals are not all tied
        frame["ghi"] = np.clip(400 * np.sin(2 * np.pi * (hour - 6) / 24), 0, None) * cloud * (1 + shift / 50)
        frames.append(frame)
    out = pd.concat(frames)
    out.index.name = "ts"
    return out


def test_fs_picks_closest_year():
    # 2003 is the "average" January; the other years are shifted +-5 F (symmetric, so the
    # all-years distribution is centred on 2003's).
    offsets = {(2001, 1): 5, (2002, 1): -5, (2004, 1): 5, (2005, 1): -5}
    hourly = synth(range(2001, 2006), offsets)
    _, chosen = ty.build_typical_year(hourly)
    assert chosen[1] == 2003


def test_typical_year_shape():
    hourly = synth(range(2001, 2006))
    frame, chosen = ty.build_typical_year(hourly)
    assert len(frame) == 8760
    assert set(frame.index.year) == {2001}
    assert sorted(set(frame.index.month)) == list(range(1, 13))
    assert sorted(chosen) == list(range(1, 13))
    assert frame.index.tz is not None and str(frame.index.tz) == "UTC"
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    assert not (frame.index.month.to_numpy() == 2)[frame.index.day.to_numpy() == 29].any()
    assert "temp" in frame.columns and "source_year" not in frame.columns


def test_typical_year_rows_come_from_chosen_year():
    hourly = synth(range(2001, 2006), {(2004, 3): 2.0})  # make March distinguishable by year
    frame, chosen = ty.build_typical_year(hourly)
    row = frame.loc["2001-03-10 05:00", "temp"]
    src = hourly.loc[f"{chosen[3]}-03-10 05:00", "temp"]
    assert row == pytest.approx(src)
    assert len(frame) == 8760


def test_design_temp_99():
    rng = np.random.default_rng(1)
    temp = rng.normal(50, 20, 5000)
    hourly = pd.DataFrame({"temp": temp}, index=pd.date_range("2001-01-01", periods=5000, freq="1h", tz="UTC"))
    assert ty.design_temperature_99(hourly) == pytest.approx(np.percentile(temp, 1))


def test_normals_hdd():
    hourly = synth(range(2001, 2006), const_temp=55)  # includes leap year 2004
    n = ty.normals(hourly)
    assert n["hdd65_annual"] == pytest.approx(3650)
    assert n["cdd65_annual"] == pytest.approx(0)
    assert n["design_temp_99"] == pytest.approx(55)
    assert n["years"] == [2001, 2005]


def test_normals_cdd():
    n = ty.normals(synth(range(2001, 2003), const_temp=75))
    assert n["cdd65_annual"] == pytest.approx(3650)
    assert n["hdd65_annual"] == pytest.approx(0)


def test_build_refuses_one_year():
    with pytest.raises(ValueError):
        ty.build_typical_year(synth([2001]))


def test_store_and_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    frame, chosen = ty.build_typical_year(synth(range(2001, 2004)))
    ty.store_typical_year(conn, frame, chosen)
    loaded = ty.load_typical_year(conn)
    assert len(loaded) == 8760
    assert loaded.index[0] == pd.Timestamp("2001-01-01 00:00", tz="UTC") or loaded.index[0].year == 2001
    pd.testing.assert_series_equal(loaded["temp"], frame["temp"], check_freq=False)
    years = {r[0] for r in conn.execute("SELECT DISTINCT source_year FROM typical_year")}
    assert years <= {2001, 2002, 2003}
    # storing again replaces, not appends
    ty.store_typical_year(conn, frame, chosen)
    assert conn.execute("SELECT COUNT(*) FROM typical_year").fetchone()[0] == 8760


def test_load_typical_year_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    assert ty.load_typical_year(conn).empty


def _fake_archive(monkeypatch, years):
    calls = []

    async def fake(http, lat, lon, start, end):
        calls.append((lat, lon, start, end))
        return synth(years)[["temp", "dew_point", "wind", "ghi", "precip", "snow_depth", "direct", "diffuse", "dni"]]

    monkeypatch.setattr(ty.openmeteo, "fetch_archive", fake)
    return calls


async def test_refresh_normals_stores_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    from hvac import config

    config.set_setting(conn, "lat", "38.0")
    config.set_setting(conn, "lon", "-78.5")
    calls = _fake_archive(monkeypatch, range(2001, 2004))
    result = await ty.refresh_normals(conn, http=None)
    assert calls[0][2].isoformat() == "1991-01-01" and calls[0][3].isoformat() == "2020-12-31"
    assert result["years"] == [2001, 2003]
    import json

    assert json.loads(config.get_setting(conn, "normals_json"))["hdd65_annual"] == pytest.approx(result["hdd65_annual"])
    typical = ty.load_typical_year(conn)
    assert len(typical) == 8760
    assert typical["sun_elevation"].notna().all()  # sun columns were added before storing
    assert conn.execute("SELECT COUNT(*) FROM weather").fetchone()[0] == 0


def test_cli_weather_normals(tmp_path, monkeypatch, capsys):
    from hvac import cli, config

    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    config.set_setting(conn, "lat", "38.0")
    config.set_setting(conn, "lon", "-78.5")
    conn.close()
    _fake_archive(monkeypatch, range(2001, 2004))
    assert cli.main(["weather", "normals"]) == 0
    out = capsys.readouterr().out
    assert "HDD65" in out and "design temperature" in out


def test_leap_day_skipped_when_2004_chosen_for_february():
    offsets = {(2001, 2): 5, (2002, 2): -5, (2003, 2): 5, (2005, 2): -5}  # 2004 is the average February
    hourly = synth(range(2001, 2006), offsets)
    frame, chosen = ty.build_typical_year(hourly)
    assert chosen[2] == 2004
    assert len(frame) == 8760
    assert frame["temp"].notna().all()
    assert not ((frame.index.month == 2) & (frame.index.day == 29)).any()
    last_feb = frame.loc["2001-02-28 23:00", "temp"]
    assert last_feb == pytest.approx(hourly.loc["2004-02-28 23:00", "temp"])
    first_mar = frame.loc["2001-03-01 00:00", "temp"]
    assert first_mar == pytest.approx(hourly.loc[f"{chosen[3]}-03-01 00:00", "temp"])


def test_normals_use_local_days_not_utc_days():
    idx = pd.date_range("2001-01-01", "2003-01-01", freq="1h", tz="UTC", inclusive="left")
    local_day = idx.tz_convert("America/New_York").tz_localize(None).normalize()
    parity = (local_day - local_day[0]).days % 2
    hourly = pd.DataFrame({"temp": np.where(parity == 0, 20.0, 100.0)}, index=idx)
    local = ty.normals(hourly, "America/New_York")["hdd65_annual"]
    utc = ty.normals(hourly, "UTC")["hdd65_annual"]
    assert local == pytest.approx(45 * 365 / 2, rel=0.01)  # 20 F local days give 45 HDD, 100 F days give 0
    assert abs(utc - local) > 0.1 * local
    assert ty.normals(hourly)["hdd65_annual"] == pytest.approx(local)  # default tz is New York


def test_tmy_station_bias_correction_insufficient_and_sufficient_overlap():
    from hvac.weather import psychro

    # Insufficient overlap (< 200 h): no correction applied.
    idx_short = pd.date_range("2026-01-01", periods=100, freq="1h", tz="UTC")
    ar_short = pd.DataFrame({"temp": 40.0, "dew_point": 30.0}, index=idx_short)
    st_short = pd.DataFrame({"temp": 42.0, "dew_point": 31.0}, index=idx_short)
    bias_none, meta_none = ty.compute_station_bias(st_short, ar_short)
    assert bias_none is None
    assert meta_none["applied"] is False and meta_none["overlap_hours"] == 100

    # Sufficient overlap (>= 200 h): month=1, station = archive + 2.0 F (temp), +1.0 F (dew_point).
    idx_long = pd.date_range("2026-01-01", periods=480, freq="1h", tz="UTC")  # 20 samples per Jan hour
    ar_long = pd.DataFrame({"temp": 40.0, "dew_point": 30.0}, index=idx_long)
    st_long = pd.DataFrame({"temp": 42.0, "dew_point": 31.0}, index=idx_long)
    bias_df, meta = ty.compute_station_bias(st_long, ar_long, min_overlap=200, shrinkage_n=12)
    assert bias_df is not None and meta["applied"] is True
    assert meta["overlap_hours"] == 480
    assert meta["mean_temp_bias"] == pytest.approx(2.0)
    # Shrinkage: 20 / (20 + 12) = 0.625 -> shrunk bias = 1.25 F
    expected_t_bias = 2.0 * (20 / 32)
    expected_d_bias = 1.0 * (20 / 32)
    assert bias_df.loc[(1, 12), "temp_bias"] == pytest.approx(expected_t_bias)
    assert bias_df.loc[(7, 12), "temp_bias"] == pytest.approx(0.0)  # no July overlap -> 0

    tmy = pd.DataFrame({
        "temp": [40.0, 70.0],
        "dew_point": [30.0, 50.0],
        "rh": [60.0, 50.0],
    }, index=pd.DatetimeIndex(["2001-01-15T12:00:00Z", "2001-07-15T12:00:00Z"]))
    adj = ty.apply_station_bias(tmy, bias_df)
    assert adj.iloc[0]["temp"] == pytest.approx(40.0 + expected_t_bias)
    assert adj.iloc[0]["dew_point"] == pytest.approx(30.0 + expected_d_bias)
    assert adj.iloc[0]["rh"] == pytest.approx(
        psychro.rh_from_dew_point(40.0 + expected_t_bias, 30.0 + expected_d_bias)
    )
    assert adj.iloc[1]["temp"] == pytest.approx(70.0)
    assert adj.iloc[1]["dew_point"] == pytest.approx(50.0)


async def test_p5_smooth_circular_station_bias_and_refresh_normals_consistency(tmp_path, monkeypatch):
    import json
    from hvac import config
    from hvac.weather.store import upsert_weather

    # Nov-Dec station overlap (+3.0 F) smoothly calibrates January (> 0 F) while decaying to 0.0 F in July (> 60 days away)
    idx_nd = pd.date_range("2026-11-01", "2027-01-01", freq="1h", tz="UTC", inclusive="left")
    ar_nd = pd.DataFrame({"temp": 35.0, "dew_point": 25.0}, index=idx_nd)
    st_nd = pd.DataFrame({"temp": 38.0, "dew_point": 27.0}, index=idx_nd)
    bias_df, meta = ty.compute_station_bias(st_nd, ar_nd, min_overlap=200, shrinkage_n=12)
    assert bias_df is not None and meta["applied"] is True
    assert bias_df.loc[(12, 6), "temp_bias"] > bias_df.loc[(1, 6), "temp_bias"] > 0.5
    assert bias_df.loc[(7, 6), "temp_bias"] == pytest.approx(0.0)

    # Smooth circular interpolation across Dec 31 -> Jan 1 (no sharp step jump at midnight Dec 31)
    edge = pd.DataFrame(
        {"temp": [30.0, 30.0], "dew_point": [20.0, 20.0], "rh": [65.0, 65.0]},
        index=pd.DatetimeIndex(["2001-12-31T12:00:00Z", "2001-01-01T12:00:00Z"]),
    )
    adj_edge = ty.apply_station_bias(edge, bias_df)
    assert abs(float(adj_edge.iloc[0]["temp"]) - float(adj_edge.iloc[1]["temp"])) < 0.15

    # refresh_normals applies station bias before BOTH normals_json and typical_year so design_temp_99 & TMY agree
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    config.set_setting(conn, "lat", "38.0")
    config.set_setting(conn, "lon", "-78.5")
    config.set_setting(conn, "tz", "UTC")
    # Seed 20 days of Jan overlap with +4.0 F station bias
    idx_ov = pd.date_range("2002-01-01", periods=480, freq="1h", tz="UTC", name="ts")
    upsert_weather(conn, pd.DataFrame({"temp": 40.0, "dew_point": 30.0}, index=idx_ov), "1h", "archive")
    upsert_weather(conn, pd.DataFrame({"temp": 44.0, "dew_point": 32.0}, index=idx_ov), "1h", "station")

    async def const_archive(http, lat, lon, start, end):
        return synth(range(2001, 2004), const_temp=40.0)[["temp", "dew_point", "wind", "ghi", "precip", "snow_depth", "direct", "diffuse", "dni"]]

    monkeypatch.setattr(ty.openmeteo, "fetch_archive", const_archive)
    res = await ty.refresh_normals(conn, http=None)
    stored_norm = json.loads(config.get_setting(conn, "normals_json"))
    tmy = ty.load_typical_year(conn)
    # January temperatures in TMY and annual HDD65 in normals_json both reflect the +station bias (< 25 * 365 = 9125)
    assert float(tmy.loc["2001-01-15 12:00", "temp"]) > 41.0
    assert stored_norm["hdd65_annual"] == pytest.approx(res["hdd65_annual"])
    assert stored_norm["hdd65_annual"] < 25.0 * 365.0 - 40.0
