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
