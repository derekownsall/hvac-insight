"""The Perez sky model, the hills' sky view factor, and the one-time recompute of stored sun figures."""
import json

import numpy as np
import pandas as pd
import pvlib
import pytest

from hvac import config
from hvac.house import house
from hvac.weather import recompute, sun
from hvac.weather.store import upsert_weather

LAT, LON = 38.0, -84.0
HILLS30 = np.array([[0, 30.0], [90, 30.0], [180, 30.0], [270, 30.0]])


def rows(values: dict, *stamps: str) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(list(stamps), utc=True), name="ts")
    return pd.DataFrame(values, index=index)


def parts(df: pd.DataFrame, surface_azimuth: float):
    """pvlib's own Perez components for hourly rows."""
    mid = df.index - pd.Timedelta(minutes=30)
    pos = pvlib.solarposition.get_solarposition(mid, LAT, LON)
    zen, az = pos["zenith"].to_numpy(), pos["azimuth"].to_numpy()
    c = pvlib.irradiance.perez(90, surface_azimuth, df["diffuse"].to_numpy(), df["dni"].to_numpy(),
                               np.asarray(pvlib.irradiance.get_extra_radiation(mid.day_of_year.to_numpy())), zen, az,
                               np.asarray(pvlib.atmosphere.get_relative_airmass(zen)), return_components=True)
    get = lambda name: np.asarray(c.get(f"poa_{name}", c.get(name)))  # noqa: E731  (renamed between pvlib versions)
    beam = df["dni"].to_numpy() * np.maximum(pvlib.irradiance.aoi_projection(90, surface_azimuth, zen, az), 0)
    ground = df["ghi"].to_numpy() * 0.2 * 0.5
    return get("isotropic"), get("circumsolar"), get("horizon"), beam, ground


def test_the_walls_use_the_perez_sky():
    df = rows({"ghi": [450.0], "dni": [800.0], "diffuse": [100.0]}, "2026-01-15 18:15")
    iso, circ, hor, beam, ground = parts(df, 180)
    out = sun.add_sun_columns(df, LAT, LON, 60)
    assert out["wall_s"].iloc[0] == pytest.approx((iso + circ + hor + beam + ground)[0])
    assert circ[0] > 20   # a clear noon sky is brighter around the sun than the isotropic model says


def test_sky_view_factor_of_a_wall():
    assert sun.sky_view_factor(None, 180) == 1.0
    assert sun.sky_view_factor(np.array([[0, 0.0], [90, 0.0], [180, 0.0], [270, 0.0]]), 0) == pytest.approx(1.0, abs=1e-4)
    # an even ring of hills: 1 - 2h/pi - sin(2h)/pi
    want = 1 - 1 / 3 - np.sin(np.pi / 3) / np.pi
    assert sun.sky_view_factor(HILLS30, 90) == pytest.approx(want, abs=1e-4)
    # hills only in the south: the south wall loses sky, the north wall none
    south = np.array([[0, 0.0], [90, 0.0], [135, 20.0], [180, 20.0], [225, 20.0], [270, 0.0]])
    assert sun.sky_view_factor(south, 180) < 0.7 and sun.sky_view_factor(south, 0) == pytest.approx(1.0, abs=1e-4)
    below = np.array([[0, -5.0], [90, -5.0], [180, -5.0], [270, -5.0]])   # looking down on the hills adds no sky
    assert sun.sky_view_factor(below, 0) == pytest.approx(1.0, abs=1e-4)


def test_hills_take_away_sky_light_as_well_as_the_beam():
    # an overcast hour, and a clear hour with the sun behind a 30 degree ridge
    df = rows({"ghi": [120.0, 300.0], "dni": [0.0, 600.0], "diffuse": [120.0, 80.0]}, "2026-01-15 18:15", "2026-01-15 18:15")
    view = sun.sky_view_factor(HILLS30, 180)
    for i in range(2):
        row = df.iloc[[i]]
        iso, circ, hor, beam, ground = parts(row, 180)
        flat = sun.add_sun_columns(row, LAT, LON, 60)["wall_s"].iloc[0]
        high = sun.add_sun_columns(row, LAT, LON, 60, horizon=HILLS30)
        assert 25 < high["sun_elevation"].iloc[0] < 35
        sun_up = high["sun_elevation"].iloc[0] > 30
        # 30° terrain blocks the 0° Perez horizon-brightening band (`hor`) completely.
        want = view * iso + ground + (circ + beam if sun_up else 0)
        assert high["wall_s"].iloc[0] == pytest.approx(want[0])
        assert high["wall_s"].iloc[0] < flat


def test_night_and_twilight_rows_are_numbers():
    df = rows({"ghi": [0.0, 8.0, 5.0], "dni": [0.0, 0.0, 20.0], "diffuse": [0.0, 8.0, 5.0]},
              "2026-01-15 05:00", "2026-01-15 12:45", "2026-01-15 13:00")
    for horizon in (None, HILLS30):
        out = sun.add_sun_columns(df, LAT, LON, 60, horizon=horizon)
        view = sun.sky_view_factor(horizon, 0)
        assert out[list(sun.WALL_COLUMNS)].notna().all().all()
        assert (out[list(sun.WALL_COLUMNS)].iloc[0] == 0).all()
        assert out["sun_elevation"].iloc[1] < 0   # sun not yet up at the midpoint, yet the hour saw some sky light
        assert out["wall_n"].iloc[1] == pytest.approx(8 * 0.5 * view + 8 * 0.2 * 0.5)


def test_missing_direct_or_diffuse_gives_no_figure_not_a_guess():
    df = rows({"ghi": [300.0, 300.0, 0.0], "dni": [np.nan, 500.0, np.nan], "diffuse": [100.0, np.nan, np.nan]},
              "2026-01-15 18:15", "2026-01-15 19:15", "2026-01-15 05:00")
    out = sun.add_sun_columns(df, LAT, LON, 60)
    assert out[list(sun.WALL_COLUMNS)].isna().all().all()
    assert out["sun_elevation"].notna().all()


# ---------------------------------------------------------------- once after an upgrade
def _old_rows(conn):
    config.set_setting(conn, "lat", str(LAT))
    config.set_setting(conn, "lon", str(LON))
    df = rows({"ghi": [450.0], "dni": [800.0], "diffuse": [100.0], "temp": [30.0]}, "2026-01-15 18:15")
    upsert_weather(conn, sun.add_sun_columns(df, LAT, LON, 60).assign(wall_s=1.0), "1h", "archive")
    conn.execute("INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, "
                 "created_at) VALUES ('rc_heat', 0, 100, '{}', '{}', ?, 'B', 1)", (json.dumps({"rolling": True}),))
    conn.commit()
    return df


def _wall_s(conn):
    return conn.execute("SELECT wall_s FROM weather").fetchone()[0]


def test_stored_figures_are_recomputed_once_after_an_upgrade(conn, monkeypatch):
    df = _old_rows(conn)
    result = house.upgrade_sun_figures(conn)
    assert result["sun_rows"] == 1 and "rc_heat" in result["refit"]
    assert _wall_s(conn) == pytest.approx(sun.add_sun_columns(df, LAT, LON, 60)["wall_s"].iloc[0])
    assert conn.execute("SELECT COUNT(*) FROM model_fit").fetchone()[0] == 0
    assert config.get_setting(conn, recompute.VERSION_KEY) == sun.SUN_MODEL_VERSION
    monkeypatch.setattr(house, "after_geometry_change", lambda *a, **k: pytest.fail("recomputed twice"))
    assert house.upgrade_sun_figures(conn) is None


def test_a_failed_upgrade_is_tried_again(conn, monkeypatch):
    _old_rows(conn)
    monkeypatch.setattr(house, "rebuild_days", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    with pytest.raises(RuntimeError):
        house.upgrade_sun_figures(conn)
    assert config.get_setting(conn, recompute.VERSION_KEY) == ""


def test_a_new_database_only_gets_the_marker(conn, monkeypatch):
    monkeypatch.setattr(house, "after_geometry_change", lambda *a, **k: pytest.fail("nothing to recompute"))
    assert house.upgrade_sun_figures(conn) is None
    assert config.get_setting(conn, recompute.VERSION_KEY) == sun.SUN_MODEL_VERSION


async def test_the_app_upgrades_at_start_and_starts_even_if_that_fails(tmp_path, monkeypatch):
    from hvac import runner

    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    calls = []

    def boom(conn):
        calls.append(1)
        raise RuntimeError("boom")

    async def no_jobs(ctx, jobs):
        calls.append(2)

    monkeypatch.setattr(house, "upgrade_sun_figures", boom)
    monkeypatch.setattr(runner, "run_jobs", no_jobs)
    assert await runner.run_all(with_web=False, install_signals=False) == 0
    assert calls == [1, 2]
