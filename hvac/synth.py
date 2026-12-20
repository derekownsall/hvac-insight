"""A synthetic house for tests and the demo: explicit-Euler 1-minute two-node RC model with a heat pump.

Deliberately independent of ``hvac.analysis.rc_model`` so tests of the estimators do not
test the estimator against itself.

Air node:  Ca dTa/dt = (ua + ua_inf*wind)(To - Ta) + (Tm - Ta)/rm + gains + solar + on*q_hp(To)
Mass node: Cm dTm/dt = (Ta - Tm)/rm
Units: degF, mph, BTU/h, BTU/degF, degF*h/BTU, ft2 (effective aperture), W/m2 for weather.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import pvlib

from hvac.analysis.frames import samples_frame
from hvac.db import WEATHER_COLUMNS
from hvac.weather.sun import add_sun_columns
from hvac.weather.store import upsert_weather

LAT, LON = 40.0, -83.0   # synthetic location
TZ = "America/New_York"
BTUH_PER_FT2_PER_WM2 = 0.3169983  # 1 W/m2 = 0.317 BTU/(h ft2)
REPORT_LATENCY_S = 3  # a sample is stored this long after the minute the change happened
COOL_SP = 78.0


@dataclass
class House:
    ua: float = 250.0
    ua_inf_per_mph: float = 8.0
    ca: float = 3000.0
    cm: float = 30000.0
    rm: float = 0.004
    aperture: dict = field(default_factory=lambda: {"n": 5, "e": 15, "s": 40, "w": 15, "roof": 10})
    gains_btuh: float = 1500.0
    q_hp: Callable[[float], float] = lambda to: 26000 + 250 * (to - 47)
    deadband_f: float = 0.5
    calib_offset_f: float = 0.0


@dataclass
class SynthResult:
    samples: pd.DataFrame
    truth: pd.DataFrame
    cycles_truth: pd.DataFrame


def make_weather(
    days: int,
    start: str = "2027-01-04",
    seed: int = 0,
    mean_f: float = 30,
    swing_f: float = 12,
    cloudy_days: set[int] | None = None,
    *,
    noise_f: float = 2.0,
    wind_mph: float | None = None,
    sun: bool = True,
    lat: float = LAT,
    lon: float = LON,
    tz: str = TZ,
) -> pd.DataFrame:
    """Hourly store-format weather (rows labelled at the end of their hour, UTC) for ``days`` days
    from 00:00 UTC on ``start``. ``swing_f`` is the peak-to-peak daily swing (warmest at 15:00 local),
    ``noise_f`` the std of slow random temperature drift, ``wind_mph`` fixes the wind (else random),
    ``sun=False`` zeroes all radiation, ``cloudy_days`` are day numbers (0 = first) that are overcast."""
    rng = np.random.default_rng(seed)
    cloudy_days = set(cloudy_days or ())
    index = pd.date_range(pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=1), periods=days * 24, freq="1h", name="ts")
    n = len(index)
    local_hour = index.tz_convert(tz)  # temperature is instantaneous: stored at its own timestamp
    hod = local_hour.hour + local_hour.minute / 60
    drift = np.zeros(n)
    for i in range(1, n):
        drift[i] = 0.95 * drift[i - 1] + rng.normal(0, noise_f * np.sqrt(1 - 0.95**2)) if noise_f else 0.0
    temp = mean_f + (swing_f / 2) * np.cos(2 * np.pi * (hod - 15) / 24) + drift
    wind = np.full(n, float(wind_mph)) if wind_mph is not None else np.clip(rng.gamma(2.0, 3.0, n), 0, 30)

    day_no = ((index - pd.Timedelta(minutes=30) - pd.Timestamp(start, tz="UTC")) // pd.Timedelta(days=1)).to_numpy()
    cloud_frac = np.where(np.isin(day_no, list(cloudy_days)), 0.95, 0.0) + np.where(
        np.isin(day_no, list(cloudy_days)), 0.0, rng.uniform(0.0, 0.3, days)[np.clip(day_no, 0, days - 1)]
    )
    mid = index - pd.Timedelta(minutes=30)
    solpos = pvlib.solarposition.get_solarposition(mid, lat, lon)
    elevation = solpos["elevation"].to_numpy()
    clear = pvlib.clearsky.simplified_solis(np.clip(elevation, 0.01, None))
    up = elevation > 0
    ghi = np.where(up, np.asarray(clear["ghi"]), 0.0) * (1 - 0.75 * cloud_frac**3.4)
    dni = np.where(up, np.asarray(clear["dni"]), 0.0) * (1 - cloud_frac) ** 1.5
    diffuse = np.clip(ghi - dni * np.sin(np.deg2rad(np.clip(elevation, 0, None))), 0, None)
    if not sun:
        ghi, dni, diffuse = np.zeros(n), np.zeros(n), np.zeros(n)

    df = pd.DataFrame(np.nan, index=index, columns=WEATHER_COLUMNS)
    df["temp"], df["wind"], df["gust"] = temp, wind, wind * 1.5
    df["rh"], df["dew_point"], df["pressure"] = 60.0, temp - 10, 1013.0
    df["wind_dir"] = rng.uniform(0, 360, n)
    df["cloud"] = cloud_frac * 100
    df["precip"], df["snowfall"], df["snow_depth"] = 0.0, 0.0, 0.0
    df["ghi"], df["dni"], df["diffuse"], df["direct"] = ghi, dni, diffuse, ghi - diffuse
    df["sunshine_s"] = np.where(dni > 120, 3600.0, 0.0)
    out = add_sun_columns(df, lat, lon, 60)
    if not sun:
        for col in ("wall_n", "wall_e", "wall_s", "wall_w"):
            out[col] = 0.0
    return out[WEATHER_COLUMNS]


def simulate(house: House, weather: pd.DataFrame, setpoints: pd.Series, seed: int = 0) -> SynthResult:
    """Run the house through ``weather`` (hourly, end-labelled) under a heating setpoint schedule.

    ``setpoints`` is a step function indexed by UTC time. The thermostat heats when its reading
    (true air temperature + calibration offset + 0.05 degF sensor noise) falls to setpoint -
    deadband and stops at setpoint + deadband. Samples are written at every change of the rounded
    reading, equipment status or setpoint, ``REPORT_LATENCY_S`` after the minute it happened,
    with the exact ``status_changed_ts``; a final row closes the window."""
    rng = np.random.default_rng(seed)
    first = weather.index[0] - pd.Timedelta(hours=1)
    minutes = pd.date_range(first, weather.index[-1], freq="1min", name="ts")
    n = len(minutes)

    temp = weather["temp"].reindex(weather.index.union(minutes)).interpolate(method="time").bfill().reindex(minutes).to_numpy()
    wind = weather["wind"].reindex(weather.index.union(minutes)).interpolate(method="time").bfill().reindex(minutes).to_numpy()
    held = weather.reindex(minutes, method="bfill")  # radiation row H describes (H-1h, H]
    ap = house.aperture
    solar = BTUH_PER_FT2_PER_WM2 * (
        ap.get("n", 0) * held["wall_n"].fillna(0) + ap.get("e", 0) * held["wall_e"].fillna(0)
        + ap.get("s", 0) * held["wall_s"].fillna(0) + ap.get("w", 0) * held["wall_w"].fillna(0)
        + ap.get("roof", 0) * held["ghi"].fillna(0)
    ).to_numpy()
    sp_series = setpoints.copy()
    sp_series.index = pd.DatetimeIndex(sp_series.index).tz_convert("UTC") if sp_series.index.tz is not None else pd.DatetimeIndex(sp_series.index).tz_localize("UTC")
    sp = sp_series.reindex(sp_series.index.union(minutes)).ffill().bfill().reindex(minutes).to_numpy(dtype="float64")
    noise = rng.normal(0, 0.05, n)

    dt = 1 / 60
    ti_arr, tm_arr, on_arr, q_arr = np.empty(n), np.empty(n), np.zeros(n, dtype=bool), np.zeros(n)
    ti = tm = float(sp[0])
    on = False
    for i in range(n):
        reading = ti + house.calib_offset_f + noise[i]
        if on and reading >= sp[i] + house.deadband_f:
            on = False
        elif not on and reading <= sp[i] - house.deadband_f:
            on = True
        q = max(house.q_hp(temp[i]), 8000.0) if on else 0.0
        ti_arr[i], tm_arr[i], on_arr[i], q_arr[i] = ti, tm, on, q
        ua = house.ua + house.ua_inf_per_mph * wind[i]
        d_ti = (ua * (temp[i] - ti) + (tm - ti) / house.rm + house.gains_btuh + solar[i] + q) / house.ca
        d_tm = (ti - tm) / house.rm / house.cm
        ti += dt * d_ti
        tm += dt * d_tm
    truth = pd.DataFrame({"Ti": ti_arr, "Tm": tm_arr, "on": on_arr, "Q": q_arr, "To": temp}, index=minutes)

    reading_q = np.floor(ti_arr + house.calib_offset_f + noise + 0.5)
    secs = ((minutes - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    key_changed = np.ones(n, dtype=bool)
    key_changed[1:] = (reading_q[1:] != reading_q[:-1]) | (on_arr[1:] != on_arr[:-1]) | (sp[1:] != sp[:-1])
    toggled = np.zeros(n, dtype=bool)
    toggled[0] = True
    toggled[1:] = on_arr[1:] != on_arr[:-1]
    last_toggle = np.maximum.accumulate(np.where(toggled, secs, 0))
    rows_at = np.nonzero(key_changed)[0].tolist()
    if rows_at[-1] != n - 1:
        rows_at.append(n - 1)  # closing row: the state is still current at the end of the window
    stamps, rows = [], []
    for i in rows_at:
        stamps.append(int(secs[i]) + REPORT_LATENCY_S)
        rows.append((
            float(reading_q[i]), 35.0, 1, float(sp[i]), COOL_SP, int(on_arr[i]), int(on_arr[i]),
            bool(on_arr[i]), False, 1, False, "synth", int(last_toggle[i]),
        ))
    samples = samples_frame(stamps, rows)

    edges = np.diff(np.concatenate([[0], on_arr.astype(int), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    cyc = []
    for a, b in zip(starts, ends):
        complete = b < n and a > 0
        cyc.append({
            "start": minutes[a], "end": minutes[b] if b < n else pd.NaT, "duration_min": float(b - a),
            "indoor_start": ti_arr[a], "indoor_end": ti_arr[min(b, n - 1)], "out_temp": temp[a],
            "setpoint": sp[a], "off_before_s": float((a - ends[len(cyc) - 1]) * 60) if len(cyc) else np.nan,
            "complete": bool(complete),
        })
    cycles_truth = pd.DataFrame(cyc, columns=[
        "start", "end", "duration_min", "indoor_start", "indoor_end", "out_temp", "setpoint", "off_before_s", "complete"])
    return SynthResult(samples=samples, truth=truth, cycles_truth=cycles_truth)


def write_to_db(conn: sqlite3.Connection, result: SynthResult, weather: pd.DataFrame) -> None:
    """Insert the synthetic samples and weather (source ``archive``, 1h) so engine code can run on a DB."""
    s = result.samples
    stamps = ((s.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()

    def cell(v):
        return None if pd.isna(v) else (int(v) if isinstance(v, (bool, np.bool_, int, np.integer)) else float(v) if not isinstance(v, str) else v)

    rows = []
    for ts, rec in zip(stamps, s.itertuples(index=False)):
        r = rec._asdict()
        rows.append((int(ts), *[cell(r[c]) for c in (
            "indoor_temp", "indoor_rh", "mode", "heat_sp", "cool_sp", "equipment_status", "stage", "fan_running",
            "aux_power", "preset_id", "hold_active", "action_source", "status_changed_ts")]))
    with conn:
        conn.executemany(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, stage, fan_running,"
            " aux_power, preset_id, hold_active, action_source, status_changed_ts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    upsert_weather(conn, weather, "1h", "archive")
