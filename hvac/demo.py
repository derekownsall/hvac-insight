"""`python -m hvac demo`: the dashboard on a made-up home, to look around before connecting anything.

A heating season of a simulated house (`hvac.synth`) is written into a new temporary folder, analysed, and served with
the clock held at the moment it was made. The collector, the weather jobs and the phone alerts are never started, the
routes that would ask another computer anything are refused, and the folder is removed when the demo stops. The real
data folder is not opened.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import socket
import tempfile
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from starlette.responses import JSONResponse

from hvac import config, db, synth
from hvac.analysis import engine, rc_model, setbacks
from hvac.analysis.stats import AnalysisResult
from hvac.sources import rooms
from hvac.weather.store import upsert_weather
from hvac.weather.typical_year import store_typical_year

DAYS = 80
SETBACK_DRAWS = 20      # the setback simulation is by far the slowest step; fewer draws are plenty for an example
LAT, LON, TZ = 40.0, -90.0, "America/Chicago"   # a made-up spot in the middle of the country
# everything that would send a request to another computer
_REACHES_OUT = ("/api/setup/find", "/api/setup/test", "/api/sensors/find", "/api/house/locate", "/api/house/buildings",
                "/api/house/horizon", "/api/heatpump/lookup", "/api/heatpump/apply", "/api/alerts/test")
_REFUSED = "This is example data, so nothing is looked up or sent. Stop the demo and run HVAC Insight to use this."
_SETTINGS = {
    "lat": str(LAT), "lon": str(LON), "tz": TZ, "location_name": "Example home", "thermostat_source": "csv",
    "heat_pump_name": "Example 2.5-ton heat pump", "rated_btuh_47": "30000", "rated_btuh_17": "22000",
    "rated_btuh_5": "19000", "rated_cooling_btuh": "30000", "seer2": "17", "hspf2": "9", "cop_5f": "2.1",
    "electricity_price": "0.14",
}


OLD, NEW = synth.House(ua_inf_per_mph=15.0), synth.House(ua_inf_per_mph=8.0)   # before and after draught-proofing


def _known_model(house: synth.House) -> AnalysisResult:
    """What a good thermal-model fit would find: the made-up house's true values, in the model's units."""
    ca = house.ca
    v = {"k_ua": house.ua / ca, "k_inf": house.ua_inf_per_mph / ca, "r_m": house.cm / ca, "k_m": 1 / (house.rm * ca),
         "q0": house.q_hp(32.0) / ca, "q1": (house.q_hp(33.0) - house.q_hp(32.0)) / ca, "c_off": 0.0}
    v.update({f"a_{w}": synth.BTUH_PER_FT2_PER_WM2 * house.aperture[w] / ca for w in ("n", "e", "s", "w", "roof")})
    v.update(dict.fromkeys(rc_model.GAIN_PARAMS, house.gains_btuh / ca))
    v["tau_h"] = (1 + v["r_m"]) / v["k_ua"]
    intervals = {k: (x * 0.95, x * 1.05) for k, x in v.items() if x}
    return AnalysisResult(kind="rc_heat", ok=True, n=30, grade="B", values=v, intervals=intervals,
                          metrics={"runtime_nmbe": 1.0, "runtime_cv_rmse": 20.0},
                          details={"structure": "2R2C_wind", "log_qproc": -5.0})


def _analyse(conn, now: pd.Timestamp, changed_on: str) -> None:
    """The app's own nightly run, except that the thermal model (minutes of fitting) is filled in from the house."""
    changed = pd.Timestamp(changed_on, tz=TZ)
    stand_ins = {
        "rc_heat": lambda inp: _known_model(NEW if pd.Timestamp(inp.start) >= changed else OLD),
        "rc_cool": lambda inp: AnalysisResult.refuse("rc_cool", "the example home has no cooling"),
    }
    missing = object()
    real = {kind: engine.ANALYSES.get(kind, missing) for kind in stand_ins}
    simulated = setbacks.simulated
    try:
        engine.ANALYSES.update(stand_ins)
        setbacks.simulated = functools.partial(simulated, n_draws=SETBACK_DRAWS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            engine.run_nightly(conn, now.to_pydatetime(), rebuild=True)
    finally:
        for kind, orig in real.items():
            if orig is missing:
                engine.ANALYSES.pop(kind, None)
            else:
                engine.ANALYSES[kind] = orig
        setbacks.simulated = simulated


def _weather(start: str, days: int, seed: int, mean_f: float) -> pd.DataFrame:
    cloudy = set(np.random.default_rng(seed).choice(days, days // 4, replace=False).tolist())
    wx = synth.make_weather(days, start, seed=seed, mean_f=mean_f, swing_f=14, noise_f=3.0, cloudy_days=cloudy,
                            lat=LAT, lon=LON, tz=TZ)
    t = np.arange(len(wx)) / 24
    wx["temp"] = wx["temp"] + 12 * np.sin(2 * np.pi * t / 23) + 5 * np.sin(2 * np.pi * t / 9.5)   # warm and cold spells
    wx["dew_point"] = wx["temp"] - 12
    return wx


def _setpoints(index: pd.DatetimeIndex) -> pd.Series:
    """68 F, turned down to 64 F overnight every other night."""
    local = index.tz_convert(TZ)
    night = ((local.hour >= 23) | (local.hour < 6)) & (local.day_of_year % 2 == 0)
    return pd.Series(np.where(night, 64.0, 68.0), index=index)


def _season(conn, now: pd.Timestamp, days: int) -> tuple[synth.SynthResult, pd.DataFrame, str]:
    """Write the readings and weather up to ``now``; the house is draught-proofed a little past half way."""
    wx = _weather((now - pd.Timedelta(days=days)).date().isoformat(), days + 3, 20, 32.0)
    seen, ahead = wx[wx.index <= now], wx[wx.index > now]
    running = wx[wx.index < now + pd.Timedelta(hours=1)]   # includes the hour now under way
    change = len(seen) * 11 // 20
    parts = [(OLD, running.iloc[:change]), (NEW, running.iloc[change:])]
    runs = []
    for house, weather in parts:
        hours = pd.date_range(weather.index[0] - pd.Timedelta(hours=1), weather.index[-1], freq="1h")
        runs.append(synth.simulate(house, weather, _setpoints(hours)))
    a, b = runs
    result = synth.SynthResult(samples=pd.concat([a.samples.iloc[:-1], b.samples]),
                               truth=pd.concat([a.truth, b.truth]), cycles_truth=a.cycles_truth)
    samples = result.samples[result.samples.index <= now]
    latest = samples.iloc[[-1]]   # the state as it is "now", so the Now page has a fresh reading
    latest.index = pd.DatetimeIndex([now - pd.Timedelta(seconds=20)], name=samples.index.name)
    result = synth.SynthResult(samples=pd.concat([samples[samples.index < latest.index[0]], latest]),
                               truth=result.truth[result.truth.index <= now], cycles_truth=result.cycles_truth)
    synth.write_to_db(conn, result, seen)
    upsert_weather(conn, ahead, "1h", "forecast")
    return result, wx, seen.index[change].tz_convert(TZ).date().isoformat()


def _extras(conn, result: synth.SynthResult, now: pd.Timestamp, changed_on: str) -> None:
    """A typical year, a power monitor, room thermometers, electric bills and a house log entry."""
    year = synth.make_weather(365, "2027-01-01", seed=12, mean_f=53.0, swing_f=16, noise_f=5.0, lat=LAT, lon=LON, tz=TZ)
    day = np.arange(len(year)) / 24
    year["temp"] = year["temp"] - 24.0 * np.cos(2 * np.pi * (day - 20) / 365)
    year["dew_point"] = year["temp"] - 12
    year.index = pd.date_range("2001-01-01", periods=len(year), freq="1h", tz="UTC", name="ts")
    store_typical_year(conn, year[db.WEATHER_COLUMNS], {m: 2000 for m in range(1, 13)})

    rng = np.random.default_rng(3)
    truth = result.truth.iloc[::5]
    secs = ((truth.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    watts = np.where(truth["on"], 1180 + 17 * np.clip(50 - truth["To"], 0, None) + rng.normal(0, 50, len(truth)),
                     24 + rng.normal(0, 2, len(truth)))
    end = int(now.timestamp())
    with conn:
        conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?, 'heat_pump', ?)",
                         [(int(t), float(w)) for t, w in zip(secs, watts) if t >= end - 60 * 86400])

    for name, offset, swing in (("Upstairs bedroom", -1.6, 0.9), ("Home office", 1.3, 0.7), ("Basement", -3.2, 0.3)):
        sensor = rooms.add(conn, name, "inside", "push")
        sid = sensor["id"] if isinstance(sensor, dict) else sensor
        readings = result.truth["Ti"].iloc[::15]
        stamps = ((readings.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
        temps = readings.to_numpy() + offset + swing * np.sin(stamps / 86400 * 2 * np.pi) + rng.normal(0, 0.1, len(stamps))
        with conn:
            conn.executemany("INSERT INTO room_sample(sensor_id, ts, temp, rh) VALUES (?,?,?,40)",
                             [(sid, int(t), float(v)) for t, v in zip(stamps, temps) if t >= end - 30 * 86400])

    today = now.tz_convert(TZ).date()
    with conn:
        conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,0)",
                     (changed_on, "air_sealing", "Sealed the attic bypasses and rim joist", "An example entry."))
        for back, kwh in ((3, 820), (2, 1150), (1, 1420)):
            first, last = today - timedelta(days=30 * back + 3), today - timedelta(days=30 * (back - 1) + 3)
            conn.execute("INSERT INTO bill(start_date, end_date, kwh, total, energy_charges, fixed_charges, price_per_kwh, "
                         "confirmed, added_at) VALUES (?,?,?,?,?,15,0.14,1,?)",
                         (first.isoformat(), last.isoformat(), kwh, round(kwh * 0.14 + 15, 2), round(kwh * 0.14, 2), end))


def build(folder: Path, now: datetime, days: int | None = None) -> None:
    """Fill ``folder`` with the example home as it would be at ``now``."""
    moment = pd.Timestamp(now).tz_convert("UTC").floor("min")
    conn = db.connect(Path(folder) / "hvac.sqlite3")
    try:
        for key, value in _SETTINGS.items():
            config.set_setting(conn, key, value)
        result, _, changed_on = _season(conn, moment, days or DAYS)
        _extras(conn, result, moment, changed_on)
        config.set_setting(conn, "normals_json", json.dumps(
            {"hdd65_annual": 5600.0, "cdd65_annual": 1000.0, "design_temp_99": 2.0, "design_temp_1": 92.0,
             "years": [2001, 2020]}))
        _analyse(conn, moment, changed_on)
    finally:
        conn.close()


class _NothingLeaves:
    """ASGI middleware, inside the app's own guard: refuses the routes that would contact another computer."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"].rstrip("/") in _REACHES_OUT:
            await JSONResponse({"detail": _REFUSED}, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def create_demo_app(now: datetime):
    """The dashboard on the data folder in use, marked as example data, with its clock held at ``now``."""
    from hvac.web.app import create_app

    app = create_app(now=lambda: now)
    app.state.demo = True
    app.user_middleware.append(_middleware(_NothingLeaves))   # appended: it runs inside _Guard
    return app


def _middleware(cls: Callable):
    from starlette.middleware import Middleware

    return Middleware(cls)


def _free_port(wanted: int) -> int:
    for port in (wanted, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return s.getsockname()[1]
    return wanted


def run(port: int = 8766) -> int:
    """Build the example home in a temporary folder and serve it until Ctrl+C."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    folder = Path(tempfile.mkdtemp(prefix="hvac-insight-demo-"))
    before = os.environ.get("HVAC_DATA")
    os.environ["HVAC_DATA"] = str(folder)   # everything the app reads or writes now stays in there
    try:
        now = datetime.now(timezone.utc)
        print("Making an example home with made-up readings. This takes a moment ...", flush=True)
        build(folder, now)
        port = _free_port(port)
        print(f"Example data is ready. Open http://localhost:{port}  (Ctrl+C stops it)", flush=True)
        uvicorn.run(create_demo_app(now), host="127.0.0.1", port=port, log_level="warning", ws="none", lifespan="off")
    except KeyboardInterrupt:
        pass
    finally:
        if before is None:
            os.environ.pop("HVAC_DATA", None)
        else:
            os.environ["HVAC_DATA"] = before
        shutil.rmtree(folder, ignore_errors=True)
    return 0
