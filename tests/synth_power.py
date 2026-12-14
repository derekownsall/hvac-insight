"""Synthetic power-monitor data: hourly running power for the rising-draw test, and raw ``power`` rows that follow
the synthetic house of ``synth.py``. Deliberately independent of ``hvac.analysis.power``."""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "America/New_York"
IDLE_W = 12.0


def draw_w(temp_f):
    """A variable-speed heat pump's running watts when heating: a floor in mild weather, rising in the cold."""
    t = np.asarray(temp_f, dtype="float64")
    return 600.0 + 45.0 * np.maximum(0.0, 55.0 - t) + 0.4 * np.maximum(0.0, 35.0 - t) ** 2


def hourly_draw(seed: int, days: int = 120, start: str = "2027-10-15", rise: float = 0.0, rise_days: int = 21,
                day_sd: float = 0.04) -> pd.DataFrame:
    """Hourly frame (UTC index; ``temp``, ``run_w``, ``run_s``) of a heating season that gets colder and then milder.
    Each day has its own autocorrelated offset (setbacks, defrosts), each hour its own noise. ``rise`` raises the draw
    by that fraction over the last ``rise_days`` days."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(pd.Timestamp(start, tz=TZ), periods=days * 24, freq="1h", name="ts").tz_convert("UTC")
    n = len(index)
    day = np.arange(n) // 24
    season = 48.0 - 18.0 * np.sin(np.pi * np.arange(days) / days)
    weather, effect = np.zeros(days), np.zeros(days)
    for i in range(1, days):
        weather[i] = 0.7 * weather[i - 1] + rng.normal(0, 4.0)
        effect[i] = 0.5 * effect[i - 1] + rng.normal(0, day_sd * np.sqrt(0.75))
    hod = np.arange(n) % 24
    temp = season[day] + weather[day] + 6.0 * np.cos(2 * np.pi * (hod - 15) / 24)
    run_w = draw_w(temp) * (1 + effect[day]) * (1 + rng.normal(0, 0.10, n))
    run_w = np.where(day >= days - rise_days, run_w * (1 + rise), run_w)
    return pd.DataFrame({"temp": temp, "run_w": run_w, "run_s": rng.uniform(1000, 3600, n)}, index=index)


def house_rows(truth: pd.DataFrame, seed: int = 0, step_min: int = 1, aux_w: float = 0.0) -> dict[str, list]:
    """(ts, watts) rows per circuit following ``synth.simulate(...).truth`` (1-minute ``on`` and ``To``)."""
    rng = np.random.default_rng(seed)
    t = truth.iloc[::step_min]
    ts = ((t.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    on = t["on"].to_numpy()
    noise = 1 + rng.normal(0, 0.03, len(t))
    heat_pump = np.where(on, draw_w(t["To"].to_numpy()) * noise, IDLE_W)
    air = np.where(on, 220.0 * noise + aux_w, 6.0)
    return {"heat_pump": list(zip(ts.tolist(), heat_pump.tolist())), "air_handler": list(zip(ts.tolist(), air.tolist()))}


def insert(conn, circuit: str, rows) -> None:
    with conn:
        conn.executemany("INSERT INTO power(ts, circuit, watts) VALUES (?,?,?)", [(int(t), circuit, w) for t, w in rows])
