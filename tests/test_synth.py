import numpy as np
import pandas as pd

import synth
from hvac.analysis import frames
from hvac.weather.store import load_weather

START = "2027-01-04"


def constant_setpoint(value=68.0):
    return pd.Series([value], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))


def test_synth_energy_balance():
    house = synth.House()
    wx = synth.make_weather(10, START, mean_f=30, swing_f=0, noise_f=0, wind_mph=0, sun=False)
    result = synth.simulate(house, wx, constant_setpoint())
    truth = result.truth.iloc[24 * 60:]  # skip the first day's warm-up
    expected = (house.ua * (68 - 30) - house.gains_btuh) / house.q_hp(30)
    assert abs(truth["on"].mean() - expected) / expected < 0.03
    assert abs(truth["Ti"].mean() - 68) < 0.2


def test_synth_readings_quantized():
    wx = synth.make_weather(3, START, seed=3)
    result = synth.simulate(synth.House(calib_offset_f=0.37), wx, constant_setpoint())
    reading = result.samples["indoor_temp"]
    assert len(reading) > 10
    assert (reading == reading.round()).all()


def test_synth_samples_are_changes_with_exact_status_times():
    wx = synth.make_weather(2, START, seed=1)
    result = synth.simulate(synth.House(), wx, constant_setpoint())
    s = result.samples
    status = s["equipment_status"].astype(int)
    toggles = s.index[status.diff().fillna(0) != 0]
    assert len(toggles) > 4
    stamps = ((s.index - pd.Timestamp(0, unit="s", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    sct = s["status_changed_ts"].astype(int).to_numpy()
    changed = np.nonzero(status.diff().fillna(0).to_numpy() != 0)[0]
    assert ((stamps[changed] - sct[changed]) == synth.REPORT_LATENCY_S).all()
    # the truth cycles start exactly at the reported change times of "on"
    on_times = {int(sct[i]) for i in changed if status.iloc[i] == 1}
    truth_starts = {int(t.timestamp()) for t in result.cycles_truth["start"]}
    assert on_times <= truth_starts


def test_synth_solar_and_setback_matter():
    wx = synth.make_weather(4, START, seed=2, cloudy_days={2, 3})
    assert wx["wall_s"].max() > 100 and wx.columns.tolist()[:3] == ["temp", "rh", "dew_point"]
    sp = pd.Series([68, 62, 68], index=pd.DatetimeIndex([f"{START} 00:00", f"{START} 03:00", f"{START} 10:00"], tz="UTC"))
    result = synth.simulate(synth.House(), wx, sp)
    assert result.truth.loc[f"{START} 09:00", "Ti"] < 65  # coasting down during the setback


def test_write_to_db_round_trip(conn):
    wx = synth.make_weather(2, START)
    result = synth.simulate(synth.House(), wx, constant_setpoint())
    synth.write_to_db(conn, result, wx)
    start, end = result.samples.index[0], result.samples.index[-1]
    loaded = frames.load_samples(conn, start, end)
    assert len(loaded) == len(result.samples)
    assert loaded["indoor_temp"].tolist() == result.samples["indoor_temp"].tolist()
    assert loaded["status_changed_ts"].tolist() == result.samples["status_changed_ts"].tolist()
    back = load_weather(conn, wx.index[0], wx.index[-1], "1h")
    assert np.allclose(back["temp"], wx["temp"])
