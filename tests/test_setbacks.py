"""Task 22: setbacks and presets."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import synth
from hvac import db
from hvac.analysis import engine, rc_model, setbacks
from hvac.analysis.frames import load_samples, samples_frame
from hvac.analysis.stats import AnalysisResult
from test_web_core import FakeCollector, make_client

TZ = "America/New_York"
START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)


# ---- helpers ---------------------------------------------------------------------------------------
def sample_rows(points):
    """points: (ts, indoor, heat_sp, preset, mode) -> samples frame."""
    stamps, rows = [], []
    for ts, indoor, sp, preset, mode in points:
        stamps.append(int(pd.Timestamp(ts, tz="UTC").timestamp()))
        rows.append((indoor, 35.0, mode, sp, 78.0, 0, 0, False, False, preset, False, "test", None))
    return samples_frame(stamps, rows)


def nightly_setpoints(days: int, every: int = 1, low: float = 63.0, high: float = 68.0) -> pd.Series:
    """68 F, dropping to ``low`` from 22:00 to 06:00 local (03:00 to 11:00 UTC) on every ``every``-th night."""
    t0 = pd.Timestamp(START, tz="UTC")
    times, vals = [t0], [high]
    for d in range(days + 1):
        if d % every == 0:
            base = t0 + pd.Timedelta(days=d)
            times += [base + pd.Timedelta(hours=3), base + pd.Timedelta(hours=11)]
            vals += [low, high]
    return pd.Series(vals, index=pd.DatetimeIndex(times))


def canned_fit(structure="1R1C", cov_scale=0.02):
    th = rc_model.default_params("heat")
    params = {n: float(th[i]) for i, n in enumerate(rc_model.PARAM_NAMES)}
    params.update(k_ua=0.1, q0=5.0, q1=0.0, c_off=0.0)
    for g in rc_model.GAIN_PARAMS:
        params[g] = 0.0
    for a in rc_model.SUN_PARAMS:
        params[a] = 0.0
    cov = np.zeros((17, 17))
    cov[rc_model.P["k_ua"], rc_model.P["k_ua"]] = (cov_scale * params["k_ua"]) ** 2
    cov[rc_model.P["q0"], rc_model.P["q0"]] = (cov_scale * params["q0"]) ** 2
    nan = float("nan")
    return rc_model.RCFit(structure=structure, params=params, cov=cov, loglik=nan, bic=nan, n_obs=1000,
                          holdout_rmse_1step=nan, holdout_rmse_24h=nan, tau_h=10.0, converged=True)


def canned_inputs(n_days=4, temp=40.0, start="2027-01-04T00:00", sp_schedule=None):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n_days * 288, freq="5min", name="ts")
    n = len(idx)
    sp = np.full(n, 68.0) if sp_schedule is None else sp_schedule(idx)
    return rc_model.RCInputs(
        index=idx, to=np.full(n, temp), wind=np.full(n, 5.0), sun=np.zeros((n, 5)), run=np.full(n, np.nan),
        period=np.zeros(n, dtype=int), y=np.full(n, np.nan), steps=[], mode="heat", setpoint=sp,
    )


def overnight(idx):
    """63 F from 03:00 to 11:00 UTC every day, else 68."""
    hour = idx.hour.to_numpy()
    return np.where((hour >= 3) & (hour < 11), 63.0, 68.0)


def event_frame(rows):
    """rows: (start, end, from_sp, to_sp, preset)."""
    df = pd.DataFrame(rows, columns=["start", "end", "from_sp", "to_sp", "preset_id"])
    df["start"], df["end"] = pd.to_datetime(df["start"], utc=True), pd.to_datetime(df["end"], utc=True)
    df["restored_sp"] = df["from_sp"]
    df["preset_id"] = pd.array(df["preset_id"], dtype="Int64")
    df["recovery_end"] = pd.NaT
    df["recovery_rate_f_per_h"] = np.nan
    return df


# ---- detect_events ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synth_week():
    wx = synth.make_weather(7, START, seed=1, mean_f=30, swing_f=8)
    return synth.simulate(synth.House(), wx, nightly_setpoints(7)).samples


def test_detect_events(synth_week):
    ev = setbacks.detect_events(synth_week)
    for col in ("start", "end", "from_sp", "to_sp", "preset_id", "recovery_end", "recovery_rate_f_per_h"):
        assert col in ev.columns
    assert len(ev) == 7  # one night per day of the week
    assert (ev["from_sp"] == 68.0).all() and (ev["to_sp"] == 63.0).all()
    local = ev["start"].dt.tz_convert(TZ)
    assert (local.dt.hour == 22).all() and (local.dt.minute <= 1).all()
    assert ((ev["end"] - ev["start"]) / pd.Timedelta(hours=1)).between(7.9, 8.1).all()
    assert (ev["preset_id"] == 1).all()
    # the heat pump gets the house back to the setpoint within hours
    assert ev["recovery_end"].notna().all() and (ev["recovery_end"] > ev["end"]).all()
    assert (ev["recovery_end"] - ev["end"]).max() < pd.Timedelta(hours=6)
    assert (ev["recovery_rate_f_per_h"] > 0).all()


def test_detect_events_edge_cases():
    day = "2027-01-04"

    def frame(points):
        return setbacks.detect_events(sample_rows(points))

    # recovery: first reading at least restored - 0.5
    ev = frame([(f"{day}T20:00", 68, 68.0, 3, 1), (f"{day}T22:00", 68, 64.0, 4, 1), ("2027-01-05T06:00", 63, 68.0, 3, 1),
                ("2027-01-05T07:30", 66, 68.0, 3, 1), ("2027-01-05T08:30", 68, 68.0, 3, 1)])
    assert len(ev) == 1 and ev.loc[0, "recovery_end"] == pd.Timestamp("2027-01-05T08:30", tz="UTC")
    assert ev.loc[0, "recovery_rate_f_per_h"] == pytest.approx((68 - 63) / 2.5)
    # a stepwise fall is one event from the first level to the lowest
    ev = frame([(f"{day}T20:00", 68, 68.0, 3, 1), (f"{day}T22:00", 68, 66.0, 4, 1), (f"{day}T23:00", 67, 63.0, 4, 1),
                ("2027-01-05T06:00", 63, 68.0, 3, 1), ("2027-01-05T07:00", 68, 68.0, 3, 1)])
    assert len(ev) == 1 and ev.loc[0, "from_sp"] == 68 and ev.loc[0, "to_sp"] == 63
    # already warm at the rise: recovered at once, no rate
    ev = frame([(f"{day}T20:00", 68, 68.0, 3, 1), (f"{day}T22:00", 68, 64.0, 4, 1), ("2027-01-05T06:00", 68, 68.0, 3, 1)])
    assert len(ev) == 1 and ev.loc[0, "recovery_end"] == ev.loc[0, "end"] and np.isnan(ev.loc[0, "recovery_rate_f_per_h"])
    # never recovered within the data: NaT
    ev = frame([(f"{day}T20:00", 68, 68.0, 3, 1), (f"{day}T22:00", 68, 64.0, 4, 1), ("2027-01-05T06:00", 63, 68.0, 3, 1),
                ("2027-01-05T07:00", 64, 68.0, 3, 1)])
    assert len(ev) == 1 and pd.isna(ev.loc[0, "recovery_end"])


@pytest.mark.parametrize("points", [
    # a 1 F drop is not a setback
    [("2027-01-04T20:00", 68, 68.0, 3, 1), ("2027-01-04T22:00", 68, 67.0, 4, 1), ("2027-01-05T06:00", 67, 68.0, 3, 1)],
    # only 30 minutes
    [("2027-01-04T20:00", 68, 68.0, 3, 1), ("2027-01-04T22:00", 68, 63.0, 4, 1), ("2027-01-04T22:30", 66, 68.0, 3, 1)],
    # never ended by a rise
    [("2027-01-04T20:00", 68, 68.0, 3, 1), ("2027-01-04T22:00", 68, 63.0, 4, 1), ("2027-01-05T06:00", 63, 63.0, 4, 1)],
    # the mode changed while the setpoint was down
    [("2027-01-04T20:00", 68, 68.0, 3, 1), ("2027-01-04T22:00", 68, 63.0, 4, 1), ("2027-01-05T01:00", 66, 63.0, 4, 0),
     ("2027-01-05T06:00", 63, 68.0, 3, 1)],
    # a 2 F rise from a low that was never a 2 F drop (a 63 setpoint that was already there when we started)
    [("2027-01-04T20:00", 68, 63.0, 3, 1), ("2027-01-05T06:00", 63, 68.0, 3, 1)],
])
def test_detect_events_refuses_non_events(points):
    assert len(setbacks.detect_events(sample_rows(points))) == 0


def test_detect_events_empty_has_columns():
    ev = setbacks.detect_events(sample_rows([]))
    assert len(ev) == 0 and {"start", "end", "from_sp", "to_sp", "preset_id", "recovery_end", "recovery_rate_f_per_h"} <= set(ev.columns)


# ---- simulated ----------------------------------------------------------------------------------------
def three_events():
    return event_frame([(f"2027-01-0{d}T03:00", f"2027-01-0{d}T11:00", 68.0, 63.0, 4) for d in (5, 6, 7)])


def test_simulated_setback_saves_in_mild_weather():
    x = canned_inputs(4, temp=40.0, sp_schedule=overnight)
    res = setbacks.simulated(canned_fit(), x, three_events(), tz=TZ, n_draws=20)
    assert res.ok and res.kind == "setback_simulated" and res.n == 3
    pct = res.values["pct:all:all"]
    assert -30 < pct < 0  # lower setpoint, same weather: less runtime
    lo, hi = res.intervals["pct:all:all"]
    assert lo <= pct <= hi and hi < 0
    assert res.details["draws"] == 20 and res.details["events_used"] == 3
    # 40 F daily mean falls in the 30-45 band, preset 4
    assert res.values["pct:4:30–45"] == pytest.approx(pct) and "pct:all:<15" not in res.values
    rows = {(r["preset"], r["band"]): r for r in res.details["rows"]}
    assert rows[("all", "<15")]["ok"] is False and rows[("all", "30–45")]["n"] == 3


def test_simulated_deeper_setback_saves_more():
    x = canned_inputs(4, temp=40.0, sp_schedule=lambda idx: np.where((idx.hour >= 3) & (idx.hour < 11), 60.0, 68.0))
    deep = event_frame([(f"2027-01-0{d}T03:00", f"2027-01-0{d}T11:00", 68.0, 60.0, 4) for d in (5, 6, 7)])
    shallow = setbacks.simulated(canned_fit(), canned_inputs(4, 40.0, sp_schedule=overnight), three_events(), tz=TZ, n_draws=0)
    res = setbacks.simulated(canned_fit(), x, deep, tz=TZ, n_draws=0)
    assert res.values["pct:all:all"] < shallow.values["pct:all:all"] < 0
    assert res.intervals == {} and "none" in res.details["interval_basis"]


def test_simulated_refusals():
    x = canned_inputs(4, 40.0, sp_schedule=overnight)
    none = setbacks.simulated(canned_fit(), x, three_events().iloc[0:0], tz=TZ)
    assert not none.ok and "no setback events" in none.refusal
    # events before the inputs begin cannot be simulated
    early = event_frame([("2027-01-04T00:30", "2027-01-04T11:00", 68.0, 63.0, 4)])
    res = setbacks.simulated(canned_fit(), x, early, tz=TZ)
    assert not res.ok and "inputs" in res.refusal
    # missing weather
    bad = canned_inputs(4, 40.0, sp_schedule=overnight)
    bad.to[:] = np.nan
    res = setbacks.simulated(canned_fit(), bad, three_events(), tz=TZ)
    assert not res.ok and "weather" in res.refusal
    cool = canned_inputs(4)
    cool.mode = "cool"
    assert not setbacks.simulated(canned_fit(), cool, three_events(), tz=TZ).ok


def test_fit_from_result_round_trip():
    fit = canned_fit()
    values = {n: v for n, v in fit.params.items() if n in rc_model.PARAM_NAMES and n != "log_qproc"}
    values["tau_h"] = 10.0
    intervals = {"k_ua": (0.1 - 0.01, 0.1 + 0.01), "q0": (4.5, 5.5)}
    stored = AnalysisResult(kind="rc_heat", ok=True, n=20, values=values, intervals=intervals, details={"structure": "1R1C"})
    rebuilt = setbacks.fit_from_result(stored)
    assert rebuilt is not None and rebuilt.structure == "1R1C" and rebuilt.mode == "heat"
    assert rebuilt.params["k_ua"] == 0.1 and rebuilt.sd("k_ua") == pytest.approx(0.01 / rc_model.CI_LEVEL)
    x = canned_inputs(4, 40.0, sp_schedule=overnight)
    a = setbacks.simulated(fit, x, three_events(), tz=TZ, n_draws=0).values["pct:all:all"]
    b = setbacks.simulated(rebuilt, x, three_events(), tz=TZ, n_draws=0).values["pct:all:all"]
    assert a == pytest.approx(b)
    assert setbacks.fit_from_result(None) is None
    assert setbacks.fit_from_result(AnalysisResult.refuse("rc_heat", "no")) is None
    assert setbacks.fit_from_result(AnalysisResult(kind="rc_heat", ok=True, values=values, details={})) is None


# ---- measured -------------------------------------------------------------------------------------------
def cp_model():
    return AnalysisResult(
        kind="cp_heat", ok=True, n=60, grade="B",
        values={"b0": 0.0, "heat_loss_index": 20.0, "balance_point": 60.0}, details={"terms": []},
    )


def day_frame(n, effect_pct=-8.0, setback_every=2, seed=0, out_lo=32.0, out_hi=44.0, noise=0.03):
    """Heating days; every ``setback_every``-th day is a setback day whose runtime is ``effect_pct`` % below the model."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2027-01-04", periods=n, freq="D", name="date")
    out = rng.uniform(out_lo, out_hi, n)
    pred = 20.0 * (60.0 - out)
    sb = (np.arange(n) % setback_every) == 0
    actual = pred * (1 + noise * rng.standard_normal(n)) * np.where(sb, 1 + effect_pct / 100, 1.0)
    days = pd.DataFrame({"season": "heating", "excluded_reason": pd.Series([None] * n, dtype="object", index=dates),
                         "out_mean": out, "runtime_heat_min": actual}, index=dates)
    ev = event_frame([
        (pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=22), pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=30), 68.0, 63.0, 4)
        for d, flag in zip(dates, sb) if flag
    ])
    return days, ev, sb


def test_measured_finds_the_effect():
    days, ev, sb = day_frame(60, effect_pct=-8.0)
    # a setback running 22:00-06:00 touches two local days; keep the days to compare clean by using a daytime setback
    ev = event_frame([
        (pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=9), pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=17), 68.0, 63.0, 4)
        for d in days.index[sb]
    ])
    res = setbacks.measured(days, ev, cp_model(), tz=TZ, n_boot=200)
    assert res.ok and res.kind == "setback_measured" and res.n == 60
    pct = res.values["pct:all:30–45"]
    assert pct == pytest.approx(-8.0, abs=2.5)
    lo, hi = res.intervals["pct:all:30–45"]
    assert lo < pct < hi and hi < 0
    assert res.values["pct:4:all"] == pytest.approx(res.values["pct:all:all"])
    rows = {(r["preset"], r["band"]): r for r in res.details["rows"]}
    assert rows[("all", "<15")]["ok"] is False and "at least 5" in rows[("all", "<15")]["refusal"]
    assert rows[("all", "30–45")]["n_setback"] == 30 and rows[("all", "30–45")]["n_other"] == 30


def test_measured_refuses_small_bands():
    days, ev, sb = day_frame(12, effect_pct=-8.0, setback_every=4)  # 3 setback days: too few anywhere
    ev = event_frame([
        (pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=9), pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=17), 68.0, 63.0, 4)
        for d in days.index[sb]
    ])
    res = setbacks.measured(days, ev, cp_model(), tz=TZ)
    assert not res.ok and "at least 5" in res.refusal and "3 setback" in res.refusal
    # enough days overall but all in one band: the other bands are refused, that band is reported
    days, ev, sb = day_frame(40, setback_every=2, out_lo=32.0, out_hi=44.0)
    ev = event_frame([
        (pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=9), pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=17), 68.0, 63.0, 4)
        for d in days.index[sb]
    ])
    res = setbacks.measured(days, ev, cp_model(), tz=TZ, n_boot=50)
    assert res.ok
    assert not any(k.endswith(":<15") or k.endswith(":≥45") or k.endswith(":15–30") for k in res.values)
    assert any(k.endswith(":30–45") for k in res.values)


def test_measured_refusals():
    days, ev, sb = day_frame(30)
    assert not setbacks.measured(days, ev.iloc[0:0], cp_model(), tz=TZ).ok
    refused = AnalysisResult.refuse("cp_heat", "not enough heating data yet")
    res = setbacks.measured(days, ev, refused, tz=TZ)
    assert not res.ok and "baseline" in res.refusal
    assert not setbacks.measured(days.iloc[0:0], ev, cp_model(), tz=TZ).ok
    excluded = days.assign(excluded_reason="config")
    assert not setbacks.measured(excluded, ev, cp_model(), tz=TZ).ok


def overnight_events(dates, every):
    nights = [dates[i] for i in range(len(dates) - 1) if i % every == 0]
    return event_frame([
        (pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=22), pd.Timestamp(d, tz=TZ).tz_convert("UTC") + pd.Timedelta(hours=30), 68.0, 63.0, 4)
        for d in nights
    ])


def test_measured_with_overnight_setbacks_on_every_fourth_night():
    """Both days an overnight setback touches are setback days (the saving sits mostly on the evening it starts)."""
    days, _, _ = day_frame(48, effect_pct=0.0)
    ev = overnight_events(days.index, 4)
    res = setbacks.measured(days, ev, cp_model(), tz=TZ, n_boot=50)
    assert res.ok, res.refusal
    assert res.details["setback_days"] == 24 and res.details["other_days"] == 24


@pytest.mark.parametrize("every", [1, 2])
def test_measured_with_setbacks_every_or_every_other_night_says_why_it_cannot_measure(every):
    days, _, _ = day_frame(20, effect_pct=0.0)
    res = setbacks.measured(days, overnight_events(days.index, every), cp_model(), tz=TZ, n_boot=20)
    assert not res.ok
    assert "heating day in the window has a setback" in res.refusal and "simulated estimate" in res.refusal
    assert res.refusal.startswith(setbacks.NOT_ABOUT_DATA)
    from hvac.web import api_setbacks
    assert api_setbacks._render(res)["message"] == res.refusal          # not "not enough data yet: ..."
    data = AnalysisResult.refuse(setbacks.MEASURED, "no usable heating days in the window yet")
    assert api_setbacks._render(data)["message"].startswith("not enough data yet")


def test_events_across_collector_gaps():
    day = "2027-01-04"
    points = [(f"{day}T20:00", 68, 68.0, 3, 1), (f"{day}T22:00", 68, 64.0, 4, 1), ("2027-01-05T06:00", 63, 68.0, 3, 1),
              ("2027-01-05T09:30", 68, 68.0, 3, 1)]
    gap = lambda a, b: pd.DataFrame({"start": pd.to_datetime([a], utc=True), "end": pd.to_datetime([b], utc=True), "cause": ["cloud"]})  # noqa: E731
    ev = setbacks.detect_events(sample_rows(points))
    assert len(ev) == 1 and ev.loc[0, "recovery_rate_f_per_h"] == pytest.approx(5 / 3.5)
    # the collector was down during the recovery: the late first sample after it would understate the rate
    ev = setbacks.detect_events(sample_rows(points), gap("2027-01-05T06:30", "2027-01-05T09:00"))
    assert len(ev) == 1 and pd.isna(ev.loc[0, "recovery_end"]) and np.isnan(ev.loc[0, "recovery_rate_f_per_h"])
    # ... or during the setback itself: we do not know what happened, so it is not an event
    assert len(setbacks.detect_events(sample_rows(points), gap("2027-01-05T01:00", "2027-01-05T02:00"))) == 0
    # a gap elsewhere changes nothing
    assert len(setbacks.detect_events(sample_rows(points), gap("2027-01-06T01:00", "2027-01-06T02:00")).dropna(subset=["recovery_end"])) == 1


def test_page_shows_cell_refusals_as_text():
    from pathlib import Path
    js = (Path(setbacks.__file__).parents[1] / "web" / "static" / "setbacks.js").read_text(encoding="utf-8")
    assert "title: c.refusal" not in js and "c.refusal ||" in js


# ---- engine, API and page ---------------------------------------------------------------------------------
def test_registered_with_engine():
    for kind in ("setback_measured", "setback_simulated"):
        assert kind in engine.ANALYSES and engine._SPECS[kind].window_days == 120


def canned_rc_heat(inp):
    f = canned_fit()
    values = {n: v for n, v in f.params.items() if n != "log_qproc"}
    values["tau_h"] = 10.0
    return AnalysisResult(kind="rc_heat", ok=True, n=30, values=values, details={"structure": "1R1C"},
                          intervals={"k_ua": (0.095, 0.105), "q0": (4.8, 5.2)})


@pytest.fixture(scope="module")
def db_setbacks(tmp_path_factory):
    path = tmp_path_factory.mktemp("sb") / "hvac.sqlite3"
    days = 60
    conn = db.connect(path)
    patch = pytest.MonkeyPatch()
    try:
        wx = synth.make_weather(days, START, seed=1, mean_f=34, swing_f=12, noise_f=6.0)
        sp = nightly_setpoints(days, every=4)
        synth.write_to_db(conn, synth.simulate(synth.House(), wx, sp), wx)
        patch.setitem(engine.ANALYSES, "rc_heat", canned_rc_heat)
        engine.run_nightly(conn, T0 + timedelta(days=days))
    finally:
        patch.undo()
        conn.close()
    return path


def test_engine_stores_both_results(db_setbacks):
    conn = db.connect(db_setbacks)
    try:
        sim = engine.latest(conn, "setback_simulated")
        meas = engine.latest(conn, "setback_measured")
    finally:
        conn.close()
    assert sim is not None and sim.ok, sim.refusal
    assert -40 < sim.values["pct:all:all"] < 0 and sim.details["events_used"] >= 10
    assert meas is not None and meas.ok, meas.refusal
    assert -25 < meas.values["pct:all:all"] < 0 and meas.intervals["pct:all:all"][1] < 0


def test_api_and_page(db_setbacks):
    c = make_client(db_setbacks, FakeCollector(), now=T0 + timedelta(days=60))
    r = c.get("/api/setbacks")
    assert r.status_code == 200 and "NaN" not in r.text
    j = r.json()
    assert j["simulated"]["ok"] is True and j["tz"] == TZ
    assert len(j["events"]) >= 10
    e = j["events"][0]
    assert e["from_sp"] == 68.0 and e["to_sp"] == 63.0 and e["start"] > 0 and e["end"] > e["start"]
    cell = next(t for t in j["table"] if t["preset"] == "all" and t["band"] == "all")
    assert cell["simulated"]["ok"] is True and cell["simulated"]["pct"] < 0
    assert cell["measured"]["ok"] is True and cell["measured"]["pct"] < 0
    assert {t["band"] for t in j["table"]} >= {"all", "<15", "15–30", "30–45", "≥45"}
    page = c.get("/setbacks")
    assert page.status_code == 200 and "NaN" not in page.text and "/static/setbacks.js" in page.text
    assert ("/setbacks", "Setbacks") in [(p, label) for p, label in __import__("hvac.web.app", fromlist=["x"]).registered_pages()]


def test_api_with_empty_db(tmp_path):
    path = tmp_path / "e.sqlite3"
    db.connect(path).close()
    c = make_client(path, FakeCollector())
    r = c.get("/api/setbacks")
    assert r.status_code == 200 and "NaN" not in r.text
    j = r.json()
    assert j["events"] == [] and j["table"] == []
    for key in ("measured", "simulated"):
        assert j[key]["ok"] is False and j[key]["message"].startswith("not enough data")
    page = c.get("/setbacks")
    assert page.status_code == 200 and "NaN" not in page.text and "Traceback" not in page.text


def test_measured_refuses_an_early_baseline():
    days, ev, sb = day_frame(30)
    early = cp_model()
    early.n, early.grade = 12, "C"
    early.details = {**early.details, "early": True, "days_have": 12, "days_needed": 21}
    res = setbacks.measured(days, ev, early, tz=TZ)
    assert not res.ok and res.grade == "insufficient"
    assert "early estimate" in res.refusal and "12" in res.refusal and "21" in res.refusal
