"""Grey-box thermal model tests. Every data set comes from tests/synth.py (an explicit-Euler 1-minute house that
shares no code with hvac.analysis.rc_model), so the estimator is never tested against itself."""
import dataclasses
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import synth
from scipy.linalg import expm

from hvac import db
from hvac.analysis import engine
from hvac.analysis import rc_model as rc
from hvac.analysis.frames import load_samples
from hvac.weather.store import load_weather

START = "2027-01-04"
TZ = "America/New_York"
def _slow_tau(ua: float, ca: float, cm: float, rm: float) -> float:
    k, km, r = ua / ca, 1.0 / (rm * ca), cm / ca
    a11, a12, a21, a22 = -(k + km), km, km / r, -km / r
    tr = a11 + a22
    disc = math.sqrt((a11 - a22) ** 2 + 4.0 * a12 * a21)
    return -1.0 / (0.5 * (tr + disc))


TRUE_TAU = _slow_tau(250.0, 3000.0, 30000.0, 0.004)  # exact slow eigenvalue -1/lambda_2, hours


def setpoints(days: int, setback: bool = True) -> pd.Series:
    """70 F most of the day, a 66 F setback from 06:00 to 16:00 local (UTC-5): the daily swing is what lets
    the mass be told from the air."""
    t0 = pd.Timestamp(START, tz="UTC")
    if not setback:
        return pd.Series([70.0], index=pd.DatetimeIndex([t0]))
    times, vals = [t0], [70.0]
    for d in range(days + 1):
        base = t0 + pd.Timedelta(days=d)
        times += [base + pd.Timedelta(hours=11), base + pd.Timedelta(hours=21)]
        vals += [66.0, 70.0]
    return pd.Series(vals, index=pd.DatetimeIndex(times))


def scenario(tmp_path_factory, days, house=None, seed=1, **weather):
    house = house or synth.House()
    wx = synth.make_weather(days, START, seed=seed, **weather)
    res = synth.simulate(house, wx, setpoints(days))
    conn = db.connect(tmp_path_factory.mktemp("rc") / "t.sqlite3")
    synth.write_to_db(conn, res, wx)
    start, end = wx.index[0], wx.index[-1]
    samples = load_samples(conn, start, end)
    w5 = load_weather(conn, start - pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), "5min")
    x = rc.build_inputs(samples, w5, start, end, TZ, "heat")
    conn.close()
    return house, res, x


def truth_params(h: synth.House, calib: float = 0.0) -> np.ndarray:
    """The synth house in the model's normalised form (per unit of air capacitance)."""
    th = rc.default_params("heat")
    P, ca = rc.P, h.ca
    th[P["k_ua"]], th[P["k_inf"]] = h.ua / ca, h.ua_inf_per_mph / ca
    th[P["r_m"]], th[P["k_m"]] = h.cm / ca, 1 / (h.rm * ca)
    for w in "nesw":
        th[P[f"a_{w}"]] = synth.BTUH_PER_FT2_PER_WM2 * h.aperture[w] / ca
    th[P["a_roof"]] = synth.BTUH_PER_FT2_PER_WM2 * h.aperture["roof"] / ca
    for g in rc.GAIN_PARAMS:
        th[P[g]] = h.gains_btuh / ca
    q32 = h.q_hp(32.0)
    th[P["q0"]], th[P["q1"]] = q32 / ca, (h.q_hp(33.0) - q32) / ca
    th[P["c_off"]] = calib
    return th


def fit_from(theta: np.ndarray, structure: str = "2R2C_wind") -> rc.RCFit:
    return rc.RCFit(structure, {n: float(theta[i]) for i, n in enumerate(rc.PARAM_NAMES)}, np.full((len(rc.PARAM_NAMES),) * 2, np.nan),
                    0.0, 0.0, 0, float("nan"), float("nan"), rc._tau(theta, structure), True, "heat")


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    """21 days of the default house with wind, and its fit (shared by several tests)."""
    house, res, x = scenario(tmp_path_factory, 21)
    return house, res, x, rc.fit(x, "2R2C_wind", n_starts=2)


# ----------------------------------------------------------------------------------------- simulation
def test_simulate_matches_synth_without_noise(main):
    house, res, x, _ = main
    n = 5 * 288
    th = truth_params(house)
    start = x.index[0]
    sim = rc.simulate(fit_from(th), x.to[:n], x.wind[:n], x.sun[:n], x.period[:n], x.setpoint[:n],
                      (res.truth.loc[start, "Ti"], res.truth.loc[start, "Tm"]), "heat", index=x.index[:n])
    truth = res.truth["on"].astype(float).iloc[: n * 5]
    daily_sim = sim.runtime_min_per_hour.groupby(sim.runtime_min_per_hour.index.floor("1D")).sum()
    daily_truth = truth.groupby(truth.index.floor("1D")).sum()
    days = daily_truth.index[1:5]  # day 1 still carries the phase of the first thermostat cycles
    rel = (daily_sim.reindex(days) - daily_truth.reindex(days)).abs() / daily_truth.reindex(days)
    assert rel.max() < 0.05, rel
    assert abs(sim.run.sum() * 5 - truth.sum()) / truth.sum() < 0.02
    assert sim.ti.shape == (n,) and set(np.unique(sim.run.round(6))) <= {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}


def test_simulate_options_move_the_runtime(main):
    house, res, x, _ = main
    n = 2 * 288
    f = fit_from(truth_params(house))
    args = (x.to[:n], x.wind[:n], x.sun[:n], x.period[:n], x.setpoint[:n], (70.0, 70.0), "heat")
    base = rc.simulate(f, *args)
    weak = rc.simulate(f, *args, capacity_scale=0.5)
    off = rc.simulate(f, *args, heat_on=False)
    assert off.run.sum() == 0 and off.ti[-1] < base.ti.min() - 1  # the house coasts down
    assert weak.run.sum() > base.run.sum()  # half the capacity runs longer to hold the same temperature
    long = rc.simulate(f, *args, min_on_steps=6)
    assert long.run.sum() > 0 and base.runtime_min_per_hour.index.name == "hour"


def test_discretisation_matches_expm():
    th = truth_params(synth.House())
    wind = np.array([0.0, 4.0, 20.0])
    d = rc._discretize(th, "2R2C_wind", wind, rc.DT_H)
    for i, w in enumerate(wind):
        kappa = th[rc.P["k_ua"]] + th[rc.P["k_inf"]] * w
        km, r = th[rc.P["k_m"]], th[rc.P["r_m"]]
        a = np.array([[-(kappa + km), km], [km / r, -km / r]])
        big = expm(np.block([[a * rc.DT_H, np.eye(2) * rc.DT_H], [np.zeros((2, 4))]]))  # [[e^{A dt}, int e^{As}]]
        phi, psi = big[:2, :2], big[:2, 2:]
        got = np.array([[d["phi11"][i], d["phi12"][i]], [d["phi21"][i], d["phi22"][i]]])
        assert np.allclose(got, phi, atol=1e-12)
        assert np.allclose([d["psi1"][i], d["psi2"][i]], psi[:, 0], atol=1e-12)
    th1 = th.copy()
    th1[rc.P["k_inf"]] = 0.0  # a 1R1C house has no wind term
    one = rc._discretize(th1, "1R1C", wind, rc.DT_H)
    assert np.allclose(one["phi11"], np.exp(-th[rc.P["k_ua"]] * rc.DT_H))
    assert np.allclose(one["psi1"], (1 - np.exp(-th[rc.P["k_ua"]] * rc.DT_H)) / th[rc.P["k_ua"]])


# ----------------------------------------------------------------------------------------- recovery
def test_fit_recovers_tau(main):
    house, _, _, f = main
    assert f.converged and f.cov_method == "hessian"
    # Whole-degree readings: over seeds 1-8 the error is 0-21% (mean 9%) on the sunnier Perez-sky house, 0-9% on the
    # old isotropic one. From exact temperatures it stays within 2% on both (checked in test_quantization_handled).
    assert abs(f.tau_h - TRUE_TAU) / TRUE_TAU < 0.20
    true_ratio = house.ua_inf_per_mph / house.ua
    assert abs(f.params["k_inf"] / f.params["k_ua"] - true_ratio) / true_ratio < 0.30
    assert f.sd("k_ua") < 0.1 * f.params["k_ua"]  # a usable, finite interval


def test_fit_recovers_south_aperture_dominates(main):
    _, _, _, f = main
    walls = {w: f.params[f"a_{w}"] for w in "nesw"}
    assert max(walls, key=walls.get) == "s"
    assert f.params["a_s"] - 1.645 * f.sd("a_s") > 0


def test_quantization_handled(main):
    """Readings rounded to whole degrees (with the step times) give the same time constant as the exact air
    temperature at every grid point."""
    house, res, x, f = main
    exact = rc.slice_inputs(x, 0, len(x))
    truth_ti = res.truth["Ti"].reindex(x.index).to_numpy()
    exact.y = np.where(np.isfinite(x.y), truth_ti, np.nan)
    exact.steps = []
    f_exact = rc.fit(exact, "2R2C_wind", n_starts=1, compute_cov=False)
    assert f_exact.converged
    assert abs(f_exact.tau_h - TRUE_TAU) / TRUE_TAU < 0.05  # the estimator itself: only rounding may cost accuracy
    assert abs(f.tau_h - f_exact.tau_h) / f_exact.tau_h < 0.20  # seed 1 gives 17%


def test_calibration_offset_is_not_identifiable_from_the_readings(tmp_path_factory):
    """A constant thermometer offset enters the idle dynamics only as k_ua * c_off, exactly like a constant level
    of internal gains. Only the wind term separates them, so the fitted offset has a wide interval (about
    0.7 F here) around the truth instead of the +-0.3 the plan hoped for, and freeing it barely improves the fit."""
    house = synth.House(calib_offset_f=1.0)
    _, _, x = scenario(tmp_path_factory, 14, house=house, seed=2)
    fixed = rc.fit(x, "2R2C_wind", n_starts=1)
    free = rc.fit(x, "2R2C_wind", n_starts=1, fit_offset=True)
    assert fixed.converged and free.converged
    assert fixed.params["c_off"] == 0.0 and abs(fixed.tau_h - TRUE_TAU) / TRUE_TAU < 0.2
    sd = free.sd("c_off")
    assert sd > 0.3  # honest: wide
    assert abs(free.params["c_off"] - 1.0) < 1.645 * sd  # and consistent with the truth
    assert free.loglik - fixed.loglik < 5.0  # the data barely prefer any offset
    # what the data do pin down: the gains absorb the offset (g + k_ua * c_off), so freeing c_off lowers them
    assert np.mean([free.params[g] for g in rc.GAIN_PARAMS]) < np.mean([fixed.params[g] for g in rc.GAIN_PARAMS])


def test_select_structure_prefers_simple_for_1r1c_house(tmp_path_factory):
    house = synth.House(cm=150.0, ua_inf_per_mph=0.0)
    _, _, x = scenario(tmp_path_factory, 14, house=house, seed=2)
    f = rc.select_structure(x, n_starts=2)
    assert f.structure == "1R1C" or f.params["r_m"] < 0.1
    assert set(f.selection["candidates"]) == set(rc.STRUCTURES) and f.converged
    assert f.holdout_rmse_24h < 0.6 and f.holdout_rmse_1step < 0.5


# ----------------------------------------------------------------------------------------- anchoring
RATED_POINTS = (47.0, 17.0, 5.0)


def rated_of(h: synth.House) -> dict:
    return {t: h.q_hp(t) for t in RATED_POINTS}


@pytest.fixture(scope="module")
def cold(tmp_path_factory):
    house, res, x = scenario(tmp_path_factory, 12, seed=3, mean_f=8, swing_f=10)
    return house, x, rc.fit(x, "2R2C_wind", n_starts=1)


def test_anchor_absolute_recovers_ua(cold):
    house, x, f = cold
    # Synthetic house has no duct losses, so verify at duct_efficiency=1.0
    out = rc.anchor_absolute(f, x, rated_of(house), duct_efficiency=1.0)
    assert out is not None and out["cold_run_hours"] >= 1
    assert abs(out["ua_btuh_per_f"] - house.ua) / house.ua < 0.20
    assert abs(out["ca_btu_per_f"] - house.ca) / house.ca < 0.20
    # the south window is ~40 ft2 of effective aperture; the brief's "/3.412" would give m2, not ft2
    assert out["aperture_ft2"]["s"] == pytest.approx(house.aperture["s"], rel=0.35)
    assert set(out["q_hp_btuh"]) == {5.0, 17.0, 32.0, 47.0}
    assert out["q_hp_btuh"][17.0] == pytest.approx(house.q_hp(17.0), rel=0.15)
    # Default duct efficiency (0.85) scales UA/Ca and attaches ±25% systematic band
    out_def = rc.anchor_absolute(f, x, rated_of(house))
    assert out_def is not None
    assert out_def["duct_efficiency"] == pytest.approx(0.85)
    assert out_def["systematic_band_pct"] == pytest.approx(25.0)
    assert out_def["ua_btuh_per_f"] == pytest.approx(out["ua_btuh_per_f"] * 0.85)
    assert out_def["ua_btuh_per_f_lo"] == pytest.approx(out_def["ua_btuh_per_f"] * 0.75)
    assert out_def["ua_btuh_per_f_hi"] == pytest.approx(out_def["ua_btuh_per_f"] * 1.25)


def test_anchor_refuses_without_cold_runs(main, cold):
    house, x, f = main[0], main[2], main[3]
    out, why = rc.anchor(f, x, rated_of(house))  # mean 30 F: no hour-long continuous run below 25 F
    assert out is None and "60 minutes" in why
    assert rc.anchor_absolute(f, x, rated_of(house)) is None
    cold_house, cold_x, cold_fit = cold
    out, why = rc.anchor(cold_fit, cold_x, {})
    assert out is None and "rated" in why
    cooling = rc.RCFit(**{**cold_fit.__dict__, "mode": "cool"})
    assert rc.anchor(cooling, cold_x, rated_of(cold_house))[0] is None


def test_rated_capacity_interpolates_and_extrapolates():
    rated = {47.0: 24000.0, 17.0: 17000.0, 5.0: 14000.0}
    assert rc.rated_capacity(rated, [47, 17, 5]).tolist() == [24000.0, 17000.0, 14000.0]
    assert rc.rated_capacity(rated, 32.0) == pytest.approx(20500.0)
    assert rc.rated_capacity(rated, 0.0) == pytest.approx(14000.0 - 5 * 250.0)  # slope of the 5-17 segment
    assert rc.rated_capacity(rated, 57.0) == pytest.approx(24000.0 + 10 * (7000 / 30))


# ----------------------------------------------------------------------------------------- filter pieces
def test_gaps_split_segments_and_unknown_is_not_idle(tmp_path_factory):
    _, res, x = scenario(tmp_path_factory, 4, seed=4)
    prep = rc._prepare(x)
    assert prep.first.sum() == 1 and rc._idle_stretches(x) > 0
    cut = rc.slice_inputs(x, 0, len(x))
    cut.run[400:430] = np.nan  # a 2.5 hour gap in the equipment record
    cut.y[400:430] = np.nan  # (slice_inputs copies, so ``x`` is untouched)
    segs = rc._segments(cut)
    assert len(segs) == 2 and segs[0][1] == 400 and segs[1][0] == 430
    ll = rc.kalman_loglik(truth_params(synth.House()), "2R2C_wind", cut)
    assert math.isfinite(ll) and ll > rc.BAD_LOGLIK
    # treating the gap as idle would be wrong: the unknown steps carry no run information at all
    assert np.isnan(cut.run[400:430]).all()


def test_build_inputs_alignment_and_modes(tmp_path_factory):
    house, res, x = scenario(tmp_path_factory, 3, seed=5)
    assert len(x.index) == len(x.to) == len(x.run) == x.sun.shape[0] and x.sun.shape[1] == 5
    assert (x.index[1:] - x.index[:-1] == pd.Timedelta(minutes=5)).all()
    assert set(np.unique(x.period)) == {0, 1, 2, 3}
    # run fraction agrees with the truth minute by minute
    on = res.truth["on"].astype(float).resample("5min").mean().reindex(x.index)
    ok = np.isfinite(x.run) & on.notna().to_numpy()
    assert np.abs(x.run[ok] - on.to_numpy()[ok]).mean() < 0.05
    # midpoint of every step is a half degree
    assert all(abs(v * 2 - round(v * 2)) < 1e-9 and abs(v - round(v)) == 0.5 for _, v in x.steps)
    assert len(x.steps) > 20
    with pytest.raises(ValueError):
        rc.build_inputs(pd.DataFrame(), pd.DataFrame(), datetime(2027, 1, 1, tzinfo=timezone.utc), datetime(2027, 1, 2, tzinfo=timezone.utc), TZ, "auto")


def test_state_and_prediction_outputs(main):
    house, res, x, f = main
    pred = rc.predict_one_step(f, x)
    assert pred.shape == (len(x),)
    ok = np.isfinite(pred) & np.isfinite(x.y)
    assert ok.mean() > 0.95
    assert np.sqrt(np.mean((pred[ok] - x.y[ok]) ** 2)) < 0.45  # quantisation alone is 0.29
    ti, tm = rc.last_state(f, x)
    end = x.index[-1]
    assert abs(ti - res.truth.loc[end, "Ti"]) < 0.8 and abs(tm - res.truth.loc[end, "Tm"]) < 2.0


def test_holdout_metrics_and_grade_inputs(main):
    _, _, x, f = main
    split = int(len(x) * 0.8)
    r1, r24, rt = rc.holdout_metrics(f, x, split)
    assert 0.25 < r1 < 0.5 and 0.2 < r24 < 0.8
    assert rt["n_hours"] >= 24 and rt["cv_rmse"] < 60 and abs(rt["nmbe"]) < 15


# ----------------------------------------------------------------------------------------- engine analysis
def test_rc_refuses_short(conn):
    wx = synth.make_weather(5, START, seed=1)
    res = synth.simulate(synth.House(), wx, setpoints(5))
    synth.write_to_db(conn, res, wx)
    now = datetime(2027, 1, 9, 12, tzinfo=timezone.utc)
    out = engine.run_nightly(conn, now)
    for kind in ("rc_heat", "rc_cool"):
        assert kind in engine.ANALYSES
        r = out[kind]
        assert not r.ok and r.grade == "insufficient" and "not enough" in r.refusal
    assert engine.latest(conn, "rc_heat").refusal == out["rc_heat"].refusal


def test_rc_analysis_result_shape(cold, monkeypatch):
    house, x, _ = cold
    rated = {"rated_btuh_47": str(house.q_hp(47)), "rated_btuh_17": str(house.q_hp(17)), "rated_btuh_5": str(house.q_hp(5))}
    monkeypatch.setattr(rc, "MIN_IDLE_STRETCHES", 1000)  # more long idle spells than 12 cold days can hold
    refused = rc._analyse("rc_heat", x, rated, 12)
    assert not refused.ok and "2 hours" in refused.refusal and refused.grade == "insufficient"
    monkeypatch.setattr(rc, "MIN_IDLE_STRETCHES", 1)
    r = rc._analyse("rc_heat", x, rated, 12, n_starts=1)
    assert r.ok and r.kind == "rc_heat" and r.grade in {"A", "B", "C", "insufficient"}
    for key in ("tau_h", "k_ua", "k_inf", "r_m", "a_s", "g_night", "q0", "q1", "c_off", "ca_btu_per_f", "q_hp_btuh_17"):
        assert key in r.values
    assert abs(r.values["ua_btuh_per_f"] - house.ua) / house.ua < 0.25
    assert {"bic", "holdout_rmse_1step", "holdout_rmse_24h", "structure"} <= set(r.metrics)
    assert r.intervals["tau_h"][0] < r.values["tau_h"] < r.intervals["tau_h"][1]
    assert "estimated" in r.details["absolute"] and r.details["structure"] in rc.STRUCTURES
    # round-trips through the strict-JSON store
    assert engine.AnalysisResult.from_json(r.to_json()).values["tau_h"] == pytest.approx(r.values["tau_h"])


def test_rc_analysis_without_ratings_gives_normalised_values_and_the_reason(main):
    house, _, x, f = main
    out, why = rc.anchor(f, x, rc.rated_from_settings({}))
    assert out is None and "rated" in why and "normalised" in why
    assert rc.rated_from_settings({"rated_btuh_47": "24000", "rated_btuh_17": "", "rated_btuh_5": "abc"}) == {47.0: 24000.0}


# ----------------------------------------------------------------------------------------- honest intervals (final review I1, I7)
def test_intervals_cover_the_truth(main):
    """The rounded, held readings bias the parameter scale by a few percent (the Hessian alone gave sds of 0.4-2%
    and 90% intervals that missed the truth for q0 and k_inf in almost every synthetic run). With the
    quantisation-sensitivity term every scale parameter's 90% interval covers the synthetic house."""
    house, _, _, f = main
    th = truth_params(house)
    assert f.model_form == "quantisation" and f.quant_shift is not None
    for name in ("k_ua", "k_inf", "q0", "q1", "a_s"):
        truth, sd = th[rc.P[name]], f.sd(name)
        assert abs(f.params[name] - truth) <= rc.CI_LEVEL * sd, (name, f.params[name], truth, sd)
    # the term is a common scale direction: k_ua and q0 move together
    corr = f.cov[rc.P["k_ua"], rc.P["q0"]] / (f.sd("k_ua") * f.sd("q0"))
    assert corr > 0.5


def test_hold_points_counts_repeated_readings():
    prep = rc._Prep(
        gidx=np.arange(8), first=np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=bool), last=np.zeros(8, dtype=bool),
        to=np.zeros(8), wind=np.zeros(8), sun=np.zeros((8, 5)), run=np.zeros(8), period=np.zeros(8, dtype=int),
        y=np.array([70, 70, 70, 71, 71, np.nan, 71, 71], dtype=float), ys=np.full(8, np.nan), y_init=np.zeros(8), n_obs=7,
    )
    # runs: [70 70 70] [71] | new segment [71] gap [71 71] -> 7 readings in 4 runs
    assert rc._hold_points(prep) == pytest.approx(7 / 4)


def test_failed_sensitivity_refit_inflates_instead(cold, monkeypatch):
    _, x, f = cold
    monkeypatch.setattr(rc, "_quantisation_shift", lambda *a, **k: None)
    g = rc.fit(x, "2R2C_wind", n_starts=1, start=f.theta())
    assert g.model_form == "fallback" and g.quant_shift is None
    hess = rc.fit(x, "2R2C_wind", n_starts=1, start=f.theta(), compute_cov=False)
    assert hess.converged and np.isfinite(g.sd("k_ua")) and g.sd("k_ua") > 0


def test_bootstrap_cov_fallback_runs(cold, monkeypatch):
    """A Hessian that is not positive definite falls back to the week-block bootstrap (BOOT_DRAWS refits)."""
    _, x, f = cold
    monkeypatch.setattr(rc, "_hessian", lambda fn, u, h: -np.eye(len(u)))
    monkeypatch.setattr(rc, "BOOT_DRAWS", 4)
    calls = []
    real = rc._bootstrap_cov

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(rc, "_bootstrap_cov", spy)
    g = rc.fit(x, "2R2C_wind", n_starts=1, start=f.theta())
    assert calls and g.cov_method == "bootstrap"
    assert np.isfinite(g.sd("k_ua")) and g.sd("k_ua") > 0 and g.model_form == "quantisation"
    assert np.allclose(g.cov[np.isfinite(g.cov)], g.cov.T[np.isfinite(g.cov.T)])


def test_bootstrap_cov_needs_two_weeks(main):
    _, _, x, f = main
    short = rc.slice_inputs(x, 0, 5 * 288)
    sp = rc._space("heat")
    cov, method = rc._bootstrap_cov(short, "2R2C_wind", f.theta(), sp, rc._free_mask("2R2C_wind"), rc._prepare(short), n_boot=3)
    assert method == "none" and np.isnan(cov).all()


def test_fit_from_result_uses_the_stored_covariance():
    th = truth_params(synth.House())
    cov = np.zeros((len(rc.PARAM_NAMES),) * 2)
    i, j = rc.P["k_ua"], rc.P["q0"]
    cov[i, i], cov[j, j], cov[i, j], cov[j, i] = 1e-6, 4e-2, 1.6e-4, 1.6e-4
    values = {n: float(th[rc.P[n]]) for n in rc.PARAM_NAMES if n != "log_qproc"}
    result = engine.AnalysisResult(kind="rc_heat", ok=True, n=14, grade="B", values=values,
                                   intervals={"k_ua": (values["k_ua"] - 0.1, values["k_ua"] + 0.1)},
                                   details={"structure": "2R2C_wind", "param_cov": cov.tolist()})
    stored = engine.AnalysisResult.from_json(result.to_json())
    f = rc.fit_from_result(stored)
    assert np.allclose(f.cov, cov)
    # without param_cov (results stored before it was kept): the diagonal from the intervals
    legacy = dataclasses.replace(stored, details={"structure": "2R2C_wind"})
    g = rc.fit_from_result(legacy)
    assert g.cov[i, i] == pytest.approx((0.2 / (2 * rc.CI_LEVEL)) ** 2) and g.cov[i, j] == 0.0
    # a malformed matrix is ignored rather than trusted
    bad = dataclasses.replace(stored, details={"structure": "2R2C_wind", "param_cov": [[1.0, 2.0]]})
    assert rc.fit_from_result(bad).cov[i, j] == 0.0


def test_rc_analysis_from_the_database(tmp_path, monkeypatch):
    """The engine entry (rc_analysis: window clamp, gaps, weather +-2 h, known_until) on a 12-day history in a
    database, to an ok result whose stored covariance rebuilds the fit (one structure, one start, for speed)."""
    days = 12
    wx = synth.make_weather(days, START, seed=1)
    res = synth.simulate(synth.House(), wx, setpoints(days))
    conn = db.connect(tmp_path / "rc.sqlite3")
    synth.write_to_db(conn, res, wx)
    real = rc.select_structure
    monkeypatch.setattr(rc, "select_structure", lambda x, n_starts=8, seed=0, structures=None: real(x, n_starts=1, structures=("2R2C_wind",)))
    now = pd.Timestamp(wx.index[-1])
    first = pd.Timestamp(int(conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]), unit="s", tz="UTC")
    tz = engine._tz(engine._settings(conn))
    engine._refresh_derived(conn, now, tz, True, first)
    inp = engine._make_input(conn, max(now - pd.Timedelta(days=30), first), now, first, engine._settings(conn))
    r = engine.ANALYSES["rc_heat"](inp)
    assert r.ok, r.refusal
    assert r.details["structure"] == "2R2C_wind" and r.details["model_form"] == "quantisation"
    cov = np.array(r.details["param_cov"])
    assert cov.shape == (len(rc.PARAM_NAMES),) * 2 and np.allclose(cov, cov.T)
    k = rc.P["k_ua"]
    lo, hi = r.intervals["k_ua"]
    assert (hi - lo) / 2 == pytest.approx(rc.CI_LEVEL * np.sqrt(cov[k, k]))
    rebuilt = rc.fit_from_result(engine.AnalysisResult.from_json(r.to_json()))
    assert np.allclose(rebuilt.cov, cov) and rebuilt.params["k_ua"] == pytest.approx(r.values["k_ua"])
    assert abs(r.values["tau_h"] - TRUE_TAU) / TRUE_TAU < 0.25


def test_rated_capacity_enforces_monotone_curve():
    # MRCOOL-like: 26k @ 47 F, 20.8k @ 17 F, 21.6k @ 5 F -> clamped to 20.8k @ 5 F
    rated = {47.0: 26000.0, 17.0: 20800.0, 5.0: 21600.0}
    vals = rc.rated_capacity(rated, [47.0, 17.0, 5.0])
    assert vals[0] == pytest.approx(26000.0)
    assert vals[1] == pytest.approx(20800.0)
    assert vals[2] == pytest.approx(20800.0)


def test_tau_uses_slow_eigenvalue_for_2r2c():
    th = rc.default_params("heat")
    th[rc.P["k_ua"]] = 0.08
    th[rc.P["k_m"]] = 0.5
    th[rc.P["r_m"]] = 10.0
    tau_eig = rc._tau(th, "2R2C")
    tau_approx = (1.0 + 10.0) / 0.08
    assert tau_eig > tau_approx  # slow eigenvalue accounts for finite coupling k_m
    assert math.isfinite(tau_eig)


def test_build_inputs_breaks_on_aux_power(tmp_path_factory):
    house, res, x = scenario(tmp_path_factory, 2, seed=7)
    samples = res.samples.copy()
    aux = samples["aux_power"].astype("object")
    aux.iloc[10:20] = True
    samples["aux_power"] = aux
    w5 = res.truth.index
    assert np.isfinite(x.run).any()
    # Rebuild with aux_power set and confirm aux intervals become NaN
    start = pd.Timestamp(samples.index[0])
    end = pd.Timestamp(samples.index[-1])
    wx = synth.make_weather(2, START, seed=7)
    w_5m = pd.DataFrame({
        "temp": 40.0, "wind": 5.0, "ghi": 0.0, "wall_n": 0.0, "wall_e": 0.0, "wall_s": 0.0, "wall_w": 0.0,
    }, index=pd.date_range(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), freq="5min", tz="UTC"))
    x_aux = rc.build_inputs(samples, w_5m, start, end, TZ, "heat")
    assert np.isnan(x_aux.run).sum() > np.isnan(x.run).sum()


def test_p11_quant_step_detection_segment_start_mask_and_short_break_tm(tmp_path_factory):
    # 1. P-16 alias intact + auto-detection of 1.0 F, 0.1 F, and 0.18 F (0.1 C) sensors
    assert rc.CI_LEVEL == rc.CI_Z
    assert rc._detect_quant_step(np.array([67.0, 67.0, 68.0, 69.0, 68.0])) == pytest.approx(1.0)
    assert rc._detect_quant_step(np.array([67.1, 67.2, 67.3, 67.5, 67.4])) == pytest.approx(0.1)
    c_temps = np.array([19.5, 19.6, 19.7, 19.8, 19.9, 20.0]) * 1.8 + 32.0
    assert rc._detect_quant_step(c_temps) == pytest.approx(0.18)

    # 2. Sub-0.5 F sensors set meas_var = delta_t^2 / 12 + 0.05^2 and suppress STEP_VAR=0.02 midpoint steps
    house, res, x = scenario(tmp_path_factory, 2, seed=9)
    fine_samples = res.samples.copy()
    fine_samples["indoor_temp"] = np.round(res.truth["Ti"].reindex(fine_samples.index, method="nearest").to_numpy(), 1)
    start, end = pd.Timestamp(fine_samples.index[0]), pd.Timestamp(fine_samples.index[-1])
    w_5m = pd.DataFrame(
        {"temp": 35.0, "wind": 4.0, "ghi": 0.0, "wall_n": 0.0, "wall_e": 0.0, "wall_s": 0.0, "wall_w": 0.0},
        index=pd.date_range(start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), freq="5min", tz="UTC"),
    )
    x_fine = rc.build_inputs(fine_samples, w_5m, start, end, TZ, "heat")
    assert x_fine.delta_t == pytest.approx(0.1)
    assert x_fine.steps == []
    prep_fine = rc._prepare(x_fine)
    assert prep_fine.meas_var == pytest.approx((0.1 ** 2) / 12.0 + 0.05 ** 2)
    # Segment-start initial observations are masked in prep.mask so they are not double-counted in log-likelihood
    assert not prep_fine.mask[:, prep_fine.first].any()

    # 3. Short break (<= 3 h) propagates deep thermal mass Tm instead of resetting Tm = Ti, while long break (> 3 h) resets
    th = truth_params(house)
    short_x = rc.slice_inputs(x, 0, 200)
    short_x.y[:] = 68.0
    short_x.y[105:] = 62.0   # abrupt air drop across a 30-min (6-step) break
    short_x.run[99:105] = np.nan
    prep_s = rc._prepare(short_x)
    kf_s = rc._kalman(th, "2R2C_wind", prep_s)
    ends_s = np.nonzero(prep_s.last)[0][:-1]
    assert len(ends_s) == 1 and kf_s.transition[1, 1, ends_s[0]] > 0.5  # deep mass state propagated

    long_x = rc.slice_inputs(x, 0, 200)
    long_x.run[80:130] = np.nan  # 250-min (> 3 h) break -> full reset
    prep_l = rc._prepare(long_x)
    kf_l = rc._kalman(th, "2R2C_wind", prep_l)
    ends_l = np.nonzero(prep_l.last)[0][:-1]
    assert len(ends_l) == 1 and kf_l.transition[1, 1, ends_l[0]] == 0.0
