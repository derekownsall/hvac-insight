import json
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from hvac.analysis.stats import (
    AnalysisResult,
    block_bootstrap,
    bocpd,
    bootstrap_interval,
    changepoints,
    cusum,
    cv_rmse,
    fractional_savings_uncertainty,
    grade,
    interval,
    lag1_autocorr,
    n_blocks,
    nmbe,
    ols_hac,
)


def _shift_series(seed=3):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, 50), rng.normal(1.5, 1, 50)])


def test_cvrmse_nmbe_known():
    y = [10, 12, 14, 16]
    yhat = [11, 11, 15, 15]
    assert cv_rmse(y, yhat, 1) == pytest.approx(100 * math.sqrt(4 / 3) / 13)
    assert cv_rmse(y, yhat, 1) == pytest.approx(8.883, abs=1e-3)
    assert nmbe(y, yhat, 1) == pytest.approx(0.0, abs=1e-12)


def test_nmbe_sign_and_degenerate():
    assert nmbe([10, 10, 10, 10], [9, 9, 9, 9], 1) == pytest.approx(100 * 4 / (3 * 10))
    assert math.isnan(cv_rmse([1, 2], [1, 2], 2))  # n - p == 0
    assert math.isnan(cv_rmse([-1, 1], [0, 0], 1))  # zero mean


def test_grade_thresholds():
    assert grade(14, 4, "daily") == "A"
    assert grade(20, 4, "daily") == "B"
    assert grade(30, 4, "daily") == "C"
    assert grade(40, 4, "daily") == "insufficient"
    assert grade(35, 9, "hourly") == "B"
    assert grade(14, -6, "daily") == "B"  # |NMBE| is used
    assert grade(float("nan"), 0, "daily") == "insufficient"
    with pytest.raises(ValueError):
        grade(10, 1, "weekly")


def test_hac_wider_than_ols_with_autocorrelation():
    rng = np.random.default_rng(1)
    n = 400
    x = np.zeros(n)
    e = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.normal()
        e[t] = 0.8 * e[t - 1] + rng.normal()
    y = 1.0 + 2.0 * x + e
    X = pd.DataFrame({"const": 1.0, "x": x})
    hac = ols_hac(y, X)
    ols = sm.OLS(y, X).fit()
    assert hac.bse["x"] > ols.bse["x"]
    assert hac.params["x"] == pytest.approx(ols.params["x"])


def test_block_bootstrap_interval_covers_mean():
    rng = np.random.default_rng(5)
    idx = pd.date_range("2025-01-01", periods=140, freq="D", tz="UTC")
    df = pd.DataFrame({"v": rng.normal(10, 2, 140)}, index=idx)
    samples = block_bootstrap(df, lambda d: float(d["v"].mean()), block="7D", n=300, seed=0)
    assert samples.shape == (300,)
    lo, hi = interval(samples, 0.90)
    assert lo < df["v"].mean() < hi
    assert lo < 10 < hi
    again = block_bootstrap(df, lambda d: float(d["v"].mean()), block="7D", n=300, seed=0)
    assert np.array_equal(samples, again)


def test_block_bootstrap_dict_stat_and_empty():
    idx = pd.date_range("2025-01-01", periods=28, freq="D", tz="UTC")
    df = pd.DataFrame({"a": np.arange(28.0)}, index=idx)
    out = block_bootstrap(df, lambda d: {"m": d["a"].mean(), "s": d["a"].sum()}, n=20)
    assert set(out) == {"m", "s"} and out["m"].shape == (20,)
    with pytest.raises(ValueError):
        block_bootstrap(df.iloc[0:0], lambda d: 0.0)


def test_interval_ignores_nan_and_rejects_empty():
    lo, hi = interval(np.array([1.0, 2.0, 3.0, np.nan, 4.0, 5.0]), 0.8)
    assert 1.0 <= lo < hi <= 5.0
    with pytest.raises(ValueError):
        interval(np.array([np.nan]))


def test_fsu_formula():
    cv, n, m, rho, F = 10.0, 60, 60, 0.0, 0.2
    t = sps.t.ppf(0.95, n - 2)
    expected = t * 1.26 * (cv / 100) * math.sqrt((n / n) * (1 + 2 / n) * (1 / m)) / F
    assert fractional_savings_uncertainty(cv, n, m, rho, F) == pytest.approx(expected)
    # autocorrelation inflates the uncertainty
    assert fractional_savings_uncertainty(cv, n, m, 0.5, F) > expected
    # degenerate inputs give NaN, not an exception
    assert math.isnan(fractional_savings_uncertainty(cv, n, m, rho, 0.0))
    assert math.isnan(fractional_savings_uncertainty(cv, 3, m, 0.9, F))


def test_lag1_autocorr():
    rng = np.random.default_rng(2)
    e = np.zeros(2000)
    for t in range(1, 2000):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    assert lag1_autocorr(e) == pytest.approx(0.7, abs=0.06)
    assert lag1_autocorr([1.0, 1.0, 1.0]) == 0.0
    assert lag1_autocorr([1.0]) == 0.0


def test_cusum_detects_shift():
    z = _shift_series()
    alarms = cusum(z)
    assert alarms and 50 <= alarms[0] <= 65
    assert cusum(np.zeros(100)) == []


def test_cusum_detects_downward_shift():
    alarms = cusum(-_shift_series())
    assert alarms and 50 <= alarms[0] <= 65


def test_bocpd_detects_shift():
    x = _shift_series()
    p = bocpd(x)
    assert p.shape == x.shape
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1
    cps = changepoints(x)
    assert any(abs(c - 50) <= 5 for c in cps)
    assert not any(c < 40 for c in cps)


def test_bocpd_short_and_flat():
    assert bocpd(np.array([1.0])).shape == (1,)
    assert changepoints(np.zeros(60) + np.random.default_rng(0).normal(0, 1e-12, 60)) == []  # flat: below the MAD floor
    with pytest.raises(ValueError):
        bocpd(np.array([1.0, np.nan, 2.0]))


def test_analysis_result_refuse_and_json_roundtrip():
    r = AnalysisResult.refuse("baseline", "only 4 usable days; need 20", n=4)
    assert not r.ok and r.grade == "insufficient" and r.n == 4
    assert AnalysisResult.from_json(r.to_json()) == r

    full = AnalysisResult(
        kind="baseline", ok=True, n=60, grade="B",
        values={"slope": 1.5, "missing": None},
        intervals={"slope": (1.2, 1.8)},
        metrics={"cv_rmse": 12.0},
        details={"note": "x", "list": [1, 2]},
    )
    back = AnalysisResult.from_json(full.to_json())
    assert back == full
    assert isinstance(back.intervals["slope"], tuple)


def test_analysis_result_json_never_contains_nan():
    r = AnalysisResult(kind="k", ok=True, values={"a": float("nan"), "b": float("inf")},
                       intervals={"a": (float("nan"), 1.0)}, metrics={"m": float("nan")},
                       details={"x": float("nan")})
    text = r.to_json()
    assert "NaN" not in text and "Infinity" not in text
    json.loads(text)  # strict-valid
    back = AnalysisResult.from_json(text)
    assert back.values == {"a": None, "b": None}
    assert "a" not in back.intervals  # an interval with a non-finite end is dropped
    assert "m" not in back.metrics
    assert back.details == {"x": None}


def test_analysis_result_defaults_not_shared():
    a = AnalysisResult(kind="a", ok=True)
    b = AnalysisResult(kind="b", ok=True)
    a.values["x"] = 1.0
    assert b.values == {}


# ---- task 11 rulings ---------------------------------------------------------------------
def test_cv_rmse_nan_when_mean_not_positive():
    assert math.isnan(cv_rmse([-4, -6, -5], [-5, -5, -5], 1))  # negative mean
    assert math.isnan(cv_rmse([0, 0, 0], [1, 1, 1], 1))
    assert grade(cv_rmse([-4, -6, -5], [-5, -5, -5], 1), 0.0, "daily") == "insufficient"


def test_changepoints_standardises_raw_scale_input():
    # BTU/h-sized values: the BOCPD prior assumes z-scale, so raw values must be standardised inside
    x = _shift_series() * 8000 + 30000
    cps = changepoints(x)
    assert any(abs(c - 50) <= 5 for c in cps)
    assert not any(c < 40 for c in cps)
    # the same series shifted/scaled gives the same answer
    assert changepoints(_shift_series() * 0.001 - 7) == changepoints(_shift_series())


def test_changepoints_constant_and_non_finite():
    assert changepoints(np.full(80, 5.0)) == []
    assert changepoints(np.full(80, 123456.0) + np.random.default_rng(1).normal(0, 1e-12, 80)) == []
    with pytest.raises(ValueError):
        changepoints(np.array([1.0, np.nan, 2.0]))


def test_to_json_cleans_timestamps_sets_and_unknown_types():
    import datetime as dt

    r = AnalysisResult(
        kind="k", ok=True,
        values={"a": 1.0, "none": None},
        intervals={"a": (1.0, 2.0)},
        metrics={"m": 3.0},
        details={
            "ts": pd.Timestamp("2027-01-04 05:00", tz="UTC"),
            "dt": dt.datetime(2027, 1, 4, 5, 0),
            "date": dt.date(2027, 1, 4),
            "nat": pd.NaT,
            "set": {3, 1, 2},
            "tags": {"b", "a"},
            "nested": {"when": [pd.Timestamp("2027-02-01")], "n": np.int64(4), "flag": np.bool_(True)},
            "td": pd.Timedelta(hours=1),
            "obj": object,
            "none": None,
        },
    )
    d = json.loads(r.to_json())
    assert d["details"]["ts"].startswith("2027-01-04T05:00")
    assert d["details"]["dt"].startswith("2027-01-04T05:00")
    assert d["details"]["date"] == "2027-01-04"
    assert d["details"]["nat"] is None and d["details"]["none"] is None
    assert d["details"]["set"] == [1, 2, 3] and d["details"]["tags"] == ["a", "b"]
    assert d["details"]["nested"] == {"when": ["2027-02-01T00:00:00"], "n": 4, "flag": True}
    assert isinstance(d["details"]["td"], str) and isinstance(d["details"]["obj"], str)
    assert d["values"] == {"a": 1.0, "none": None}
    assert d["intervals"] == {"a": [1.0, 2.0]} and d["metrics"] == {"m": 3.0}


def test_to_json_cleans_numpy_in_intervals_and_metrics():
    r = AnalysisResult(kind="k", ok=True, intervals={"a": (np.float32(1.5), np.float64(2.5)), "b": (np.nan, 1.0)},
                       metrics={"m": np.float32(2.0), "bad": np.inf})
    d = json.loads(r.to_json())
    assert d["intervals"] == {"a": [1.5, 2.5]} and d["metrics"] == {"m": 2.0}


# ---- final review fixes (C: I2, M2, M3, M7) --------------------------------------------------------
def test_fsu_uses_effective_n_in_the_small_sample_term():
    """GL14: (1 + 2/n'), not (1 + 2/n), with n' = n (1 - rho) / (1 + rho)."""
    cv, n, m, rho, F = 10.0, 60, 30, 0.5, 0.2
    n_eff = n * (1 - rho) / (1 + rho)
    t = sps.t.ppf(0.95, n_eff - 2)
    expected = t * 1.26 * (cv / 100) * math.sqrt((n / n_eff) * (1 + 2 / n_eff) * (1 / m)) / F
    assert fractional_savings_uncertainty(cv, n, m, rho, F) == pytest.approx(expected)


def test_block_bootstrap_needs_four_blocks():
    idx = pd.date_range("2025-01-01", periods=21, freq="D", tz="UTC")  # three calendar weeks: 10 distinct resamples
    df = pd.DataFrame({"a": np.arange(21.0)}, index=idx)
    assert n_blocks(df, "7D") == 3
    out = block_bootstrap(df, lambda d: float(d["a"].mean()), n=50, min_blocks=4)
    assert np.isfinite(block_bootstrap(df, lambda d: float(d["a"].mean()), n=5)).all()  # opt-in only
    assert out.shape == (50,) and np.isnan(out).all()
    with pytest.raises(ValueError):
        interval(out)
    both = block_bootstrap(df, lambda d: {"m": d["a"].mean(), "s": d["a"].sum()}, n=5, min_blocks=4)
    assert set(both) == {"m", "s"} and np.isnan(both["s"]).all()
    assert n_blocks(df.iloc[0:0]) == 0


def test_bootstrap_interval_is_wider_than_the_plain_percentile_and_covers():
    """On AR(0.5) residuals and 8-9 weekly blocks the plain percentile interval of a mean covers well under 90%;
    the small-block correction brings it near nominal."""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2025-01-01", periods=60, freq="D", tz="UTC")
    plain = corrected = 0
    reps = 120
    for _ in range(reps):
        e = np.zeros(60)
        for t in range(1, 60):
            e[t] = 0.5 * e[t - 1] + rng.normal()
        df = pd.DataFrame({"v": e}, index=idx)
        draws = block_bootstrap(df, lambda d: float(d["v"].mean()), n=200, seed=int(rng.integers(1 << 30)))
        lo, hi = interval(draws, 0.90)
        plain += lo <= 0 <= hi
        clo, chi = bootstrap_interval(draws, float(e.mean()), n_blocks(df), 0.90)
        assert clo <= lo and chi >= hi
        corrected += clo <= 0 <= chi
    assert plain / reps < 0.85
    assert corrected / reps >= 0.85


# ---- physics review fixes (M11, C2, Low) -----------------------------------------------------------
def test_newey_west_lag_bandwidth():
    from hvac.analysis.stats import newey_west_lag

    assert newey_west_lag(26) == 2
    assert newey_west_lag(60) == 3
    assert newey_west_lag(100) == 4
    assert newey_west_lag(2) == 0


def test_bootstrap_interval_robust_mad_and_bounds():
    rng = np.random.default_rng(7)
    good = rng.normal(32.0, 2.0, 192)
    poisoned = np.concatenate([good, np.full(8, 1000.0)])  # 4% degenerate grid-edge draws
    lo, hi = bootstrap_interval(poisoned, 32.0, blocks=8, level=0.90, robust=True)
    lo_raw, hi_raw = bootstrap_interval(poisoned, 32.0, blocks=8, level=0.90, robust=False)
    assert (hi - lo) < 0.25 * (hi_raw - lo_raw)
    # BP bounds clipping
    blo, bhi = bootstrap_interval(np.linspace(55.0, 72.0, 100), 68.0, blocks=6, bounds=(40.0, 70.0))
    assert blo >= 40.0 and bhi <= 70.0


def test_lag1_autocorr_respects_calendar_gaps():
    dates = pd.DatetimeIndex(["2027-01-01", "2027-01-02", "2027-01-03", "2027-01-10", "2027-01-11", "2027-01-12"])
    # Consecutive pairs have +1 correlation; gap pair jumps across sign
    e = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    r_naive = lag1_autocorr(e)
    r_gap = lag1_autocorr(e, dates=dates)
    assert r_gap > r_naive
    with pytest.raises(ValueError):
        bootstrap_interval([1.0], 0.0, 8)


def test_ols_hac_t_intervals_are_wider():
    rng = np.random.default_rng(2)
    x = rng.normal(size=25)
    X = pd.DataFrame({"const": 1.0, "x": x})
    y = 1 + x + rng.normal(size=25)
    z_ci = np.asarray(ols_hac(y, X).conf_int(alpha=0.1))
    t_ci = np.asarray(ols_hac(y, X, use_t=True).conf_int(alpha=0.1))
    assert (t_ci[:, 1] - t_ci[:, 0] > z_ci[:, 1] - z_ci[:, 0]).all()


def test_p10_changepoints_standardise_input_false():
    # Pre-widened z-scores with amplitude 0.25 SD (tiny drift well below 1 effective SD) must NOT trigger when standardise_input=False
    z_small = np.concatenate([np.zeros(40), np.full(40, 0.25)]) + np.random.default_rng(9).normal(0, 0.05, 80)
    assert changepoints(z_small, threshold=0.8, standardise_input=True) != []
    assert changepoints(z_small, threshold=0.8, standardise_input=False) == []
