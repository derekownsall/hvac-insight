"""Summer: the month-by-month cooling figures, the sun's cost and the cooling bill."""
import pandas as pd
import pytest

from hvac import config, cost, db
from hvac.analysis import cooling, solar
from hvac.analysis.stats import AnalysisResult


def _days(rows):
    frame = pd.DataFrame(rows)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date")), name="date")
    return frame


def _day(date, run, out, season="cooling", excluded=None):
    return {"date": date, "season": season, "runtime_cool_min": run, "out_mean": out, "out_max": out + 10,
            "indoor_mean": 75.0, "setpoint_mean": 74.0, "indoor_rh_mean": 55.0, "excluded_reason": excluded}


def test_months_of_cooling_are_summed_and_set_against_degree_days():
    rows = [_day(f"2027-07-{d:02d}", 300.0, 75.0) for d in range(1, 11)]        # 100 degree-days
    rows += [_day("2027-07-20", 900.0, 90.0, excluded="coverage")]               # left out
    rows += [_day("2027-09-01", 0.0, 62.0), _day("2027-12-01", 0.0, 30.0, season="heating")]
    got = cooling.monthly(_days(rows))
    assert [m["month"] for m in got] == ["2027-07"]                              # no cooling ran in the others
    july = got[0]
    assert july["days"] == 10 and july["hours"] == 50.0 and july["min_per_degree_day"] == 30.0
    assert july["above_setting_f"] == 1.0 and july["hottest_f"] == 85.0 and july["hottest_day_hours"] == 5.0


def test_a_mild_month_has_no_figure_per_degree_day():
    got = cooling.monthly(_days([_day("2027-05-01", 30.0, 66.0)]))
    assert got[0]["min_per_degree_day"] is None and got[0]["hours"] == 0.5
    assert cooling.monthly(pd.DataFrame()) == []


def test_sun_adds_cooling_only_when_the_fit_says_so():
    fit = lambda coef: AnalysisResult(kind="cp_cool", ok=True, values={"sun_coef": coef})  # noqa: E731
    assert solar.sun_added_min(fit(8.0), 2.0) == 16.0
    assert solar.sun_added_min(fit(-8.0), 2.0) is None and solar.sun_added_min(None, 2.0) is None


def test_the_cooling_bill_needs_a_price_and_a_rating(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    assert "price per kWh" in cost.cooling_year(conn, pd.Timestamp("2027-07-01").date())["reason"]
    config.set_setting(conn, "electricity_price", "0.15")
    assert "typical year" in cost.cooling_year(conn, pd.Timestamp("2027-07-01").date())["reason"]
    conn.close()
