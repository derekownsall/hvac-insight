"""What the certified ratings suggest the heat pump should draw, next to what the monitor measured."""
from datetime import datetime, timezone

import pandas as pd
import pytest

import synth_power as sp
from hvac import config, db
from hvac.analysis import expected
from hvac.weather.store import upsert_weather
from test_web_core import FakeCollector, make_client

T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
START = int(T0.timestamp())
NOW = datetime.fromtimestamp(START + 86400, timezone.utc)
RATINGS = {"rated_btuh_47": "36000", "rated_btuh_17": "25000", "rated_btuh_5": "27000", "hspf2": "9.25", "cop_5f": "2.0"}


def rate(conn, **over):
    for key, value in {**RATINGS, **over}.items():
        config.set_setting(conn, key, value)


def weather(conn, temp=17.0, hours=24):
    index = pd.date_range(T0, periods=hours + 1, freq="1h", name="ts")
    upsert_weather(conn, pd.DataFrame({"temp": temp}, index=index), "1h", "obs")


def run_hours(conn, watts, first=0, hours=4, minutes=60, aux=0, mode="heat", circuit="heat_pump"):
    """``hours`` hours from hour ``first``, each running ``minutes`` minutes at ``watts``."""
    readings = []
    for h in range(first, first + hours):
        a = START + h * 3600
        readings += [(a + 60 * m, float(watts)) for m in range(minutes)]
        if circuit == "heat_pump":
            conn.execute("INSERT INTO cycle(start_ts, end_ts, mode, aux) VALUES (?,?,?,?)", (a, a + minutes * 60, mode, aux))
    sp.insert(conn, circuit, readings)
    conn.commit()


# ---------------------------------------------------------------- the estimate itself
def test_variable_speed_points_follow_the_ratings():
    pts = expected.draw_points(36000, 25000, 27000, 9.25, 2.0, "variable")
    # qm17 = 25/36 = 0.694: between the table's 0.62 and 0.78 columns at HSPF2 9.25
    cop47 = 3.627 + (25 / 36 - 0.62) / (0.78 - 0.62) * (3.305 - 3.627)
    low, full, high = pts[47]
    assert full == pytest.approx(36000 / (cop47 * 3.412142), rel=1e-4)
    assert low == pytest.approx(full * (0.272 / 0.908) * (0.730 / 0.939)) and high == pytest.approx(full / (0.908 * 0.939))
    assert pts[17][1] == pytest.approx(25000 / (cop47 / 1.351 * 3.412142), rel=1e-4)
    assert pts[5][1] == pytest.approx(27000 / (2.0 * 3.412142), rel=1e-4)   # the certified COP at 5 F is used as is


def test_between_and_beyond_the_rated_temperatures():
    pts = {47: (100.0, 300.0, 400.0), 17: (100.0, 270.0, 300.0), 5: (100.0, 240.0, 250.0)}
    assert expected.at(pts, 32)[1] == pytest.approx(285)
    assert expected.at(pts, 11)[1] == pytest.approx(255)
    assert expected.at(pts, 62)[1] == pytest.approx(315)     # beyond 47 F along the 17-47 line
    assert expected.at(pts, -7)[1] == pytest.approx(210)     # below 5 F along the 5-17 line


def test_staging_and_missing_optional_ratings():
    one = expected.draw_points(36000, 25000, None, 8.0, None, "single")
    assert all(low == full == high for low, full, high in one.values())
    two = expected.draw_points(36000, 25000, None, 8.0, None, "two")
    assert two[47][0] == pytest.approx(two[47][1] * 0.712 * 0.850) and two[47][2] == two[47][1]
    assert one[5][1] == pytest.approx(one[17][1] + (one[17][1] - one[47][1]) * 12 / 30)
    assert expected.draw_points(36000, 25000, None, 9.25, None, "variable")[5][1] > 0
    assert expected.compressor("Continuously variable") == "variable" and expected.compressor("") == "variable"
    assert expected.compressor("Single-stage") == "single" and expected.compressor("Two stage") == "two"


# ---------------------------------------------------------------- next to the monitor
def test_no_ratings_gives_a_reason_and_no_figures(conn):
    run_hours(conn, 2000)
    out = expected.build(conn, NOW)
    assert out["ok"] is False and "HSPF2" in out["message"] and "rows" not in out


def test_no_monitor_on_the_heat_pump_gives_a_reason(conn):
    rate(conn)
    sp.insert(conn, "whole_home", [(START, 3000.0)])
    out = expected.build(conn, NOW)
    assert out["ok"] is False and "heat pump's own circuit" in out["message"] and "rows" not in out


def test_measured_beside_the_estimate(conn):
    rate(conn)
    weather(conn)
    run_hours(conn, 2000, first=0, hours=4)                 # non-stop
    run_hours(conn, 1000, first=4, hours=4, minutes=20)     # gentle, cycling
    run_hours(conn, 9000, first=8, hours=4, aux=1)          # backup heat: left out
    run_hours(conn, 9000, first=12, hours=4, mode="cool")   # cooling: left out
    out = expected.build(conn, NOW)
    assert out["ok"] and out["estimate"] is True and out["includes_fan"] is False
    (row,) = out["rows"]
    assert row["from_f"] == 15 and row["hours"] == 8 and row["hard_hours"] == 4
    assert row["hard_watts"] == pytest.approx(2000) and row["watts"] == pytest.approx((4 * 60 * 2000 + 4 * 20 * 1000) / 320)
    low, full, high = expected.at(expected.draw_points(36000, 25000, 27000, 9.25, 2.0, "variable"), 17.0)
    assert (row["low"], row["full"], row["high"]) == pytest.approx((low, full, high), rel=1e-3)
    assert row["above"] is False and out["above"] is False
    assert out["now"]["temp"] == 17 and out["now"]["high"] == pytest.approx(high, rel=1e-3)


def test_well_above_full_output_is_pointed_out(conn):
    rate(conn)
    weather(conn)
    run_hours(conn, 6000)
    run_hours(conn, 500, circuit="air_handler")
    out = expected.build(conn, NOW)
    assert out["includes_fan"] is True
    assert out["rows"][0]["hard_watts"] == pytest.approx(6500) and out["rows"][0]["above"] and out["above"]


def test_two_outdoor_units_double_the_estimate(conn):
    rate(conn)
    weather(conn)
    run_hours(conn, 2000)
    one = expected.build(conn, NOW)["rows"][0]["full"]
    config.set_setting(conn, "units", "2")
    assert expected.build(conn, NOW)["rows"][0]["full"] == pytest.approx(2 * one)


def test_with_no_heating_measured_yet_the_rated_temperatures_are_listed(conn):
    rate(conn)
    sp.insert(conn, "heat_pump", [(START, 10.0)])
    out = expected.build(conn, NOW)
    assert out["ok"] and out["measured"] is False
    assert [r["at_f"] for r in out["rows"]] == [47, 17, 5] and all(r["watts"] is None for r in out["rows"])


def test_the_page_and_api_show_it_as_an_estimate(tmp_path):
    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    rate(conn)
    weather(conn)
    run_hours(conn, 2000)
    conn.close()
    c = make_client(path, FakeCollector(), now=NOW)
    j = c.get("/api/power").json()["expected"]
    assert j["ok"] and j["rows"][0]["hard_watts"] == pytest.approx(2000)
    page = c.get("/power").text
    assert 'id="pw-expected"' in page and "estimate from the certified ratings" in page.lower()
    script = c.get("/static/power.js").text
    assert "expected(j)" in script and "Estimate" in script
