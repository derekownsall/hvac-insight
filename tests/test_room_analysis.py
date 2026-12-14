"""Thermometers in the heat-loss figures, the room ranking and the setting suggestions."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from hvac import config, db
from hvac.analysis import changepoint, house_temp
from hvac.analysis import rooms as room_report
from hvac.analysis.frames import load_days
from hvac.sources import rooms

NOW = datetime(2027, 1, 20, 12, 0, tzinfo=timezone.utc)
T = int(NOW.timestamp())


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    c = db.connect(tmp_path / "hvac.sqlite3")
    config.set_setting(c, "tz", "UTC")
    yield c
    c.close()


def add_day(conn, date, indoor, out):
    with conn:
        conn.execute("INSERT INTO day(date, data_json, coverage_pct) VALUES (?,?,100)",
                     (date, json.dumps({"indoor_mean": indoor, "out_mean": out, "season": "heating"})))


def fill(conn, sensor_id, day, temp, hours=24):
    start = int(datetime.fromisoformat(day + "T00:00:00+00:00").timestamp())
    for h in range(hours):
        rooms.record(conn, sensor_id, start + h * 3600, temp, None)


def days(conn):
    return load_days(conn, datetime(2027, 1, 1, tzinfo=timezone.utc), NOW)


def test_without_thermometers_the_days_are_untouched(conn):
    add_day(conn, "2027-01-04", 68, 30)
    assert "out_eff" not in days(conn).columns


def test_a_warmer_house_counts_as_a_colder_day(conn):
    rooms.add(conn, "Den", "inside", "push")
    for date, den in (("2027-01-04", 66), ("2027-01-05", 70)):
        add_day(conn, date, 68, 30)
        fill(conn, "den", date, den)
    got = days(conn)
    assert list(got["house_mean"]) == [67, 69]
    assert list(got["out_eff"]) == [31, 29]          # around the house's usual 68
    assert list(got["out_mean"]) == [30, 30]         # what is shown stays the real outdoor temperature


def test_a_day_the_thermometer_was_off_uses_its_usual_difference(conn):
    rooms.add(conn, "Den", "inside", "push")
    for date in ("2027-01-04", "2027-01-05"):
        add_day(conn, date, 68, 30)
    fill(conn, "den", "2027-01-05", 62)
    got = days(conn)
    assert list(got["house_mean"]) == [65, 65] and list(got["out_eff"]) == [30, 30]


def test_an_outdoor_thermometer_adds_only_its_day_to_day_difference(conn):
    rooms.add(conn, "Porch", "outside", "push")
    for date, porch in (("2027-01-04", 33), ("2027-01-05", 33), ("2027-01-06", 37)):
        add_day(conn, date, 68, 30)
        fill(conn, "porch", date, porch)
    assert list(days(conn)["out_eff"]) == [30, 30, 34]


def test_the_fit_uses_the_adjusted_temperature():
    frame = pd.DataFrame({"out_mean": [30.0, 40.0], "out_eff": [28.0, None]})
    assert list(changepoint._out(frame)) == [28.0, 40.0]


def test_an_older_thermometer_table_gets_the_new_columns(tmp_path):
    path = tmp_path / "old.sqlite3"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE room_sensor (id TEXT PRIMARY KEY, name TEXT NOT NULL, place TEXT NOT NULL, "
                "source TEXT NOT NULL, entity TEXT, humidity_entity TEXT)")
    raw.execute("INSERT INTO room_sensor VALUES ('den','Den','inside','push','','')")
    raw.commit()
    raw.close()
    c = db.connect(path)
    [s] = rooms.sensors(c)
    assert (s["zone"], s["target_heat"], s["target_cool"]) == ("", 68.0, 76.0)
    c.close()


def test_zone_and_comfort_temperatures_can_be_changed_and_are_checked(conn):
    rooms.add(conn, "Den", "inside", "push")
    rooms.update(conn, "den", "Upstairs", 66, 74)
    assert (rooms.get(conn, "den")["zone"], rooms.get(conn, "den")["target_heat"]) == ("Upstairs", 66.0)
    for bad in ((40, 76), (68, 95), ("warm", 76)):
        with pytest.raises(ValueError):
            rooms.update(conn, "den", "", *bad)


def two_rooms(conn):
    """A week of a heating house: the den is 2 °F colder and cools twice as fast as the office when the heat is off."""
    rooms.add(conn, "Den", "inside", "push")
    rooms.add(conn, "Office", "inside", "push")
    rooms.update(conn, "office", "Upstairs", 68, 76)
    start = T - 7 * 86400
    with conn:
        for h in range(7 * 24 + 1):
            ts = start + h * 3600
            for minute in range(0, 60, 5):
                conn.execute("INSERT INTO sample(ts, indoor_temp, mode, heat_sp, equipment_status) VALUES (?,?,?,?,?)",
                             (ts + minute * 60, 68.0, 1, 68.0, 0))
            conn.execute("INSERT INTO weather(ts, resolution, source, fetched_at, temp) VALUES (?,?,?,?,?)", (ts, "1h", "obs", T, 30.0))
    for h in range(7 * 24):
        step = h % 4                                     # cools for four hours, then warmed again
        rooms.record(conn, "den", start + h * 3600, 66.0 - 1.0 * step, None)
        rooms.record(conn, "office", start + h * 3600, 68.0 - 0.5 * step, None)


def test_rooms_are_ranked_by_how_well_they_hold_heat(conn):
    two_rooms(conn)
    got = room_report.report(conn, T)
    by = {r["name"]: r for r in got["rooms"]}
    assert by["Den"]["difference"] == pytest.approx(-3.5, abs=0.1)
    assert by["Den"]["loss_per_hour"] > 1.5 * by["Office"]["loss_per_hour"]
    assert "Loses heat fastest" in by["Den"]["notes"] and "Coldest" in by["Den"]["notes"]
    assert got["rooms"].index(by["Office"]) < got["rooms"].index(by["Den"])


def test_each_zone_gets_a_suggestion(conn):
    two_rooms(conn)
    got = room_report.report(conn, T)
    assert got["season"] == "heating"
    main, up = got["zones"]
    # main zone: the thermostat's room (68) and the den (3.5 colder) average 1.75 below the thermostat
    assert main["zone"] == "" and main["set_to"] == 70
    assert "70 °F" in main["advice"]
    assert up["zone"] == "Upstairs" and up["change"] == 1 and "own thermostat" in up["advice"]


def test_a_new_thermometer_is_not_judged_yet(conn):
    rooms.add(conn, "Den", "inside", "push")
    rooms.record(conn, "den", T - 600, 66.0, None)
    got = room_report.report(conn, T)
    assert got["rooms"] == [] and got["waiting"] == ["Den"] and got["zones"] == []


def test_house_temp_ignores_days_with_only_a_few_hours(conn):
    rooms.add(conn, "Den", "inside", "push")
    add_day(conn, "2027-01-04", 68, 30)
    fill(conn, "den", "2027-01-04", 50, hours=3)
    assert "out_eff" not in house_temp.apply(conn, pd.DataFrame({"out_mean": [30.0]},
                                             index=pd.DatetimeIndex(["2027-01-04"])), "UTC").columns


def test_whole_degree_readings_still_show_heat_loss():
    index = pd.date_range("2027-01-10T20:00Z", periods=48, freq="1h")
    temp = pd.Series([68.0 - (i % 12) // 4 for i in range(48)], index=index)   # one whole degree every four hours
    run, out = pd.Series(0.0, index=index), pd.Series(30.0, index=index)
    assert room_report._loss_rate(temp, run, out, "UTC") > 0
