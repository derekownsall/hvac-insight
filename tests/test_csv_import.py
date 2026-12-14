"""CSV import: generic files and the ecobee monthly report."""
from datetime import datetime, timezone

import pytest

from hvac import cli, config, db
from hvac.collector import replay
from hvac.sources import base, csv_import
from hvac.sources.csv_import import CsvError

NOW = datetime(2027, 3, 1, tzinfo=timezone.utc).timestamp()


def utc(*a):
    return int(datetime(*a, tzinfo=timezone.utc).timestamp())


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture
def conn(data):
    c = db.connect()
    config.set_setting(c, "tz", "America/New_York")
    yield c
    c.close()


def load(conn, text, **kw):
    kw.setdefault("now", NOW)
    return csv_import.import_text(conn, text, **kw)


def samples(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM sample ORDER BY ts")]


def gaps(conn):
    return [(r["start_ts"], r["end_ts"]) for r in conn.execute("SELECT * FROM gap ORDER BY start_ts")]


GENERIC = """timestamp,indoor_temp,mode,heat_setpoint,cool_setpoint,running,humidity
2027-01-04T12:00:00Z,68.0,heat,70,,1,40
2027-01-04T12:05:00Z,68.5,heat,70,,1,40
2027-01-04T12:10:00Z,69.0,heat,70,,0,40
"""


def test_generic_columns(conn):
    r = load(conn, GENERIC)
    assert (r["rows"], r["added"], r["bad"]) == (3, 3, 0)
    s = samples(conn)
    assert [x["ts"] for x in s] == [utc(2027, 1, 4, 12, 0), utc(2027, 1, 4, 12, 5), utc(2027, 1, 4, 12, 10)]
    assert (s[0]["indoor_temp"], s[0]["mode"], s[0]["heat_sp"], s[0]["cool_sp"], s[0]["equipment_status"], s[0]["indoor_rh"]) == (
        68.0, 1, 70.0, None, 1, 40.0)
    assert [x["received_at"] for x in conn.execute("SELECT received_at FROM raw_event")] == [x["ts"] for x in s]


def test_reimporting_adds_nothing_and_replay_rebuilds(conn):
    load(conn, GENERIC)
    before = samples(conn)
    r = load(conn, GENERIC)
    assert r["added"] == 0 and r["already"] == 3
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 3
    assert samples(conn) == before
    replay(conn)
    assert [x["ts"] for x in samples(conn)] == [x["ts"] for x in before]


def test_local_times_use_the_time_zone_and_mapping_and_celsius(conn):
    text = "When,Room,Heating\n1/4/2027 07:00,20,yes\n1/4/2027 07:05,21,no\n"
    r = load(conn, text, mapping={"timestamp": "When", "indoor_temp": "Room", "running": "Heating"}, celsius=True)
    assert r["added"] == 2
    assert [(x["ts"], x["indoor_temp"], x["equipment_status"]) for x in samples(conn)] == [
        (utc(2027, 1, 4, 12, 0), 68.0, 1), (utc(2027, 1, 4, 12, 5), 69.8, 0)]


def test_runtime_seconds_keep_exact_runtime_and_join_cycles(conn):
    text = ("timestamp,indoor_temp,mode,runtime\n"
            "2027-01-04T12:00:00Z,68,heat,0\n"
            "2027-01-04T12:05:00Z,68,heat,120\n"    # starts: the run is at the end of the interval
            "2027-01-04T12:10:00Z,68,heat,300\n"
            "2027-01-04T12:15:00Z,68,heat,60\n"     # stops: the run is at the start
            "2027-01-04T12:20:00Z,68,heat,0\n")
    load(conn, text)
    changes = [(x["ts"] - utc(2027, 1, 4, 12, 0), x["equipment_status"]) for x in samples(conn)]
    assert changes == [(0, 0), (480, 1), (960, 0)]     # one 480 s cycle: 120 + 300 + 60


def test_holes_in_a_file_are_gaps_not_idle_time(conn):
    text = "timestamp,indoor_temp\n" + "".join(
        f"2027-01-04T{h}:00Z,68\n" for h in ("12:00", "12:05", "12:10", "15:00", "15:05"))
    load(conn, text)
    assert gaps(conn) == [(utc(2027, 1, 4, 12, 10), utc(2027, 1, 4, 15, 0))]


def test_filling_a_gap_later_removes_it(conn):
    def file(*times):
        return "timestamp,indoor_temp\n" + "".join(f"2027-01-04T{t}:00Z,68\n" for t in times)

    load(conn, file("12:00", "12:05", "13:00", "13:05"))
    load(conn, file("14:00", "14:05"))
    assert len(gaps(conn)) == 2
    load(conn, file(*[f"12:{m:02d}" for m in range(10, 60, 5)]))
    assert gaps(conn) == [(utc(2027, 1, 4, 13, 5), utc(2027, 1, 4, 14, 0))]


def test_history_before_live_data_leaves_the_missing_weeks_unknown(conn):
    live = csv_import.Sample(ts=utc(2027, 1, 20), indoor_temp=70.0, indoor_rh=None, mode=1, heat_sp=70.0, cool_sp=None,
                             equipment_status=0, stage=None, fan_running=None, aux_power=None, preset_id=None,
                             hold_active=None, action_source=None, status_changed_ts=None)
    base.store_sample(conn, "home_assistant", live, live.ts)
    r = load(conn, GENERIC + "2027-01-20T00:00:00Z,50,heat,70,,0,40\n")
    assert r["added"] == 3 and r["overlap"] == 1        # what was recorded live wins
    assert gaps(conn) == [(utc(2027, 1, 4, 12, 10), live.ts)]


ECOBEE = """#Thermostat identifier = 123,
#Thermostat name = Home,
#Report Start Date = 2027-01-04,
Date,Time,System Setting,System Mode,Calendar Event,Program Mode,Cool Set Temp (F),Heat Set Temp (F),Current Temp (F),Current Humidity (%RH),Outdoor Temp (F),Wind Speed (km/h),Heat Stage 1 (sec),Aux Heat 1 (sec),Fan (sec),Thermostat Temperature (F),
2027-01-04,07:00:00,heat,heatStage1On,,Home,75,70,68.2,35,20,3,300,0,300,68.2,
2027-01-04,07:05:00,heat,heatStage1On,,Home,75,70,68.4,35,20,3,300,120,300,68.4,
2027-01-04,07:10:00,heat,heatOff,,Home,75,70,68.9,35,20,3,0,0,0,68.9,
2027-01-04,07:15:00,,,,,,,,,,,,,,,
"""


def test_ecobee_monthly_report(conn):
    r = load(conn, ECOBEE, preset="ecobee")
    assert (r["rows"], r["added"], r["bad"]) == (4, 3, 1)
    s = samples(conn)
    assert s[0]["ts"] == utc(2027, 1, 4, 12, 0)
    assert (s[0]["indoor_temp"], s[0]["indoor_rh"], s[0]["heat_sp"], s[0]["cool_sp"], s[0]["mode"]) == (68.2, 35.0, 70.0, 75.0, 1)
    assert [(x["equipment_status"], x["aux_power"]) for x in s] == [(1, 0), (1, 1), (0, 0)]


def test_ecobee_is_recognised_without_choosing_it(conn):
    assert load(conn, ECOBEE)["preset"] == "ecobee"


def test_ecobee_celsius_and_cooling(conn):
    text = ("Date,Time,System Setting,Current Temp (C),Cool Stage 1 (sec)\n"
            "2027-01-04,07:00:00,auto,20,300\n")
    load(conn, text, preset="ecobee")
    s = samples(conn)[0]
    assert (s["indoor_temp"], s["mode"], s["equipment_status"]) == (68.0, 3, 1)


def test_the_repeated_hour_in_autumn_stays_in_order(conn):
    text = "timestamp,indoor_temp\n2026-11-01 01:00,68\n2026-11-01 01:30,69\n2026-11-01 01:00,70\n2026-11-01 01:30,71\n"
    load(conn, text)
    assert [x["ts"] for x in samples(conn)] == [utc(2026, 11, 1, 5, 0), utc(2026, 11, 1, 5, 30),
                                               utc(2026, 11, 1, 6, 0), utc(2026, 11, 1, 6, 30)]


@pytest.mark.parametrize("text,words", [
    ("", "empty"),
    (",,,\n", "empty"),
    ("a,b\n1,2\n", "time"),
    ("timestamp,note\n2027-01-04T00:00Z,x\n", "temperature"),
    ("timestamp,indoor_temp\nnonsense,68\n", "no usable rows"),
])
def test_unusable_files_say_why_and_add_nothing(conn, text, words):
    with pytest.raises(CsvError, match=words):
        load(conn, text)
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 0


def test_a_mapping_that_names_a_missing_column_is_an_error(conn):
    with pytest.raises(CsvError, match="Nope"):
        load(conn, GENERIC, mapping={"indoor_temp": "Nope"})
    with pytest.raises(CsvError, match="colour"):
        load(conn, GENERIC, mapping={"colour": "mode"})


def test_future_rows_are_refused(conn):
    r = load(conn, GENERIC + "2030-01-01T00:00:00Z,68,heat,70,,0,40\n")
    assert r["added"] == 3 and r["bad"] == 1


def test_the_days_appear_right_after_the_import(conn):
    load(conn, GENERIC)
    csv_import.refresh_after_import(conn, utc(2027, 1, 4, 12, 0), now=NOW)
    assert [r["date"] for r in conn.execute("SELECT date FROM day ORDER BY date LIMIT 1")] == ["2027-01-04"]


def test_cli_import_csv(data, capsys):
    path = data / "export.csv"
    # dates in the past of any real clock (the command uses the real time)
    path.write_text(GENERIC.replace("indoor_temp", "Temp").replace("2027-", "2026-"), encoding="utf-8")
    assert cli.main(["import-csv", str(path), "--map", "indoor_temp=Temp"]) == 0
    out = capsys.readouterr().out
    assert "3" in out and "weather backfill 2026-01-04" in out
    assert cli.main(["import-csv", str(data / "missing.csv")]) == 1
    assert cli.main(["import-csv", str(path), "--map", "nonsense"]) == 2
