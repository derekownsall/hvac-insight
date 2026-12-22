"""Optional room and outdoor thermometers: storing, the three ways in, and what the pages get."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from fakes_sources import HA, TOKEN, FakeHTTP
from fastapi.testclient import TestClient

from hvac import config, db
from hvac.sources import home_assistant as ha
from hvac.sources import rooms
from hvac.web import app as webapp

NOW = datetime(2027, 2, 2, 12, 0, tzinfo=timezone.utc)
T = int(NOW.timestamp())


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    db.connect(p).close()
    return p


@pytest.fixture
def conn(path):
    c = db.connect(path)
    yield c
    c.close()


@pytest.fixture
def client(path):
    return TestClient(webapp.create_app(now=lambda: NOW), raise_server_exceptions=False)


def readings(conn, sensor_id):
    return [tuple(r) for r in conn.execute("SELECT ts, temp, rh FROM room_sample WHERE sensor_id = ? ORDER BY ts", (sensor_id,))]


def test_nothing_is_set_up_to_begin_with(conn):
    assert rooms.sensors(conn) == []


def test_a_sensor_gets_an_id_from_its_name_and_removing_it_keeps_its_readings(conn):
    a = rooms.add(conn, "Back Bedroom", "inside", "push")
    b = rooms.add(conn, "Back bedroom!", "inside", "csv")
    assert (a["id"], b["id"]) == ("back_bedroom", "back_bedroom_2")
    rooms.record(conn, a["id"], T, 64.0, 45.0)
    rooms.remove(conn, a["id"])
    assert [s["id"] for s in rooms.sensors(conn)] == ["back_bedroom_2"]
    assert readings(conn, "back_bedroom") == [(T, 64.0, 45.0)]
    assert rooms.add(conn, "Back Bedroom", "inside", "push")["id"] == "back_bedroom"   # its history comes back


@pytest.mark.parametrize("args", [("", "inside", "push"), ("x" * 61, "inside", "push"), ("Den", "attic", "push"),
                                  ("Den", "inside", "carrier pigeon"), ("Den", "inside", "home_assistant")])
def test_a_bad_sensor_is_refused(conn, args):
    with pytest.raises(ValueError):
        rooms.add(conn, *args)


def test_impossible_readings_are_dropped_and_a_time_is_stored_once(conn):
    rooms.add(conn, "Den", "inside", "push")
    assert not rooms.record(conn, "den", T, 900.0, None)
    assert not rooms.record(conn, "den", T, float("nan"), None)
    assert rooms.record(conn, "den", T, 66.0, 130.0)     # the humidity alone is nonsense
    assert not rooms.record(conn, "den", T, 67.0, None)
    assert readings(conn, "den") == [(T, 66.0, None)]


async def test_home_assistant_sensors_are_read_and_converted(conn):
    rooms.add(conn, "Porch", "outside", "home_assistant", entity="sensor.porch_temp", humidity_entity="sensor.porch_rh")
    http = FakeHTTP({
        f"{HA}/api/states/sensor.porch_temp": {"state": "-5", "attributes": {"unit_of_measurement": "°C"}},
        f"{HA}/api/states/sensor.porch_rh": {"state": "70", "attributes": {"unit_of_measurement": "%"}},
    })
    client = ha.HomeAssistantClient(http, HA, TOKEN)
    await rooms.poll_home_assistant(conn, client, T)
    await rooms.poll_home_assistant(conn, client, T + 60)     # unchanged: not stored again
    await rooms.poll_home_assistant(conn, client, T + 301)    # but again after five minutes
    assert readings(conn, "porch") == [(T, 23.0, 70.0), (T + 301, 23.0, 70.0)]


async def test_one_unreachable_sensor_does_not_stop_the_others(conn):
    rooms.add(conn, "Gone", "inside", "home_assistant", entity="sensor.gone")
    rooms.add(conn, "Den", "inside", "home_assistant", entity="sensor.den")
    http = FakeHTTP({f"{HA}/api/states/sensor.den": {"state": "66.5", "attributes": {"unit_of_measurement": "°F"}}})
    await rooms.poll_home_assistant(conn, ha.HomeAssistantClient(http, HA, TOKEN), T)
    assert readings(conn, "den") == [(T, 66.5, None)] and readings(conn, "gone") == []


def test_a_csv_file_is_imported_once(conn):
    config.set_setting(conn, "tz", "UTC")
    rooms.add(conn, "Attic", "inside", "csv")
    text = "Timestamp,Temperature,Humidity\n2027-02-01 10:00,10,50\n2027-02-01 10:05,11,\nnot a time,12,40\n"
    first = rooms.import_csv(conn, "attic", text, celsius=True)
    again = rooms.import_csv(conn, "attic", text, celsius=True)
    assert (first["added"], first["bad"], again["added"]) == (2, 1, 0)
    assert [r[1] for r in readings(conn, "attic")] == [50.0, 51.8]


def test_a_csv_without_the_needed_columns_says_so(conn):
    rooms.add(conn, "Attic", "inside", "csv")
    with pytest.raises(ValueError, match="time column"):
        rooms.import_csv(conn, "attic", "a,b\n1,2\n")


def test_a_room_is_compared_with_the_thermostat(conn):
    rooms.add(conn, "Den", "inside", "push")
    with conn:
        conn.execute("INSERT INTO sample(ts, indoor_temp, mode, equipment_status) VALUES (?,?,?,?)", (T - 600, 68.0, 1, 0))
    rooms.record(conn, "den", T - 300, 64.0, None)
    rooms.record(conn, "den", T - 60, 65.0, None)
    [s] = rooms.summary(conn, T)
    assert s["temp"] == 65.0 and s["difference"] == pytest.approx(-3.5) and s["compared_with"] == "the thermostat"


def test_a_program_can_send_readings_to_a_sensor_set_up_for_it(client, conn):
    body = {"sensor": "den", "temperature": 20, "unit": "C", "humidity": 40}
    assert client.post("/api/sensors/reading", json=body).status_code == 404   # no such sensor yet
    assert client.post("/api/sensors/add", json={"name": "Den", "place": "inside", "source": "push"}).status_code == 200
    assert client.post("/api/sensors/reading", json=body).status_code == 200
    assert readings(conn, "den") == [(T, 68.0, 40.0)]
    assert client.post("/api/sensors/reading", json=body | {"temperature": "warm"}).status_code == 422
    assert client.post("/api/sensors/reading", json=body, headers={"Origin": "http://evil.example"}).status_code == 403


def test_the_rooms_page_is_optional_and_the_chart_gets_the_sensors(client, conn):
    html = client.get("/rooms").text
    assert "Optional" in html and 'href="/rooms" aria-current="page"' in html
    assert client.get("/api/timeline", params={"start": "2027-02-02T00:00:00Z", "end": "2027-02-02T13:00:00Z"}).json()["rooms"] == []
    rooms.add(conn, "Porch", "outside", "push")
    rooms.record(conn, "porch", T - 60, 30.0, None)
    got = client.get("/api/timeline", params={"start": "2027-02-02T00:00:00Z", "end": "2027-02-02T13:00:00Z"}).json()["rooms"]
    assert got == [{"id": "porch", "name": "Porch", "place": "outside", "ts": [(T - 60) * 1000], "temp": [30.0]}]
    listed = client.get("/api/sensors").json()["sensors"]
    assert listed[0]["name"] == "Porch" and listed[0]["temp"] == 30.0
    assert "NaN" not in json.dumps(listed)


def test_the_runner_reads_the_sensors():
    from hvac import runner

    assert "sensors" in runner._builtin_jobs()


def test_a_reading_can_be_given_a_time_but_not_one_in_the_future(client, conn):
    client.post("/api/sensors/add", json={"name": "Den", "place": "inside", "source": "push"})
    body = {"sensor": "den", "temperature": 66}
    earlier = (NOW - timedelta(minutes=5)).isoformat()
    assert client.post("/api/sensors/reading", json=body | {"time": earlier}).status_code == 200
    assert client.post("/api/sensors/reading", json=body | {"time": (NOW + timedelta(days=1)).isoformat()}).status_code == 422
    assert [r[0] for r in readings(conn, "den")] == [T - 300]


async def test_poll_home_assistant_batches_states_for_3_or_more_entities_with_fallback(conn):
    for name, ent in (("Room A", "sensor.a"), ("Room B", "sensor.b"), ("Room C", "sensor.c")):
        rooms.add(conn, name, "inside", "home_assistant", entity=ent)

    bulk_payload = [
        {"entity_id": "sensor.a", "state": "68.0", "attributes": {"unit_of_measurement": "°F"}},
        {"entity_id": "sensor.b", "state": "69.0", "attributes": {"unit_of_measurement": "°F"}},
        {"entity_id": "sensor.c", "state": "70.0", "attributes": {"unit_of_measurement": "°F"}},
    ]
    http_bulk = FakeHTTP({f"{HA}/api/states": bulk_payload})
    await rooms.poll_home_assistant(conn, ha.HomeAssistantClient(http_bulk, HA, TOKEN), T)
    assert http_bulk.urls == [f"{HA}/api/states"]
    assert readings(conn, "room_a") == [(T, 68.0, None)]
    assert readings(conn, "room_c") == [(T, 70.0, None)]

    # Fallback when /api/states is unavailable (404) in a minimal fake server
    http_per = FakeHTTP({f"{HA}/api/states/{s['entity_id']}": s | {"state": "72.0"} for s in bulk_payload})
    await rooms.poll_home_assistant(conn, ha.HomeAssistantClient(http_per, HA, TOKEN), T + 60)
    assert f"{HA}/api/states/sensor.a" in http_per.urls
    assert readings(conn, "room_a")[-1] == (T + 60, 72.0, None)
