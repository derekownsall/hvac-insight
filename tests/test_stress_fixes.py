"""Stress findings: host checking, CSV import, thermometers, settings, bills and bad input."""
import socket
import threading
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import billpdf
from hvac import bills, cli, config, db
from hvac.sources import csv_import, rooms
from hvac.sources.csv_import import CsvError
from hvac.web import app as webapp

NOW = datetime(2027, 3, 1, tzinfo=timezone.utc)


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


@pytest.fixture
def client(conn):
    return TestClient(webapp.create_app(now=lambda: NOW), raise_server_exceptions=False)


def load(conn, text, **kw):
    kw.setdefault("now", NOW.timestamp())
    return csv_import.import_text(conn, text, **kw)


def samples(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM sample ORDER BY ts")]


def table(header, *rows):
    return "\n".join((header, *rows)) + "\n"


# ---- 1. the Host header ---------------------------------------------------------------------------------------------
@pytest.fixture
def strict(monkeypatch):
    monkeypatch.delenv("HVAC_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("HVAC_WEB_HOST", raising=False)


@pytest.mark.parametrize("host", ["rebind.attacker.example", "rebind.attacker.example:8765", "evil.ts.net.attacker.example",
                                  "localhost.attacker.example", "127.0.0.1.nip.io", "localhost:abc", "a@localhost", ""])
@pytest.mark.parametrize("path", ["/api/settings", "/", "/static/app.css", "/api/export/samples.csv"])
def test_a_strange_host_name_is_refused_even_for_reading(strict, client, host, path):
    r = client.get(path, headers={"Host": host})
    assert r.status_code == 403
    assert "HVAC_ALLOWED_HOSTS" in r.text and "web_allowed_hosts" in r.text


def test_a_rebinding_write_with_matching_origin_is_refused(strict, client):
    r = client.put("/api/settings", json={"ntfy_topic": "stolen"},
                   headers={"Host": "rebind.example:8765", "Origin": "http://rebind.example:8765"})
    assert r.status_code == 403
    assert client.get("/api/settings", headers={"Host": "localhost"}).json()["settings"]["ntfy_topic"] == ""


@pytest.mark.parametrize("host", ["localhost", "localhost:8765", "127.0.0.1:8765", "[::1]:8765", "192.168.1.20:8765",
                                  "100.101.102.103", "[fd7a:115c:a1e0::1]", "desk.tail1234.ts.net",
                                  "DESK.Tail1234.TS.NET:443", "localhost."])
def test_the_usual_names_work(strict, client, host):
    assert client.get("/api/settings", headers={"Host": host}).status_code == 200


def test_this_machines_name_the_dashboard_url_web_host_and_listed_names_work(strict, client, conn, monkeypatch):
    assert client.get("/api/settings", headers={"Host": socket.gethostname() + ":8765"}).status_code == 200
    config.set_setting(conn, "dashboard_url", "https://hvac.home.example/")
    config.set_setting(conn, "web_host", "box.lan")
    config.set_setting(conn, "web_allowed_hosts", "one.example, *.lab.example")
    monkeypatch.setenv("HVAC_ALLOWED_HOSTS", "two.example")
    for host in ("hvac.home.example", "box.lan:8765", "one.example", "a.lab.example", "two.example"):
        assert client.get("/api/settings", headers={"Host": host}).status_code == 200, host
    assert client.get("/api/settings", headers={"Host": "lab.example.org"}).status_code == 403


def test_the_allowed_names_setting_is_checked(client):
    assert client.put("/api/settings", json={"web_allowed_hosts": "nas.lan, *.home.example"}).status_code == 200
    for bad in ("*", "http://nas.lan", "a b/c", "*.com"):
        assert client.put("/api/settings", json={"web_allowed_hosts": bad}).status_code == 422, bad


# ---- 2 and 8. numbers, units and plausibility ----------------------------------------------------------------------
def test_semicolon_files_with_decimal_commas(conn):
    r = load(conn, table("timestamp;temperature;runtime;humidity", "2026-01-05 10:00;20,5;150,0;45,5",
                         "2026-01-05 10:05;20,6;300,0;46,0"), celsius=True)
    assert r["added"] == 2
    s = samples(conn)
    assert [x["indoor_temp"] for x in s if x["ts"] == utc(2026, 1, 5, 15, 0)] == [68.9]
    assert s[0]["indoor_rh"] == 45.5
    assert not r["warnings"]


def test_a_numeric_column_that_cannot_be_read_fails(conn):
    with pytest.raises(CsvError, match="temperature"):
        load(conn, table("timestamp,indoor_temp,running", "2026-01-05 10:00,warm,1", "2026-01-05 10:05,cold,0"))
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 0


def test_a_partly_unreadable_column_warns(conn):
    r = load(conn, table("timestamp,indoor_temp,running", "2026-01-05 10:00,68,1", "2026-01-05 10:05,oops,0",
                         "2026-01-05 10:10,unavailable,0"))
    assert r["added"] == 3 and len(r["warnings"]) == 1 and "oops" in r["warnings"][0]


def test_impossible_temperatures_are_left_out_and_reported(conn):
    r = load(conn, table("timestamp,indoor_temp,running", "2026-01-05 10:00,68,1", "2026-01-05 10:05,9999,0",
                         "2026-01-05 10:10,-9999,0", "2026-01-05 10:15,inf,0", "2026-01-05 10:20,1e308,0"), celsius=False)
    assert r["added"] == 5
    assert {x["indoor_temp"] for x in samples(conn)} <= {68.0, None}
    assert any("-60" in w for w in r["warnings"])


def test_celsius_overflow_is_not_stored_as_infinity(conn):
    with pytest.raises(CsvError, match="temperature"):
        load(conn, table("timestamp,indoor_temp", "2026-01-05 10:00,1e308", "2026-01-05 10:05,1e308"), celsius=True)


@pytest.mark.parametrize("header,value,stored", [("indoor temperature (C)", "20", 68.0), ("Temperature (°C)", "20", 68.0),
                                                 ("Temperature (F)", "70", 70.0), ("indoor_temp_c", "20", 68.0),
                                                 ("Indoor Temp °F", "70", 70.0)])
def test_units_in_the_header_are_used(conn, header, value, stored):
    r = load(conn, table(f"timestamp,{header},running", f"2026-01-05 10:00,{value},1"))
    assert samples(conn)[0]["indoor_temp"] == stored and r["ignored"] == []


def test_ignored_columns_are_reported(conn):
    r = load(conn, table("timestamp,indoor_temp,Outdoor (C),note", "2026-01-05 10:00,68,3,x"))
    assert r["ignored"] == ["Outdoor (C)", "note"]
    assert "Outdoor (C)" in csv_import.describe(r)


def test_ecobee_degree_sign_header(conn):
    load(conn, table("Date,Time,Current Temp (°C),Heat Stage 1 (sec)", "2026-01-05,10:00:00,20,300"), preset="ecobee")
    assert samples(conn)[0]["indoor_temp"] == 68.0


# ---- 3. day and month order ----------------------------------------------------------------------------------------
def test_day_first_is_detected_over_the_whole_file(conn):
    rows = [f"{d:02d}/01/2026 10:00,68,1" for d in range(1, 29)]
    r = load(conn, table("timestamp,indoor_temp,running", *rows))
    assert (r["added"], r["bad"]) == (28, 0)
    days = [datetime.fromtimestamp(x["ts"], timezone.utc) for x in conn.execute("SELECT received_at AS ts FROM raw_event")]
    assert {d.month for d in days} == {1} and sorted(d.day for d in days) == list(range(1, 29))


def test_dotted_dates_are_day_first(conn):
    load(conn, table("timestamp,indoor_temp", "05.01.2026 10:00,68"))
    assert samples(conn)[0]["ts"] == utc(2026, 1, 5, 15, 0)


def test_an_ambiguous_date_order_is_refused_until_chosen(conn):
    text = table("timestamp,indoor_temp", "05/01/2026 10:00,68", "05/01/2026 10:05,68")
    with pytest.raises(CsvError, match="date order"):
        load(conn, text)
    assert load(conn, text, date_order="dmy")["added"] == 2
    assert samples(conn)[0]["ts"] == utc(2026, 1, 5, 15, 0)


def test_neighbouring_days_show_the_order(conn):
    load(conn, table("timestamp,indoor_temp", "05/01/2026 23:55,68", "06/01/2026 00:00,68"))
    assert samples(conn)[0]["ts"] == utc(2026, 1, 6, 4, 55)


def test_an_order_that_does_not_matter_is_accepted(conn):
    assert load(conn, table("timestamp,indoor_temp", "01/01/2026 10:00,68", "01/01/2026 10:05,68"))["added"] == 2


def test_mixed_day_and_month_orders_are_refused(conn):
    with pytest.raises(CsvError, match="mix"):
        load(conn, table("timestamp,indoor_temp", "25/01/2026 10:00,68", "01/25/2026 10:05,68"))
    with pytest.raises(CsvError, match="date order"):
        load(conn, table("timestamp,indoor_temp", "25/01/2026 10:00,68"), date_order="mdy")


# ---- 4. taking an import back ------------------------------------------------------------------------------------------
def _live(conn, ts, temp, status=0):
    s = csv_import.Sample(ts=ts, indoor_temp=temp, indoor_rh=None, mode=1, heat_sp=70.0, cool_sp=None,
                          equipment_status=status, stage=None, fan_running=None, aux_power=None, preset_id=None,
                          hold_active=None, action_source=None, status_changed_ts=None)
    csv_import.base.store_sample(conn, "home_assistant", s, ts)


def _file(*times, temp=20, day="2026-01-05"):
    return table("timestamp,indoor_temp", *[f"{day}T{t}:00Z,{temp}" for t in times])


def test_removing_imported_rows_leaves_live_data_alone(conn):
    _live(conn, utc(2026, 1, 6, 12, 0), 70.0)
    load(conn, _file("12:00", "12:05", "12:10"))
    csv_import.refresh_after_import(conn, utc(2026, 1, 5, 12, 0), now=NOW.timestamp())
    assert conn.execute("SELECT COUNT(*) FROM day").fetchone()[0] > 0
    r = csv_import.remove_imported(conn, now=NOW.timestamp())
    assert r["removed"] == 3
    assert [x["indoor_temp"] for x in samples(conn)] == [70.0]
    assert conn.execute("SELECT COUNT(*) FROM raw_event").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM gap").fetchone()[0] == 0
    assert conn.execute("SELECT MIN(date) FROM day").fetchone()[0] >= "2026-01-06"


def test_removing_restores_a_live_reading_that_matched_the_imported_one(conn):
    load(conn, _file("12:00", temp=70))
    _live(conn, utc(2026, 1, 5, 13, 0), 70.0)
    row = dict(samples(conn)[0])
    assert row["indoor_temp"] == 70.0
    conn.execute("UPDATE sample SET heat_sp = 70.0")
    conn.execute("DELETE FROM sample WHERE ts = ?", (utc(2026, 1, 5, 13, 0),))   # as if it matched the imported state
    conn.commit()
    csv_import.remove_imported(conn, now=NOW.timestamp())
    assert [x["ts"] for x in samples(conn)] == [utc(2026, 1, 5, 13, 0)]


def test_removing_brings_back_the_live_outage(conn):
    _live(conn, utc(2026, 1, 5, 9, 0), 70.0)
    _live(conn, utc(2026, 1, 5, 16, 0), 71.0)
    conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,?)", (utc(2026, 1, 5, 9, 0), utc(2026, 1, 5, 16, 0), "network"))
    conn.commit()
    load(conn, _file("12:00", "12:05"))
    csv_import.remove_imported(conn, now=NOW.timestamp())
    assert [(r["start_ts"], r["end_ts"]) for r in conn.execute("SELECT * FROM gap")] == [(utc(2026, 1, 5, 9, 0), utc(2026, 1, 5, 16, 0))]


def test_replace_swaps_the_rows_in_the_files_range(conn):
    text = _file("12:00", "12:05")
    load(conn, text)
    load(conn, _file("12:00", day="2026-02-01"))
    r = load(conn, text, celsius=True, replace=True)
    assert r["added"] == 2 and r["replaced"] == 2
    assert sorted({x["indoor_temp"] for x in samples(conn)}) == [20.0, 68.0]   # February's row is untouched


def test_replace_with_an_unusable_file_removes_nothing(conn):
    load(conn, _file("12:00"))
    with pytest.raises(CsvError):
        load(conn, table("timestamp,indoor_temp", "junk,1"), replace=True)
    assert len(samples(conn)) == 1


def test_remove_imported_on_the_command_line(conn, data, capsys):
    path = data / "a.csv"
    path.write_text(_file("12:00", "12:05"), encoding="utf-8")
    assert cli.main(["import-csv", str(path)]) == 0
    assert cli.main(["import-csv", str(path), "--celsius", "--replace"]) == 0
    assert samples(conn)[0]["indoor_temp"] == 68.0
    assert cli.main(["import-csv", "--remove-imported"]) == 0
    assert "2" in capsys.readouterr().out
    assert samples(conn) == []
    assert cli.main(["import-csv"]) == 2


def test_remove_imported_on_the_web(client, conn):
    files = {"file": ("a.csv", _file("12:00", "12:05").encode(), "text/csv")}
    assert client.post("/api/setup/import-csv", files=files).status_code == 200
    assert client.post("/api/systems/1/remove-imported", json={}).status_code == 422
    r = client.post("/api/systems/1/remove-imported", json={"confirm": True})
    assert r.status_code == 200 and r.json()["removed"] == 2 and samples(conn) == []
    assert client.post("/api/systems/9/remove-imported", json={"confirm": True}).status_code == 404
    page = client.get("/setup").text
    assert 'id="su-remove"' in page and 'name="replace"' in page and 'name="date_order"' in page
    assert client.get("/static/imports.js").status_code == 200


# ---- 5. thermometers ------------------------------------------------------------------------------------------------
def test_a_thermometer_row_dated_9999_is_skipped(client, conn):
    rooms.add(conn, "Den", "inside", "csv")
    text = table("timestamp,temperature", "9999-12-31 23:00,68", "0001-01-01 00:00,68", "2027-06-01 00:00,68",
                 "2027-01-04 10:00,66")
    r = client.post("/api/sensors/import", data={"sensor": "den"}, files={"file": ("d.csv", text.encode(), "text/csv")})
    assert r.status_code == 200 and (r.json()["added"], r.json()["bad"]) == (1, 3)
    for path in ("/api/sensors", "/api/sensors/report", "/api/timeline", "/api/performance", "/api/days"):
        assert client.get(path).status_code == 200, path


def test_stored_bad_thermometer_rows_are_not_read(client, conn):
    rooms.add(conn, "Den", "inside", "csv")
    conn.execute("INSERT INTO room_sample(ts, sensor_id, temp) VALUES (253402300000, 'den', 68)")
    conn.commit()
    assert rooms.latest(conn, "den") is None
    assert client.get("/api/sensors").status_code == 200


def test_thermometer_files_read_decimal_commas_units_and_order(conn):
    rooms.add(conn, "Den", "inside", "csv")
    r = rooms.import_csv(conn, "den", table("timestamp;temperature (C)", "25.01.2026 10:00;20,5"))
    assert r["added"] == 1
    assert rooms.latest(conn, "den")["temp"] == 68.9


# ---- 6 and 7. upload limits and the second heat pump --------------------------------------------------------------------
def test_a_thermometer_file_over_a_megabyte_uploads(client, conn):
    rooms.add(conn, "Den", "inside", "csv")
    text = "timestamp,temperature,note\n2027-01-04 10:00,66," + "x" * (2 * 1024 * 1024) + "\n"
    r = client.post("/api/sensors/import", data={"sensor": "den"}, files={"file": ("d.csv", text.encode(), "text/csv")})
    assert r.status_code != 413


def test_the_second_heat_pump_takes_the_same_options(client, conn):
    n = client.post("/api/systems/add", json={"name": "Up", "source": "csv"}).json()["id"]
    text = table("timestamp,Room", "05/01/2026 10:00,20", "05/01/2026 10:05,20")
    r = client.post(f"/api/systems/{n}/import", files={"file": ("a.csv", text.encode(), "text/csv")},
                    data={"celsius": "true", "preset": "generic", "mapping": "indoor_temp=Room", "date_order": "dmy"})
    assert r.status_code == 200, r.text
    other = db.connect(conn.execute("PRAGMA database_list").fetchone()[2].replace("hvac.sqlite3", f"system-{n}.sqlite3"))
    assert [x["indoor_temp"] for x in samples(other)] == [68.0]
    other.close()
    r = client.post(f"/api/systems/{n}/remove-imported", json={"confirm": True})
    assert r.json()["removed"] == 2


# ---- 9. AES bills ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["AES-128", "AES-256"])
def test_a_bill_with_only_an_owner_password_and_aes_opens(algorithm):
    import io

    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(billpdf.make_pdf(billpdf.SIMPLE))).pages:
        writer.add_page(page)
    writer.encrypt(user_password="", owner_password="owner", algorithm=algorithm)
    out = io.BytesIO()
    writer.write(out)
    assert bills.extract(out.getvalue())["fields"]["kwh"]["value"] == 1210


# ---- 10. web_host ------------------------------------------------------------------------------------------------------------
def test_a_mistyped_web_host_is_not_saved(client, conn, monkeypatch):
    real = socket.getaddrinfo

    def no_dns(host, *a, **k):
        if host in ("my-pc.typo", "127.0.0.l"):
            raise socket.gaierror("unknown")
        return real(host, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    for bad in ("127.0.0.l", "my-pc.typo", "127.0.0", "203.0.113.7"):
        assert client.put("/api/settings", json={"web_host": bad}).status_code == 422, bad
    for good in ("127.0.0.1", "0.0.0.0", "localhost"):
        assert client.put("/api/settings", json={"web_host": good}).status_code == 200, good


async def test_an_address_that_cannot_be_bound_falls_back_to_this_pc(conn, data, monkeypatch):
    import asyncio

    import aiohttp

    from hvac import runner

    monkeypatch.delenv("HVAC_WEB_HOST", raising=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config.set_setting(conn, "web_host", "203.0.113.7")
    config.set_setting(conn, "web_port", str(port))
    ctx = runner.AppContext(conn_factory=db.connect, http=None, collector=None, stop=asyncio.Event())
    task = asyncio.create_task(webapp.web_job(ctx))
    try:
        async with aiohttp.ClientSession() as http:
            for _ in range(100):
                try:
                    async with http.get(f"http://127.0.0.1:{port}/api/settings") as r:
                        assert r.status == 200
                        break
                except aiohttp.ClientError:
                    await asyncio.sleep(0.05)
            else:
                pytest.fail("the dashboard never answered on 127.0.0.1")
    finally:
        ctx.stop.set()
        await task


# ---- 11 to 13. order, quotes, concurrency --------------------------------------------------------------------------------
@pytest.mark.parametrize("newest_first", [False, True])
def test_the_autumn_hour_lands_right_whichever_way_the_file_runs(conn, newest_first):
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("America/New_York")
    start = utc(2026, 11, 1, 4, 0)
    truth = [(start + 300 * i, i) for i in range(48)]
    rows = [f"{datetime.fromtimestamp(t, tz):%Y-%m-%d %H:%M},{i}" for t, i in truth]
    r = load(conn, table("timestamp,indoor_temp", *(rows[::-1] if newest_first else rows)))
    assert r["added"] == 48
    assert [(x["ts"], int(x["indoor_temp"])) for x in samples(conn)] == truth


@pytest.mark.parametrize("after", [2, 30])
def test_a_stray_quote_does_not_swallow_the_file(conn, after):
    rows = ["2026-01-05T10:00,68,1", '"2026-01-05T10:05,68,1'] + [f"2026-01-05T11:{i:02d},68,1" for i in range(after)]
    with pytest.raises(CsvError, match="line 3"):
        load(conn, table("timestamp,indoor_temp,running", *rows))


def test_a_quoted_note_over_two_lines_is_fine(conn):
    assert load(conn, 'timestamp,indoor_temp,note\n2026-01-05T10:00,68,"two\nlines"\n')["added"] == 1


def test_two_imports_at_once_do_not_double_the_rows(conn):
    text = table("timestamp,indoor_temp", *[f"2026-01-05T{h:02d}:{m:02d}:00Z,{60 + m % 7}" for h in range(12) for m in range(0, 60, 5)])
    results, errors = [], []

    def work():
        c = db.connect()
        try:
            results.append(load(c, text))
        except Exception as exc:  # pragma: no cover - shown by the assertion
            errors.append(exc)
        finally:
            c.close()

    threads = [threading.Thread(target=work) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and sum(r["added"] for r in results) == 144
    assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT received_at) FROM raw_event").fetchone()[:] == (144, 144)


# ---- 14. European bills -----------------------------------------------------------------------------------------------------
def _values(rows):
    result = bills.extract(billpdf.make_pdf(rows))
    return {k: v["value"] for k, v in result["fields"].items()}, " ".join(result["notes"]).lower()


def test_decimal_comma_bills_are_not_guessed_at():
    values, notes = _values(["Service Period: 03/11/2026 - 04/12/2026", "Total kWh Used: 1.210",
                             "Customer Charge  14,00 EUR", "Total Amount Due  149,51 EUR"])
    assert set(values.values()) == {None} and "decimal comma" in notes


@pytest.mark.parametrize("rows", [
    ["Service Period: 03/11/2026 - 04/12/2026", "Total kWh Used: 1,210", "Total Amount Due  £149.51"],
    ["Service Period: 03/11/2026 - 04/12/2026", "Total kWh Used: 1,210", "Payment due 25/12/2026"],
])
def test_day_first_bills_get_no_guessed_dates(rows):
    values, notes = _values(rows)
    assert values["start_date"] is None and values["end_date"] is None and values["kwh"] == 1210
    assert "day/month" in notes


# ---- 15 and 16. bad input is a 422, never a 500 ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["-5", "abc", "1e9", "nan"])
def test_the_typed_price_is_checked(client, value):
    assert client.put("/api/settings", json={"electricity_price": value}).status_code == 422
    assert client.put("/api/settings", json={"electricity_price": "0.17"}).status_code == 200
    assert client.put("/api/settings", json={"electricity_price": ""}).status_code == 200


BIG = 10 ** 400


@pytest.mark.parametrize("path", [f"/api/{p}?{q}={d}" for p in ("timeline", "days", "export/days.csv", "export/samples.csv")
                                  for q in ("start", "end") for d in ("9999-12-31", "0001-01-01", "0001-01-01T00:00%2B14:00")])
def test_dates_at_the_ends_of_the_calendar(client, path):
    assert client.get(path).status_code == 422


@pytest.mark.parametrize("method,path,body", [
    ("delete", "/api/bills/99999999999999999999999", None),
    ("delete", "/api/log/99999999999999999999999", None),
    ("get", "/api/attachments/99999999999999999999999", None),
    ("post", "/api/systems/99999999999999999999999/remove-imported", {"confirm": True}),
    ("post", "/api/systems/remove", {"id": BIG}),
    ("post", "/api/systems/update", {"id": BIG}),
    ("post", "/api/sensors/reading", {"sensor": "x", "temperature": BIG}),
    ("post", "/api/sensors/update", {"id": "x", "target_heat": BIG, "target_cool": 76}),
    ("post", "/api/bills", {"start_date": "2026-11-01", "end_date": "2026-12-01", "kwh": BIG}),
    ("post", "/api/bills", {"start_date": "9999-12-01", "end_date": "9999-12-31", "kwh": 1}),
    ("post", "/api/bills", {"start_date": "0001-01-01", "end_date": "0001-02-01", "kwh": 1}),
    ("post", "/api/log", {"date": "9999-12-31", "category": "note", "title": "t"}),
    ("post", "/api/log", {"date": "2026-12-01", "category": "note", "title": "\ud800"}),
    ("post", "/api/tags", {"date": "0001-01-01", "tag": "away"}),
    ("post", "/api/systems/add", {"name": "\ud800", "source": "csv"}),
    ("post", "/api/systems/unseen", {"text": "\ud800"}),
    ("put", "/api/settings", {"location_name": "\ud800"}),
    ("put", "/api/settings", {"\ud800": "x"}),
    ("put", "/api/settings", {"lat": BIG}),
])
def test_odd_values_are_refused_not_crashed_on(client, method, path, body):
    import json

    kwargs = {} if body is None else {"content": json.dumps(body).encode(), "headers": {"Content-Type": "application/json"}}
    r = client.request(method.upper(), path, **kwargs)
    assert 400 <= r.status_code < 500, (r.status_code, r.text[:200])


@pytest.mark.parametrize("cookie", [b"system=\xb2", b"system=999", b"system=abc"])
def test_an_odd_system_cookie_is_ignored(client, cookie):
    for path in ("/api/now", "/", "/power"):
        assert client.get(path, headers=[(b"cookie", cookie)]).status_code == 200, path
    assert client.get("/api/now?system=%C2%B2").status_code == 200


def test_unchanged_web_host_that_is_down_does_not_block_saving(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    config.set_setting(conn, "web_host", "203.0.113.7")   # stored earlier, not an address of this PC now
    conn.close()
    client = TestClient(webapp.create_app())
    r = client.put("/api/settings", json={"web_host": "203.0.113.7", "location_name": "Home"})
    assert r.status_code == 200, r.text
    assert client.post("/api/compare", json={"log_id": int("9" * 30)}).status_code == 422
