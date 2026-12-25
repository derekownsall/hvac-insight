"""Task 12: the web core. A TestClient over a temp database filled with the synthetic house."""
import asyncio
import csv
import io
import json
import socket
import sqlite3
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import aiohttp
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import synth
from hvac import config, db, runner
from hvac.analysis import engine
from hvac.analysis.daily import DAY_COLUMNS
from hvac.analysis.stats import AnalysisResult
from hvac.web import api_core
from hvac.web import app as webapp

START = "2027-01-04"
T0 = datetime(2027, 1, 4, tzinfo=timezone.utc)
N_DAYS = 60
NOW = T0 + timedelta(days=N_DAYS, hours=-1)


class FakeCollector:
    def __init__(self, **status):
        self.status = {"connected": True, "last_event_ts": int(NOW.timestamp()) - 20, "last_error": None, "auth_failed": False}
        self.status.update(status)


def make_ctx(path, collector=None):
    return runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=collector, stop=asyncio.Event())


def make_client(path, collector=None, now=NOW):
    app = webapp.create_app(make_ctx(path, collector), now=lambda: now)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="module")
def filled_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("filled") / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        wx = synth.make_weather(N_DAYS, START, seed=1, mean_f=30, swing_f=12)
        sp = pd.Series([68.0], index=pd.DatetimeIndex([pd.Timestamp(START, tz="UTC")]))
        synth.write_to_db(conn, synth.simulate(synth.House(), wx, sp), wx)
        engine.run_nightly(conn, T0 + timedelta(days=N_DAYS))
    finally:
        conn.close()
    return path


@pytest.fixture
def filled_copy(filled_db, tmp_path):
    """A private copy of the filled database, for tests that write to it."""
    import shutil

    path = tmp_path / "copy.sqlite3"
    shutil.copy(filled_db, path)
    return path


@pytest.fixture
def empty_client(data_dir):
    path = data_dir / "hvac.sqlite3"
    db.connect(path).close()
    return make_client(path, FakeCollector(last_event_ts=None, connected=False))


@pytest.fixture
def client(filled_db):
    return make_client(filled_db, FakeCollector())


def one(path, sql, args=()):
    """First row of a query on a database file (and the connection closed again)."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, args).fetchone()
    finally:
        conn.close()


def ms(ts):
    return int(ts.timestamp() * 1000)


# ---- API: now, timeline, days ----------------------------------------------------------------
def test_now_returns_latest_state(client):
    r = client.get("/api/now")
    assert r.status_code == 200
    j = r.json()
    st = j["state"]
    assert st["indoor_temp"] is not None and st["mode_name"] == "heat" and st["heat_sp"] == 68.0
    assert isinstance(st["running"], bool) and st["fresh"] is True
    assert j["today"]["date"] == "2027-03-04" and 0 <= j["today"]["runtime_min"] <= 24 * 60
    assert 99 <= j["today"]["coverage_pct"] <= 100
    assert j["outdoor"]["temp"] is not None
    assert j["collector"]["connected"] is True and j["banner"] is None
    assert set(j["heat_loss"]) >= {"ok", "refusal", "values", "intervals", "grade", "n"}
    assert set(j["normal_year"]) >= {"ok", "refusal", "values", "intervals", "grade", "n"}
    assert "NaN" not in r.text


def test_now_running_since_comes_from_the_status_change(filled_copy):
    conn = sqlite3.connect(filled_copy)
    ts, = conn.execute("SELECT MAX(ts) FROM sample WHERE ts <= ?", (int(NOW.timestamp()),)).fetchone()
    conn.execute("UPDATE sample SET equipment_status = 1, status_changed_ts = ? WHERE ts = ?", (ts - 600, ts))
    conn.commit()
    conn.close()
    j = make_client(filled_copy, FakeCollector()).get("/api/now").json()
    assert j["state"]["running"] is True and j["state"]["ts"] == ts * 1000
    assert j["running_since"] == (ts - 600) * 1000
    later = NOW + timedelta(hours=3)  # three hours after the newest sample in the database
    stale = make_client(filled_copy, FakeCollector(last_event_ts=ts - 3 * 3600), now=later).get("/api/now").json()
    assert stale["state"]["fresh"] is False and stale["state"]["running"] is None and stale["running_since"] is None


def test_now_banner_for_sign_in_and_connection_down(filled_db):
    c = make_client(filled_db, FakeCollector(auth_failed=True, connected=False))
    b = c.get("/api/now").json()["banner"]
    assert b["level"] == "error" and "sign" in b["text"].lower()
    old = int(NOW.timestamp()) - 3 * 3600
    c = make_client(filled_db, FakeCollector(connected=False, last_event_ts=old), now=NOW + timedelta(hours=3))
    b = c.get("/api/now").json()["banner"]
    assert b["level"] == "error" and "connection down" in b["text"].lower()
    j = c.get("/api/health").json()
    assert j["connection"]["ongoing_outage"] is True and j["connection"]["silent_s"] >= 3600


def test_timeline_downsamples(client):
    r = client.get("/api/timeline", params={"start": "2027-01-04", "end": "2027-03-04"})
    assert r.status_code == 200
    j = r.json()
    s = j["series"]
    assert 1000 < len(s["ts"]) <= 5000
    assert len(s["indoor"]) == len(s["setpoint"]) == len(s["humidity"]) == len(s["ts"])
    assert len(j["weather"]["ts"]) <= 5000 and len(j["weather"]["ghi"]) == len(j["weather"]["ts"])
    assert j["bands"]["running"] and j["bands"]["night"]
    assert all(b["end"] > b["start"] for b in j["bands"]["running"] + j["bands"]["night"])
    assert "NaN" not in r.text


def test_timeline_short_window_has_run_bands_and_markers(filled_copy):
    client = make_client(filled_copy, FakeCollector())
    conn = sqlite3.connect(filled_copy)
    conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES ('2027-02-01','note','Sealed attic hatch','x',0)")
    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES ('2027-02-01','guests','',0,1)")
    conn.commit()
    conn.close()
    j = client.get("/api/timeline", params={"start": "2027-02-01", "end": "2027-02-02"}).json()
    assert j["step_s"] == 60 and len(j["series"]["ts"]) == 2 * 24 * 60
    assert [m["title"] for m in j["log"]] == ["Sealed attic hatch"]
    assert [t["tag"] for t in j["tags"]] == ["guests"]
    assert j["tz"] == "America/New_York"


def test_days_and_csv(client):
    j = client.get("/api/days", params={"start": "2027-02-01", "end": "2027-02-28"}).json()
    assert len(j["days"]) == 28
    d = j["days"][0]
    assert d["date"] == "2027-02-01" and "runtime_heat_min" in d and d["flags"] == [] and d["tags"] == []


def test_days_csv_header(client):
    r = client.get("/api/export/days.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(r.text)))
    assert rows[0] == ["date", *DAY_COLUMNS, "tags"]
    assert len(rows) > 50 and "nan" not in r.text.lower()


def test_samples_csv_and_range(client):
    r = client.get("/api/export/samples.csv", params={"start": "2027-01-04", "end": "2027-01-05"})
    rows = list(csv.reader(io.StringIO(r.text)))
    assert rows[0][:2] == ["ts_utc", "ts_local"] and "indoor_temp" in rows[0] and "mode_name" in rows[0]
    assert 1 < len(rows) < 2000 and rows[1][0].startswith("2027-01-04T")
    bad = client.get("/api/export/samples.csv", params={"start": "yesterday"})
    assert bad.status_code == 422 and "start" in bad.json()["detail"]
    assert client.get("/api/timeline", params={"start": "2027-02-02", "end": "2027-02-01"}).status_code == 422


# ---- first weeks: nothing on any page may show NaN or a traceback -------------------------------
def test_pages_with_empty_db(empty_client):
    paths = [p for p, _ in webapp.registered_pages()]
    assert {"/", "/timeline", "/days", "/log", "/health", "/settings"} <= set(paths)
    for path in paths:
        r = empty_client.get(path)
        assert r.status_code == 200, path
        assert "NaN" not in r.text and "Traceback" not in r.text, path
        assert 'src="/static/app.js"' in r.text and "cdn" not in r.text.lower(), path
    api = ["/api/now", "/api/timeline", "/api/days", "/api/health", "/api/settings", "/api/log", "/api/tags",
           "/api/export/days.csv", "/api/export/samples.csv"]
    for path in api:
        r = empty_client.get(path)
        assert r.status_code == 200, path
        assert "NaN" not in r.text and "Traceback" not in r.text, path
    now = empty_client.get("/api/now").json()
    assert now["state"] is None and now["heat_loss"]["ok"] is False
    assert now["heat_loss"]["message"].startswith("not enough data yet")
    assert now["banner"]["level"] == "info"
    h = empty_client.get("/api/health").json()
    assert h["last_raw_event"] is None and h["gaps"] == []


def test_pages_with_filled_db(client):
    for path, _ in webapp.registered_pages():
        r = client.get(path)
        assert r.status_code == 200 and "NaN" not in r.text
    h = client.get("/api/health").json()
    assert len(h["coverage"]) <= 90 and h["coverage"] and {m["kind"] for m in h["models"]} >= {"cp_heat", "cp_cool", "cp_5p"}
    assert all("NaN" not in json.dumps(m) for m in h["models"])


def test_static_echarts_is_vendored_and_docs_are_off(client):
    r = client.get("/static/echarts.min.js")
    assert r.status_code == 200 and len(r.content) > 500_000 and b'"5.5.1"' in r.content
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]


def test_errors_show_no_internals(filled_db, monkeypatch):
    c = make_client(filled_db, FakeCollector())

    def boom(*a, **k):
        raise RuntimeError("secret internal detail")

    from hvac.web import api_core

    monkeypatch.setattr(api_core, "build_now", boom)
    r = c.get("/api/now")
    assert r.status_code == 500 and "secret" not in r.text and "Traceback" not in r.text
    assert r.json()["detail"]
    r = c.get("/nope")
    assert r.status_code == 404 and "Traceback" not in r.text and "text/html" in r.headers["content-type"]
    assert c.get("/api/nope").json()["detail"] == "Not Found"


# ---- settings --------------------------------------------------------------------------------
def test_settings_roundtrip(data_dir):
    path = data_dir / "hvac.sqlite3"
    db.connect(path).close()
    c = make_client(path)
    j = c.get("/api/settings").json()
    assert set(j["settings"]) == set(config.DEFAULTS) and j["settings"]["web_host"] == "127.0.0.1"
    r = c.put("/api/settings", json={"lat": 38.45, "lon": "-84.94", "tz": "America/Chicago", "web_port": "9000", "rated_btuh_47": 36000})
    assert r.status_code == 200
    assert r.json()["restart_required"] == ["web_port", "tz"]
    s = c.get("/api/settings").json()["settings"]
    assert (s["lat"], s["lon"], s["tz"], s["web_port"], s["rated_btuh_47"]) == ("38.45", "-84.94", "America/Chicago", "9000", "36000")
    assert c.put("/api/settings", json={"lat": ""}).json()["settings"]["lat"] == ""


def test_settings_rejects_unknown_key_and_bad_number(data_dir):
    path = data_dir / "hvac.sqlite3"
    db.connect(path).close()
    c = make_client(path)
    for body in (
        {"nope": "1"},
        {"lat": "abc"}, {"lat": 91}, {"lon": float("inf")}, {"lat": True}, {"lat": None},
        {"web_port": "0"}, {"web_port": "70000"}, {"web_port": "80.5"},
        {"house_front_bearing": 400}, {"rated_btuh_47": -5},
        {"tz": "Mars/Olympus"}, {"ntfy_server": "ftp://x"}, {"ntfy_topic": "a b"}, {"web_host": ""},
    ):
        r = c.put("/api/settings", content=json.dumps(body, allow_nan=True), headers={"content-type": "application/json"})
        assert r.status_code == 422, body
        assert isinstance(r.json()["detail"], str)
    # one bad value stores nothing
    r = c.put("/api/settings", json={"lat": 38.0, "lon": 500})
    assert r.status_code == 422 and c.get("/api/settings").json()["settings"]["lat"] == ""
    assert c.put("/api/settings", content=b"[1]", headers={"content-type": "application/json"}).status_code == 422


def test_dates_follow_the_tz_setting(filled_db, tmp_path):
    import shutil

    copy = tmp_path / "hvac.sqlite3"
    shutil.copy(filled_db, copy)
    conn = db.connect(copy)
    config.set_setting(conn, "tz", "Pacific/Auckland")
    conn.close()
    c = make_client(copy, FakeCollector())
    assert c.get("/api/timeline", params={"start": "2027-02-01", "end": "2027-02-01"}).json()["tz"] == "Pacific/Auckland"
    j = c.get("/api/timeline", params={"start": "2027-02-01", "end": "2027-02-01"}).json()
    assert j["start"] == ms(pd.Timestamp("2027-01-31 11:00", tz="UTC"))  # Auckland midnight, UTC+13
    assert j["end"] - j["start"] == 24 * 3600 * 1000
    assert 'data-tz="Pacific/Auckland"' in c.get("/").text


# ---- log, tags, attachments -------------------------------------------------------------------
def test_log_crud(empty_client):
    c = empty_client
    r = c.post("/api/log", json={"date": "2027-02-01", "category": "insulation", "title": "Attic <b>R-49</b>", "details": "blown-in"})
    assert r.status_code == 201
    eid = r.json()["id"]
    assert [e["title"] for e in c.get("/api/log").json()["entries"]] == ["Attic <b>R-49</b>"]
    assert c.put(f"/api/log/{eid}", json={"title": "Attic R-60", "category": "air_sealing"}).json()["category"] == "air_sealing"
    assert c.get("/api/log", params={"category": "windows"}).json()["entries"] == []
    for bad in (
        {"date": "2027-13-01", "category": "note", "title": "x"}, {"date": "2027-02-01", "category": "bogus", "title": "x"},
        {"date": "2027-02-01", "category": "note", "title": "  "}, {"date": "2027-02-01", "category": "note"},
    ):
        assert c.post("/api/log", json=bad).status_code == 422, bad
    assert c.put("/api/log/999", json={"title": "x"}).status_code == 404
    assert c.delete(f"/api/log/{eid}").status_code == 200
    assert c.get("/api/log").json()["entries"] == [] and c.delete(f"/api/log/{eid}").status_code == 404


def _png():
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def test_attachment_upload_safety(data_dir, empty_client):
    c = empty_client
    eid = c.post("/api/log", json={"date": "2027-02-01", "category": "note", "title": "photos"}).json()["id"]
    r = c.post(f"/api/log/{eid}/attachments", files={"file": ("../../evil.py", b"print(1)", "text/x-python")})
    assert r.status_code == 201, r.text
    a = r.json()
    root = (data_dir / "attachments").resolve()
    row = one(data_dir / "hvac.sqlite3", "SELECT filename, path, size FROM attachment WHERE id=?", (a["id"],))
    stored = (data_dir / row[1]).resolve()
    assert stored.parent == root / str(eid) and stored.suffix == ".bin" and stored.read_bytes() == b"print(1)"
    assert len(stored.stem) == 36 and "evil" not in stored.name and ".." not in row[1]
    assert "/" not in row[0] and "\\" not in row[0] and row[2] == 8
    assert not list(root.parent.glob("evil*")) and not list(data_dir.parent.glob("evil*"))

    # a 26 MB upload is refused
    big = c.post(f"/api/log/{eid}/attachments", files={"file": ("big.pdf", b"x" * (26 * 1024 * 1024), "application/pdf")})
    assert big.status_code == 413
    assert len(list((root / str(eid)).iterdir())) == 1

    # a PDF downloads, a PNG shows inline; neither trusts the client's content type
    pdf = c.post(f"/api/log/{eid}/attachments", files={"file": ("report.PDF", b"%PDF-1.4 x", "text/html")}).json()
    d = c.get(f"/api/attachments/{pdf['id']}")
    assert d.status_code == 200 and d.content == b"%PDF-1.4 x"
    assert d.headers["content-disposition"].startswith("attachment") and "report.PDF" in d.headers["content-disposition"]
    png = c.post(f"/api/log/{eid}/attachments", files={"file": ("shot.png", _png(), "image/png")}).json()
    d = c.get(f"/api/attachments/{png['id']}")
    assert d.headers["content-type"] == "image/png" and d.headers["content-disposition"].startswith("inline")
    # an HTML/SVG file is never rendered by the browser
    svg = c.post(f"/api/log/{eid}/attachments", files={"file": ("x.svg", b"<svg onload=alert(1)>", "image/svg+xml")}).json()
    d = c.get(f"/api/attachments/{svg['id']}")
    assert d.headers["content-disposition"].startswith("attachment") and not d.headers["content-type"].startswith("image/")
    # listed with the entry; deleted from disk with it
    ent = c.get("/api/log").json()["entries"][0]
    assert {x["filename"] for x in ent["attachments"]} >= {"report.PDF", "shot.png"}
    path = data_dir / one(data_dir / "hvac.sqlite3", "SELECT path FROM attachment WHERE id=?", (png["id"],))[0]
    assert c.delete(f"/api/attachments/{png['id']}").status_code == 200 and not path.exists()
    assert c.get(f"/api/attachments/{png['id']}").status_code == 404
    assert c.delete(f"/api/log/{eid}").status_code == 200 and not (root / str(eid)).exists()
    assert c.post("/api/log/999/attachments", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 404


def test_chunked_oversize_upload_is_413_and_stores_nothing(data_dir, empty_client):
    """No Content-Length (chunked): the body limit still refuses it."""
    c = empty_client
    eid = c.post("/api/log", json={"date": "2027-02-01", "category": "note", "title": "t"}).json()["id"]

    def body():
        yield b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\nContent-Type: application/octet-stream\r\n\r\n'
        for _ in range(27):
            yield b"x" * (1024 * 1024)
        yield b"\r\n--B--\r\n"

    r = c.post(f"/api/log/{eid}/attachments", content=body(), headers={"content-type": "multipart/form-data; boundary=B"})
    assert r.status_code == 413 and "too large" in r.json()["detail"]
    assert not list((data_dir / "attachments").rglob("*.bin"))


def test_json_endpoints_have_a_small_body_limit(empty_client):
    r = empty_client.post("/api/log", json={"date": "2027-02-01", "category": "note", "title": "x", "details": "y" * 2_000_000})
    assert r.status_code == 413


def test_cross_site_writes_are_refused(empty_client):
    body = {"date": "2027-02-01", "category": "note", "title": "x"}
    r = empty_client.post("/api/log", json=body, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = empty_client.post("/api/log", json=body, headers={"origin": "http://testserver"})
    assert r.status_code == 201


def test_tag_accept_dismiss(data_dir, empty_client):
    c = empty_client
    conn = sqlite3.connect(data_dir / "hvac.sqlite3")
    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES ('2027-02-02','windows_open','',1,NULL)")
    conn.execute("INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES ('2027-02-03','cooking','',1,NULL)")
    conn.commit()
    r = c.post("/api/tags", json={"date": "2027-02-01", "tag": "guests", "note": "party"})
    assert r.status_code == 201
    got = {(t["date"], t["tag"]): t for t in c.get("/api/tags", params={"start": "2027-02-01", "end": "2027-02-28"}).json()["tags"]}
    assert got[("2027-02-01", "guests")]["state"] == "accepted" and got[("2027-02-01", "guests")]["note"] == "party"
    assert got[("2027-02-02", "windows_open")]["state"] == "suggested"
    assert c.post("/api/tags/2027-02-02/windows_open/accept").json()["state"] == "accepted"
    assert c.post("/api/tags/2027-02-03/cooking/dismiss").json()["state"] == "dismissed"
    rows = dict(conn.execute("SELECT tag, accepted FROM day_tag").fetchall())
    assert rows == {"guests": 1, "windows_open": 1, "cooking": 0}
    assert c.post("/api/tags/2027-02-09/cooking/accept").status_code == 404
    assert c.delete("/api/tags/2027-02-01/guests").status_code == 200
    assert c.delete("/api/tags/2027-02-01/guests").status_code == 404
    for bad in ({"date": "2027-02-30", "tag": "guests"}, {"date": "2027-02-01", "tag": "party"}, {"date": "2027-02-01"}):
        assert c.post("/api/tags", json=bad).status_code == 422, bad
    assert c.post("/api/tags/2027-02-01/party/accept").status_code == 422
    # a re-tag of a dismissed suggestion accepts it with the new note
    c.post("/api/tags", json={"date": "2027-02-03", "tag": "cooking", "note": "roast"})
    assert conn.execute("SELECT accepted, note FROM day_tag WHERE tag='cooking'").fetchone() == (1, "roast")
    conn.close()


# ---- the render_result helper ------------------------------------------------------------------
def test_render_result():
    ok = AnalysisResult(kind="k", ok=True, n=40, grade="B", values={"a": 1.5, "b": float("nan")}, intervals={"a": (1.0, 2.0), "b": (float("nan"), 1.0)})
    out = webapp.render_result(ok)
    assert out["ok"] is True and out["grade"] == "B" and out["n"] == 40
    assert out["values"] == {"a": 1.5, "b": None} and out["intervals"] == {"a": [1.0, 2.0]}
    no = webapp.render_result(AnalysisResult.refuse("k", "only 9 usable days (need 14)", n=9))
    assert no["ok"] is False and no["refusal"] == "only 9 usable days (need 14)"
    assert no["message"] == "not enough data yet: only 9 usable days (need 14)" and no["values"] == {} and no["grade"] == "insufficient"
    assert webapp.render_result(AnalysisResult.refuse("k", "not enough data: 3 days"))["message"] == "not enough data: 3 days"
    assert webapp.render_result(None)["message"].startswith("not enough data yet")
    json.dumps(out, allow_nan=False)


def test_register_router_adds_nav_entry(data_dir, monkeypatch):
    from fastapi import APIRouter

    monkeypatch.setattr(webapp, "_ROUTERS", list(webapp._ROUTERS))
    monkeypatch.setattr(webapp, "_PAGES", list(webapp._PAGES))
    r = APIRouter()

    @r.get("/api/extra")
    def extra():
        return {"x": float("nan")}

    webapp.register_router(r, ("/extra", "Extra"))
    webapp.register_router(r, ("/extra", "Extra"))
    assert webapp.registered_pages().count(("/extra", "Extra")) == 1
    db.connect(data_dir / "hvac.sqlite3").close()
    c = make_client(data_dir / "hvac.sqlite3")
    assert c.get("/api/extra").json() == {"x": None}  # NaN never reaches the wire


# ---- serving from the runner --------------------------------------------------------------------
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _get(port, path="/api/health"):
    async with aiohttp.ClientSession() as http:
        async with http.get(f"http://127.0.0.1:{port}{path}") as r:
            return r.status, await r.text()


async def test_web_job_serves_on_the_configured_port_and_stops_cleanly(data_dir):
    port = _free_port()
    conn = db.connect()
    config.set_setting(conn, "web_port", str(port))
    conn.close()
    ctx = runner.AppContext(conn_factory=db.connect, http=None, collector=None, stop=asyncio.Event())
    task = asyncio.create_task(webapp.web_job(ctx))
    status = None
    for _ in range(100):
        await asyncio.sleep(0.05)
        try:
            status, text = await _get(port)
            break
        except aiohttp.ClientConnectionError:
            continue
    assert status == 200 and "coverage" in text
    ctx.stop.set()
    await asyncio.wait_for(task, 6)
    with pytest.raises(aiohttp.ClientConnectionError):
        await _get(port)


def test_web_job_binds_loopback_by_default_and_env_overrides(data_dir, monkeypatch):
    conn = db.connect()
    assert webapp.bind_address(conn)[0] == "127.0.0.1"
    monkeypatch.setenv("HVAC_WEB_HOST", "0.0.0.0")
    assert webapp.bind_address(conn)[0] == "0.0.0.0"
    conn.close()


async def test_web_job_port_in_use_is_an_error_the_supervisor_can_restart(data_dir):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        conn = db.connect()
        config.set_setting(conn, "web_port", str(s.getsockname()[1]))
        conn.close()
        ctx = runner.AppContext(conn_factory=db.connect, http=None, collector=None, stop=asyncio.Event())
        with pytest.raises(RuntimeError, match="web server"):
            await asyncio.wait_for(webapp.web_job(ctx), 6)


def test_run_all_includes_the_web_job_only_with_web():
    assert "web" in runner._web_jobs(True) and runner._web_jobs(False) == {}


async def test_oversize_upload_is_cut_off_on_a_real_server(data_dir):
    """A real socket, a streamed body with no Content-Length: the server stops reading and answers 413."""
    port = _free_port()
    conn = db.connect()
    config.set_setting(conn, "web_port", str(port))
    conn.close()
    ctx = runner.AppContext(conn_factory=db.connect, http=None, collector=None, stop=asyncio.Event())
    task = asyncio.create_task(webapp.web_job(ctx))
    base = f"http://127.0.0.1:{port}"
    sent = {"mb": 0}

    async def body():
        yield b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\nContent-Type: application/octet-stream\r\n\r\n'
        for _ in range(120):
            sent["mb"] += 1
            yield b"x" * (1024 * 1024)
            await asyncio.sleep(0)
        yield b"\r\n--B--\r\n"

    try:
        async with aiohttp.ClientSession() as http:
            for _ in range(100):
                try:
                    async with http.post(f"{base}/api/log", json={"date": "2027-02-01", "category": "note", "title": "t"}) as r:
                        entry = await r.json()
                    break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.05)
            status = None
            try:
                async with http.post(f"{base}/api/log/{entry['id']}/attachments", data=body(), headers={"content-type": "multipart/form-data; boundary=B"}) as r:
                    status = r.status
            except (aiohttp.ClientError, ConnectionError):
                pass  # the server may close the connection before the client has finished writing
        assert status in (413, None) and sent["mb"] < 120
        assert not list((data_dir / "attachments").rglob("*.bin"))
    finally:
        ctx.stop.set()
        await asyncio.wait_for(task, 6)


def test_the_web_package_never_talks_to_the_cloud():
    """Only api_control.py may invoke hvac.cloud.control; all other web modules remain strictly read-only."""
    import re
    from pathlib import Path

    root = Path(webapp.__file__).parent
    for path in root.glob("*.py"):
        if path.name == "api_control.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"hvac\.cloud(?!\.parse\b)|^\s*(import|from)\s+(aiohttp|requests|httpx|websockets?)\b|send_str|\.collector\.client", source, re.M), path.name
    for path in (root / "static").glob("app.js"):
        js = path.read_text(encoding="utf-8")
        assert "innerHTML" not in js and not re.search(r"https?://", js.replace("http://localhost", ""))


def test_now_compares_today_with_yesterday_only_when_yesterday_was_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    c = db.connect()
    config.set_setting(c, "tz", "UTC")
    tz = ZoneInfo("UTC")
    now = pd.Timestamp("2027-01-03 06:00", tz="UTC")
    assert api_core._today(c, tz, now, None)["yesterday"] is None
    start = int(pd.Timestamp("2027-01-02", tz="UTC").timestamp())
    with c:
        for i in range(0, 24 * 60, 5):   # running for the first ten minutes of every hour
            c.execute("INSERT INTO sample(ts, mode, equipment_status) VALUES (?,1,?)", (start + i * 60, 1 if i % 60 < 10 else 0))
    got = api_core._today(c, tz, now, None)["yesterday"]
    c.close()
    assert got["runtime_min"] == pytest.approx(240, abs=5) and got["by_now_min"] == pytest.approx(60, abs=5)


def test_the_app_can_be_added_to_a_phone_home_screen():
    from pathlib import Path

    static = Path(webapp.__file__).parent / "static"
    manifest = json.loads((static / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["theme_color"] == "#06090F"
    for icon in manifest["icons"]:
        assert (static / icon["src"].rsplit("/", 1)[1]).read_bytes().startswith(b"\x89PNG")


def test_settings_secret_masking_and_new_keys(data_dir):
    path = data_dir / "hvac.sqlite3"
    db.connect(path).close()

    class DummyHttp:
        def post(self, *a, **kw):
            class Resp:
                status = 200
                async def __aenter__(self): return self
                async def __aexit__(self, *e): return False
                async def text(self): return "ok"
            return Resp()

    app = webapp.create_app(
        runner.AppContext(conn_factory=lambda: db.connect(path), http=DummyHttp(), collector=None, stop=asyncio.Event()),
        now=lambda: NOW,
    )
    c = TestClient(app, raise_server_exceptions=False)
    j0 = c.get("/api/settings").json()
    assert j0["ntfy_topic_set"] is False and j0["sensor_token_set"] is False

    r = c.put("/api/settings", json={
        "housing_type": "manufactured_hud",
        "heartbeat_url": "https://hc-ping.com/00000000-0000-0000-0000-000000000000",
        "ntfy_topic": "private-topic-123",
        "sensor_token": "private-sensor-456",
    })
    assert r.status_code == 200, r.text
    rj = r.json()
    assert rj["ntfy_topic_set"] is True and rj["sensor_token_set"] is True
    assert rj["settings"]["ntfy_topic"] == "" and rj["settings"]["sensor_token"] == ""
    assert "private-topic-123" not in r.text and "private-sensor-456" not in r.text

    g = c.get("/api/settings")
    assert "private-topic-123" not in g.text and "private-sensor-456" not in g.text
    gj = g.json()
    assert gj["ntfy_topic_set"] is True and gj["sensor_token_set"] is True
    assert gj["settings"]["housing_type"] == "manufactured_hud"

    # Blank PUT without clear_* preserves stored secrets
    r2 = c.put("/api/settings", json={"ntfy_topic": "", "sensor_token": "", "housing_type": ""})
    assert r2.status_code == 200
    conn = db.connect(path)
    assert config.get_setting(conn, "ntfy_topic") == "private-topic-123"
    assert config.get_setting(conn, "sensor_token") == "private-sensor-456"
    assert config.get_setting(conn, "housing_type") == "site_built"
    conn.close()

    # Test alert response never leaks the ntfy topic name
    ta = c.post("/api/alerts/test")
    assert ta.status_code == 200 and ta.json()["sent"] is True
    assert "private-topic-123" not in ta.text
    assert ta.json()["message"] == "Test alert sent to your configured ntfy topic. Check your phone."

    # Explicit clear_* wipes stored secrets
    r3 = c.put("/api/settings", json={
        "ntfy_topic": "", "clear_ntfy_topic": True,
        "sensor_token": "", "clear_sensor_token": True,
    })
    assert r3.status_code == 200 and r3.json()["ntfy_topic_set"] is False and r3.json()["sensor_token_set"] is False
    conn = db.connect(path)
    assert config.get_setting(conn, "ntfy_topic") == "" and config.get_setting(conn, "sensor_token") == ""
    conn.close()

    # Invalid values return 422
    for bad in (
        {"housing_type": "igloo"},
        {"heartbeat_url": "ftp://bad.example"},
        {"sensor_token": "x" * 129},
    ):
        assert c.put("/api/settings", json=bad).status_code == 422, bad


def test_webp_magic_check_and_report_picked_system(data_dir, empty_client):
    c = empty_client
    eid = c.post("/api/log", json={"date": "2027-02-01", "category": "note", "title": "webp"}).json()["id"]
    good_webp = b"RIFF\x18\x00\x00\x00WEBPVP8 " + b"\x00" * 16
    a_ok = c.post(f"/api/log/{eid}/attachments", files={"file": ("photo.webp", good_webp, "image/webp")}).json()
    d_ok = c.get(f"/api/attachments/{a_ok['id']}")
    assert d_ok.headers["content-type"] == "image/webp" and d_ok.headers["content-disposition"].startswith("inline")

    bad_webp = c.post(f"/api/log/{eid}/attachments", files={"file": ("fake.webp", b"<html>nope</html>", "image/webp")}).json()
    d_bad = c.get(f"/api/attachments/{bad_webp['id']}")
    assert d_bad.headers["content-type"] == "application/octet-stream"
    assert d_bad.headers["content-disposition"].startswith("attachment")

    assert "/report" in webapp._PICKED_PAGES
    rep = c.get("/report")
    assert rep.status_code == 200 and 'data-explain-set="tech"' in rep.text and "/static/report.js" in rep.text


def test_no_inline_scripts_no_innerhtml_no_bom_no_pii_and_aria_charts():
    import re
    from pathlib import Path

    root = Path(webapp.__file__).parent
    assert not (root / "static" / "health_weather.js").exists()

    # 1. Zero inline <script> without src= across ALL templates, plus ARIA labels on all ECharts containers
    chart_ids = {
        "day-chart", "rm-chart", "tl-chart", "days-chart", "h-coverage", "perf-scatter", "cool-chart",
        "sun-profile", "sun-cool-profile", "sun-walls", "hum-scatter", "cold-scatter", "cold-forecast",
        "hot-scatter", "hot-forecast", "cmp-chart",
    }
    seen_charts = set()
    for tpl in sorted((root / "templates").glob("*.html")):
        raw = tpl.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {tpl.name}"
        html = raw.decode("utf-8")
        for m in re.finditer(r"<script\b([^>]*)>", html, re.I):
            assert re.search(r"\bsrc\s*=", m.group(1), re.I), f"inline <script> without src= in {tpl.name}: {m.group(0)}"
        for cid in chart_ids:
            m = re.search(rf'<div\b[^>]*\bid="{re.escape(cid)}"[^>]*>', html)
            if m:
                tag = m.group(0)
                assert 'role="img"' in tag and re.search(r'aria-label="[^"]+"', tag), f"missing ARIA on #{cid} in {tpl.name}"
                seen_charts.add(cid)
    assert seen_charts == chart_ids

    # 2. Zero innerHTML in all static/*.js (excluding vendored echarts.min.js), plus no BOM and no leaked PII
    for js_path in sorted((root / "static").glob("*.js")):
        raw = js_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {js_path.name}"
        if js_path.name == "echarts.min.js":
            continue
        js = raw.decode("utf-8")
        assert "innerHTML" not in js, f"innerHTML found in {js_path.name}"

    from test_repo_hygiene import find_pii_hits

    for p in [*root.glob("*.py"), *(root / "templates").glob("*.html"), *(root / "static").glob("*.js"), *(root / "static").glob("*.css")]:
        if p.name == "echarts.min.js":
            continue
        txt = p.read_text(encoding="utf-8")
        hits = find_pii_hits(txt)
        assert not hits, f"PII {hits!r} found in {p.name}"
