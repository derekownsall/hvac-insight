"""The "Electric bills" page and its API, and the cost helper (price, the heat pump's power draw, dollars)."""
import asyncio
from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient

import billpdf
from billpdf import make_pdf
from hvac import bills, config, cost, db, runner, tariff
from hvac.analysis import engine
from hvac.analysis.stats import AnalysisResult
from hvac.web import app as webapp

TODAY = date(2027, 1, 15)
PDF = {"Content-Type": "application/pdf"}

@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    db.connect(p).close()
    return p

@pytest.fixture
def client(path):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    now = datetime(2027, 1, 15, 12, tzinfo=timezone.utc)
    return TestClient(webapp.create_app(ctx, now=lambda: now), raise_server_exceptions=False)

def bill(**over):
    out = {"start_date": "2026-11-03", "end_date": "2026-12-04", "kwh": 1210, "total": 149.51, "energy_charges": 127.05,
           "fixed_charges": 14.0, "price_per_kwh": 0.11}
    out.update(over)
    return out

# ---- the page and reading a PDF -----------------------------------------------------------------------------------------
def test_page_is_in_the_nav_and_renders(client):
    r = client.get("/bills")
    assert r.status_code == 200
    assert 'href="/bills"' in r.text and "Electric bills" in r.text
    for name in ("bills.js", "bills.css"):
        assert f"/static/{name}" in r.text
        assert client.get(f"/static/{name}").status_code == 200

def test_reading_a_pdf_stores_nothing(client, path, tmp_path):
    before = sorted(p.name for p in tmp_path.rglob("*") if "sqlite" not in p.name)
    r = client.post("/api/bills/read", content=make_pdf(billpdf.SIMPLE), headers=PDF)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["fields"]["kwh"]["value"] == 1210 and j["fields"]["kwh"]["lines"]
    assert "9988776655" not in r.text and "Sample" not in r.text
    assert client.get("/api/bills").json()["bills"] == []
    assert sorted(p.name for p in tmp_path.rglob("*") if "sqlite" not in p.name) == before

def test_a_refused_pdf_says_why(client):
    r = client.post("/api/bills/read", content=b"not a pdf at all", headers=PDF)
    assert r.status_code == 422 and "not a PDF" in r.json()["detail"]

def test_reading_needs_a_pdf_body_and_this_site(client):
    data = make_pdf(billpdf.SIMPLE)
    assert client.post("/api/bills/read", content=data, headers={"Content-Type": "text/plain"}).status_code == 415
    r = client.post("/api/bills/read", content=data, headers={**PDF, "Origin": "http://evil.example"})
    assert r.status_code == 403

def test_a_large_pdf_passes_the_general_limit_but_not_its_own(client):
    padded = make_pdf(billpdf.SIMPLE) + b"\n%" + b"x" * (2 * 1024 * 1024)
    assert client.post("/api/bills/read", content=padded, headers=PDF).status_code == 200
    huge = b"%PDF-1.4\n" + b"x" * (bills.MAX_PDF_BYTES + 2 * 1024 * 1024)
    assert client.post("/api/bills/read", content=huge, headers=PDF).status_code == 413

# ---- saving, listing, deleting ------------------------------------------------------------------------------------------
def test_save_list_and_delete(client, path):
    r = client.post("/api/bills", json=bill())
    assert r.status_code == 201, r.text
    saved = r.json()["bill"]
    assert saved["price_per_kwh"] == 0.11 and r.json()["overlaps"] == []
    conn = db.connect(path)
    assert conn.execute("SELECT confirmed FROM bill").fetchone()[0] == 1
    conn.close()
    j = client.get("/api/bills").json()
    assert [b["id"] for b in j["bills"]] == [saved["id"]] and j["overlaps"] == []
    assert client.delete(f"/api/bills/{saved['id']}").status_code == 200
    assert client.delete(f"/api/bills/{saved['id']}").status_code == 404
    assert client.get("/api/bills").json()["bills"] == []

def test_typed_in_bill_with_blanks(client):
    r = client.post("/api/bills", json={"start_date": "2026-11-03", "end_date": "2026-12-04", "kwh": 1000,
                                        "energy_charges": 120, "total": None, "price_per_kwh": ""})
    assert r.status_code == 201, r.text
    saved = r.json()["bill"]
    assert saved["price_per_kwh"] == pytest.approx(0.12) and saved["total"] is None

@pytest.mark.parametrize("over", [
    {"start_date": "2026-02-30"}, {"end_date": "2026-11-03"}, {"end_date": "2027-11-03"}, {"kwh": -1}, {"kwh": "lots"},
    {"price_per_kwh": 50}, {"total": True}, {"account_number": "123"},
    {"kwh": None, "total": None, "energy_charges": None, "fixed_charges": None, "price_per_kwh": None},
])
def test_bad_bills_are_refused(client, over):
    assert client.post("/api/bills", json=bill(**over)).status_code == 422

def test_overlapping_periods_are_warned_about_but_shared_read_dates_are_not(client):
    a = client.post("/api/bills", json=bill()).json()["bill"]["id"]
    r = client.post("/api/bills", json=bill(start_date="2026-12-04", end_date="2027-01-05"))
    assert r.json()["overlaps"] == []
    c = client.post("/api/bills", json=bill(start_date="2026-11-20", end_date="2026-12-01"))
    assert c.json()["overlaps"] == [a]
    assert client.get("/api/bills").json()["overlaps"] == [[a, c.json()["bill"]["id"]]]

# ---- the price and where it came from ---------------------------------------------------------------------------------------
def test_price_source(client, path):
    assert client.get("/api/bills").json()["price"] is None
    conn = db.connect(path)
    config.set_setting(conn, "electricity_price", "0.2")
    assert tariff.price_with_source(conn, TODAY) == (0.2, "setting", None)
    conn.close()
    assert "Settings" in client.get("/api/bills").json()["price"]["source"]
    client.post("/api/bills", json=bill())
    p = client.get("/api/bills").json()["price"]
    assert p["price"] == 0.11 and "latest bill" in p["source"] and "2026-12-04" in p["source"]
    client.post("/api/bills", json=bill(start_date="2027-01-05", end_date="2027-02-04", price_per_kwh=0.13))
    p = client.get("/api/bills").json()["price"]
    assert p["price"] == 0.13 and "covers today" in p["source"]

# ---- the heat pump's power draw and dollars ------------------------------------------------------------------------------------
def rated(conn, **extra):
    for k, v in {"rated_btuh_47": "26000", "rated_btuh_5": "21600", "hspf2": "9.7", "cop_5f": "1.9", **extra}.items():
        config.set_setting(conn, k, v)

def measured(conn, minutes, watts=1500.0, aux=0):
    t0 = 1_800_000_000
    with conn:
        conn.execute("INSERT INTO cycle(start_ts, end_ts, mode, aux) VALUES (?,?,'heat',?)", (t0, t0 + minutes * 60, aux))
        for i in range(minutes):
            conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?,'heat_pump',?)", (t0 + i * 60, watts))
            conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?,'air_handler',?)", (t0 + i * 60 + 5, 100.0))
        conn.execute("INSERT INTO power(ts, circuit, watts) VALUES (?,'heat_pump',?)", (t0 + 10**6, 5.0))  # idle: not counted

def test_power_draw_is_unknown_without_ratings_or_readings(conn):
    assert cost.power_draw(conn) is None

def test_power_draw_from_the_ratings_is_labelled_rough(conn):
    rated(conn)
    d = cost.power_draw(conn)
    assert d["kw"] == pytest.approx(26000 / 9.7 / 1000) and d["rough"] and "rough estimate" in d["source"]
    config.set_setting(conn, "hspf2", "")
    d = cost.power_draw(conn)
    assert d["kw"] == pytest.approx(21600 / (1.9 * 3.412142) / 1000) and d["rough"]

def test_measured_power_wins_over_the_ratings(conn):
    rated(conn)
    measured(conn, 120)
    d = cost.power_draw(conn)
    # 2h of readings without outdoor temperature span wins over ratings but stays marked rough until >=3h & >=10 F span.
    assert d["kw"] == pytest.approx(1.6) and d["rough"] and "measured" in d["source"]

def test_too_few_readings_or_only_backup_heat_fall_back(conn):
    rated(conn)
    measured(conn, 10)
    measured(conn, 120, watts=9000.0, aux=1)
    assert cost.power_draw(conn)["rough"]

def normal_year_result(conn, hours=1000.0):
    result = AnalysisResult(kind="normal_year", ok=True, n=30, grade="B", values={"heating_hours": hours},
                            intervals={"heating_hours": (hours * 0.9, hours * 1.1)}, metrics={}, details={})
    engine._save(conn, "normal_year", result, 1_793_000_000, 1_798_000_000, 1_798_000_000)


def test_typical_year_cost_needs_price_power_and_hours(conn):
    out = cost.typical_year(conn, TODAY)
    assert not out["ok"] and "price" in out["reason"]
    config.set_setting(conn, "electricity_price", "0.10")
    out = cost.typical_year(conn, TODAY)
    assert not out["ok"] and "power" in out["reason"]
    rated(conn)
    out = cost.typical_year(conn, TODAY)
    assert not out["ok"] and "not run" in out["reason"]
    normal_year_result(conn)
    out = cost.typical_year(conn, TODAY)
    kw = 26000 / 9.7 / 1000
    assert out["ok"] and out["rough"]
    assert out["dollars"] == pytest.approx(1000 * kw * 0.10)
    assert out["interval"] == pytest.approx([900 * kw * 0.10, 1100 * kw * 0.10])
    assert out["kwh"] == pytest.approx(1000 * kw)

def test_rate_for_other_pages(client, path):
    assert client.get("/api/bills/rate").json() == {"rate": None}
    conn = db.connect(path)
    rated(conn)
    config.set_setting(conn, "electricity_price", "0.10")
    conn.close()
    rate = client.get("/api/bills/rate").json()["rate"]
    assert rate["per_hour"] == pytest.approx(26000 / 9.7 / 1000 * 0.10) and rate["rough"]
    for page in ("/whatif", "/compare"):
        assert "/static/costs.js" in client.get(page).text
    assert client.get("/static/costs.js").status_code == 200

def test_usage_beside_heating_hours(client, path):
    import json

    conn = db.connect(path)
    with conn:
        for day, minutes, coverage in (("2026-11-03", 120, 100), ("2026-11-04", 240, 99), ("2026-11-05", 600, 40),
                                       ("2026-12-04", 999, 100)):   # the read date belongs to the next bill
            conn.execute("INSERT INTO day(date, data_json, coverage_pct) VALUES (?,?,?)",
                         (day, json.dumps({"runtime_heat_min": minutes}), coverage))
    conn.close()
    client.post("/api/bills", json=bill())
    client.post("/api/bills", json=bill(start_date="2026-09-03", end_date="2026-10-03"))
    rows = client.get("/api/bills").json()["usage"]
    assert rows[0] == {"start_date": "2026-11-03", "end_date": "2026-12-04", "days": 31, "kwh": 1210,
                       "kwh_per_day": pytest.approx(1210 / 31), "heating_hours": 6.0, "data_days": 2,
                       "heating_hours_per_day": 3.0}
    assert rows[1]["data_days"] == 0 and rows[1]["heating_hours"] is None


def test_smarthub_csv_over_1_2mb_succeeds_and_rejects_binary(client):
    from datetime import timedelta

    # Build a >1.25 MB SmartHub daily usage CSV export (previously rejected at 1 MB by _Guard with 413)
    header = "Meter,Service Location,Date,Usage (kWh),Notes\n"
    pad = "SmartHub Meter Export Row - Standard Residential Tariff Schedule A" * 38
    base_day = date(2025, 1, 1)
    lines = [header]
    for i in range(520):
        d = (base_day + timedelta(days=i)).isoformat()
        lines.append(f"100200,{pad},{d},{28.5 + (i % 15):.2f},Verified\n")
    payload = "".join(lines).encode("utf-8")
    assert len(payload) > 1_250_000

    r = client.post("/api/bills/smarthub", content=payload, headers={"Content-Type": "text/csv"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["granularity"] == "daily" and j["days"] == 520 and j["total_kwh"] > 10_000

    bad = client.post("/api/bills/smarthub", content=b"Date,kWh\x00\x00binary\n2026-01-01,10\n", headers={"Content-Type": "text/csv"})
    assert bad.status_code == 422 and "binary" in bad.json()["detail"].lower()
