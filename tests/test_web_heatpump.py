"""The "Your heat pump" page and its API, and the `specs` command. ENERGY STAR is replaced by the recorded fixture."""
import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hvac import cli, config, db, runner
from hvac import equipment_specs as specs
from hvac.analysis import engine
from hvac.web import app as webapp

FIXTURE = Path(__file__).parent / "fixtures" / "energystar_mvp24.json"
OUTDOOR, INDOOR, AHRI = "MVP-24-HP-C-230A00-O", "MVP-24-HP-MUAH-230A00-O", "216032536"


@pytest.fixture
def energystar(monkeypatch):
    """ENERGY STAR answers with the recorded records (filtered like the real query would be); every ask is recorded."""
    asked = []

    async def fake_get_json(http, params):
        asked.append(params)
        return json.loads(FIXTURE.read_text(encoding="utf-8"))

    monkeypatch.setattr(specs, "_get_json", fake_get_json)
    return asked


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    db.connect(p).close()
    return p


def client(path):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None, stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx), raise_server_exceptions=False)


def setting(path, key):
    conn = db.connect(path)
    try:
        return config.get_setting(conn, key)
    finally:
        conn.close()


def hand_entered(path):
    conn = db.connect(path)
    for k, v in (("rated_btuh_47", "26000"), ("rated_btuh_17", "20800"), ("rated_btuh_5", "21600")):
        config.set_setting(conn, k, v)
    conn.close()


# ---- the page ------------------------------------------------------------------------------------------------------------
def test_page_is_in_the_nav_and_renders(path):
    r = client(path).get("/heatpump")
    assert r.status_code == 200
    assert 'href="/heatpump"' in r.text and "Your heat pump" in r.text
    assert "/static/heatpump.js" in r.text and 'id="hp-lookup"' in r.text
    assert client(path).get("/static/heatpump.js").status_code == 200
    assert client(path).get("/static/heatpump.css").status_code == 200


def test_get_with_nothing_stored(path):
    j = client(path).get("/api/heatpump").json()
    assert j["current"]["source"] == "none" and j["answer"] is None
    assert j["prefill"] == ""
    assert j["product_finder_url"] == "https://www.energystar.gov/productfinder"
    assert "does not report" in j["hints"]["note"] or "No device record" in j["hints"]["note"]


def test_get_with_hand_entered_capacities(path):
    hand_entered(path)
    j = client(path).get("/api/heatpump").json()
    assert j["current"]["source"] == "entered"
    assert j["answer"] == "The heat pump: 26,000 BTU/h of heat at 47 °F, 20,800 at 17 °F, 21,600 at 5 °F."
    assert j["prefill"] == ""  # no outdoor model stored, so nothing is guessed
    rows = {r["key"]: r for r in j["table"]}
    assert rows["rated_btuh_47"]["value"] == 26000 and rows["seer2"]["value"] is None
    assert rows["rated_btuh_17"]["meaning"].startswith("Heat in a hard freeze: 80%")


def test_lookup_returns_the_pairings(path, energystar):
    r = client(path).post("/api/heatpump/lookup", json={"model": " mvp-24-hp-c-230a00-o "})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["model"] == OUTDOOR and len(j["rows"]) > 1
    assert any(row["indoor_model"] == INDOOR and AHRI in row["ahri_refs"] for row in j["rows"])
    assert energystar and OUTDOOR in energystar[0]["$where"]
    assert setting(path, "rated_btuh_47") == ""  # a lookup stores nothing


def test_lookup_refuses_a_bad_model_without_asking(path, energystar):
    r = client(path).post("/api/heatpump/lookup", json={"model": "x' or '1'='1"})
    assert r.status_code == 422 and "model number" in r.json()["detail"]
    assert energystar == []


def test_lookup_when_energystar_cannot_be_reached(path, monkeypatch):
    async def down(http, params):
        raise specs.SpecsError("could not reach ENERGY STAR (no route); check the internet connection and try again")

    monkeypatch.setattr(specs, "lookup", lambda model, http=None: down(None, None))
    r = client(path).post("/api/heatpump/lookup", json={"model": OUTDOOR})
    assert r.status_code == 502 and "could not reach ENERGY STAR" in r.json()["detail"]


def test_apply_stores_the_chosen_pairing_and_marks_the_model(path, energystar):
    hand_entered(path)
    conn = db.connect(path)
    config.set_setting(conn, "rated_btuh_5", "21000")  # differs from the record, so the model must be recomputed
    conn.close()
    r = client(path).post("/api/heatpump/apply", json={"model": OUTDOOR, "indoor": INDOOR, "ahri": AHRI})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["current"]["source"] == "record" and j["current"]["ahri_ref"] == AHRI
    assert j["answer"].startswith("MRCOOL MVP Series, 2 tons: 26,000 BTU/h of heat at 47 °F")
    assert j["prefill"] == OUTDOOR
    assert setting(path, "rated_btuh_5") == "21600" and setting(path, "hspf2") == "9.7"
    assert setting(path, "specs_source").startswith(f"ENERGY STAR certified record, AHRI {AHRI}, retrieved ")
    conn = db.connect(path)
    assert "rc_heat" in engine.stale_kinds(conn)
    conn.close()
    assert j["recompute"] is True


def test_apply_with_an_unknown_pairing_is_404(path, energystar):
    r = client(path).post("/api/heatpump/apply", json={"model": OUTDOOR, "indoor": "NOPE-1", "ahri": "1"})
    assert r.status_code == 404
    assert setting(path, "rated_btuh_47") == ""


def test_apply_needs_the_ahri_number_when_the_indoor_unit_is_ambiguous(path, energystar):
    r = client(path).post("/api/heatpump/apply", json={"model": OUTDOOR, "indoor": "MCMP1824BOTB"})
    assert r.status_code == 404 and "AHRI" in r.json()["detail"]


def test_apply_refuses_bad_input(path, energystar):
    c = client(path)
    assert c.post("/api/heatpump/apply", json={"model": OUTDOOR}).status_code == 422
    assert c.post("/api/heatpump/apply", json={"model": 5, "indoor": INDOOR}).status_code == 422


# ---- the command ----------------------------------------------------------------------------------------------------------
def test_cli_lookup_lists_the_pairings(path, energystar, capsys):
    assert cli.main(["specs", "lookup", OUTDOOR]) == 0
    out = capsys.readouterr().out
    assert INDOOR in out and AHRI in out and "26,000" in out and "pairings" in out


def test_cli_lookup_with_no_match(path, monkeypatch, capsys):
    async def none(http, params):
        return []

    monkeypatch.setattr(specs, "_get_json", none)
    assert cli.main(["specs", "lookup", "ABC-123"]) == 1
    assert "No ENERGY STAR record" in capsys.readouterr().out


def test_cli_lookup_bad_model(path, energystar, capsys):
    assert cli.main(["specs", "lookup", "a%b"]) == 2
    assert energystar == []


def test_cli_apply_prints_what_it_stored(path, energystar, capsys):
    assert cli.main(["specs", "apply", OUTDOOR, "--indoor", INDOOR]) == 0
    out = capsys.readouterr().out
    assert "rated_btuh_47 = 26000" in out and "hspf2 = 9.7" in out and f"AHRI {AHRI}" in out
    assert setting(path, "outdoor_model") == OUTDOOR


def test_cli_apply_ambiguous_indoor_asks_for_the_ahri_number(path, energystar, capsys):
    assert cli.main(["specs", "apply", OUTDOOR, "--indoor", "MCMP1824BOTB"]) == 1
    assert "--ahri" in capsys.readouterr().out
    assert setting(path, "rated_btuh_47") == ""
