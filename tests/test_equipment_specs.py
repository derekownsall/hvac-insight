"""The heat pump's certified ratings: ENERGY STAR lookup (recorded fixture, fake HTTP), storing them, and what
changes when they change. No test here touches the network."""
import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import pytest

from hvac import config
from hvac import equipment_specs as specs
from hvac.analysis import engine
from hvac.analysis.engine import register_analysis, run_nightly

FIXTURE = Path(__file__).parent / "fixtures" / "energystar_mvp24.json"
DEVICE = Path(__file__).parent / "fixtures" / "device_record.json"
OWNER_OUTDOOR = "MVP-24-HP-C-230A00-O"
OWNER_INDOOR = "MVP-24-HP-MUAH-230A00-O"
OWNER_AHRI = "216032536"


def recorded() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class _Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise aiohttp.ClientResponseError(None, (), status=self.status, message="error")

    async def json(self, content_type=None):
        return self.payload


class FakeHttp:
    """Stands in for an aiohttp session: ``get`` returns a canned payload (or raises) and records what was asked."""

    def __init__(self, payload=None, status=200, error=None):
        self.payload, self.status, self.error = payload, status, error
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, **kw):
        self.calls.append((url, dict(params or {})))
        if self.error is not None:
            raise self.error
        return _Resp(self.payload, self.status)


def lookup(model, payload=None, **kw):
    http = FakeHttp(recorded() if payload is None else payload, **kw)
    return asyncio.run(specs.lookup(model, http=http)), http


# ---- model numbers ---------------------------------------------------------------------------------------------------
def test_clean_model_strips_spaces_and_case():
    assert specs.clean_model("  mvp-24-hp-c- 230a00-o ") == OWNER_OUTDOOR


@pytest.mark.parametrize("bad", ["", "  ", "ab", "MVP' OR 1=1 --", "MVP%", "A" * 61, "MVP_24\n"])
def test_clean_model_refuses_what_is_not_a_model_number(bad):
    with pytest.raises(ValueError):
        specs.clean_model(bad)


# ---- lookup ----------------------------------------------------------------------------------------------------------
def test_lookup_sends_only_the_model_number():
    rows, http = lookup(" mvp-24-hp-c-230a00 ")
    (url, params), = http.calls
    assert url == specs.API_URL
    assert set(params) == {"$limit", "$where"}
    where = params["$where"]
    assert "upper(model_number) like '%MVP-24-HP-C-230A00%'" in where
    assert "upper(indoor_unit_model_number) like '%MVP-24-HP-C-230A00%'" in where
    assert rows


def test_lookup_normalises_the_owners_record():
    rows, _ = lookup("MVP-24-HP-C-230A00")
    row = specs.find_row(rows, OWNER_INDOOR, OWNER_AHRI)
    assert row is not None
    assert row["brand"] == "MRCOOL" and row["series"] == "MVP Series"
    assert row["outdoor_model"] == OWNER_OUTDOOR and row["indoor_model"] == OWNER_INDOOR
    assert row["btuh_47"] == 26000 and row["btuh_17"] == 20800 and row["btuh_5"] == 21600
    assert row["cooling_btuh"] == 24000 and row["tons"] == 2.0
    assert row["seer2"] == 18.1 and row["eer2"] == 11.0 and row["hspf2"] == 9.7 and row["cop_5f"] == 1.87
    assert row["refrigerant"] == "R-454B"
    assert row["cold_climate"] is True
    assert row["ahri_ref"] == OWNER_AHRI and OWNER_AHRI in row["ahri_refs"]
    assert row["compressor_staging"] == "Continuously variable"


def test_lookup_returns_every_pairing_and_folds_identical_ones():
    raw = recorded()
    rows, _ = lookup("MVP-24-HP-C-230A00")
    assert 1 < len(rows) < len(raw)  # many indoor units pair with this outdoor unit; identical ratings fold together
    every_ref = {r["ahri_reference_number"] for r in raw}
    assert {ref for r in rows for ref in r["ahri_refs"]} == every_ref
    assert len({r["key"] for r in rows}) == len(rows)
    # an exact duplicate in the payload changes nothing
    again, _ = lookup("MVP-24-HP-C-230A00", payload=raw + [dict(raw[0])])
    assert len(again) == len(rows)


def test_lookup_matches_the_indoor_unit_too():
    rows, http = lookup(" mvp-24-hp-muah-230a00-o")
    assert [r["indoor_model"] for r in rows] == [OWNER_INDOOR]
    assert "indoor_unit_model_number" in http.calls[0][1]["$where"]


def test_lookup_with_no_matches_is_an_empty_list():
    rows, _ = lookup("XYZ-123", payload=[])
    assert rows == []


def test_lookup_keeps_rows_with_malformed_numbers_but_drops_the_bad_values():
    base = dict(recorded()[0])
    base.update({
        "heating_capacity_at_47_f_btu_h": "26,000", "heating_capacity_at_17_f_btu_h": "n/a",
        "heating_capacity_at_5_f_btu_h": "-5", "cop_at_5_f": "NaN", "seer2_btu_wh": None,
    })
    base.pop("hspf2_btu_wh")
    rows, _ = lookup(OWNER_OUTDOOR, payload=[base])
    (row,) = rows
    assert row["btuh_47"] == 26000
    assert row["btuh_17"] is None and row["btuh_5"] is None and row["cop_5f"] is None
    assert row["seer2"] is None and row["hspf2"] is None


def test_lookup_ignores_entries_that_are_not_records():
    rows, _ = lookup(OWNER_OUTDOOR, payload=["junk", 3, None, recorded()[0]])
    assert len(rows) == 1


@pytest.mark.parametrize("http", [
    FakeHttp(error=aiohttp.ClientConnectionError("no route to host")),
    FakeHttp(error=asyncio.TimeoutError()),
    FakeHttp(payload=[], status=503),
    FakeHttp(payload={"error": True, "message": "bad query"}),
])
def test_lookup_failures_say_what_went_wrong(http):
    with pytest.raises(specs.SpecsError, match="ENERGY STAR"):
        asyncio.run(specs.lookup(OWNER_OUTDOOR, http=http))


def test_lookup_refuses_a_bad_model_before_asking():
    http = FakeHttp(payload=[])
    with pytest.raises(ValueError):
        asyncio.run(specs.lookup("x' or 1=1", http=http))
    assert http.calls == []


# ---- apply -----------------------------------------------------------------------------------------------------------
def owner_row():
    rows, _ = lookup(OWNER_OUTDOOR)
    return specs.find_row(rows, OWNER_INDOOR, OWNER_AHRI)


def test_apply_stores_every_rating(conn):
    stored = specs.apply(conn, owner_row(), today=date(2026, 12, 13))
    get = lambda k: config.get_setting(conn, k)  # noqa: E731
    assert (get("rated_btuh_47"), get("rated_btuh_17"), get("rated_btuh_5")) == ("26000", "20800", "21600")
    assert get("rated_cooling_btuh") == "24000"
    assert (get("seer2"), get("eer2"), get("hspf2"), get("cop_5f")) == ("18.1", "11", "9.7", "1.87")
    assert get("ahri_ref") == OWNER_AHRI
    assert get("outdoor_model") == OWNER_OUTDOOR and get("indoor_model") == OWNER_INDOOR
    assert get("refrigerant") == "R-454B"
    assert get("heat_pump_name") == "MRCOOL MVP Series"
    assert get("specs_source") == f"ENERGY STAR certified record, AHRI {OWNER_AHRI}, retrieved 2026-12-13"
    assert stored["rated_btuh_47"] == "26000" and stored["specs_source"] == get("specs_source")
    # the analyses read the same keys
    from hvac.analysis.rc_model import rated_from_settings
    assert rated_from_settings({k: get(k) for k in config.DEFAULTS}) == {47.0: 26000.0, 17.0: 20800.0, 5.0: 21600.0}


def test_apply_leaves_a_value_the_record_lacks(conn):
    config.set_setting(conn, "rated_btuh_5", "21000")
    row = dict(owner_row(), btuh_5=None)
    stored = specs.apply(conn, row, today=date(2026, 12, 13))
    assert config.get_setting(conn, "rated_btuh_5") == "21000"
    assert "rated_btuh_5" not in stored and "rated_btuh_5" in stored["_kept"]


def test_apply_marks_the_rated_analyses_for_recompute(conn):
    specs.apply(conn, owner_row(), today=date(2026, 12, 13))
    assert engine.stale_kinds(conn) >= set(specs.RATED_KINDS)


def test_apply_with_unchanged_ratings_marks_nothing(conn):
    specs.apply(conn, owner_row(), today=date(2026, 12, 13))
    conn.execute("DELETE FROM setting WHERE key = ?", (engine.STALE_KINDS_KEY,))
    conn.commit()
    specs.apply(conn, owner_row(), today=date(2026, 12, 14))
    assert engine.stale_kinds(conn) == set()


# ---- what the page shows ---------------------------------------------------------------------------------------------
def test_current_with_hand_entered_capacities(conn):
    for k, v in (("rated_btuh_47", "26000"), ("rated_btuh_17", "20800"), ("rated_btuh_5", "21600")):
        config.set_setting(conn, k, v)
    cur = specs.current(conn)
    assert cur["source"] == "entered"
    assert cur["values"]["rated_btuh_47"] == 26000 and cur["values"]["seer2"] is None
    assert cur["outdoor_model"] == ""


def test_current_with_nothing(conn):
    assert specs.current(conn)["source"] == "none"


def test_current_after_apply(conn):
    specs.apply(conn, owner_row(), today=date(2026, 12, 13))
    cur = specs.current(conn)
    assert cur["source"] == "record" and cur["ahri_ref"] == OWNER_AHRI
    assert cur["outdoor_model"] == OWNER_OUTDOOR and cur["values"]["hspf2"] == 9.7
    assert cur["specs_source"].startswith("ENERGY STAR certified record")


def test_device_hints_say_the_thermostat_does_not_report_the_model(conn):
    conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?, 'record', ?)",
                 (1_800_000_000, DEVICE.read_text(encoding="utf-8")))
    conn.commit()
    hints = specs.device_hints(conn)
    assert hints["thermostat"] == "MST04"
    assert hints["heat_pump"] is True and hints["stages"] == 1
    assert hints["model"] is None
    assert "does not report" in hints["note"]


def test_device_hints_with_no_record(conn):
    hints = specs.device_hints(conn)
    assert hints["thermostat"] is None and hints["model"] is None


def test_device_hints_survive_a_broken_record(conn):
    conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (1, 'record', 'not json')")
    conn.commit()
    assert specs.device_hints(conn)["model"] is None


# ---- engine: a stale kind recomputes its stored rolling windows once ----------------------------------------------
@pytest.fixture
def fresh_registry(monkeypatch):
    monkeypatch.setattr(engine, "ANALYSES", {})
    monkeypatch.setattr(engine, "_SPECS", {})


def test_stale_kinds_recompute_their_rolling_windows_once(conn, fresh_registry):
    from test_engine import fill, probe  # tests/ is on sys.path (pytest rootdir import)

    calls = {"a": 0, "b": 0}

    def counted(name):
        inner = probe(name)

        def fn(inp):
            calls[name] += 1
            return inner(inp)
        return fn

    register_analysis("a", counted("a"), window_days=20, rolling_step_days=10)
    register_analysis("b", counted("b"), window_days=20, rolling_step_days=10)
    now = fill(conn, 60)
    run_nightly(conn, now)
    first = dict(calls)
    assert first["a"] >= 3

    engine.kinds_changed(conn, ["a"])
    assert engine.stale_kinds(conn) == {"a"}
    calls.update(a=0, b=0)
    run_nightly(conn, now + timedelta(hours=1))
    assert calls["a"] == first["a"]  # every rolling window plus the trailing one
    assert calls["b"] == 1           # trailing only
    assert engine.stale_kinds(conn) == set()


def test_kinds_changed_accumulates(conn):
    engine.kinds_changed(conn, ["rc_heat"])
    engine.kinds_changed(conn, ["x"])
    assert engine.stale_kinds(conn) == {"rc_heat", "x"}
