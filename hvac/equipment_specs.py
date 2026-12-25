"""The heat pump's certified ratings, from ENERGY STAR's public certification records.

The thermal model turns its relative numbers into BTU/h with the rated heat output at 47, 17 and 5 degF
(``rated_btuh_*``); the other ratings (cooling capacity, SEER2, EER2, HSPF2, COP at 5 degF, the AHRI certificate) are
shown on the "Your heat pump" page. ``lookup`` asks ENERGY STAR's open-data API (no key) for every certified pairing
whose outdoor or indoor model number contains the given model number; only that model number is sent. ``apply``
stores one pairing's ratings in the settings and, when the rated capacities changed, marks the analyses that use them
for a full recompute on the next nightly run.

The thermostat cloud does not report the heat pump's make, model or size (``device_hints`` says what it does report),
so the owner types the model number from the outdoor unit's label.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from datetime import date

import aiohttp

from hvac import config

API_URL = "https://data.energystar.gov/resource/w7cv-9xjt.json"
PRODUCT_FINDER_URL = "https://www.energystar.gov/productfinder"
AHRI_DIRECTORY_URL = "https://www.ahridirectory.org"
MAX_ROWS = 200
TIMEOUT_S = 20
# analyses whose stored windows depend on the rated capacities. The equipment trend reads the rc_heat windows and
# is recomputed every night; the cold-limit estimates use the model's relative numbers only.
RATED_KINDS = ("rc_heat",)
RATED_KEYS = ("rated_btuh_47", "rated_btuh_17", "rated_btuh_5")
NUMBER_KEYS = (*RATED_KEYS, "rated_cooling_btuh", "seer2", "eer2", "hspf2", "cop_5f")
TEXT_KEYS = ("outdoor_model", "indoor_model", "ahri_ref", "heat_pump_name", "refrigerant", "specs_source",
             "compressor_staging")
# federal minimums for split-system heat pumps since 2023 (10 CFR 430.32), for the plain-language notes
MIN_SEER2, MIN_HSPF2 = 14.3, 7.5

_MODEL = re.compile(r"^[A-Z0-9*][A-Z0-9*./+-]{2,59}$")
# record field -> (normalised name, kind)
_NUMBERS = {
    "heating_capacity_at_47_f_btu_h": "btuh_47",
    "heating_capacity_at_17_f_btu_h": "btuh_17",
    "heating_capacity_at_5_f_btu_h": "btuh_5",
    "cooling_capacity_btu_h": "cooling_btuh",
    "seer2_btu_wh": "seer2",
    "eer2_btu_wh": "eer2",
    "hspf2_btu_wh": "hspf2",
    "cop_at_5_f": "cop_5f",
}
_TEXTS = {
    "outdoor_unit_brand_name": "brand",
    "series_name": "series",
    "energy_star_partner": "partner",
    "model_number": "outdoor_model",
    "indoor_unit_model_number": "indoor_model",
    "product_type": "product_type",
    "compressor_staging": "compressor_staging",
    "refrigerant_with_gwp": "refrigerant_detail",
}
_NOT_IN_KEY = {"ahri_ref", "ahri_refs", "date_certified", "key"}  # two records differing only here are one pairing


class SpecsError(Exception):
    """The lookup failed; the message says what went wrong and what to do (shown to the owner as is)."""


# ---- model numbers and the query ---------------------------------------------------------------------------------------
def clean_model(model) -> str:
    """The model number as ENERGY STAR writes it: no spaces, upper case. ValueError if it cannot be one (only letters,
    digits and * . / + - are allowed, 3 to 60 of them, so nothing else can reach the query)."""
    text = re.sub(r"\s+", "", str(model or "")).upper()
    if not _MODEL.match(text):
        raise ValueError("a model number is 3 to 60 letters, digits, dashes, dots or slashes, as on the unit's label")
    return text


def query_params(model: str) -> dict[str, str]:
    m = clean_model(model)
    return {
        "$limit": str(MAX_ROWS),
        "$where": f"upper(model_number) like '%{m}%' OR upper(indoor_unit_model_number) like '%{m}%'",
    }


# ---- normalising the records --------------------------------------------------------------------------------------------
def _number(value) -> float | None:
    """A positive finite number from a record field ("26000", "26,000", 18.1), else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _text(value) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


def normalise(record: dict) -> dict:
    """One ENERGY STAR record as the app's names: numbers as floats (None when missing or unreadable)."""
    row: dict = {name: _number(record.get(field)) for field, name in _NUMBERS.items()}
    row.update({name: _text(record.get(field)) for field, name in _TEXTS.items()})
    row["refrigerant"] = row["refrigerant_detail"].split("(")[0].strip()
    row["cold_climate"] = _text(record.get("cold_climate")).lower() == "yes"
    row["tons"] = None if row["cooling_btuh"] is None else round(row["cooling_btuh"] / 6000.0) / 2.0
    row["ahri_ref"] = _text(record.get("ahri_reference_number"))
    row["ahri_refs"] = [row["ahri_ref"]] if row["ahri_ref"] else []
    row["date_certified"] = _text(record.get("date_certified"))[:10]
    return row


def _compact(model: str) -> str:
    return re.sub(r"\s+", "", model).upper()


def normalise_all(records, model: str) -> list[dict]:
    """The pairings in an API answer whose outdoor or indoor model contains ``model``: records that differ only in
    their AHRI certificate number fold into one row (``ahri_refs`` lists them all). Exact model matches come first."""
    m = clean_model(model)
    rows: dict[tuple, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        row = normalise(record)
        if m not in _compact(row["outdoor_model"]) and m not in _compact(row["indoor_model"]):
            continue
        key = tuple((k, json.dumps(v)) for k, v in sorted(row.items()) if k not in _NOT_IN_KEY)
        if key in rows:
            refs = rows[key]["ahri_refs"]
            refs.extend(r for r in row["ahri_refs"] if r not in refs)
        else:
            rows[key] = row
    out = list(rows.values())
    for row in out:
        row["key"] = f"{row['indoor_model']}|{row['ahri_ref']}"
    exact = lambda r: m in (_compact(r["outdoor_model"]), _compact(r["indoor_model"]))  # noqa: E731
    return sorted(out, key=lambda r: not exact(r))


def matches(rows: list[dict], indoor: str | None, ahri: str | None = None) -> list[dict]:
    """The pairings with this indoor model (any, when empty), narrowed to the AHRI number when one is given."""
    want = _compact(indoor or "")
    hits = [r for r in rows if not want or _compact(r["indoor_model"]) == want]
    if ahri and str(ahri).strip():
        hits = [r for r in hits if str(ahri).strip() in r["ahri_refs"]]
    return hits


def find_row(rows: list[dict], indoor: str | None, ahri: str | None = None) -> dict | None:
    """The one pairing with this indoor model (and AHRI number, when given); None if there is none or several."""
    hits = matches(rows, indoor, ahri)
    return hits[0] if len(hits) == 1 else None


MAX_RESPONSE_BYTES = 5 * 1024 * 1024


# ---- the lookup ---------------------------------------------------------------------------------------------------------
async def _get_json(http, params: dict):
    async with http.get(API_URL, params=params, allow_redirects=False) as resp:
        status = getattr(resp, "status", 200)
        if status in (301, 302, 303, 307, 308):
            raise SpecsError(f"ENERGY STAR answered with an unexpected redirect (HTTP {status}); try again later")
        resp.raise_for_status()
        content = getattr(resp, "content", None)
        if content is not None and hasattr(content, "iter_chunked"):
            buf = bytearray()
            async for chunk in content.iter_chunked(65536):
                buf.extend(chunk)
                if len(buf) > MAX_RESPONSE_BYTES:
                    raise SpecsError("ENERGY STAR response was unexpectedly large; try again later")
            return json.loads(buf.decode("utf-8"))
        return await resp.json(content_type=None)


async def lookup(model: str, http=None) -> list[dict]:
    """Every certified pairing for ``model`` (outdoor or indoor model number), normalised; [] when there is none.
    ``http`` is an aiohttp session (None: one is opened for this call). SpecsError when ENERGY STAR cannot be asked."""
    params = query_params(model)  # ValueError before anything is sent
    try:
        if http is None:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=TIMEOUT_S)) as session:
                payload = await _get_json(session, params)
        else:
            payload = await _get_json(http, params)
    except aiohttp.ClientResponseError as exc:
        raise SpecsError(f"ENERGY STAR answered with an error (HTTP {exc.status}); try again later") from None
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        reason = type(exc).__name__ if not str(exc) else str(exc)
        raise SpecsError(f"could not reach ENERGY STAR ({reason}); check the internet connection and try again") from None
    if not isinstance(payload, list):
        raise SpecsError("ENERGY STAR did not answer with a list of records; try again later")
    return normalise_all(payload, model)


# ---- storing -----------------------------------------------------------------------------------------------------------
def _fmt(value: float) -> str:
    return f"{value:.10g}"


def heat_pump_name(row: dict) -> str:
    return " ".join(p for p in (row.get("brand", ""), row.get("series", "")) if p)


def apply(conn: sqlite3.Connection, row: dict, today: date | None = None) -> dict:
    """Store one pairing's ratings. A number the record lacks leaves the stored value alone (listed in ``_kept``).
    Returns the stored settings, plus ``_kept`` and ``_recompute`` (True when a rated capacity changed, so the analyses
    using them were marked for a full recompute on the next nightly run)."""
    from hvac.analysis import engine

    when = (today or date.today()).isoformat()
    numbers = {
        "rated_btuh_47": row.get("btuh_47"), "rated_btuh_17": row.get("btuh_17"), "rated_btuh_5": row.get("btuh_5"),
        "rated_cooling_btuh": row.get("cooling_btuh"), "seer2": row.get("seer2"), "eer2": row.get("eer2"),
        "hspf2": row.get("hspf2"), "cop_5f": row.get("cop_5f"),
    }
    texts = {
        "outdoor_model": row.get("outdoor_model", ""), "indoor_model": row.get("indoor_model", ""),
        "ahri_ref": row.get("ahri_ref", ""), "heat_pump_name": heat_pump_name(row),
        "refrigerant": row.get("refrigerant", ""), "compressor_staging": row.get("compressor_staging", ""),
        "specs_source": f"ENERGY STAR certified record, AHRI {row.get('ahri_ref') or 'unknown'}, retrieved {when}",
    }
    before = {k: config.get_float(conn, k) for k in RATED_KEYS}
    stored: dict = {}
    kept: list[str] = []
    for key, value in numbers.items():
        if value is None:
            kept.append(key)
            continue
        stored[key] = _fmt(value)
    stored.update({k: v for k, v in texts.items() if v})
    for key, value in stored.items():
        config.set_setting(conn, key, value)
    changed = any(before[k] != config.get_float(conn, k) for k in RATED_KEYS)
    if changed:
        engine.kinds_changed(conn, RATED_KINDS)
    stored["_kept"] = kept
    stored["_recompute"] = changed
    return stored


# ---- what the page shows ------------------------------------------------------------------------------------------------
def current(conn: sqlite3.Connection) -> dict:
    """The stored ratings: ``values`` (numbers or None), the model numbers and source text, and ``source``:
    "record" (from ENERGY STAR), "entered" (capacities typed in Settings) or "none"."""
    values = {k: config.get_float(conn, k) for k in NUMBER_KEYS}
    out = {k: config.get_setting(conn, k).strip() for k in TEXT_KEYS}
    if out["specs_source"]:
        source = "record"
    elif any(values[k] is not None for k in RATED_KEYS):
        source = "entered"
    else:
        source = "none"
    return {"values": values, "source": source, **out}


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_HINT_KEY = re.compile(r"model|capacity|btu|tonnage", re.IGNORECASE)


def _find_hint(obj, path: str = "") -> tuple[str, str] | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if _HINT_KEY.search(str(k)) and isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v).strip():
                return here, str(v).strip()
            found = _find_hint(v, here)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_hint(v, path)
            if found:
                return found
    return None


def device_hints(conn: sqlite3.Connection) -> dict:
    """What the thermostat's latest device record says about the equipment: the thermostat model, whether it is set up
    for a heat pump and how many stages, and any field that looks like a model number or capacity (none so far)."""
    row = conn.execute("SELECT payload_json FROM raw_event WHERE source = 'record' ORDER BY id DESC LIMIT 1").fetchone()
    dev = None
    if row is not None:
        try:
            dev = json.loads(row[0])
        except ValueError:
            dev = None
    if not isinstance(dev, dict):
        return {"thermostat": None, "heat_pump": None, "stages": None, "model": None,
                "note": "No device record from the thermostat yet."}
    eq = dev.get("equipmentSettings") if isinstance(dev.get("equipmentSettings"), dict) else {}
    thermostat = _text(dev.get("deviceTypeVersion")) or None
    hp = _int(eq.get("heatPumpType"))
    heat_pump = None if hp is None else hp > 0
    stages = _int(eq.get("heatPumpStages"))
    hint = _find_hint(dev)
    if hint:
        note = f"The thermostat reports {hint[0]} = {hint[1]}; check it against the outdoor unit's label."
    else:
        what = "a heat pump" if heat_pump else "its equipment"
        if heat_pump and stages:
            what += f" with {stages} stage{'s' if stages != 1 else ''}"
        name = f"The thermostat ({thermostat})" if thermostat else "The thermostat"
        note = f"{name} is set up for {what} but does not report its make, model or size."
    return {"thermostat": thermostat, "heat_pump": heat_pump, "stages": stages,
            "model": hint[1] if hint else None, "note": note}


def _thousands(value: float | None) -> str:
    return "–" if value is None else f"{value:,.0f}"


def answer(cur: dict) -> str | None:
    """One sentence: what heat pump this is and its heat output at 47, 17 and 5 degF; None without capacities."""
    v = cur["values"]
    if all(v[k] is None for k in RATED_KEYS):
        return None
    cooling = v.get("rated_cooling_btuh")
    tons = None if cooling is None else round(cooling / 6000.0) / 2.0
    name = cur.get("heat_pump_name") or "The heat pump"
    size = "" if tons is None else f", {tons:g} ton{'s' if tons != 1 else ''}"
    return (f"{name}{size}: {_thousands(v['rated_btuh_47'])} BTU/h of heat at 47 °F, "
            f"{_thousands(v['rated_btuh_17'])} at 17 °F, {_thousands(v['rated_btuh_5'])} at 5 °F.")


def _pct(a: float | None, b: float | None) -> str | None:
    return None if a is None or b is None else f"{100.0 * a / b:.0f}%"


def table(cur: dict) -> list[dict]:
    """Every stored rating with its unit and one plain-language line about what it means for this house."""
    v = cur["values"]
    b47 = v["rated_btuh_47"]
    p17, p5 = _pct(v["rated_btuh_17"], b47), _pct(v["rated_btuh_5"], b47)
    cooling = v["rated_cooling_btuh"]
    hspf2, seer2, cop5 = v["hspf2"], v["seer2"], v["cop_5f"]
    rows = [
        ("rated_btuh_47", "Heat output at 47 °F", "BTU/h",
         "Full heat on a mild day. The thermal model uses the three heat outputs to turn its estimates into BTU/h."),
        ("rated_btuh_17", "Heat output at 17 °F", "BTU/h",
         f"Heat in a hard freeze: {p17} of the 47 °F output." if p17 else "Heat in a hard freeze."),
        ("rated_btuh_5", "Heat output at 5 °F", "BTU/h",
         f"Heat on the coldest nights: {p5} of the 47 °F output." if p5 else "Heat on the coldest nights."),
        ("rated_cooling_btuh", "Cooling output", "BTU/h",
         "Cooling at 95 °F outdoors; 12,000 BTU/h is one ton" + (f", so this is a {round(cooling / 6000.0) / 2.0:g}-ton unit." if cooling else ".")),
        ("seer2", "SEER2", "BTU/Wh",
         "Cooling over a typical summer, per watt-hour of electricity; higher costs less to run"
         + (f" (the federal minimum is {MIN_SEER2:g})." if seer2 else ".")),
        ("eer2", "EER2", "BTU/Wh", "Cooling per watt-hour on a hot 95 °F afternoon rather than across the season."),
        ("hspf2", "HSPF2", "BTU/Wh",
         (f"Heating over a typical winter, per watt-hour: about {hspf2 / 3.412:.1f} units of heat for each unit of "
          f"electricity on average (the federal minimum is {MIN_HSPF2:g}).") if hspf2 else
         "Heating over a typical winter, per watt-hour of electricity; higher costs less to run."),
        ("cop_5f", "COP at 5 °F", "",
         (f"At 5 °F it still gives {cop5:.2f} units of heat per unit of electricity, {cop5:.1f} times what "
          "electric resistance heat gives for the same power.") if cop5 else
         "Units of heat per unit of electricity at 5 °F; resistance heat is 1."),
    ]
    out = [{"key": k, "label": label, "unit": unit, "value": v[k], "meaning": meaning} for k, label, unit, meaning in rows]
    out += [
        {"key": "outdoor_model", "label": "Outdoor unit", "unit": "", "value": cur["outdoor_model"] or None,
         "meaning": "The model number on the outdoor unit's label."},
        {"key": "indoor_model", "label": "Indoor unit", "unit": "", "value": cur["indoor_model"] or None,
         "meaning": "The indoor unit (air handler or coil) it was certified with; the ratings hold for this pairing."},
        {"key": "ahri_ref", "label": "AHRI certificate", "unit": "", "value": cur["ahri_ref"] or None,
         "meaning": "The certificate number for this exact pairing; look it up at ahridirectory.org."},
        {"key": "refrigerant", "label": "Refrigerant", "unit": "", "value": cur["refrigerant"] or None,
         "meaning": "What a technician needs to know before servicing it."},
    ]
    return out
