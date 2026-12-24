"""Standards-backed ratings for the heat pump and the house envelope.

Kept strictly separate from statistical confidence grades (ASHRAE Guideline 14 CV(RMSE)/NMBE):
these compare measured & certified performance against published benchmarks:

- **Equipment efficiency:** ENERGY STAR Cold Climate Heat Pump (SEER2 >= 15.2, HSPF2 >= 8.1 ducted,
  COP at 5 F >= 1.75, 5 F capacity >= 70% of rated 47 F capacity).
- **Cycling health:** ACCA Manual S / compressor start limits (healthy <= 3 cycles/run-hour).
- **Design-day coverage:** 99% local winter design temperature vs. cold limit.
- **House envelope:** IECC Climate Zone 4 peak design heat load per sq ft
  (tight <= 20, average 20-30, leaky > 30 BTU/h·ft²), requiring ``floor_area_sqft`` and an
  anchored ``rc_heat`` UA estimate.
"""
from __future__ import annotations

import json
import math
import sqlite3

from hvac import config
from hvac.analysis import coldlimit, engine

ES_SEER2_MIN = 15.2
ES_HSPF2_MIN = 8.1
ES_COP5_MIN = 1.75
ES_CAP_RATIO_MIN = 0.70

ACCA_CPH_HEALTHY = 3.0
ACCA_CPH_WATCH = 4.5
ACCA_SHORT10_HEALTHY = 0.35
ACCA_SHORT10_WATCH = 0.50

IECC_TIGHT_MAX = 20.0
IECC_AVERAGE_MAX = 30.0
SITE_UA_TIGHT_MAX = 0.30        # BTU / (h * F * ft2) site-built IECC envelope conductance
SITE_UA_TYPICAL_MAX = 0.50
HUD_UA_TIGHT_MAX = 0.42         # BTU / (h * F * ft2) HUD 24 CFR 3280 Zone II/III manufactured home
HUD_UA_TYPICAL_MAX = 0.68
DESIGN_INDOOR_F = 68.0


def _fin(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _normals_dict(conn: sqlite3.Connection) -> dict:
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "null")
    except ValueError:
        return {}
    return normals if isinstance(normals, dict) else {}


def _design_temp(conn: sqlite3.Connection) -> float | None:
    d = _normals_dict(conn).get("design_temp_99")
    return float(d) if _fin(d) else None


def _climate_zone_labels(normals: dict, housing_type: str) -> tuple[str, str]:
    """Return ``(short_label, standard_label)`` from ``hdd65_annual`` and ``housing_type``."""
    hdd = normals.get("hdd65_annual")
    if housing_type == "manufactured_hud":
        if _fin(hdd):
            zone = "Zone III" if hdd >= 4500 else ("Zone II" if hdd >= 2500 else "Zone I")
            return f"HUD {zone}", f"HUD 24 CFR 3280 ({zone})"
        return "HUD Zone II/III", "HUD 24 CFR 3280"
    if _fin(hdd):
        if hdd < 900:
            z = 1
        elif hdd < 1800:
            z = 2
        elif hdd < 3600:
            z = 3
        elif hdd < 5400:
            z = 4
        elif hdd < 7200:
            z = 5
        elif hdd < 9000:
            z = 6
        elif hdd < 12600:
            z = 7
        else:
            z = 8
        return f"IECC Zone {z}", f"IECC Climate Zone {z}"
    return "IECC Zone 4", "IECC Climate Zone 4"


def _efficiency_rating(conn: sqlite3.Connection) -> dict:
    seer2 = config.get_float(conn, "seer2")
    hspf2 = config.get_float(conn, "hspf2")
    cop5 = config.get_float(conn, "cop_5f")
    cap47 = config.get_float(conn, "rated_btuh_47")
    cap5 = config.get_float(conn, "rated_btuh_5")
    cap_ratio = (cap5 / cap47) if (_fin(cap5) and _fin(cap47) and cap47 > 0) else None

    if all(v is None for v in (seer2, hspf2, cop5, cap_ratio)):
        return {
            "id": "efficiency",
            "title": "Heat-pump efficiency",
            "status": "waiting",
            "label_plain": "No ratings yet",
            "label_tech": "No ENERGY STAR data",
            "detail_plain": "Look up your model on the Your heat pump page to check efficiency.",
            "detail_tech": "Enter certified SEER2, HSPF2, COP 5°F, and 47°F/5°F capacity ratings.",
        }

    checks = []
    if _fin(seer2):
        checks.append(("SEER2", seer2, ES_SEER2_MIN, seer2 >= ES_SEER2_MIN, f"{seer2:.1f} (≥ {ES_SEER2_MIN:g})"))
    if _fin(hspf2):
        checks.append(("HSPF2", hspf2, ES_HSPF2_MIN, hspf2 >= ES_HSPF2_MIN, f"{hspf2:.1f} (≥ {ES_HSPF2_MIN:g})"))
    if _fin(cop5):
        checks.append(("COP 5°F", cop5, ES_COP5_MIN, cop5 >= ES_COP5_MIN, f"{cop5:.2f} (≥ {ES_COP5_MIN:g})"))
    if _fin(cap_ratio):
        pct = cap_ratio * 100.0
        checks.append(("5°F/47°F cap", pct, ES_CAP_RATIO_MIN * 100.0, cap_ratio >= ES_CAP_RATIO_MIN, f"{pct:.0f}% (≥ {ES_CAP_RATIO_MIN * 100:.0f}%)"))

    all_four_present = len(checks) == 4
    all_pass = all(c[3] for c in checks)
    core_present = "SEER2" in {c[0] for c in checks} and "HSPF2" in {c[0] for c in checks}
    core_checks = {c[0]: c[3] for c in checks}
    core_pass = core_checks.get("SEER2", False) and core_checks.get("HSPF2", False)

    summary_tech = "ENERGY STAR Cold Climate: " + " · ".join(f"{c[0]} {c[4]} {'✓' if c[3] else '✗'}" for c in checks)
    if all_four_present and all_pass:
        status, plain, tech = "ok", "Cold-climate top tier", "Meets ENERGY STAR Cold Climate"
        detail_plain = "Meets high-efficiency and cold-weather output benchmarks."
    elif core_pass and all_pass:
        status, plain, tech = "ok", "High efficiency", "Meets SEER2/HSPF2 floor"
        detail_plain = "Meets modern high-efficiency cooling and heating benchmarks."
    elif not core_present and all_pass:
        status, plain, tech = "ok", "Cold output passes", "Partial: rated capacity passes"
        detail_plain = "Strong cold-weather output so far. Look up your model on Your heat pump to check SEER2/HSPF2."
    elif core_pass:
        status, plain, tech = "caution", "Efficient, check cold rating", "SEER2/HSPF2 pass; cold check mixed"
        detail_plain = "Efficient overall, though one cold-weather benchmark falls short."
    elif not core_present:
        status, plain, tech = "caution", "Partial rating — check model", "Partial: cold check below floor"
        detail_plain = "Look up your model on Your heat pump to check full SEER2/HSPF2 ratings."
    else:
        status, plain, tech = "caution", "Below cold-climate tier", "Below ENERGY STAR Cold Climate"
        detail_plain = "Older or standard-efficiency ratings compared with current cold-climate units."

    return {
        "id": "efficiency",
        "title": "Heat-pump efficiency",
        "status": status,
        "label_plain": plain,
        "label_tech": tech,
        "detail_plain": detail_plain,
        "detail_tech": summary_tech,
    }


def _cycling_rating(eq) -> dict:
    if eq is None or not eq.ok:
        return {
            "id": "cycling",
            "title": "Cycling health",
            "status": "waiting",
            "label_plain": "Waiting for cycles",
            "label_tech": "No complete cycles yet",
            "detail_plain": "Needs complete heating or cooling cycles to judge start/stop frequency.",
            "detail_tech": "ACCA Manual S target: ≤ 3 starts/hr in part-load weather.",
        }
    v = eq.values or {}
    cph = v.get("cycles_per_active_hour")
    if not _fin(cph):
        cph = v.get("cycles_per_hour")
    short10 = v.get("share_under_10min")
    if not _fin(cph):
        return {
            "id": "cycling",
            "title": "Cycling health",
            "status": "waiting",
            "label_plain": "Waiting for data",
            "label_tech": "cycles_per_active_hour unavailable",
            "detail_plain": "Not enough completed heating cycles yet.",
            "detail_tech": "ACCA Manual S target: ≤ 3 starts/hr in part-load weather.",
        }
    s10_pct = short10 * 100.0 if _fin(short10) else None
    short_high = _fin(short10) and short10 > ACCA_SHORT10_WATCH
    short_mod = _fin(short10) and short10 > ACCA_SHORT10_HEALTHY

    if cph <= ACCA_CPH_HEALTHY and not short_mod:
        status, plain, tech = "ok", "Healthy cycling", "ACCA Manual S: healthy"
        detail_plain = f"Starts about {cph:.1f} times/hr in part-load weather — easy on the compressor."
    elif cph <= ACCA_CPH_WATCH or (cph <= ACCA_CPH_HEALTHY and short_mod and not short_high):
        status, plain, tech = "caution", "Watch short runs", "ACCA Manual S: borderline"
        detail_plain = f"{cph:.1f} starts/hr in part-load weather; mild weather can trigger shorter runs."
    else:
        status, plain, tech = "problem", "Frequent short cycling", "ACCA Manual S: high cycling"
        detail_plain = f"{cph:.1f} starts/hr in part-load weather suggests frequent brief runs (possible oversizing or setback/differential tuning)."

    parts = [f"{cph:.2f} starts/hr in part-load weather (target ≤ {ACCA_CPH_HEALTHY:g})"]
    if s10_pct is not None:
        parts.append(f"{s10_pct:.0f}% under 10 min")
    return {
        "id": "cycling",
        "title": "Cycling health",
        "status": status,
        "label_plain": plain,
        "label_tech": tech,
        "detail_plain": detail_plain,
        "detail_tech": " · ".join(parts) + ".",
    }


def _design_margin_rating(conn: sqlite3.Connection, design_f: float | None) -> dict:
    if design_f is None:
        return {
            "id": "design_margin",
            "title": "Cold-day sizing margin",
            "status": "waiting",
            "label_plain": "Needs typical year",
            "label_tech": "No 99% design temp",
            "detail_plain": "Available once your location's typical weather year is built.",
            "detail_tech": "Compares 99% heating design temperature against cold_limit_phys / cannot_hold_f.",
        }
    phys = engine.latest(conn, coldlimit.PHYSICAL)
    emp = engine.latest(conn, coldlimit.EMPIRICAL)
    if phys is not None and phys.ok and _fin(phys.values.get("limit_f")):
        lim = float(phys.values["limit_f"])
        margin = design_f - lim
        kind_label = "thermal-model limit"
        is_cont = False
    elif emp is not None and emp.ok and _fin(emp.values.get("limit_f")):
        lim = float(emp.values["limit_f"])
        margin = design_f - lim
        is_cont = (emp.details or {}).get("limit_kind") == "continuous_run"
        kind_label = "continuous-run temp" if is_cont else "cannot-hold limit"
    else:
        return {
            "id": "design_margin",
            "title": "Cold-day sizing margin",
            "status": "waiting",
            "label_plain": "Waiting for cold spell",
            "label_tech": f"Design low {design_f:.1f}°F; no limit yet",
            "detail_plain": f"Your area's coldest typical winter hours hit about {design_f:.0f} °F.",
            "detail_tech": f"99% design temp {design_f:.1f} °F; waiting on cold_limit_emp / cold_limit_phys.",
        }

    if is_cont:
        status = "ok" if margin >= 0 else "caution"
        plain = f"Steady below {lim:.0f} °F" if margin < 0 else "Plenty of headroom"
        tech = f"{margin:+.1f}°F vs continuous-run"
        detail_plain = f"Typical winter lows hit {design_f:.0f} °F; this unit runs steadily below about {lim:.0f} °F (normal for variable-speed)."
    elif margin >= 5:
        status, plain, tech = "ok", "Well sized for winter", f"{margin:+.1f}°F margin"
        detail_plain = f"Keeps up down to ~{lim:.0f} °F — comfortably below your {design_f:.0f} °F design low."
    elif margin >= 0:
        status, plain, tech = "ok", "Just covers design low", f"{margin:+.1f}°F margin"
        detail_plain = f"Keeps up down to ~{lim:.0f} °F, right around your {design_f:.0f} °F design low."
    else:
        status, plain, tech = "caution", "Tight on extreme nights", f"{margin:+.1f}°F below design"
        detail_plain = f"May need backup heat or extra warmth below ~{lim:.0f} °F (design low {design_f:.0f} °F)."

    return {
        "id": "design_margin",
        "title": "Cold-day sizing margin",
        "status": status,
        "label_plain": plain,
        "label_tech": tech,
        "detail_plain": detail_plain,
        "detail_tech": f"99% design {design_f:.1f} °F vs {kind_label} {lim:.1f} °F (margin {margin:+.1f} °F).",
    }


def _envelope_rating(conn: sqlite3.Connection, design_f: float | None, cp_heat) -> dict:
    sqft = config.get_float(conn, "floor_area_sqft")
    housing_type = (config.get_setting(conn, "housing_type") or "site_built").strip().lower()
    is_hud = housing_type == "manufactured_hud"
    normals = _normals_dict(conn)
    zone_short, _ = _climate_zone_labels(normals, housing_type)
    rc = engine.latest(conn, "rc_heat")
    ua = None
    if rc is not None and rc.ok and rc.grade != "insufficient" and not (rc.details or {}).get("physics_warning"):
        cand = (rc.values or {}).get("ua_btuh_per_f")
        if _fin(cand) and cand > 0:
            ua = float(cand)
    bp = cp_heat.values.get("balance_point") if (cp_heat is not None and cp_heat.ok) else None

    if sqft is not None and sqft > 0 and ua is not None:
        ua_per_sqft = ua / sqft
        tight_max, typ_max = (HUD_UA_TIGHT_MAX, HUD_UA_TYPICAL_MAX) if is_hud else (SITE_UA_TIGHT_MAX, SITE_UA_TYPICAL_MAX)
        load_per_sqft = (ua * max(DESIGN_INDOOR_F - design_f, 1.0) / sqft) if design_f is not None else None
        load_phrase = f" (~{load_per_sqft:.0f} BTU/h·ft² on a design day)" if load_per_sqft is not None else ""
        if ua_per_sqft <= tight_max:
            status, plain, tech = "ok", "Tight, well-insulated", f"{zone_short}: high-perf"
            if is_hud:
                detail_plain = (
                    f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — strong insulation and tightness "
                    "for a HUD-code manufactured home."
                )
            else:
                detail_plain = f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — strong insulation and air sealing."
        elif ua_per_sqft <= typ_max:
            status = "caution"
            plain = "Typical manufactured home" if is_hud else "Average existing home"
            tech = f"{zone_short}: typical"
            if is_hud:
                detail_plain = (
                    f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — typical for a manufactured home; "
                    "underbelly wrap, skirting air-sealing, and crossover duct sealing pay off most."
                )
            else:
                detail_plain = f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — typical for an existing home."
        else:
            status, plain, tech = "problem", "Leaky / under-insulated", f"{zone_short}: high loss"
            if is_hud:
                detail_plain = (
                    f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — underbelly wrap, skirting air-sealing, "
                    "and crossover duct sealing pay off most."
                )
            else:
                detail_plain = f"Conductance {ua_per_sqft:.2f} BTU/(h·°F·ft²){load_phrase} — air sealing or attic insulation would pay off most."
        tech_parts = [
            f"UA/ft² = {ua_per_sqft:.2f} BTU/(h·°F·ft²) (UA {ua:.0f} BTU/h·°F, {sqft:.0f} ft²; "
            f"tight ≤ {tight_max:.2f}, typical ≤ {typ_max:.2f})"
        ]
        if load_per_sqft is not None and design_f is not None:
            tech_parts.append(f"Peak load ≈ {load_per_sqft:.1f} BTU/h·ft² at {design_f:.1f} °F design")
        return {
            "id": "envelope",
            "title": "House insulation & tightness",
            "status": status,
            "label_plain": plain,
            "label_tech": tech,
            "detail_plain": detail_plain,
            "detail_tech": " · ".join(tech_parts) + ".",
        }

    missing = []
    if sqft is None or sqft <= 0:
        missing.append("square footage in Settings")
    if ua is None:
        missing.append("the thermal model (10 days of indoor temps)")
    if sqft is None or sqft <= 0:
        short_plain = "Needs sq ft & model" if ua is None else "Needs sq ft"
        short_tech = "Missing floor_area_sqft"
    else:
        short_plain = "Needs 10d model"
        short_tech = "Waiting on RC fit"
    bp_note = f" Heating starts around {bp:.0f} °F." if _fin(bp) else ""
    return {
        "id": "envelope",
        "title": "House insulation & tightness",
        "status": "waiting",
        "label_plain": short_plain,
        "label_tech": short_tech,
        "detail_plain": "Add " + " and ".join(missing) + " to benchmark against other homes." + bp_note,
        "detail_tech": f"{zone_short} UA/ft² benchmark requires UA (rc_heat) and floor_area_sqft.{bp_note}",
    }


def scorecard(conn: sqlite3.Connection) -> dict:
    """Return standards-backed ratings for equipment and house envelope."""
    normals = _normals_dict(conn)
    design_val = normals.get("design_temp_99")
    design_f = float(design_val) if _fin(design_val) else None
    housing_type = (config.get_setting(conn, "housing_type") or "site_built").strip().lower()
    _, env_standard = _climate_zone_labels(normals, housing_type)
    eq = engine.latest(conn, "equipment")
    cp_heat = engine.latest(conn, "cp_heat")
    return {
        "equipment": [
            _efficiency_rating(conn),
            _cycling_rating(eq),
            _design_margin_rating(conn, design_f),
        ],
        "house": [
            _envelope_rating(conn, design_f, cp_heat),
        ],
        "standards": ["ENERGY STAR Cold Climate", "ACCA Manual S", env_standard],
    }
