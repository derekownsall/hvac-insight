"""Sun page: the sun coefficient, the walls the sun comes in through, and sunny against cloudy days.

``GET /api/sun`` returns the latest stored ``solar``, ``sun_pairs`` and ``cp_heat_night`` results (values with
intervals and a grade, or the reason they refused) with the pieces the charts need: the walls (compass key,
current front/back/left/right label, aperture with interval), the day pairs, the hourly runtime profiles of
clear and overcast days and the afternoon overshoot, and today's sun so far with the runtime it saved. The same pair
figures for cooling days come from ``sun_pairs_cool`` (``pairs_cool``, ``cool_*``), with ``cooling_seen`` (has the heat
pump ever cooled) and ``added_today_min`` (cooling today's sun added).
Labels follow the ``house_front_bearing`` setting as it is now, not as it was when the result was stored.
Read-only: nothing here touches the thermostat or the network.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
from fastapi import APIRouter, Request

from hvac import config
from hvac.analysis import engine, solar
from hvac.web.app import db_session, get_tz, now_utc, register_router, render_page, render_result

router = APIRouter()


def _bearing(conn: sqlite3.Connection) -> float | None:
    return solar._bearing({"house_front_bearing": config.get_setting(conn, "house_front_bearing")})


def _walls(result, labels: dict[str, str]) -> dict:
    """Wall rows in compass order, preferring square feet over the model's raw units when every wall has them."""
    walls = (result.details.get("walls") if result is not None and result.ok else None) or {}
    use_ft2 = bool(walls) and all(d.get("aperture_ft2") is not None for d in walls.values())
    rows = []
    for w in solar.WALLS:
        d = walls.get(w)
        if d is None:
            continue
        if use_ft2:
            rows.append({"wall": w, "label": labels[w], "compass": solar.COMPASS[w], "value": d["aperture_ft2"], "lo": None, "hi": None, "rel_se": d["rel_se"]})
        else:  # milli-degF per hour per W/m2: the raw model unit is too small to read
            rows.append({"wall": w, "label": labels[w], "compass": solar.COMPASS[w], "value": d["aperture"] * 1000,
                         "lo": d["lo"] * 1000, "hi": d["hi"] * 1000, "rel_se": d["rel_se"]})
    return {"unit": "ft²" if use_ft2 else "m°F/h per W/m²", "rows": rows}


def build_sun(conn: sqlite3.Connection, now: pd.Timestamp) -> dict:
    tz = get_tz(conn)
    bearing = _bearing(conn)
    labels = solar.wall_labels(bearing)
    sol, pairs, night = engine.latest(conn, solar.SOLAR), engine.latest(conn, solar.SUN_PAIRS), engine.latest(conn, "cp_heat_night")
    heat = engine.latest(conn, "cp_heat")
    kwh = solar.sun_so_far_kwh(conn, tz, now)
    ok = sol is not None and sol.ok
    pd_ = pairs.details if pairs is not None and pairs.ok else {}
    cool_pairs = engine.latest(conn, solar.SUN_PAIRS_COOL)
    cd = cool_pairs.details if cool_pairs is not None and cool_pairs.ok else {}
    cooled = conn.execute("SELECT 1 FROM day WHERE json_extract(data_json, '$.runtime_cool_min') > 0 LIMIT 1").fetchone()
    return {
        "tz": tz.key,
        "front_bearing": bearing,
        "labels": labels,
        "solar": render_result(sol),
        "seasons": sol.details.get("seasons", {}) if ok else {},
        "walls": _walls(sol, labels),
        "walls_reason": sol.details.get("walls_reason") if ok else None,
        "pairs": render_result(pairs),
        "pair_rows": pd_.get("pairs", []),
        "profile": {"clear": pd_.get("hourly_profile_clear"), "cloudy": pd_.get("hourly_profile_cloudy")},
        "overshoot_f": pd_.get("overshoot_f"),
        "cooling_seen": cooled is not None,
        "pairs_cool": render_result(cool_pairs),
        "cool_pair_rows": cd.get("pairs", []),
        "cool_profile": {"clear": cd.get("hourly_profile_clear"), "cloudy": cd.get("hourly_profile_cloudy")},
        "cool_overshoot_f": cd.get("overshoot_f"),
        "added_today_min": solar.sun_added_min(engine.latest(conn, "cp_cool"), kwh),
        "night": render_result(night),
        "night_cool": render_result(engine.latest(conn, "cp_cool_night")),
        "all_day_cool": render_result(engine.latest(conn, "cp_cool")),
        "all_day": render_result(heat),
        "today": {"sun_kwh": kwh, "sun_saved_min": solar.sun_saved_min(heat, kwh)},
    }


@router.get("/api/sun")
def api_sun(request: Request):
    with db_session(request) as conn:
        return build_sun(conn, now_utc(request))


@router.get("/sun", include_in_schema=False, name="page_sun")
def page_sun(request: Request):
    return render_page(request, "sun.html", "Sun")


register_router(router, ("/sun", "Sun"))
