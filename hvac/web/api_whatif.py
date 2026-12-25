"""What-if planner page: pick a house change (a preset or sliders) and see what it does to heating, cooling, the cold
limit and the hold time over a typical weather year.

``GET /api/whatif`` lists the presets, the slider parameters and range, the default setpoints and whether the thermal
model needed is available. ``POST /api/whatif {preset | changes, heat_sp, cool_sp}`` runs the planner (on demand, one
simulation of the typical year per parameter draw, so it can take a minute) as a background job
(``hvac/web/jobs.py``): it answers ``202 {"job": id}`` and ``GET /api/whatif/jobs/{id}`` returns the result as the other
pages show them once it is done. Results are estimates; nothing here talks to the thermostat or changes a setting.
"""
from __future__ import annotations

import json
import math
import sqlite3

from fastapi import APIRouter, Body, HTTPException, Request

from hvac import config
from hvac.analysis import engine, rc_model, whatif
from hvac.analysis.stats import _clean
from hvac.web import jobs
from hvac.web.app import db_session, get_tz, register_router, render_page, render_result
from hvac.weather.typical_year import load_typical_year

router = APIRouter()

SLIDERS = ("k_ua", "k_inf", "a_n", "a_e", "a_s", "a_w", "q0")
SP_RANGE = (40.0, 90.0)


def _fits(conn: sqlite3.Connection) -> tuple[rc_model.RCFit | None, rc_model.RCFit | None]:
    return (rc_model.usable_fit(engine.latest(conn, "rc_heat"), "heat"),
            rc_model.usable_fit(engine.latest(conn, "rc_cool"), "cool"))


def _default_setpoints(conn: sqlite3.Connection) -> dict[str, float]:
    out = {"heat_sp": whatif.DEFAULT_HEAT_SP, "cool_sp": whatif.DEFAULT_COOL_SP}
    last = conn.execute("SELECT MAX(ts) FROM sample").fetchone()[0]
    if last is None:
        return out
    for col in ("heat_sp", "cool_sp"):
        vals = sorted(r[0] for r in conn.execute(
            f"SELECT {col} FROM sample WHERE ts > ? AND {col} IS NOT NULL", (int(last) - 14 * 86400,)))
        if vals:
            out[col] = float(vals[len(vals) // 2])
    return out


def _design_temp(conn: sqlite3.Connection) -> float | None:
    try:
        normals = json.loads(config.get_setting(conn, "normals_json") or "null")
    except ValueError:
        return None
    value = normals.get("design_temp_99") if isinstance(normals, dict) else None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _setpoint(payload: dict, key: str, default: float) -> float:
    raw = payload.get(key)
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise HTTPException(422, f"{key} must be a number of degrees F") from None
    if not (SP_RANGE[0] <= v <= SP_RANGE[1]):
        raise HTTPException(422, f"{key} must be between {SP_RANGE[0]:.0f} and {SP_RANGE[1]:.0f} degrees F")
    return v


def build_info(conn: sqlite3.Connection) -> dict:
    heat, cool = _fits(conn)
    typical = load_typical_year(conn)
    unseen = engine.unseen_refusal(conn, "rc_heat")
    heating_message = None if heat is not None else (
        unseen.refusal if unseen else "the heating thermal model (rc_heat) has not been fitted yet")
    if heat is None and cool is None:
        message = "not enough data yet: " + heating_message
    elif len(typical) < whatif.MIN_TYPICAL_HOURS:
        message = "not enough data yet: there is no typical weather year; run `python -m hvac weather normals` to build it"
    else:
        message = None
    return {
        "ready": message is None, "message": message, "has_cooling_model": cool is not None,
        "has_heating_model": heat is not None, "heating_message": heating_message,
        "presets": whatif.PRESETS, "sliders": list(SLIDERS), "slider_range": list(whatif.SLIDER_RANGE),
        "defaults": _default_setpoints(conn), "tz": get_tz(conn).key,
    }


def whatif_request(conn: sqlite3.Connection, payload: dict) -> tuple:
    """The validated request (422 for a bad one) as a hashable key: (changes, setpoints)."""
    preset = payload.get("preset")
    raw = payload.get("changes")
    if raw is not None and not isinstance(raw, dict):
        raise HTTPException(422, "changes must be an object of parameter: fraction")
    try:
        changes = whatif.merge_changes(preset if isinstance(preset, str) and preset else None, raw)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    defaults = _default_setpoints(conn)
    setpoints = {
        "heat_sp": _setpoint(payload, "heat_sp", defaults["heat_sp"]), "cool_sp": _setpoint(payload, "cool_sp", defaults["cool_sp"]),
        "tz": get_tz(conn).key, "design_temp_f": _design_temp(conn),
    }
    return tuple(sorted(changes.items())), tuple(sorted(setpoints.items()))


def compute_whatif(conn: sqlite3.Connection, req: tuple) -> dict:
    changes, setpoints = dict(req[0]), dict(req[1])
    heat, cool = _fits(conn)
    result = whatif.whatif(heat, cool, load_typical_year(conn), changes, setpoints, n_draws=whatif.N_DRAWS)
    out = render_result(result)
    out["details"] = _clean(result.details) if result.ok else {}
    return out


@router.get("/api/whatif")
def api_whatif(request: Request):
    with db_session(request) as conn:
        return build_info(conn)


@router.post("/api/whatif")
def api_whatif_run(request: Request, payload: dict = Body(...)):
    with db_session(request) as conn:
        req = whatif_request(conn, payload)
        version = jobs.data_version(conn)
    try:
        job = jobs.jobs_of(request.app).submit(
            ("whatif", req, version, whatif.N_DRAWS),
            jobs.run_with_connection(jobs.conn_factory_of(request), lambda c: compute_whatif(c, req)),
        )
    except jobs.QueueFullError:
        raise HTTPException(429, "too many background runs queued; wait a moment and try again") from None
    return jobs.respond(job)


@router.get("/api/whatif/jobs/{job_id}")
def api_whatif_job(request: Request, job_id: str):
    with db_session(request) as conn:
        db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    job = jobs.jobs_of(request.app).get(job_id)
    if job is None or len(job.key) < 3 or job.key[0] != "whatif" or job.key[2][0] != db_path:
        raise HTTPException(404, jobs.LOST_MESSAGE)
    return jobs.respond(job)


@router.get("/whatif", include_in_schema=False, name="page_whatif")
def page_whatif(request: Request):
    return render_page(request, "whatif.html", "What-if planner")


register_router(router, ("/whatif", "What-if"))
