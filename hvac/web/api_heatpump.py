"""The "Your heat pump" page: the heat pump's certified ratings and where they came from.

``GET /api/heatpump`` shows what is stored (from an ENERGY STAR record, typed in Settings, or nothing yet), one answer
sentence, every rating with a plain-language meaning, and what the thermostat says about the equipment.
``POST /api/heatpump/lookup {model}`` asks ENERGY STAR for the certified pairings of that model number (stores nothing).
``POST /api/heatpump/apply {model, indoor, ahri}`` looks the model up again (the browser's numbers are never trusted)
and stores the chosen pairing's ratings. Nothing here talks to the thermostat.
"""
from __future__ import annotations

import asyncio
import sqlite3

from fastapi import APIRouter, Body, HTTPException, Request

from hvac import equipment_specs as specs
from hvac.web.app import connection_factory, db_session, register_router, render_page

router = APIRouter()


def build_heatpump(conn: sqlite3.Connection) -> dict:
    cur = specs.current(conn)
    return {
        "current": cur,
        "answer": specs.answer(cur),
        "table": specs.table(cur),
        "hints": specs.device_hints(conn),
        "prefill": cur["outdoor_model"],
        "product_finder_url": specs.PRODUCT_FINDER_URL,
        "ahri_directory_url": specs.AHRI_DIRECTORY_URL,
    }


def _text(payload: dict, key: str, required: bool = True) -> str:
    value = payload.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise HTTPException(422, f"{key} must be given as text")
    return value.strip()


async def _lookup(model: str, http=None) -> tuple[str, list[dict]]:
    try:
        clean = specs.clean_model(model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    try:
        return clean, await specs.lookup(clean, http=http)
    except specs.SpecsError as exc:
        raise HTTPException(502, str(exc)) from None


@router.get("/api/heatpump")
def api_heatpump(request: Request):
    with db_session(request) as conn:
        return build_heatpump(conn)


@router.post("/api/heatpump/lookup")
async def api_heatpump_lookup(request: Request, payload: dict = Body(...)):
    ctx = request.app.state.ctx
    http = ctx.http if ctx is not None else None
    model, rows = await _lookup(_text(payload, "model"), http=http)
    return {"model": model, "rows": rows}


@router.post("/api/heatpump/apply")
async def api_heatpump_apply(request: Request, payload: dict = Body(...)):
    model_text, indoor, ahri = _text(payload, "model"), _text(payload, "indoor"), _text(payload, "ahri", required=False)
    ctx = request.app.state.ctx
    http = ctx.http if ctx is not None else None
    model, rows = await _lookup(model_text, http=http)
    hits = specs.matches(rows, indoor, ahri)
    if not hits:
        raise HTTPException(404, f"ENERGY STAR has no certified pairing of {model} with indoor unit {indoor}"
                                 + (f" and AHRI number {ahri}" if ahri else ""))
    if len(hits) > 1:
        raise HTTPException(404, f"{model} with {indoor} has {len(hits)} certified pairings; choose one by its AHRI number")
    factory = connection_factory(request)

    def _store():
        conn = factory()
        try:
            stored = specs.apply(conn, hits[0])
            out = build_heatpump(conn)
            out["stored"] = {k: v for k, v in stored.items() if not k.startswith("_")}
            out["kept"], out["recompute"] = stored["_kept"], stored["_recompute"]
            return out
        finally:
            conn.close()

    return await asyncio.to_thread(_store)


@router.get("/heatpump", include_in_schema=False, name="page_heatpump")
def page_heatpump(request: Request):
    return render_page(request, "heatpump.html", "Your heat pump")


register_router(router, ("/heatpump", "Your heat pump"))
