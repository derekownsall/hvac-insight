"""Before/after comparison page and API (Task 24).

``POST /api/compare`` takes ``{before_start, before_end, after_start, after_end}`` (local dates, inclusive) or
``{log_id[, days_each_side]}`` and returns the comparison (``analysis/compare.py``) as the pages show it: the savings
with its interval, the thermal-model headline and parameter changes, the typical-year change and the day rows for the
predicted-versus-actual chart; or, when it refuses, the human-readable reason (HTTP 200). It reads stored days and
samples only; nothing is sent to the thermostat or the weather service. The thermal-model part fits two grey-box models
and takes minutes, so the work runs as a background job (``hvac/web/jobs.py``): the POST validates the request and
answers ``202 {"job": id, "status": "running"}`` (or 200 with the result when the same request on the same data finished
recently), and ``GET /api/compare/jobs/{id}`` returns the status, then the result.
"""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Body, HTTPException, Request

from hvac.analysis import compare
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.web import jobs
from hvac.web.app import db_session, register_router, render_page, render_result, valid_date

router = APIRouter()

MIN_DATE, MAX_DATE = date(1990, 1, 1), date(2100, 12, 31)
MAX_DAYS_EACH_SIDE = 365


def _date(payload: dict, key: str) -> date:
    if payload.get(key) in (None, ""):
        raise HTTPException(422, f"{key} is required (YYYY-MM-DD), or give a log_id")
    d = date.fromisoformat(valid_date(payload.get(key)))
    if not MIN_DATE <= d <= MAX_DATE:
        raise HTTPException(422, f"{key} must be between {MIN_DATE} and {MAX_DATE}")
    return d


def _int(payload: dict, key: str, low: int, high: int | None = None) -> int:
    v = payload.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < low or (high is not None and v > high):
        raise HTTPException(422, f"{key} must be a whole number" + (f" from {low} to {high}" if high is not None else f" of at least {low}"))
    return v


def render_compare(result: AnalysisResult) -> dict:
    out = render_result(result)
    if not result.ok and result.refusal != compare.REFUSE_FEW_DAYS:
        out["message"] = result.refusal   # "not enough data yet" would misdescribe a configuration change or a poor baseline
    out["kind"] = result.kind
    out["details"] = _clean(result.details)
    return out


def _request(payload: dict) -> tuple:
    """The validated request as a hashable key (422 for a bad one)."""
    if payload.get("log_id") is not None:
        log_id = _int(payload, "log_id", 1)
        each = _int(payload, "days_each_side", 1, MAX_DAYS_EACH_SIDE) if "days_each_side" in payload else compare.DEFAULT_DAYS_EACH_SIDE
        return ("log", log_id, each)
    before = (_date(payload, "before_start"), _date(payload, "before_end"))
    after = (_date(payload, "after_start"), _date(payload, "after_end"))
    return ("dates", before, after)


def run_compare(conn, req: tuple) -> dict:
    if req[0] == "log":
        return render_compare(compare.compare_log_entry(conn, req[1], req[2]))
    return render_compare(compare.compare(conn, req[1], req[2]))


@router.post("/api/compare")
def api_compare(request: Request, payload: dict = Body(...)):
    req = _request(payload)
    with db_session(request) as conn:
        version = jobs.data_version(conn)
    job = jobs.jobs_of(request.app).submit(("compare", req, version), jobs.run_with_connection(jobs.conn_factory_of(request), lambda c: run_compare(c, req)))
    return jobs.respond(job)


@router.get("/api/compare/jobs/{job_id}")
def api_compare_job(request: Request, job_id: str):
    job = jobs.jobs_of(request.app).get(job_id)
    if job is None or job.key[0] != "compare":
        raise HTTPException(404, jobs.LOST_MESSAGE)
    return jobs.respond(job)


@router.get("/compare", include_in_schema=False, name="page_compare")
def page_compare(request: Request):
    return render_page(request, "compare.html", "Before and after")


register_router(router, ("/compare", "Before/after"))
