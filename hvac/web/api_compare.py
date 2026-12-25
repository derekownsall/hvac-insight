"""Before/after comparison page and API (Task 24).

``POST /api/compare`` takes ``{before_start, before_end, after_start, after_end}`` (local dates, inclusive) or
``{log_id[, days_each_side]}`` and returns the comparison (``analysis/compare.py``) as the pages show it: the savings
with its interval, the thermal-model headline and parameter changes, the typical-year change and the day rows for the
predicted-versus-actual chart; or, when it refuses, the human-readable reason (HTTP 200). ``season`` may be
``"heating"``, ``"cooling"`` or ``"auto"`` (the default): auto compares whichever season the two periods have the days
for, and when they have both, the answer carries the second one in ``other``. A cooling answer also carries ``rate``
(dollars per hour of cooling, or null). It reads stored days and
samples only; nothing is sent to the thermostat or the weather service. The thermal-model part fits two grey-box models
and takes minutes, so the work runs as a background job (``hvac/web/jobs.py``): the POST validates the request and
answers ``202 {"job": id, "status": "running"}`` (or 200 with the result when the same request on the same data finished
recently), and ``GET /api/compare/jobs/{id}`` returns the status, then the result.
"""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Body, HTTPException, Request

from hvac import cost
from hvac.analysis import compare
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.web import jobs
from hvac.web.api_bills import _today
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


SEASON_CHOICES = ("auto", *compare.SEASONS)


def _request(payload: dict) -> tuple:
    """The validated request as a hashable key (422 for a bad one)."""
    season = payload.get("season", "auto")
    if season not in SEASON_CHOICES:
        raise HTTPException(422, "season must be auto, heating or cooling")
    if payload.get("log_id") is not None:
        log_id = _int(payload, "log_id", 1)
        if log_id >= 2 ** 63:   # no database id is that large
            raise HTTPException(422, "no such log entry")
        each = _int(payload, "days_each_side", 1, MAX_DAYS_EACH_SIDE) if "days_each_side" in payload else compare.DEFAULT_DAYS_EACH_SIDE
        return ("log", season, log_id, each)
    before = (_date(payload, "before_start"), _date(payload, "before_end"))
    after = (_date(payload, "after_start"), _date(payload, "after_end"))
    if before[0] > before[1]:
        raise HTTPException(422, "before_start must not be after before_end")
    if after[0] > after[1]:
        raise HTTPException(422, "after_start must not be after after_end")
    if (before[1] - before[0]).days + 1 > MAX_DAYS_EACH_SIDE or (after[1] - after[0]).days + 1 > MAX_DAYS_EACH_SIDE:
        raise HTTPException(422, f"each date window may span at most {MAX_DAYS_EACH_SIDE} days")
    return ("dates", season, before, after)


def run_compare(conn, req: tuple, today: date) -> dict:
    kind, season = req[0], req[1]
    if season != "auto":
        seasons = [season]
    else:
        periods = compare.log_periods(conn, req[2], req[3]) if kind == "log" else (req[2], req[3])
        seasons = compare.seasons_to_compare(conn, periods[0], periods[1]) if periods else ["heating"]
    answers = []
    for name in seasons:
        if kind == "log":
            out = render_compare(compare.compare_log_entry(conn, req[2], req[3], name))
        else:
            out = render_compare(compare.compare(conn, req[2], req[3], name))
        out["season"] = name
        if name == "cooling":
            out["rate"] = cost.per_cooling_hour(conn, today)
        answers.append(out)
    answers.sort(key=lambda x: not x["ok"])   # a season that could be compared leads; a refused one is still shown beside it
    if len(answers) > 1:
        answers[0]["other"] = answers[1]
    return answers[0]


@router.post("/api/compare")
def api_compare(request: Request, payload: dict = Body(...)):
    req = _request(payload)
    with db_session(request) as conn:
        version = jobs.data_version(conn)
        today = _today(request, conn)
    work = jobs.run_with_connection(jobs.conn_factory_of(request), lambda c: run_compare(c, req, today))
    try:
        job = jobs.jobs_of(request.app).submit(("compare", req, version), work)
    except jobs.QueueFullError:
        raise HTTPException(429, "too many background runs queued; wait a moment and try again") from None
    return jobs.respond(job)


@router.get("/api/compare/jobs/{job_id}")
def api_compare_job(request: Request, job_id: str):
    with db_session(request) as conn:
        db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    job = jobs.jobs_of(request.app).get(job_id)
    if job is None or len(job.key) < 3 or job.key[0] != "compare" or job.key[2][0] != db_path:
        raise HTTPException(404, jobs.LOST_MESSAGE)
    return jobs.respond(job)


@router.get("/compare", include_in_schema=False, name="page_compare")
def page_compare(request: Request):
    return render_page(request, "compare.html", "Before and after")


register_router(router, ("/compare", "Before/after"))
