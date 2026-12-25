"""Background jobs for the slow pages (before/after comparison, what-if planner).

A comparison fits two grey-box models (minutes) and the what-if planner simulates a typical year per parameter
draw (about a minute), far longer than a browser or proxy should hold a request open. So the page POSTs its request,
gets ``202 {"job": id, "status": "running"}`` back at once and polls ``GET .../jobs/{id}`` until the job is done.

* One worker thread (``ThreadPoolExecutor(max_workers=1)``) runs every heavy web job, one at a time, so at most one
  CPU-heavy simulation competes with the collector and the nightly engine. Later submissions wait in its queue.
* A job is keyed by its normalised request plus the *data version* (``data_version``: the newest day, model fit,
  configuration change, tag and typical-year row). A second identical request, while the first runs or within
  ``FRESH_S`` after it finished, gets the same job back (the result, when done) instead of a second computation.
* The worker opens its own database connection (``conn_factory``): sqlite connections belong to the thread that
  made them, so the request's connection is never passed in.
* An exception is logged and the job becomes ``failed`` with "internal error; see the log". The last ``MAX_JOBS``
  jobs are kept in memory only: after a restart (or once evicted) the id is unknown and the poll answers 404
  with a sentence that says to run it again.

Nothing here talks to the thermostat.
"""
from __future__ import annotations

import itertools
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

MAX_JOBS = 16
MAX_PENDING = 4
FRESH_S = 6 * 3600
FAILED_MESSAGE = "internal error; see the log"
LOST_MESSAGE = "this result is no longer available (the app restarted, or newer runs replaced it); run it again"


class QueueFullError(RuntimeError):
    """Raised when too many background web jobs are already queued."""


@dataclass
class Job:
    id: str
    key: tuple
    status: str = "running"               # running | done | failed
    started: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    finished: float | None = None
    finished_mono: float | None = None
    result: Any = None
    message: str | None = None
    _mono_clock: Callable[[], float] = field(default=time.monotonic, repr=False, compare=False)

    def info(self, now: float | None = None) -> dict:
        now_mono = self._mono_clock() if now is None else now
        end_mono = self.finished_mono if self.finished_mono is not None else now_mono
        return {
            "job": self.id, "status": self.status,
            "started": datetime.fromtimestamp(self.started, timezone.utc).isoformat(),
            "elapsed_s": round(max(end_mono - self.started_mono, 0.0), 1),
        }


class Jobs:
    """The single-worker job queue of one app (``app.state.jobs``)."""

    def __init__(self, max_jobs: int = MAX_JOBS, fresh_s: float = FRESH_S, clock: Callable[[], float] = time.monotonic):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hvac-web-job")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._max, self._fresh, self._clock = max_jobs, fresh_s, clock
        self._shutdown = False

    def submit(self, key: tuple, fn: Callable[[], Any], *, reuse_done: bool = True) -> Job:
        """The job for ``key``: an existing one that is running (or finished less than ``FRESH_S`` ago when
        ``reuse_done`` is True), else a new one that runs ``fn()`` on the worker. A failed job is never reused."""
        with self._lock:
            now_mono = self._clock()
            for job in reversed(self._jobs.values()):
                if job.key != key:
                    continue
                if job.status == "running" or (
                    reuse_done and job.status == "done"
                    and now_mono - (job.finished_mono if job.finished_mono is not None else now_mono) < self._fresh
                ):
                    return job
            if self._shutdown:
                raise QueueFullError("background worker is shutting down; try again in a moment")
            pending = sum(1 for j in self._jobs.values() if j.status == "running")
            if pending >= MAX_PENDING:
                raise QueueFullError("too many background jobs are already running; try again in a moment")
            now_wall = time.time()
            job = Job(
                id=f"{next(self._ids)}-{int(now_mono * 1000) % 100000:05d}",
                key=key, started=now_wall, started_mono=now_mono, _mono_clock=self._clock,
            )
            self._jobs[job.id] = job
            try:
                self._executor.submit(self._run, job, fn)
            except RuntimeError:
                self._jobs.pop(job.id, None)
                raise QueueFullError("background worker is shutting down; try again in a moment") from None
            self._evict()
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(str(job_id))

    def _run(self, job: Job, fn: Callable[[], Any]) -> None:
        try:
            result = fn()
        except Exception:
            log.exception("background job %s failed", job.id)
            with self._lock:
                job.status, job.message = "failed", FAILED_MESSAGE
                job.finished, job.finished_mono = time.time(), self._clock()
            return
        with self._lock:
            job.result, job.status = result, "done"
            job.finished, job.finished_mono = time.time(), self._clock()

    def _evict(self) -> None:
        """Keep the newest ``max_jobs``; running jobs are dropped last (their thread still finishes)."""
        while len(self._jobs) > self._max:
            victim = next((k for k, j in self._jobs.items() if j.status != "running"), None)
            if victim is None:
                victim = next(iter(self._jobs))
            del self._jobs[victim]

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            self._executor.shutdown(wait=False, cancel_futures=True)


_VERSION_SETTINGS = (
    "tz", "lat", "lon", "floor_area_sqft", "housing_type", "duct_efficiency",
    "nws_station", "compressor_staging", "utility_hp_kw",
    "rated_btuh_47", "rated_btuh_17", "rated_btuh_5", "rated_cooling_btuh",
    "seer2", "eer2", "hspf2", "cop_5f", "unseen_heat", "house_wall_azimuths",
    "house_horizon", "normals_json", "electricity_price", "backup_heat", "units",
    "last_analysis_run",
)


def data_version(conn: sqlite3.Connection) -> tuple:
    """What a cached result depends on: when any of these move, the same request is computed again."""
    q = lambda sql: tuple(conn.execute(sql).fetchone())  # noqa: E731
    placeholders = ",".join("?" * len(_VERSION_SETTINGS))
    settings = tuple(sorted(
        (r[0], r[1]) for r in conn.execute(
            f"SELECT key, value FROM setting WHERE key IN ({placeholders})", _VERSION_SETTINGS
        )
    ))
    return (
        conn.execute("PRAGMA database_list").fetchone()[2],   # which heat pump's file
        q("SELECT MAX(date), COUNT(*), COUNT(excluded_reason) FROM day"),
        q("SELECT MAX(id), MAX(created_at) FROM model_fit"),
        q("SELECT MAX(id), MAX(ts) FROM config_change"),
        q("SELECT COUNT(*), SUM(accepted), GROUP_CONCAT(date || ':' || tag || ':' || COALESCE(note, '') || ':' || COALESCE(accepted, -1) ORDER BY date, tag) FROM day_tag"),
        q("SELECT MAX(id), COUNT(*) FROM log_entry"),
        q("SELECT COUNT(*), MAX(ts) FROM typical_year"),
        q("SELECT COUNT(*), MAX(added_at), COALESCE(SUM(confirmed), 0) FROM bill"),
        q("SELECT MAX(fetched_at) FROM weather"),
        settings,
    )


def run_with_connection(conn_factory: Callable[[], sqlite3.Connection], work: Callable[[sqlite3.Connection], Any]) -> Callable[[], Any]:
    """A job body that opens its own connection in the worker thread, runs ``work(conn)`` and closes it."""
    def body() -> Any:
        conn = conn_factory()
        try:
            return work(conn)
        finally:
            conn.close()
    return body


def job_payload(job: Job) -> tuple[int, dict]:
    """(HTTP status, body) for a job: 202 while it runs, 200 with the result merged in when done, 200 with a
    readable ``message`` when it failed."""
    info = job.info()
    if job.status == "running":
        return 202, info
    if job.status == "failed":
        return 200, {**info, "ok": False, "failed": True, "message": job.message or FAILED_MESSAGE}
    return 200, {**(job.result or {}), **info}


def respond(job: Job):
    from hvac.web.app import SafeJSONResponse  # local: app imports this module when it builds an app

    status, body = job_payload(job)
    return SafeJSONResponse(body, status_code=status)


def conn_factory_of(request) -> Callable[[], sqlite3.Connection]:
    """How the worker opens its own connection: the app context's factory (or the default database)."""
    from hvac.web.app import connection_factory

    return connection_factory(request)


def jobs_of(app) -> Jobs:
    jobs = getattr(app.state, "jobs", None)
    if jobs is None:
        jobs = app.state.jobs = Jobs()
    return jobs
