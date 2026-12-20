"""One long-running process: the collector, the weather jobs and any registered jobs.

Later tasks add jobs with `register_job(name, factory)`; the factory receives an `AppContext`
and returns a coroutine that runs until `ctx.stop` is set. The dashboard is one such job
(`hvac.web.app.web_job`), included unless `run_all(with_web=False)` / `run --no-web`.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sqlite3
import sys
import threading
import time
import traceback
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

import aiohttp

from hvac import config, db

log = logging.getLogger(__name__)

RESTART_DELAY_S = 60.0   # a crashed job is restarted after this long
STOP_GRACE_S = 10.0      # on stop, jobs get this long to finish before being cancelled
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUPS = 4          # hvac.log plus 4 backups = 5 files of 2 MB


@dataclass
class AppContext:
    """What every job gets. Jobs open their own connection with `conn_factory`."""

    conn_factory: Callable[[], sqlite3.Connection]
    http: aiohttp.ClientSession
    collector: "Collector | None"  # noqa: F821  (imported lazily; see run_all)
    stop: asyncio.Event
    connections: dict[str, str] | None = None  # the connection settings the running jobs were built from


JobFactory = Callable[[AppContext], Awaitable[None]]
_JOBS: dict[str, JobFactory] = {}
CYCLES_EVERY_S = 60   # how stale the drawn run periods can be


def register_job(name: str, factory: JobFactory) -> None:
    _JOBS[name] = factory


def registered_jobs() -> dict[str, JobFactory]:
    return dict(_JOBS)


# ---- logging ---------------------------------------------------------------------
class _LogHandler(RotatingFileHandler):
    """Windows cannot rename a file another program has open (someone watching the log). Then keep appending and
    rotate later, instead of losing every line until it is closed."""

    def doRollover(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        probe = self.baseFilename + ".rotating"
        try:
            os.replace(self.baseFilename, probe)   # try before the backups are shuffled
            os.replace(probe, self.baseFilename)
        except OSError:
            self.stream = self._open()
            return
        super().doRollover()


def setup_logging(log_dir: Path | None = None) -> RotatingFileHandler:
    """Log to <data>/logs/hvac.log (rotating). Returns the handler so callers can remove it."""
    log_dir = Path(log_dir) if log_dir is not None else config.data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = _LogHandler(
        log_dir / "hvac.log", maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    return handler


# ---- supervision -----------------------------------------------------------------
async def _supervise(name: str, factory: JobFactory, ctx: AppContext) -> None:
    """Run one job; if it crashes, log it and start it again after RESTART_DELAY_S."""
    while not ctx.stop.is_set():
        try:
            await factory(ctx)
            if ctx.stop.is_set():
                return
            log.warning("job %r returned on its own; restarting in %.0f s", name, RESTART_DELAY_S)
        except asyncio.CancelledError:
            raise
        except Exception:  # includes ExceptionGroup from a TaskGroup
            log.exception("job %r crashed; restarting in %.0f s", name, RESTART_DELAY_S)
        try:
            await asyncio.wait_for(ctx.stop.wait(), RESTART_DELAY_S)
        except TimeoutError:
            pass


async def run_jobs(ctx: AppContext, jobs: dict[str, JobFactory]) -> None:
    """Run all jobs side by side until ctx.stop is set, then wait up to STOP_GRACE_S for them."""
    tasks = [asyncio.create_task(_supervise(n, f, ctx), name=f"job:{n}") for n, f in jobs.items()]
    try:
        await ctx.stop.wait()
    finally:
        ctx.stop.set()  # also when this coroutine itself is cancelled
        _, pending = await asyncio.wait(tasks, timeout=STOP_GRACE_S) if tasks else (set(), set())
        for t in pending:
            log.warning("job %s did not stop in %.0f s; cancelling", t.get_name(), STOP_GRACE_S)
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


def _builtin_jobs() -> dict[str, JobFactory]:
    from hvac.alerts import alerts_job
    from hvac.analysis.cycles import refresh_recent_cycles
    from hvac.analysis.engine import analysis_job
    from hvac.cloud.client import CieloClient
    from hvac import systems
    from hvac.sources import factory, rooms
    from hvac.sources import systems as system_readers
    from hvac.weather.fetcher import WeatherJobs

    async def collector_job(ctx: AppContext) -> None:
        # A fresh client on every (re)start picks up a new `login` from session.json; also publish on ctx.cielo_client
        # so secondary smarthvac readers always follow the active shared client.
        if hasattr(ctx.collector, "client"):
            shared = CieloClient(ctx.http, config.data_dir() / "session.json")
            ctx.cielo_client = shared
            ctx.collector.client = shared
        await ctx.collector.run(ctx.stop)

    async def power_job(ctx: AppContext) -> None:
        conn = ctx.conn_factory()
        try:
            poller = factory.build_power(conn, ctx.http)
            await (ctx.stop.wait() if poller is None else poller.run(ctx.stop))
        finally:
            conn.close()

    async def weather_job(ctx: AppContext) -> None:
        conn = ctx.conn_factory()
        try:
            await WeatherJobs(conn, ctx.http).run(ctx.stop)
        finally:
            conn.close()

    async def cycles_job(ctx: AppContext) -> None:
        def refresh() -> None:   # its own connection, opened in the worker thread
            conn = ctx.conn_factory()
            try:
                refresh_recent_cycles(conn, datetime.now(timezone.utc))
                for s in systems.all_systems(conn)[1:]:
                    try:
                        other = systems.open_system(conn, s["id"])
                        try:
                            refresh_recent_cycles(other, datetime.now(timezone.utc))
                        finally:
                            other.close()
                    except Exception:
                        log.warning("could not refresh cycles for heat pump %s", s["id"], exc_info=True)
            finally:
                conn.close()

        while not ctx.stop.is_set():
            await asyncio.to_thread(refresh)
            try:
                await asyncio.wait_for(ctx.stop.wait(), CYCLES_EVERY_S)
            except TimeoutError:
                pass

    async def sensors_job(ctx: AppContext) -> None:
        await rooms.run(ctx.conn_factory, ctx.http, ctx.stop, time.time)

    async def systems_job(ctx: AppContext) -> None:
        await system_readers.run(ctx)

    return {"systems": systems_job, "sensors": sensors_job, "cycles": cycles_job, "collector": collector_job, "power": power_job, "weather": weather_job, "analysis": analysis_job,
            "alerts": alerts_job}


def _web_jobs(with_web: bool) -> dict[str, JobFactory]:
    if not with_web:
        return {}
    from hvac.web.app import web_job

    return {"web": web_job}


def _install_signal_handlers(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> list:
    """Ctrl+C / SIGTERM / Ctrl+Break set `stop`. Returns [(signal, previous handler)] to restore."""
    if threading.current_thread() is not threading.main_thread():
        return []
    previous = []
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        previous.append((sig, signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))))
    return previous


def acquire_instance_lock(folder: Path):
    """Exclusive OS lock on <folder>/hvac.lock, held while the returned file stays open.

    Returns the open file, or None if another process holds the lock.
    """
    f = open(Path(folder) / "hvac.lock", "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    try:
        f.seek(0)
        f.truncate()
        f.write(f"{os.getpid()}\n".encode("ascii"))
        f.flush()
    except OSError:
        pass
    return f


def release_instance_lock(f) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    f.close()


def _upgrade_stored_figures(conn) -> None:
    """Before the jobs start: redo stored figures an upgrade made out of date. A failure never stops the app."""
    from hvac.house import house

    try:
        house.upgrade_sun_figures(conn)
    except Exception:
        log.exception("could not recompute the stored sun figures; it is tried again at the next start")
        conn.rollback()


async def run_all(with_web: bool = True, install_signals: bool = True) -> int:
    """Start the collector, the weather jobs and every registered job; return after a stop.

    Returns 0 after a normal stop, 1 if another instance already runs on this data folder.
    `with_web` adds the dashboard job (uvicorn on the `web_host`:`web_port` settings).
    """
    from hvac.sources import factory

    handler = setup_logging()
    folder = config.data_dir()
    lock = acquire_instance_lock(folder)
    if lock is None:
        msg = f"HVAC Insight is already running for {folder}"
        log.error(msg)
        if sys.stdout is not None:
            print(msg)
        logging.getLogger().removeHandler(handler)
        handler.close()
        return 1
    stop = asyncio.Event()
    previous = _install_signal_handlers(asyncio.get_running_loop(), stop) if install_signals else []
    collector_conn = db.connect()
    try:
        _upgrade_stored_figures(collector_conn)
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            collector = factory.build_thermostat(collector_conn, http)
            ctx = AppContext(conn_factory=db.connect, http=http, collector=collector, stop=stop,
                             connections=factory.snapshot(collector_conn))
            log.info("HVAC Insight started (data folder %s)", config.data_dir())
            await run_jobs(ctx, {**_builtin_jobs(), **_web_jobs(with_web), **_JOBS})
            log.info("HVAC Insight stopped")
    finally:
        for sig, old in previous:
            signal.signal(sig, old)
        collector_conn.close()
        release_instance_lock(lock)
        logging.getLogger().removeHandler(handler)
        handler.close()
    return 0


def _log_startup_failure() -> None:
    """Under pythonw nobody sees a traceback: put it in the log, or in a plain file if logging fails."""
    text = traceback.format_exc()
    try:
        handler = setup_logging()
        try:
            log.error("HVAC Insight failed to start:\n%s", text)
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
    except Exception:
        import tempfile

        for folder in (None, Path(tempfile.gettempdir())):
            try:
                base = folder or config.data_dir() / "logs"
                base.mkdir(parents=True, exist_ok=True)
                with open(base / "hvac-startup-error.log", "a", encoding="utf-8") as f:
                    f.write(text)
                return
            except Exception:
                continue


def run_main(with_web: bool = True) -> int:
    """CLI entry for `run`: never lets a start-up exception vanish."""
    try:
        return asyncio.run(run_all(with_web=with_web)) or 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        _log_startup_failure()
        return 1
