"""One long-running process: the collector, the weather jobs and any registered jobs.

Later tasks add jobs with `register_job(name, factory)`; the factory receives an `AppContext`
and returns a coroutine that runs until `ctx.stop` is set. The dashboard is one such job
(`hvac.web.app.web_job`), included unless `run_all(with_web=False)` / `run --no-web`.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import signal
import socket
import sqlite3
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import DefaultResolver

from hvac import config, db

log = logging.getLogger(__name__)

RESTART_DELAY_S = 60.0   # a crashed job is restarted after this long
STOP_GRACE_S = 8.0       # on stop, jobs get this long to finish before being cancelled (< Docker 10s SIGKILL)
STOP_FILE = "hvac.stop"
STOP_CHECK_S = 2.0
ROLLOVER_COOLDOWN_S = 60.0
MAINTENANCE_EVERY_S = 3600.0
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUPS = 4          # hvac.log plus 4 backups = 5 files of 2 MB
_monotonic = time.monotonic

_IMDS_V4 = ipaddress.ip_network("169.254.0.0/16")
_IMDS_V6 = ipaddress.ip_address("fd00:ec2::254")


def _is_imds_address(host: str) -> bool:
    """True for cloud instance-metadata link-local addresses (allows LAN, loopback, and IPv6 mDNS)."""
    raw = (host or "").strip().strip("[]").split("%", 1)[0]
    if not raw:
        return False
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv4Address):
        return ip in _IMDS_V4
    return ip == _IMDS_V6


class _SafeResolver(AbstractResolver):
    """Wrap ``aiohttp.DefaultResolver`` to block cloud IMDS addresses while allowing LAN, loopback, and IPv6 mDNS."""

    def __init__(self, inner: AbstractResolver | None = None) -> None:
        self._inner = inner or DefaultResolver()

    async def resolve(
        self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_UNSPEC
    ) -> list[dict[str, Any]]:
        if _is_imds_address(host):
            raise OSError(f"blocked cloud metadata address: {host}")
        records = await self._inner.resolve(host, port=port, family=family)
        for rec in records:
            if _is_imds_address(str(rec.get("host", ""))):
                raise OSError("blocked cloud metadata address")
        return records

    async def close(self) -> None:
        await self._inner.close()


class _SafeConnector(aiohttp.TCPConnector):
    """``TCPConnector`` that also blocks literal IMDS IPs before ``_resolve_host`` short-circuits."""

    async def _resolve_host(self, host: str, port: int, traces: Any = None) -> list[Any]:
        if _is_imds_address(host):
            raise OSError(f"blocked cloud metadata address: {host}")
        return await super()._resolve_host(host, port, traces=traces)


def build_connector() -> aiohttp.TCPConnector:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return _SafeConnector(
            resolver=_SafeResolver(),
            ttl_dns_cache=300,
            happy_eyeballs_delay=0.25,
            enable_cleanup_closed=True,
        )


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
    rotate later (with a 60-second retry cooldown), instead of thrashing syscalls on every line."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._next_rollover_try = 0.0

    def shouldRollover(self, record) -> int:  # type: ignore[override]
        if _monotonic() < self._next_rollover_try:
            return 0
        return super().shouldRollover(record)

    def doRollover(self) -> None:
        if _monotonic() < self._next_rollover_try:
            return
        if self.stream:
            self.stream.close()
            self.stream = None
        probe = self.baseFilename + ".rotating"
        try:
            os.replace(self.baseFilename, probe)   # try before the backups are shuffled
            os.replace(probe, self.baseFilename)
        except OSError:
            self._next_rollover_try = _monotonic() + ROLLOVER_COOLDOWN_S
            self.stream = self._open()
            return
        self._next_rollover_try = 0.0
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
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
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

    async def maintenance_job(ctx: AppContext) -> None:
        from hvac import backup
        from hvac.sources import smarthub

        def scan_imports() -> None:
            folder = config.data_dir()
            imp = folder / "imports"
            if not imp.is_dir():
                return
            conn = ctx.conn_factory()
            try:
                smarthub.scan_import_folder(conn, imp)
            except Exception:
                log.warning("could not scan imports folder", exc_info=True)
            finally:
                conn.close()

        def auto_backup() -> None:
            try:
                made = backup.maybe_auto_backup(config.data_dir())
                if made is not None:
                    log.info("wrote weekly local backup %s", made.name)
            except Exception:
                log.warning("could not write weekly local backup", exc_info=True)

        await asyncio.to_thread(scan_imports)
        try:
            await asyncio.wait_for(ctx.stop.wait(), 60.0)
            return
        except TimeoutError:
            pass
        while not ctx.stop.is_set():
            await asyncio.to_thread(scan_imports)
            await asyncio.to_thread(auto_backup)
            try:
                await asyncio.wait_for(ctx.stop.wait(), MAINTENANCE_EVERY_S)
            except TimeoutError:
                pass

    async def autopilot_job(ctx: AppContext) -> None:
        from hvac.analysis import autopilot

        try:
            await asyncio.wait_for(ctx.stop.wait(), 45.0)
            return
        except TimeoutError:
            pass
        while not ctx.stop.is_set():
            conn = ctx.conn_factory()
            try:
                await autopilot.step(conn, ctx.http, collector=ctx.collector)
            except Exception:
                log.warning("autopilot step failed", exc_info=True)
            finally:
                conn.close()
            try:
                await asyncio.wait_for(ctx.stop.wait(), 15 * 60.0)
            except TimeoutError:
                pass

    return {"systems": systems_job, "sensors": sensors_job, "cycles": cycles_job, "collector": collector_job,
            "power": power_job, "weather": weather_job, "analysis": analysis_job, "alerts": alerts_job,
            "autopilot": autopilot_job, "maintenance": maintenance_job}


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


def request_stop(folder: Path, timeout_s: float = 8.0) -> str:
    """Touch ``<folder>/hvac.stop`` and wait up to ``timeout_s`` for ``hvac.lock`` to be released.

    Returns ``"not_running"``, ``"stopped"``, or ``"timeout"``.
    """
    folder = Path(folder)
    sentinel = folder / STOP_FILE
    probe = acquire_instance_lock(folder)
    if probe is not None:
        release_instance_lock(probe)
        sentinel.unlink(missing_ok=True)
        return "not_running"
    sentinel.write_text(f"{os.getpid()}\n", encoding="ascii")
    deadline = _monotonic() + timeout_s
    while _monotonic() < deadline:
        time.sleep(0.15)
        probe = acquire_instance_lock(folder)
        if probe is not None:
            release_instance_lock(probe)
            sentinel.unlink(missing_ok=True)
            return "stopped"
    return "timeout"


async def _watch_stop_file(folder: Path, stop: asyncio.Event) -> None:
    sentinel = Path(folder) / STOP_FILE
    while not stop.is_set():
        if sentinel.exists():
            sentinel.unlink(missing_ok=True)
            log.info("graceful stop requested via %s", STOP_FILE)
            stop.set()
            return
        try:
            await asyncio.wait_for(stop.wait(), STOP_CHECK_S)
        except TimeoutError:
            pass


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
    (folder / STOP_FILE).unlink(missing_ok=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    _orig_exc_handler = loop.get_exception_handler()

    def _loop_exc_handler(lp, context):
        exc = context.get("exception")
        if (
            isinstance(exc, ConnectionResetError)
            and getattr(exc, "winerror", None) == 10054
            and "_ProactorBasePipeTransport" in str(context.get("handle") or context.get("message") or "")
        ):
            log.debug("suppressed benign Windows Proactor socket reset (WinError 10054)")
            return
        if _orig_exc_handler is not None:
            _orig_exc_handler(lp, context)
        else:
            lp.default_exception_handler(context)

    loop.set_exception_handler(_loop_exc_handler)
    previous = _install_signal_handlers(loop, stop) if install_signals else []
    collector_conn = db.connect()
    try:
        _upgrade_stored_figures(collector_conn)
        timeout = aiohttp.ClientTimeout(total=30)
        connector = build_connector()
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as http:
            collector = factory.build_thermostat(collector_conn, http)
            ctx = AppContext(conn_factory=db.connect, http=http, collector=collector, stop=stop,
                             connections=factory.snapshot(collector_conn))
            log.info("HVAC Insight started (data folder %s)", config.data_dir())
            watcher = asyncio.create_task(_watch_stop_file(folder, stop), name="stop-watcher")
            try:
                await run_jobs(ctx, {**_builtin_jobs(), **_web_jobs(with_web), **_JOBS})
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            log.info("HVAC Insight stopped")
    finally:
        (folder / STOP_FILE).unlink(missing_ok=True)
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
