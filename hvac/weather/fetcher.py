"""Scheduled weather jobs: recent+forecast every 15 min, archive daily, first-run backfill."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
import pandas as pd

from hvac import config, db
from hvac.weather import openmeteo, station, sun
from hvac.weather.store import upsert_weather

STATION_OK_KEY = "station_last_ok"
STATION_ERROR_KEY = "station_last_error"

log = logging.getLogger(__name__)

RECENT_EVERY_S = 15 * 60
ARCHIVE_AT = (3, 30)  # local time of the daily archive refresh
ARCHIVE_LAG_DAYS = 5  # the archive trails real time by about 5 days
ARCHIVE_WINDOW_DAYS = 10
DEFAULT_BACKFILL_DAYS = 30
MAX_HOLD_S = 86400   # the longest a Retry-After is honoured
LAST_OK_KEY = "weather_last_ok"        # setting: Unix time of the last successful fetch (shown on Health)
_COORD_QUERY_RE = re.compile(r"(?i)\b(lat(?:itude)?|lon(?:gitude)?)=[^&\s'\")]+")
_NWS_POINTS_RE = re.compile(r"(/points/)-?\d+(?:\.\d+)?,-?\d+(?:\.\d+)?")


def scrub_location_text(exc: BaseException | str) -> str:
    """Scrub ``latitude=``/``longitude=`` query parameters and ``/points/<lat>,<lon>`` paths before logging."""
    text = str(exc)
    text = _COORD_QUERY_RE.sub(r"\1=[redacted]", text)
    return _NWS_POINTS_RE.sub(r"\1[redacted]", text)


LAST_ERROR_KEY = "weather_last_error"  # setting: what the latest fetch failed with, empty after a success


def latest_device_record(conn: sqlite3.Connection) -> dict | None:
    """Most recent stored device record that carries a weather location, if any."""
    rows = conn.execute(
        "SELECT payload_json FROM raw_event WHERE source IN ('record', 'import') ORDER BY id DESC LIMIT 50"
    ).fetchall()
    for row in rows:
        try:
            payload = json.loads(row[0])
        except ValueError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("deviceWeatherLocation"), dict):
            return payload
    return None


async def ensure_location(conn: sqlite3.Connection, http, device_record: dict | None) -> tuple[float, float]:
    """Settings lat/lon if set, else geocode the device's weather city/state and store the result."""
    lat, lon = config.get_float(conn, "lat"), config.get_float(conn, "lon")
    if lat is not None and lon is not None:
        return lat, lon
    location = (device_record or {}).get("deviceWeatherLocation") or {}
    city, state = location.get("city"), location.get("state")
    if not city or not state:
        raise LookupError("no location: set lat and lon with `settings set lat ...` / `settings set lon ...`")
    lat, lon, name = await openmeteo.geocode(http, city, state)
    config.set_setting(conn, "lat", repr(lat))
    config.set_setting(conn, "lon", repr(lon))
    config.set_setting(conn, "location_name", name)
    return lat, lon


def _retry_after(exc: Exception, now: float) -> float | None:
    """Seconds the service asked us to wait (429 / 503 with Retry-After), else None."""
    if not isinstance(exc, aiohttp.ClientResponseError) or exc.status not in (429, 503) or not exc.headers:
        return None
    value = exc.headers.get("Retry-After", "")
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - now
        except (TypeError, ValueError):
            return None
    return min(max(seconds, 0.0), MAX_HOLD_S)


def weather_point(lat: float, lon: float) -> tuple[float, float]:
    """The location sent to the weather service: rounded to 0.01 degree (about 1 km, finer than its grid), so a
    precise house location found on the Your house page never leaves this computer for the weather. The sun
    geometry still uses the precise location."""
    return round(lat, 2), round(lon, 2)


class _Stopped(Exception):
    """Internal sentinel raised when ``stop`` is set while awaiting an in-flight weather fetch."""


class WeatherJobs:
    def __init__(
        self,
        conn: sqlite3.Connection,
        http,
        now_fn: Callable[[], float] = time.time,
        on_tick: Callable[[], None] | None = None,
    ):
        self.conn = conn
        self.http = http
        self.now_fn = now_fn
        self.on_tick = on_tick
        self._hold: dict[str, float] = {}   # service ("forecast" or "archive") -> do not ask again before this time
        self._stop: asyncio.Event | None = None

    # -- helpers --
    def _tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(config.get_setting(self.conn, "tz") or "America/New_York")
        except Exception:
            return ZoneInfo("America/New_York")

    async def _run_cancelable(self, coro):
        """Await ``coro``, aborting promptly if ``self._stop`` becomes set."""
        stop = self._stop
        if stop is None:
            return await coro
        if stop.is_set():
            coro.close()
            raise _Stopped()
        job_task = asyncio.create_task(coro)
        stop_task = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait({job_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            if job_task in done:
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
                return job_task.result()
            job_task.cancel()
            await asyncio.gather(job_task, return_exceptions=True)
            raise _Stopped()
        except asyncio.CancelledError:
            job_task.cancel()
            stop_task.cancel()
            await asyncio.gather(job_task, stop_task, return_exceptions=True)
            raise

    def _today(self) -> date:
        return datetime.fromtimestamp(self.now_fn(), self._tz()).date()

    async def _location(self) -> tuple[float, float]:
        known = config.get_float(self.conn, "lat") is not None and config.get_float(self.conn, "lon") is not None
        # the device record is only needed to work out a location that is not set yet; it means reading raw events
        return await ensure_location(self.conn, self.http, None if known else latest_device_record(self.conn))

    def next_archive_run(self) -> float:
        """Unix time of the next 03:30 in the configured time zone."""
        tz = self._tz()
        now = datetime.fromtimestamp(self.now_fn(), tz)
        candidate = datetime.combine(now.date(), datetime.min.time(), tz).replace(hour=ARCHIVE_AT[0], minute=ARCHIVE_AT[1])
        if candidate <= now:
            candidate = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tz).replace(
                hour=ARCHIVE_AT[0], minute=ARCHIVE_AT[1]
            )
        return candidate.timestamp()

    # -- jobs --
    async def refresh_recent(self) -> dict[str, int]:
        """Fetch the last 3 days and next 7; store obs (15m, 1h) and forecast (1h)."""
        lat, lon = await self._location()
        now = self.now_fn()
        obs_15m, obs_1h, forecast = await openmeteo.fetch_recent_and_forecast(self.http, *weather_point(lat, lon), now=now)
        # The 15m block has no snow_depth; borrow the latest hourly value so wall albedo sees snow.
        with_snow = obs_15m.copy()
        with_snow["snow_depth"] = (
            obs_1h["snow_depth"].reindex(obs_1h.index.union(obs_15m.index)).ffill().reindex(obs_15m.index)
            if "snow_depth" in obs_1h
            else np.nan
        )
        walls, horizon = sun.house_geometry(self.conn)
        db_file = self.conn.execute("PRAGMA database_list").fetchone()[2]

        def _compute_and_store() -> dict[str, int]:
            w15 = sun.add_sun_columns(with_snow, lat, lon, 15, walls, horizon).drop(columns="snow_depth")
            w1h = sun.add_sun_columns(obs_1h, lat, lon, 60, walls, horizon)
            wf = sun.add_sun_columns(forecast, lat, lon, 60, walls, horizon)
            target = db.connect(Path(db_file)) if db_file else self.conn
            try:
                out = {
                    "obs_15m": upsert_weather(target, w15, "15m", "obs"),
                    "obs_1h": upsert_weather(target, w1h, "1h", "obs"),
                    "forecast_1h": upsert_weather(target, wf, "1h", "forecast"),
                }
                with target:
                    target.execute("DELETE FROM weather WHERE source = 'forecast' AND ts < ?", (int(now) - 3600,))
                return out
            finally:
                if target is not self.conn:
                    target.close()

        return await asyncio.to_thread(_compute_and_store) if db_file else _compute_and_store()

    async def refresh_archive(self, start: date, end: date) -> int:
        lat, lon = await self._location()
        frame = await openmeteo.fetch_archive(self.http, *weather_point(lat, lon), start, end)
        walls, horizon = sun.house_geometry(self.conn)
        db_file = self.conn.execute("PRAGMA database_list").fetchone()[2]

        def _compute_and_store() -> int:
            wf = sun.add_sun_columns(frame, lat, lon, 60, walls, horizon)
            target = db.connect(Path(db_file)) if db_file else self.conn
            try:
                return upsert_weather(target, wf, "1h", "archive")
            finally:
                if target is not self.conn:
                    target.close()

        return await asyncio.to_thread(_compute_and_store) if db_file else _compute_and_store()

    async def _ensure_station(self) -> str | None:
        raw = config.get_setting(self.conn, "nws_station")
        if raw.lower() == "off":
            return None
        if raw:
            return station.clean_station(raw)
        if self.now_fn() < getattr(self, "_station_discover_retry_at", 0.0):
            return None
        lat, lon = await self._location()
        found = await station.discover_station(self.http, *weather_point(lat, lon))
        if found is None:
            # Never auto-persist "off" on transient discovery failure; back off in memory for 6 hours
            self._station_discover_retry_at = self.now_fn() + 6 * 3600
            return None
        sid, name = found
        config.set_setting(self.conn, "nws_station", sid)
        config.set_setting(self.conn, "nws_station_name", name)
        log.info("discovered nearest NWS station %s (%s)", sid, name)
        return sid

    async def _store_station(self, df_15m, df_1h) -> dict[str, int]:
        db_file = self.conn.execute("PRAGMA database_list").fetchone()[2]

        def _write() -> dict[str, int]:
            target = db.connect(Path(db_file)) if db_file else self.conn
            try:
                return {
                    "15m": upsert_weather(target, df_15m, "15m", "station"),
                    "1h": upsert_weather(target, df_1h, "1h", "station"),
                }
            finally:
                if target is not self.conn:
                    target.close()

        return await asyncio.to_thread(_write) if db_file else _write()

    async def refresh_station(self) -> dict[str, int] | None:
        sid = await self._ensure_station()
        if not sid:
            return None
        df_15m, df_1h = await station.fetch_recent(self.http, sid)
        counts = await self._store_station(df_15m, df_1h)
        config.set_setting(self.conn, STATION_OK_KEY, str(int(self.now_fn())))
        config.set_setting(self.conn, STATION_ERROR_KEY, "")
        return counts

    async def backfill_station(self, start: date, end: date) -> dict[str, int] | None:
        sid = await self._ensure_station()
        if not sid:
            return None
        totals = {"15m": 0, "1h": 0}
        flushed = False

        async def _flush(df_15m: pd.DataFrame, df_1h: pd.DataFrame) -> None:
            nonlocal flushed
            flushed = True
            c = await self._store_station(df_15m, df_1h)
            totals["15m"] += c["15m"]
            totals["1h"] += c["1h"]

        if "on_chunk" in inspect.signature(station.fetch_history).parameters:
            df_15m, df_1h = await station.fetch_history(self.http, sid, start, end, on_chunk=_flush)
        else:
            df_15m, df_1h = await station.fetch_history(self.http, sid, start, end)
        if not flushed:
            totals = await self._store_station(df_15m, df_1h)
        config.set_setting(self.conn, STATION_OK_KEY, str(int(self.now_fn())))
        config.set_setting(self.conn, STATION_ERROR_KEY, "")
        return totals

    async def _guarded_station(self, job) -> bool:
        try:
            await self._run_cancelable(job())
        except _Stopped:
            return False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = scrub_location_text(exc).strip()
            log.warning("weather station fetch failed: %s", f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__)
            try:
                config.set_setting(self.conn, STATION_ERROR_KEY, f"{type(exc).__name__}")
            except Exception:
                pass
            return False
        return True

    def _backfill_range(self) -> tuple[date, date] | None:
        """First run only (no archive rows yet): first sample day (or today-30) .. today-5."""
        if self.conn.execute("SELECT 1 FROM weather WHERE source = 'archive' LIMIT 1").fetchone():
            return None
        end = self._today() - timedelta(days=ARCHIVE_LAG_DAYS)
        first = self.conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
        if first is None:
            start = self._today() - timedelta(days=DEFAULT_BACKFILL_DAYS)
        else:
            start = datetime.fromtimestamp(first, self._tz()).date()
        return (start, end) if start <= end else None

    def _held(self, service: str) -> bool:
        return self.now_fn() < self._hold.get(service, 0.0)

    async def _guarded(self, name: str, job) -> bool:
        """Run one fetch unless its service asked us to wait; True if it succeeded."""
        service = "forecast" if name == "recent" else "archive"
        if self._held(service):
            return False
        try:
            await self._run_cancelable(job())
        except _Stopped:
            return False
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # network and parse problems must not stop the loop
            msg = scrub_location_text(exc).strip()
            log.warning("weather job %s failed: %s", name, f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__)
            wait = _retry_after(exc, self.now_fn())
            if wait is not None:
                self._hold[service] = self.now_fn() + wait
            status = getattr(exc, "status", None)   # no message text: it can hold the location
            err_text = f"{name}: {type(exc).__name__}" + (f" {status}" if status else "")
            config.set_setting(self.conn, f"{LAST_ERROR_KEY}_{service}", err_text)
            config.set_setting(self.conn, LAST_ERROR_KEY, err_text)
            return False
        config.set_setting(self.conn, LAST_OK_KEY, str(int(self.now_fn())))
        config.set_setting(self.conn, f"{LAST_ERROR_KEY}_{service}", "")
        other_err = config.get_setting(self.conn, f"{LAST_ERROR_KEY}_{'archive' if service == 'forecast' else 'forecast'}")
        config.set_setting(self.conn, LAST_ERROR_KEY, other_err or "")
        return True

    def _last_archive_day(self) -> date | None:
        last = self.conn.execute("SELECT MAX(ts) FROM weather WHERE source = 'archive'").fetchone()[0]
        return None if last is None else datetime.fromtimestamp(last, self._tz()).date()

    def _archive_window(self) -> tuple[date, date]:
        """The daily archive refresh: the last few days, reaching back to the last stored day after an outage."""
        today = self._today()
        start, end = today - timedelta(days=ARCHIVE_WINDOW_DAYS), today - timedelta(days=ARCHIVE_LAG_DAYS)
        last = self._last_archive_day()
        return (start if last is None else min(start, last)), end

    async def run(self, stop: asyncio.Event) -> None:
        next_archive = self.next_archive_run()
        last = self._last_archive_day()
        if last is not None and last < self._today() - timedelta(days=ARCHIVE_WINDOW_DAYS):
            next_archive = self.now_fn()   # behind: do not wait for the night (the app may be restarted before it)
        backfilled = False
        station_backfilled = False
        self._stop = stop
        try:
            while not stop.is_set():
                if not backfilled:
                    window = self._backfill_range()
                    if window is None:
                        backfilled = True
                    else:
                        await self._guarded("backfill", lambda: self.refresh_archive(*window))
                        backfilled = self._backfill_range() is None
                if stop.is_set():
                    break
                await self._guarded("recent", self.refresh_recent)
                if stop.is_set():
                    break
                if config.get_setting(self.conn, "nws_station").lower() != "off":
                    last_st = self.conn.execute("SELECT MAX(ts) FROM weather WHERE source = 'station'").fetchone()[0]
                    if last_st is None:
                        if not station_backfilled:
                            first = self.conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
                            if first is not None:
                                s_start = datetime.fromtimestamp(first, self._tz()).date()
                                backfill_res: dict[str, int] | None = None

                                async def _initial_backfill():
                                    nonlocal backfill_res
                                    backfill_res = await self.backfill_station(s_start, self._today())

                                if await self._guarded_station(_initial_backfill) and backfill_res is not None:
                                    station_backfilled = True
                    else:
                        if (self.now_fn() - int(last_st)) > 36 * 3600:
                            # Catch up missed NWS station days after a multi-day outage BEFORE refresh_station() advances MAX(ts)
                            gap_start = max(
                                datetime.fromtimestamp(int(last_st), self._tz()).date(),
                                self._today() - timedelta(days=30),
                            )
                            catchup_res: dict[str, int] | None = None

                            async def _catchup_backfill():
                                nonlocal catchup_res
                                catchup_res = await self.backfill_station(gap_start, self._today())

                            if await self._guarded_station(_catchup_backfill) and catchup_res is not None:
                                station_backfilled = True
                        else:
                            station_backfilled = True
                    if not stop.is_set():
                        await self._guarded_station(self.refresh_station)
                if not stop.is_set() and self.now_fn() >= next_archive and not self._held("archive"):
                    window = self._archive_window()
                    ok = await self._guarded("archive", lambda: self.refresh_archive(*window))
                    next_archive = self.next_archive_run() if ok else self.now_fn() + 3600
                if self.on_tick is not None:
                    self.on_tick()
                if stop.is_set():
                    break
                try:
                    await asyncio.wait_for(stop.wait(), timeout=RECENT_EVERY_S)
                except asyncio.TimeoutError:
                    pass
        finally:
            self._stop = None
