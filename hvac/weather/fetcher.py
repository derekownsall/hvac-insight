"""Scheduled weather jobs: recent+forecast every 15 min, archive daily, first-run backfill."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac import config
from hvac.weather import openmeteo, sun
from hvac.weather.store import upsert_weather

log = logging.getLogger(__name__)

RECENT_EVERY_S = 15 * 60
ARCHIVE_AT = (3, 30)  # local time of the daily archive refresh
ARCHIVE_LAG_DAYS = 5  # the archive trails real time by about 5 days
ARCHIVE_WINDOW_DAYS = 10
DEFAULT_BACKFILL_DAYS = 30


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


def weather_point(lat: float, lon: float) -> tuple[float, float]:
    """The location sent to the weather service: rounded to 0.01 degree (about 1 km, finer than its grid), so a
    precise house location found on the Your house page never leaves this computer for the weather. The sun
    geometry still uses the precise location."""
    return round(lat, 2), round(lon, 2)


class WeatherJobs:
    def __init__(self, conn: sqlite3.Connection, http, now_fn: Callable[[], float] = time.time):
        self.conn = conn
        self.http = http
        self.now_fn = now_fn

    # -- helpers --
    def _tz(self) -> ZoneInfo:
        return ZoneInfo(config.get_setting(self.conn, "tz") or "America/New_York")

    def _today(self) -> date:
        return datetime.fromtimestamp(self.now_fn(), self._tz()).date()

    async def _location(self) -> tuple[float, float]:
        return await ensure_location(self.conn, self.http, latest_device_record(self.conn))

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
        walls_15m = sun.add_sun_columns(with_snow, lat, lon, 15, walls, horizon).drop(columns="snow_depth")
        counts = {
            "obs_15m": upsert_weather(self.conn, walls_15m, "15m", "obs"),
            "obs_1h": upsert_weather(self.conn, sun.add_sun_columns(obs_1h, lat, lon, 60, walls, horizon), "1h", "obs"),
            "forecast_1h": upsert_weather(
                self.conn, sun.add_sun_columns(forecast, lat, lon, 60, walls, horizon), "1h", "forecast"
            ),
        }
        with self.conn:
            self.conn.execute(
                "DELETE FROM weather WHERE source = 'forecast' AND ts < ?", (int(now) - 3600,)
            )
        return counts

    async def refresh_archive(self, start: date, end: date) -> int:
        lat, lon = await self._location()
        frame = await openmeteo.fetch_archive(self.http, *weather_point(lat, lon), start, end)
        walls, horizon = sun.house_geometry(self.conn)
        return upsert_weather(self.conn, sun.add_sun_columns(frame, lat, lon, 60, walls, horizon), "1h", "archive")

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

    async def _guarded(self, name: str, job) -> None:
        try:
            await job()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # network and parse problems must not stop the loop
            log.warning("weather job %s failed: %s", name, exc)

    async def run(self, stop: asyncio.Event) -> None:
        next_archive = self.next_archive_run()
        backfilled = False
        while not stop.is_set():
            if not backfilled:
                window = self._backfill_range()
                if window is None:
                    backfilled = True
                else:
                    await self._guarded("backfill", lambda: self.refresh_archive(*window))
                    backfilled = self._backfill_range() is None
            await self._guarded("recent", self.refresh_recent)
            if self.now_fn() >= next_archive:
                today = self._today()
                await self._guarded(
                    "archive",
                    lambda: self.refresh_archive(
                        today - timedelta(days=ARCHIVE_WINDOW_DAYS), today - timedelta(days=ARCHIVE_LAG_DAYS)
                    ),
                )
                next_archive = self.next_archive_run()
            try:
                await asyncio.wait_for(stop.wait(), timeout=RECENT_EVERY_S)
            except asyncio.TimeoutError:
                pass
