"""Open-Meteo HTTP client and payload parsing (no database access).

Radiation values are averages over the PRECEDING hour (or 15 minutes), so a row's
timestamp is the END of its interval; see `sun.add_sun_columns`.
"""
from __future__ import annotations

import asyncio
import time
from datetime import date, timedelta

import aiohttp
import pandas as pd

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

HOURLY_VARS = (
    "temperature_2m relative_humidity_2m dew_point_2m surface_pressure wind_speed_10m "
    "wind_gusts_10m wind_direction_10m cloud_cover precipitation snowfall snow_depth "
    "shortwave_radiation direct_radiation diffuse_radiation direct_normal_irradiance "
    "sunshine_duration"
).split()
_NOT_IN_15M = {"surface_pressure", "cloud_cover", "snow_depth"}
MINUTELY15_VARS = [v for v in HOURLY_VARS if v not in _NOT_IN_15M]

RENAME = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "rh",
    "dew_point_2m": "dew_point",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind",
    "wind_gusts_10m": "gust",
    "wind_direction_10m": "wind_dir",
    "cloud_cover": "cloud",
    "precipitation": "precip",
    "snowfall": "snowfall",
    "snow_depth": "snow_depth",
    "shortwave_radiation": "ghi",
    "direct_radiation": "direct",
    "diffuse_radiation": "diffuse",
    "direct_normal_irradiance": "dni",
    "sunshine_duration": "sunshine_s",
}

_UNITS = {
    "temperature_unit": "fahrenheit",
    "wind_speed_unit": "mph",
    "timezone": "GMT",
    "timeformat": "unixtime",
}

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

_ABBREVIATIONS = (("Mt ", "Mount "), ("Mt. ", "Mount "), ("St ", "Saint "), ("St. ", "Saint "),
                  ("Ft ", "Fort "), ("Ft. ", "Fort "))


_RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRY_BACKOFF_S = 1.0


async def _get_json(http, url: str, params: dict) -> dict:
    for attempt in range(3):
        long_retry_after = False
        try:
            async with http.get(url, params=params) as resp:
                status = getattr(resp, "status", 200)
                if status in _RETRY_STATUSES and attempt < 2:
                    delay = RETRY_BACKOFF_S * (2 ** attempt)
                    headers = getattr(resp, "headers", None) or {}
                    ra = headers.get("Retry-After") if hasattr(headers, "get") else None
                    if ra is not None:
                        try:
                            ra_val = float(ra)
                            if ra_val > 30.0:
                                long_retry_after = True
                                resp.raise_for_status()
                            delay = max(delay, min(ra_val, 30.0))
                        except (TypeError, ValueError):
                            pass
                    await asyncio.sleep(delay)
                    continue
                resp.raise_for_status()
                return await resp.json()
        except aiohttp.ClientResponseError as exc:
            if long_retry_after or (exc.status < 500 and exc.status != 429) or attempt >= 2:
                raise
            await asyncio.sleep(RETRY_BACKOFF_S * (2 ** attempt))
        except (aiohttp.ClientError, TimeoutError, OSError):
            if attempt >= 2:
                raise
            await asyncio.sleep(RETRY_BACKOFF_S * (2 ** attempt))
    raise RuntimeError("unreachable")


def to_frame(payload: dict, block: str) -> pd.DataFrame:
    """Parse one block ("hourly" or "minutely_15") into a frame with store column names.

    Index is a tz-aware UTC DatetimeIndex named ``ts``; JSON nulls become NaN.
    Unknown variables are ignored, missing ones are simply absent.
    """
    data = payload.get(block) or {}
    times = data.get("time") or []
    index = pd.DatetimeIndex(pd.to_datetime(times, unit="s", utc=True), name="ts")
    columns = {}
    for api_name, store_name in RENAME.items():
        if api_name in data:
            arr = pd.to_numeric(pd.Series(data[api_name], dtype="object"), errors="coerce").to_numpy(dtype="float64")
            if len(arr) != len(index):
                continue
            columns[store_name] = arr
    return pd.DataFrame(columns, index=index)


async def fetch_recent_and_forecast(
    http, lat: float, lon: float, now: float | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (obs_15m, obs_1h, forecast_1h): rows with ts <= now are obs, later ones forecast."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "minutely_15": ",".join(MINUTELY15_VARS),
        "past_days": 3,
        "forecast_days": 7,
        **_UNITS,
    }
    payload = await _get_json(http, FORECAST_URL, params)
    now_ts = pd.Timestamp(time.time() if now is None else now, unit="s", tz="UTC")
    m15 = to_frame(payload, "minutely_15")
    hourly = to_frame(payload, "hourly")
    return m15[m15.index <= now_ts], hourly[hourly.index <= now_ts], hourly[hourly.index > now_ts]


async def fetch_archive(http, lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    """Hourly archive data for start..end inclusive, requested in chunks of at most one year."""
    frames = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=364), end)
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(HOURLY_VARS),
            **_UNITS,
        }
        frames.append(to_frame(await _get_json(http, ARCHIVE_URL, params), "hourly"))
        chunk_start = chunk_end + timedelta(days=1)
    if not frames:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="ts"))
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="last")]
    # The archive lags ~5 days: trailing rows can be entirely null.
    return out.dropna(how="all")


def _name_variants(city: str) -> list[str]:
    variants = [city]
    for short, long in _ABBREVIATIONS:
        if city.startswith(short):
            variants.append(long + city[len(short):])
    return variants


async def geocode(http, city: str, state: str) -> tuple[float, float, str]:
    """Look up (lat, lon, "City, ST") for a US city; raises LookupError when nothing matches."""
    state = state.strip()
    abbreviation = state.upper() if state.upper() in STATE_NAMES else None
    full_name = STATE_NAMES[abbreviation] if abbreviation else state
    if abbreviation is None:
        abbreviation = next((k for k, v in STATE_NAMES.items() if v.lower() == state.lower()), state)
    for name in _name_variants(city.strip()):
        payload = await _get_json(http, GEOCODING_URL, {"name": name, "count": 10, "country_code": "US"})
        for result in payload.get("results") or []:
            if str(result.get("admin1", "")).lower() == full_name.lower():
                return float(result["latitude"]), float(result["longitude"]), f"{result.get('name', name)}, {abbreviation}"
    raise LookupError(f"no geocoding result for {city}, {state}")

