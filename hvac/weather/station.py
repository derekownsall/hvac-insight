"""Official NWS/NOAA airport station observations & IEM ASOS historical METAR archive.

Used as ``source="station"`` (highest precedence over Open-Meteo ``archive``/``obs``/``forecast``)
for measured ``temp``, ``dew_point``, and ``rh`` only.
Wind, gust, and wind direction are intentionally left NULL in stored station rows (``to_weather_frames``)
because AWOS stations report calm < 3 kt as 0 and disagree with Open-Meteo archive/TMY/forecast wind.
Open-Meteo continues to supply ``wind``, ``gust``, ``wind_dir``, ``pressure``, solar radiation
(``ghi``/``dni``/``diffuse``/``wall_*``), cloud cover, precipitation, snow, and 7-day forecasts,
which ``store._read()`` merges seamlessly.
"""
from __future__ import annotations

import asyncio
import csv
import inspect
import io
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import date, timedelta

import aiohttp
import numpy as np
import pandas as pd

from hvac.weather import psychro

log = logging.getLogger(__name__)

NWS_POINTS_URL = "https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
NWS_OBS_URL = "https://api.weather.gov/stations/{station}/observations"
AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
USER_AGENT = "HVACInsight/0.1 (local residential analytics)"
NWS_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/geo+json"}

STATION_RE = re.compile(r"^[A-Z0-9]{3,5}$")
ICAO_K_RE = re.compile(r"^K[A-Z0-9]{3}$")
ICAO_US_RE = re.compile(r"^(?:K[A-Z0-9]{3}|(?:PA|PH|TJ)[A-Z0-9]{2})$")
ICAO_4_RE = re.compile(r"^[A-Z][A-Z0-9]{3}$")
HISTORY_CHUNK_DAYS = 90
HISTORY_TIMEOUT_S = 90
STATION_COLS = ["temp", "rh", "dew_point", "wind", "gust", "wind_dir"]
MAX_GAP_MIN = 90
LATEST_CARRY_MIN = 20

_WIND_TO_MPH = {
    "wmoUnit:km_h-1": 0.621371,
    "wmoUnit:m_s-1": 2.236936,
    "wmoUnit:kn": 1.150779,
    "wmoUnit:mi_h-1": 1.0,
}


def clean_station(code: str) -> str:
    """Normalise an NWS station code setting: ``""`` (auto), ``"off"``, or an ICAO/FAA ID such as ``"KORD"``."""
    raw = (code or "").strip()
    if not raw:
        return ""
    if raw.lower() == "off":
        return "off"
    upper = raw.upper()
    if not STATION_RE.fullmatch(upper):
        raise ValueError("station code must be 3-5 letters/digits (e.g. KORD), 'off', or blank for auto")
    return upper


def iem_station_code(station: str) -> str:
    """Convert a 4-letter US ICAO code to the identifier used by IEM's ASOS archive.

    CONUS ``K...`` stations are stored in IEM under their 3-letter FAA LID (``KORD`` -> ``ORD``),
    whereas Alaska (``PA..``), Hawaii (``PH..``), and Puerto Rico (``TJ..``) stations are stored in
    IEM under their full 4-letter ICAO code (``PANC``, ``PHNL``, ``TJSJ``).
    """
    code = clean_station(station)
    if len(code) == 4:
        if code.startswith(("PA", "PH", "TJ")):
            return code
        if code.startswith("K"):
            return code[1:]
    return code


def _wind_mph(obj: dict | None) -> float:
    if not isinstance(obj, dict) or obj.get("value") is None:
        return float("nan")
    try:
        val = float(obj["value"])
    except (TypeError, ValueError):
        return float("nan")
    factor = _WIND_TO_MPH.get(str(obj.get("unitCode") or ""), 0.621371)
    return val * factor


def _temp_f(obj: dict | None) -> float:
    if not isinstance(obj, dict) or obj.get("value") is None:
        return float("nan")
    try:
        val = float(obj["value"])
    except (TypeError, ValueError):
        return float("nan")
    unit = str(obj.get("unitCode") or "").strip().lower()
    if unit.endswith("degf") or unit in ("f", "°f"):
        return val
    if unit.endswith(":k") or unit == "k":
        return (val - 273.15) * 9.0 / 5.0 + 32.0
    return val * 9.0 / 5.0 + 32.0


def _num(obj: dict | None) -> float:
    if not isinstance(obj, dict) or obj.get("value") is None:
        return float("nan")
    try:
        return float(obj["value"])
    except (TypeError, ValueError):
        return float("nan")


def _csv_float(text: str | None) -> float:
    s = (text or "").strip()
    if not s or s in ("M", "T", "null", "NaN"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _clean_wind_dir(wind_mph: float, wind_dir: float) -> float:
    """Mask calm wind direction 0 (reported by AWOS/METAR when calm) to NaN so it never averages as north."""
    if not np.isfinite(wind_dir):
        return float("nan")
    if wind_dir == 0.0 and (not np.isfinite(wind_mph) or wind_mph == 0.0):
        return float("nan")
    return wind_dir


def parse_nws_observations(payload: dict) -> pd.DataFrame:
    """Parse an NWS GeoJSON ``/stations/{id}/observations`` payload into a UTC DataFrame."""
    rows: list[tuple[pd.Timestamp, float, float, float, float, float, float]] = []
    for feat in payload.get("features") or []:
        props = feat.get("properties") if isinstance(feat, dict) else None
        if not isinstance(props, dict) or not props.get("timestamp"):
            continue
        try:
            ts = pd.Timestamp(props["timestamp"])
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        except (TypeError, ValueError):
            continue
        wind_mph = _wind_mph(props.get("windSpeed"))
        wind_dir = _clean_wind_dir(wind_mph, _num(props.get("windDirection")))
        rows.append((
            ts,
            _temp_f(props.get("temperature")),
            _num(props.get("relativeHumidity")),
            _temp_f(props.get("dewpoint")),
            wind_mph,
            _wind_mph(props.get("windGust")),
            wind_dir,
        ))
    if not rows:
        return pd.DataFrame(columns=STATION_COLS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    df = pd.DataFrame(rows, columns=["ts", *STATION_COLS]).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype("float64")


def _rh_from_temp_dewp_c(temp_c: float, dewp_c: float) -> float:
    """Relative humidity (%) from air and dew-point temperatures in C over water via ``psychro``.
    Saturation over water matches WMO/METAR reporting convention even below freezing."""
    if not (np.isfinite(temp_c) and np.isfinite(dewp_c)):
        return float("nan")
    return float(psychro.rh_from_dew_point(temp_c * 9.0 / 5.0 + 32.0, dewp_c * 9.0 / 5.0 + 32.0))


def _opt_float(val) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def parse_awc_metar(payload: list | dict) -> pd.DataFrame:
    """Parse NOAA Aviation Weather Center ``/api/data/metar?format=json`` records into a UTC DataFrame."""
    empty = pd.DataFrame(columns=STATION_COLS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    if not isinstance(payload, list):
        return empty
    rows: list[tuple[pd.Timestamp, float, float, float, float, float, float]] = []
    for rec in payload:
        if not isinstance(rec, dict):
            continue
        ts: pd.Timestamp | None = None
        if rec.get("obsTime") is not None:
            try:
                ts = pd.Timestamp(float(rec["obsTime"]), unit="s", tz="UTC")
            except (TypeError, ValueError):
                ts = None
        if ts is None and rec.get("reportTime"):
            try:
                ts = pd.Timestamp(rec["reportTime"])
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            except (TypeError, ValueError):
                ts = None
        if ts is None:
            continue
        temp_c = _opt_float(rec.get("temp"))
        dewp_c = _opt_float(rec.get("dewp"))
        temp_f = temp_c * 9.0 / 5.0 + 32.0 if np.isfinite(temp_c) else float("nan")
        dewp_f = dewp_c * 9.0 / 5.0 + 32.0 if np.isfinite(dewp_c) else float("nan")
        rh = _rh_from_temp_dewp_c(temp_c, dewp_c)
        wind_kn = _opt_float(rec.get("wspd"))
        gust_kn = _opt_float(rec.get("wgst"))
        wind_mph = wind_kn * 1.150779 if np.isfinite(wind_kn) else float("nan")
        gust_mph = gust_kn * 1.150779 if np.isfinite(gust_kn) else float("nan")
        wind_dir = _clean_wind_dir(wind_mph, _opt_float(rec.get("wdir")))
        rows.append((ts, temp_f, rh, dewp_f, wind_mph, gust_mph, wind_dir))
    if not rows:
        return empty
    df = pd.DataFrame(rows, columns=["ts", *STATION_COLS]).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype("float64")


def parse_iem_csv(text: str) -> pd.DataFrame:
    """Parse an Iowa Environmental Mesonet ASOS ``onlycomma`` CSV into a UTC DataFrame."""
    rows: list[tuple[pd.Timestamp, float, float, float, float, float, float]] = []
    reader = csv.DictReader(io.StringIO(text or ""))
    for rec in reader:
        valid = (rec.get("valid") or "").strip()
        if not valid:
            continue
        try:
            ts = pd.Timestamp(valid, tz="UTC")
        except (TypeError, ValueError):
            continue
        wind_kn = _csv_float(rec.get("sknt"))
        gust_kn = _csv_float(rec.get("gust"))
        wind_mph = wind_kn * 1.150779 if np.isfinite(wind_kn) else float("nan")
        wind_dir = _clean_wind_dir(wind_mph, _csv_float(rec.get("drct")))
        rows.append((
            ts,
            _csv_float(rec.get("tmpf")),
            _csv_float(rec.get("relh")),
            _csv_float(rec.get("dwpf")),
            wind_mph,
            gust_kn * 1.150779 if np.isfinite(gust_kn) else float("nan"),
            wind_dir,
        ))
    if not rows:
        return pd.DataFrame(columns=STATION_COLS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    df = pd.DataFrame(rows, columns=["ts", *STATION_COLS]).set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.astype("float64")


def _align(raw: pd.DataFrame, freq: str, max_gap: pd.Timedelta, carry_latest: pd.Timedelta | None = None) -> pd.DataFrame:
    """Align irregular METAR observations onto a regular UTC grid (``15min`` or ``1h``)."""
    empty = pd.DataFrame(columns=STATION_COLS, index=pd.DatetimeIndex([], tz="UTC", name="ts"), dtype="float64")
    if raw.empty:
        return empty
    clean = raw.sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    t0 = clean.index[0].floor(freq)
    t1 = clean.index[-1].ceil(freq) if carry_latest is not None else clean.index[-1].floor(freq)
    if t1 < t0:
        return empty
    grid = pd.date_range(t0, t1, freq=freq, tz="UTC", name="ts")
    union = clean.index.union(grid)
    wide = clean.reindex(union)

    # Interpolate temp, dew_point, and wind only; RH is recomputed from interpolated T and Td below
    # (linear RH interpolation is not psychrometrically consistent).
    linear_cols = ["temp", "dew_point", "wind"]
    out = pd.DataFrame(index=union, columns=STATION_COLS, dtype="float64")
    out[linear_cols] = wide[linear_cols].interpolate(method="time", limit_area="inside")

    times = pd.Series(union, index=union)
    for col in linear_cols:
        real = wide[col].notna()
        before = times.where(real).ffill()
        after = times.where(real).bfill()
        out.loc[~real & ((after - before) > max_gap), col] = np.nan

    # Carry the very latest real reading forward slightly onto the next 15m tick so live views stay fresh,
    # but only when the last obs is within carry_latest AND the gap preceding it was <= max_gap.
    if carry_latest is not None:
        last_ts = clean.index[-1]
        after_ticks = grid[(grid > last_ts) & (grid - last_ts <= carry_latest)]
        if len(after_ticks):
            tick = after_ticks[0]
            for col in linear_cols:
                real_idx = clean.index[clean[col].notna()]
                if len(real_idx) == 0:
                    continue
                col_last_ts = real_idx[-1]
                if tick - col_last_ts > carry_latest:
                    continue
                if len(real_idx) >= 2 and (col_last_ts - real_idx[-2]) > max_gap:
                    continue
                val = clean.at[col_last_ts, col]
                if np.isfinite(val):
                    out.at[tick, col] = float(val)

    # Clip Td <= T and recompute RH consistently over water via psychro.
    both_t = out["temp"].notna() & out["dew_point"].notna()
    out.loc[both_t, "dew_point"] = np.minimum(out.loc[both_t, "dew_point"], out.loc[both_t, "temp"])
    out["rh"] = np.asarray(psychro.rh_from_dew_point(out["temp"].to_numpy(), out["dew_point"].to_numpy()), dtype="float64")

    # Gust: max observation within the trailing interval (or nearest within 30m for 15m).
    gust_vals = clean["gust"].dropna()
    if not gust_vals.empty:
        if freq == "1h":
            resampled = gust_vals.resample("1h", closed="right", label="right").max()
            out["gust"] = resampled.reindex(union)
        else:
            out["gust"] = gust_vals.reindex(grid, method="nearest", tolerance=pd.Timedelta(minutes=30)).reindex(union)

    # Wind direction: nearest observation within 45 min (avoids 359°/1° linear wraparound artifacts).
    # Mask calm wind_dir == 0 (when wind is 0 or missing) before nearest-neighbour fill so calm never reads as north.
    wd_clean = clean["wind_dir"].where(~(clean["wind_dir"].eq(0.0) & (clean["wind"].isna() | clean["wind"].eq(0.0))))
    wd_vals = wd_clean.dropna()
    if not wd_vals.empty:
        out["wind_dir"] = wd_vals.reindex(grid, method="nearest", tolerance=pd.Timedelta(minutes=45)).reindex(union)

    result = out.reindex(grid).dropna(how="all")
    result.index.name = "ts"
    return result


def to_weather_frames(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(df_15m, df_1h)`` aligned METAR DataFrames ready for ``store.upsert_weather(..., source='station')``.

    Station rows intentionally supply only ``temp``, ``dew_point``, and ``rh``; ``wind``, ``gust``,
    and ``wind_dir`` are set to NaN so Open-Meteo supplies wind consistently across fits, TMY, and forecasts.
    """
    max_gap = pd.Timedelta(minutes=MAX_GAP_MIN)
    df_15m = _align(raw, "15min", max_gap, carry_latest=pd.Timedelta(minutes=LATEST_CARRY_MIN))
    df_1h = _align(raw, "1h", max_gap, carry_latest=None)
    for df in (df_15m, df_1h):
        if not df.empty:
            df[["wind", "gust", "wind_dir"]] = np.nan
    return df_15m, df_1h


async def discover_station(http, lat: float, lon: float) -> tuple[str, str] | None:
    """Find the nearest NWS/NOAA observation station for ``(lat, lon)`` (returns ``(id, name)`` or ``None``)."""
    url = NWS_POINTS_URL.format(lat=round(float(lat), 2), lon=round(float(lon), 2))
    async with http.get(url, headers=NWS_HEADERS) as resp:
        if resp.status in (404, 400):
            return None
        resp.raise_for_status()
        pts = await resp.json(content_type=None)
    stations_url = ((pts.get("properties") or {}).get("observationStations")) if isinstance(pts, dict) else None
    if not stations_url or not str(stations_url).startswith("https://api.weather.gov/"):
        return None
    async with http.get(stations_url, headers=NWS_HEADERS) as resp:
        if resp.status == 404:
            return None
        resp.raise_for_status()
        data = await resp.json(content_type=None)
    candidates: list[tuple[str, str]] = []
    for feat in (data.get("features") or []) if isinstance(data, dict) else []:
        props = feat.get("properties") if isinstance(feat, dict) else None
        if not isinstance(props, dict):
            continue
        sid = props.get("stationIdentifier")
        if sid and STATION_RE.fullmatch(str(sid).upper()):
            code = str(sid).upper()
            candidates.append((code, str(props.get("name") or code)))
    if not candidates:
        return None
    nearby = candidates[:10]
    for pattern in (ICAO_US_RE, ICAO_4_RE):
        hit = next((c for c in nearby if pattern.fullmatch(c[0])), None)
        if hit is not None:
            return hit
    return candidates[0]


async def fetch_recent(http, station_id: str, limit: int = 120, hours: int = 48) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch recent official METAR observations from NOAA AWC (with NWS fallback)."""
    sid = clean_station(station_id)
    if not sid or sid == "off":
        raise ValueError(f"invalid station id: {station_id!r}")
    try:
        async with http.get(
            AWC_METAR_URL,
            params={"ids": sid, "hours": str(hours), "format": "json"},
            headers={"User-Agent": USER_AGENT},
        ) as resp:
            if resp.status == 200:
                payload = await resp.json(content_type=None)
                raw = parse_awc_metar(payload)
                if not raw.empty:
                    return to_weather_frames(raw)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        msg = str(exc).strip()
        log.warning("AWC METAR fetch failed for %s (%s); falling back to NWS", sid, f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__)
    url = NWS_OBS_URL.format(station=sid)
    payload = None
    for attempt in range(2):
        try:
            async with http.get(url, params={"limit": str(limit)}, headers=NWS_HEADERS) as resp:
                if getattr(resp, "status", 200) in (429, 500, 502, 503, 504) and attempt < 1:
                    await asyncio.sleep(1.5)
                    continue
                resp.raise_for_status()
                payload = await resp.json(content_type=None)
                break
        except aiohttp.ClientResponseError as exc:
            if (exc.status < 500 and exc.status != 429) or attempt >= 1:
                raise
            await asyncio.sleep(1.5)
        except (aiohttp.ClientError, TimeoutError, OSError):
            if attempt >= 1:
                raise
            await asyncio.sleep(1.5)
    return to_weather_frames(parse_nws_observations(payload or {}))


async def fetch_history(
    http,
    station_id: str,
    start: date,
    end: date,
    *,
    on_chunk: Callable[[pd.DataFrame, pd.DataFrame], Awaitable[None] | None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch historical ASOS/AWOS METAR observations from Iowa Environmental Mesonet for ``[start, end]`` (inclusive),
    chunked into 90-day windows with a 90-second per-request timeout.

    When ``on_chunk`` is provided, each 90-day chunk is aligned and flushed incrementally via ``on_chunk(df_15m, df_1h)``
    (preserving boundary continuity with the preceding chunk's final observation) so partial progress survives errors.
    """
    if start > end:
        return to_weather_frames(parse_iem_csv(""))
    iem_code = iem_station_code(station_id)
    timeout = aiohttp.ClientTimeout(total=HISTORY_TIMEOUT_S)
    raw_chunks: list[pd.DataFrame] = []
    prev_tail: pd.DataFrame | None = None
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=HISTORY_CHUNK_DAYS - 1), end)
        end_excl = chunk_end + timedelta(days=1)
        params = [
            ("station", iem_code),
            ("data", "tmpf"), ("data", "dwpf"), ("data", "relh"),
            ("data", "drct"), ("data", "sknt"), ("data", "gust"),
            ("year1", str(chunk_start.year)), ("month1", str(chunk_start.month)), ("day1", str(chunk_start.day)),
            ("year2", str(end_excl.year)), ("month2", str(end_excl.month)), ("day2", str(end_excl.day)),
            ("tz", "Etc/UTC"), ("format", "onlycomma"),
            ("latlon", "no"), ("elev", "no"), ("missing", "M"), ("trace", "T"),
        ]
        text = ""
        for attempt in range(2):
            try:
                async with http.get(IEM_ASOS_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout) as resp:
                    if getattr(resp, "status", 200) in (429, 500, 502, 503, 504) and attempt < 1:
                        await asyncio.sleep(2.0)
                        continue
                    resp.raise_for_status()
                    text = await resp.text()
                break
            except aiohttp.ClientResponseError as exc:
                if (exc.status < 500 and exc.status != 429) or attempt >= 1:
                    raise
                await asyncio.sleep(2.0)
            except (aiohttp.ClientError, TimeoutError, OSError):
                if attempt >= 1:
                    raise
                await asyncio.sleep(2.0)
        parsed = parse_iem_csv(text)
        if not parsed.empty:
            if on_chunk is not None:
                chunk_raw = pd.concat([prev_tail, parsed]) if prev_tail is not None else parsed
                chunk_raw = chunk_raw.sort_index()
                chunk_raw = chunk_raw[~chunk_raw.index.duplicated(keep="last")]
                df_15m, df_1h = to_weather_frames(chunk_raw)
                res = on_chunk(df_15m, df_1h)
                if inspect.isawaitable(res):
                    await res
                prev_tail = parsed.iloc[[-1]]
            else:
                raw_chunks.append(parsed)
        chunk_start = chunk_end + timedelta(days=1)
    if on_chunk is not None or not raw_chunks:
        return to_weather_frames(parse_iem_csv(""))
    combined = pd.concat(raw_chunks).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return to_weather_frames(combined)
