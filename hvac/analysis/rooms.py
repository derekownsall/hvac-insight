"""Which rooms do best, and what to set each zone to. Advice only: nothing is ever sent to a thermostat.

A *zone* is a name given to thermometers on the Rooms page; those without one share the thermostat's zone.
Everything here looks at the last 14 days of hourly means.
"""
from __future__ import annotations

import sqlite3
from datetime import timedelta

import pandas as pd

from hvac.analysis.frames import _local_tz, as_utc_ts, hourly_frame, load_gaps, load_samples, state_on_grid
from hvac.analysis.house_temp import hourly
from hvac.sources import rooms as sensors_store
from hvac.weather.store import load_weather

WINDOW = timedelta(days=14)
MIN_HOURS = 24          # hours shared with the thermostat before a room is judged
MIN_COOLING_HOURS = 12  # quiet night hours needed to say how fast a room loses heat
MIN_GAP_OUTSIDE_F = 15
NIGHT = (20, 7)
LIMITS = {"heating": (60, 78), "cooling": (70, 85)}


def _loss_rate(temp: pd.Series, run: pd.Series, out: pd.Series, tz: str) -> float | None:
    """Share of the indoor-outdoor difference lost per hour, at night with the heat pump off the whole hour,
    the hour before it, and the hour after it."""
    local = temp.index.tz_convert(tz).hour
    after = temp.shift(-1, freq="1h").reindex(temp.index)
    run_before = run.shift(1, freq="1h").reindex(temp.index)
    run_after = run.shift(-1, freq="1h").reindex(temp.index)
    drop = temp - after
    gap = temp - out.reindex(temp.index)
    quiet = ((run_before == 0) & (run.reindex(temp.index) == 0) & (run_after == 0) & (gap >= MIN_GAP_OUTSIDE_F) & drop.notna()
             & ((local >= NIGHT[0]) | (local < NIGHT[1])))
    # totals, not a median: a thermostat reads whole degrees, so most single hours show no change at all
    if quiet.sum() < MIN_COOLING_HOURS:
        return None
    return max(float(drop[quiet].sum() / gap[quiet].sum()), 0.0)


def _swing(temp: pd.Series, tz: str) -> float | None:
    by_day = temp.groupby(temp.index.tz_convert(tz).date)
    spread = (by_day.max() - by_day.min())[by_day.count() >= 12]
    return None if spread.empty else float(spread.mean())


def _room(name: str, zone: str, temp: pd.Series, rh: pd.Series, main: pd.DataFrame, tz: str, targets) -> dict:
    shared = (temp - main["indoor_temp"].reindex(temp.index)).dropna()
    rate = _loss_rate(temp, main["run_frac"], main["temp"], tz)
    return {
        "name": name, "zone": zone, "hours": len(shared), "average": float(temp.mean()),
        "difference": float(shared.mean()) if len(shared) else None, "swing": _swing(temp, tz),
        "humidity": None if rh.dropna().empty else float(rh.mean()),
        # shown as degrees lost in an hour on a 30 °F night, which is easier to picture than the share
        "loss_per_hour": None if rate is None else rate * max(float(temp.mean()) - 30.0, 0.0),
        "targets": targets, "notes": [],
    }


def _label(found: list[dict]) -> None:
    def mark(key, low: str | None, high: str | None, apart: float) -> None:
        have = [r for r in found if r[key] is not None]
        if len(have) < 2:
            return
        a, b = min(have, key=lambda r: r[key]), max(have, key=lambda r: r[key])
        if b[key] - a[key] < apart:
            return
        if low:
            a["notes"].append(low)
        if high:
            b["notes"].append(high)

    mark("average", "Coldest", "Warmest", 1.0)
    mark("loss_per_hour", "Holds heat best", "Loses heat fastest", 0.15)
    mark("swing", None, "Temperature swings the most", 1.0)
    for r in found:
        if r["humidity"] is not None and r["humidity"] > 60:
            r["notes"].append("Damp")
        elif r["humidity"] is not None and r["humidity"] < 30:
            r["notes"].append("Very dry")


def _zone(zone: str, members: list[dict], thermostat: dict, season: str) -> dict:
    measured = [r for r in members if r is not thermostat]
    k = 0 if season == "heating" else 1
    default = sensors_store.DEFAULT_TARGETS[k]
    target = sum(r["targets"][k] for r in measured) / len(measured) if measured else default
    gap = sum(r["difference"] for r in members) / len(members)
    low, high = LIMITS[season]
    worst = (min if season == "heating" else max)(measured, key=lambda r: r["difference"])
    out = {"zone": zone, "rooms": [r["name"] for r in members], "target": round(target), "set_to": None, "change": None}
    if not zone:
        set_to = int(min(max(round(target - gap), low), high))
        out["set_to"] = set_to
        out["advice"] = (f"Set the thermostat to {set_to} °F. These rooms should then average about "
                         f"{set_to + gap:.0f} °F, with {worst['name']} at about {set_to + worst['difference']:.0f} °F.")
        return out
    average = sum(r["average"] for r in members) / len(members)
    change = round(target - average)
    out["change"] = change
    colder = "colder" if gap < 0 else "warmer"
    lead = f"Averages {average:.0f} °F, {abs(gap):.1f} °F {colder} than the thermostat's room. "
    if change == 0:
        out["advice"] = lead + f"That is on your {target:.0f} °F, so leave it as it is."
    else:
        way = "up" if change > 0 else "down"
        more = "more" if (change > 0) == (season == "heating") else "less"
        out["advice"] = (lead + f"If it has its own thermostat, turn that {way} about {abs(change)} °F. If it does not, "
                         f"give these rooms {more} air by opening or partly closing vents, a little at a time and never "
                         "more than one or two.")
    return out


def report(conn: sqlite3.Connection, now: int, readings: sqlite3.Connection | None = None, system: int = 1) -> dict:
    readings = readings or conn   # the thermostat of heat pump ``system``
    tz = str(_local_tz(conn))
    end = as_utc_ts(pd.Timestamp(now, unit="s", tz="UTC"))
    start = end - WINDOW
    samples = load_samples(readings, start, end)
    result = {"season": "heating", "rooms": [], "zones": [], "waiting": []}
    inside = [s for s in sensors_store.sensors(conn) if s["place"] == "inside" and s["system"] == system]
    if not inside:
        return result
    if samples.empty:
        result["waiting"] = [s["name"] for s in inside]
        return result
    weather = load_weather(conn, start, end, "1h")
    gaps = load_gaps(readings, start, end)
    known_until = samples.attrs.get("known_until")
    main = hourly_frame(samples, weather, start, end, gaps=gaps, known_until=known_until)
    # Align thermostat indoor_temp / indoor_rh to the same [H, H+1h) hourly-mean basis as house_temp.hourly
    g5 = state_on_grid(samples, "5min", start, end, gaps=gaps, known_until=known_until)
    if len(g5):
        g5_hour = pd.DatetimeIndex(g5.index).floor("1h").as_unit("ns")
        for col in ("indoor_temp", "indoor_rh"):
            if col in g5.columns:
                hm = pd.to_numeric(g5[col], errors="coerce").groupby(g5_hour).mean().reindex(main.index)
                main[col] = hm.fillna(main[col])
    if "temp" not in main:
        main["temp"] = float("nan")
    mode = str(samples["mode_name"].iloc[-1]) if "mode_name" in samples else ""
    if mode in ("heat", "cool"):
        result["season"] = mode + "ing"
    elif main["temp"].tail(72).mean() > 62:
        result["season"] = "cooling"
    season = result["season"]

    found = []
    for s in inside:
        own = hourly(conn, s["id"], int(start.timestamp()), now)
        room = _room(s["name"], s["zone"], own["temp"], own["rh"], main, tz, (s["target_heat"], s["target_cool"]))
        if room["hours"] < MIN_HOURS:
            result["waiting"].append(s["name"])
        else:
            found.append(room)
    if not found:
        return result
    thermostat = _room("Thermostat", "", main["indoor_temp"].dropna(), main["indoor_rh"].dropna(), main, tz,
                       sensors_store.DEFAULT_TARGETS)
    everyone = [thermostat, *found]
    _label(everyone)
    # best first: the slowest to lose heat; rooms without that figure after them, closest to the thermostat first
    everyone.sort(key=lambda r: (r["loss_per_hour"] is None, r["loss_per_hour"] or abs(r["difference"])))
    result["rooms"] = everyone
    for zone in sorted({r["zone"] for r in found}):
        members = [r for r in everyone if r["zone"] == zone]
        if any(r is not thermostat for r in members):
            result["zones"].append(_zone(zone, members, thermostat, season))
    return result
