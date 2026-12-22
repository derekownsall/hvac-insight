"""Sun analyses (spec 6.5): what the sun does to the house, and how much it saves.

* ``wall_labels``: which compass wall is the front, back, left or right of the house.
* ``solar_summary`` (kind ``solar``): the sun coefficient of the heating and cooling baselines (minutes of
  runtime per kWh/m2 of sun on the day), the sun's average effect per day, and the solar aperture of each wall
  from the grey-box model, for the walls that model has pinned down.
* ``sunny_cloudy_pairs`` (kind ``sun_pairs``): a plain before/after look that needs no model: each clear day is
  paired with the nearest-in-date overcast day of about the same outdoor temperature, and the runtime,
  the hour-by-hour runtime and the afternoon overshoot of the two are compared.
* the same on cooling days (kind ``sun_pairs_cool``): there the sun adds runtime.

Everything refuses with a human-readable reason when there is not enough data; nothing here raises for that.
Runtime is minutes per day, sun kWh/m2 per day (``days.sun_kwh``), temperatures degF.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from hvac.analysis import changepoint
from hvac.analysis.frames import as_utc_ts, local_day_bounds
from hvac.analysis.stats import AnalysisResult, block_bootstrap, interval
from hvac.weather.store import load_weather

log = logging.getLogger(__name__)

SOLAR = "solar"
SUN_PAIRS = "sun_pairs"
SUN_PAIRS_COOL = "sun_pairs_cool"
WALLS = ("n", "e", "s", "w")
COMPASS = {"n": "north", "e": "east", "s": "south", "w": "west"}
MAX_REL_SE = 0.5                # a wall aperture is reported only if its standard error is under half its size
RC_Z90 = 1.645                  # the grey-box model's 90% interval is value +- 1.645 standard errors
CLEAR_PCT, CLOUDY_PCT = 0.70, 0.30
MIN_PAIRS = 5
MIN_MONTH_DAYS = 6              # a calendar month with fewer usable days has no meaningful percentiles
BOOT_N = 300
OVERSHOOT_HOURS = range(12, 17)  # local 12:00 up to 17:00


# ---------------------------------------------------------------------------------- walls
def wall_labels(front_bearing: float | None) -> dict[str, str]:
    """Names for the four compass walls, as seen from inside looking out of the front.

    ``front_bearing`` is the compass direction the front wall faces (outward, degrees). The compass wall
    nearest that direction (within 45 degrees; exactly 45 goes clockwise) is the front, the opposite wall the
    back, the wall at bearing - 90 the left and the one at bearing + 90 the right. None: the compass names."""
    if front_bearing is None or not np.isfinite(front_bearing):
        return dict(COMPASS)
    front = int(((float(front_bearing) % 360.0) + 45.0) // 90.0) % 4  # 0 n, 1 e, 2 s, 3 w
    roles = {0: "front", 1: "right", 2: "back", 3: "left"}
    return {w: roles[(i - front) % 4] for i, w in enumerate(WALLS)}


def _bearing(settings: dict) -> float | None:
    try:
        return float(str(settings.get("house_front_bearing", "")).strip())
    except ValueError:
        return None


def _walls_from_rc(rc: AnalysisResult | None) -> tuple[dict[str, dict], str | None]:
    """(walls that are well determined, reason when none is)."""
    if rc is None:
        return {}, "the thermal model has not run yet, so the walls' solar apertures are not known"
    if not rc.ok:
        return {}, f"the thermal model has no result yet ({rc.refusal})"
    walls: dict[str, dict] = {}
    weak: list[str] = []
    for w in WALLS:
        a = rc.values.get(f"a_{w}")
        iv = rc.intervals.get(f"a_{w}")
        if a is None or iv is None or not np.isfinite(a):
            weak.append(w)
            continue
        lo, hi = float(iv[0]), float(iv[1])
        se = (hi - lo) / (2 * RC_Z90)
        rel = se / abs(a) if a != 0 else float("inf")
        if (lo > 0 or hi < 0) and rel < MAX_REL_SE:
            walls[w] = {"aperture": float(a), "lo": lo, "hi": hi, "rel_se": float(rel),
                        "aperture_ft2": rc.values.get(f"aperture_ft2_{w}")}
        else:
            weak.append(w)
    reason = None
    if not walls:
        reason = ("none of the four walls has a solar aperture the thermal model can pin down yet (its 90% interval must "
                  f"exclude zero with a relative standard error under {MAX_REL_SE:.0%}); more sunny days will help")
    return walls, reason


# ---------------------------------------------------------------------------------- solar summary
def _season_card(cp: AnalysisResult, days: pd.DataFrame, season: str) -> dict:
    card: dict = {"ok": bool(cp.ok), "refusal": cp.refusal, "n": int(cp.n)}
    coef = cp.values.get("sun_coef") if cp.ok else None
    if cp.ok and coef is None:
        dropped = (cp.details.get("dropped_terms") or {}).get("sun")
        card["refusal"] = "the model has no sun term" + (f" ({dropped})" if dropped else "")
        card["ok"] = False
    if card["ok"]:
        y_col = changepoint._Y_COL["cp_heat" if season == "heating" else "cp_cool"]
        used = changepoint._usable(days, y_col, season)
        sun_col = ((cp.details or {}).get("sun_col") or "sun_kwh") if isinstance(cp.details, dict) else "sun_kwh"
        if sun_col not in used.columns:
            sun_col = "sun_kwh"
        mean_kwh = float(changepoint._col(used, sun_col).mean()) if len(used) else float("nan")
        card.update(sun_coef=float(coef), interval=list(cp.intervals.get("sun_coef", ())) or None, grade=cp.grade,
                    sun_col=sun_col, mean_sun_kwh=mean_kwh, effect_min_per_day=float(coef) * mean_kwh)
    return card


def solar_summary(
    days: pd.DataFrame,
    rc: AnalysisResult | None,
    cp: AnalysisResult | None,
    front_bearing: float | None,
    cp_cool: AnalysisResult | None = None,
    rc_cool: AnalysisResult | None = None,
    *,
    hours: pd.DataFrame | None = None,
    tz: str = "America/New_York",
) -> AnalysisResult:
    """The sun's effect on the house (kind ``solar``).

    ``cp`` is the heating change-point result (``cp_heat``) and ``cp_cool`` the cooling one; either left None is
    fitted from ``days``. ``values.sun_coef`` is the heating coefficient (minutes per kWh/m2, negative: sun
    replaces runtime), or the cooling one if heating has none; ``sun_coef_heat`` and ``sun_coef_cool`` are
    always given when known, with their intervals. ``details.seasons`` splits the effect by season with the mean
    daily sun and the resulting minutes per day (``details.seasons.heating.effect_min_per_day`` is minus the
    runtime the sun saves on an average heating day). ``rc`` (the ``rc_heat`` result) gives the walls: only a wall
    whose 90% interval excludes zero and whose relative standard error is under 50% is reported in
    ``details.walls`` (keyed n/e/s/w, aperture in degF/h per W/m2, ft2 when the model could anchor them). When
    ``rc`` pins down no wall, ``rc_cool`` (the summer fit) is used if it does;
    otherwise ``details.walls_reason`` says why. ``details.labels`` names the walls for ``front_bearing``."""
    heat = cp if cp is not None else changepoint.fit_heating(days, hours=hours, tz=tz)
    cool = cp_cool if cp_cool is not None else changepoint.fit_cooling(days, hours=hours, tz=tz)
    seasons = {"heating": _season_card(heat, days, "heating"), "cooling": _season_card(cool, days, "cooling")}
    good = [s for s in ("heating", "cooling") if seasons[s]["ok"]]
    if not good:
        why = "; ".join(f"{s}: {seasons[s]['refusal']}" for s in seasons)
        return AnalysisResult.refuse(SOLAR, f"the sun's effect cannot be estimated yet ({why})", n=max(int(heat.n), int(cool.n)))
    main = seasons[good[0]]
    values: dict[str, float | None] = {"sun_coef": main["sun_coef"]}
    intervals: dict[str, tuple[float, float]] = {}
    if main["interval"]:
        intervals["sun_coef"] = tuple(main["interval"])
    for s, key in (("heating", "sun_coef_heat"), ("cooling", "sun_coef_cool")):
        if seasons[s]["ok"]:
            values[key] = seasons[s]["sun_coef"]
            if seasons[s]["interval"]:
                intervals[key] = tuple(seasons[s]["interval"])
    walls, reason = _walls_from_rc(rc)
    if not walls:   # in summer there is no heating fit, but the cooling one sees the same windows
        walls_cool, _ = _walls_from_rc(rc_cool)
        if walls_cool:
            walls, reason = walls_cool, None
    for w, d in walls.items():
        values[f"aperture_{w}"] = d["aperture"]
        intervals[f"aperture_{w}"] = (d["lo"], d["hi"])
        if d["aperture_ft2"] is not None:
            values[f"aperture_ft2_{w}"] = d["aperture_ft2"]
    details = {
        "primary_season": good[0], "seasons": seasons, "walls": walls, "walls_reason": reason,
        "walls_omitted": [w for w in WALLS if w not in walls] if walls else [],
        "wall_unit": "degF/h per W/m2", "labels": wall_labels(front_bearing), "front_bearing": front_bearing,
    }
    return AnalysisResult(kind=SOLAR, ok=True, n=int(main["n"]), grade=main["grade"], values=values,
                          intervals=intervals, details=details)


def run_solar(inp) -> AnalysisResult:
    """Engine wrapper: the newest stored ``rc_heat`` result gives the walls (``rc_heat`` runs before this)."""
    from hvac.analysis import engine  # imported late: the engine imports this module

    unseen = engine.unseen_refusal(inp.conn, "cp_heat")
    rc_heat = None if unseen is not None else engine.latest(inp.conn, "rc_heat")
    days_for_solar = inp.days.iloc[0:0] if (unseen is not None and len(inp.days) and "season" in inp.days.columns and (inp.days["season"] == "cooling").sum() == 0) else (
        inp.days[inp.days["season"] != "heating"] if (unseen is not None and "season" in inp.days.columns) else inp.days
    )
    tz = inp.settings.get("tz") or "America/New_York"
    return solar_summary(days_for_solar, rc_heat, None, _bearing(inp.settings),
                         rc_cool=engine.latest(inp.conn, "rc_cool"), hours=inp.hours, tz=tz)


class _SunKwh(float):
    """Horizontal GHI float (JSON-serializable) carrying per-column solar totals (e.g. ``wall_s_kwh``)."""

    by_col: dict[str, float]

    def __new__(cls, val: float, by_col: dict[str, float]):
        obj = super().__new__(cls, val)
        obj.by_col = by_col
        return obj


def _resolve_sun_kwh(cp: AnalysisResult, sun_kwh: float | None, wall_s_kwh: float | None = None) -> float | None:
    if sun_kwh is None and wall_s_kwh is None:
        return None
    sun_col = ((cp.details or {}).get("sun_col") or "sun_kwh") if isinstance(cp.details, dict) else "sun_kwh"
    if sun_col == "wall_s_kwh" and wall_s_kwh is not None:
        val = wall_s_kwh
    elif hasattr(sun_kwh, "by_col") and sun_col in sun_kwh.by_col:
        val = sun_kwh.by_col[sun_col]
    else:
        val = sun_kwh
    return float(val) if val is not None and np.isfinite(val) else None


def sun_saved_min(cp: AnalysisResult | None, sun_kwh: float | None, *, wall_s_kwh: float | None = None) -> float | None:
    """Minutes of heating runtime the sun saved for ``sun_kwh`` of sun: ``-sun_coef * kwh`` (using ``wall_s_kwh`` when
    ``cp`` was fitted against south-wall irradiance and it is available). None when the heating baseline has no
    (negative) sun coefficient or the sun is unknown.

    This is the same-day effect only: the daily coefficient sees the runtime a sunny day saves on that day, not the
    warmth stored in the house and released later, so it understates the sun's whole effect (pages label it so)."""
    if cp is None or not cp.ok:
        return None
    eff = _resolve_sun_kwh(cp, sun_kwh, wall_s_kwh=wall_s_kwh)
    if eff is None:
        return None
    coef = cp.values.get("sun_coef")
    if coef is None or not np.isfinite(coef) or coef >= 0:
        return None
    return float(-coef * eff)


def sun_added_min(cp: AnalysisResult | None, sun_kwh: float | None, *, wall_s_kwh: float | None = None) -> float | None:
    """The summer counterpart: minutes of cooling ``sun_kwh`` of sun added. None without a positive sun coefficient."""
    if cp is None or not cp.ok:
        return None
    eff = _resolve_sun_kwh(cp, sun_kwh, wall_s_kwh=wall_s_kwh)
    if eff is None:
        return None
    coef = cp.values.get("sun_coef")
    if coef is None or not np.isfinite(coef) or coef <= 0:
        return None
    return float(coef * eff)


def sun_so_far_kwh(conn: sqlite3.Connection, tz: ZoneInfo, now: datetime) -> float | None:
    """kWh/m2 of sun on the horizontal plane in the local day so far (hours that have ended), or None without weather.
    Also attaches ``.by_col`` with ``wall_s_kwh`` when south-wall irradiance is stored."""
    now = as_utc_ts(now)
    a, b = local_day_bounds(now.tz_convert(tz).date(), tz)
    w = load_weather(conn, a, min(b, now))
    w = w[(w.index > a) & (w.index <= min(b, now)) & w["ghi"].notna()]  # a row labelled H describes the hour before H
    if w.empty:
        return None
    ghi_kwh = float(w["ghi"].sum()) / 1000.0
    by_col: dict[str, float] = {"sun_kwh": ghi_kwh}
    if "wall_s" in w.columns and w["wall_s"].notna().any():
        by_col["wall_s_kwh"] = float(w["wall_s"].dropna().sum()) / 1000.0
    return _SunKwh(ghi_kwh, by_col)


def sun_for_model_kwh(conn: sqlite3.Connection, tz: ZoneInfo, now: datetime, cp: AnalysisResult | None) -> float | None:
    """kWh/m2 of sun in the local day so far on the plane ``cp`` uses (``wall_s_kwh`` or ``sun_kwh``)."""
    got = sun_so_far_kwh(conn, tz, now)
    if got is None:
        return None
    if cp is None or not cp.ok:
        return float(got)
    return _resolve_sun_kwh(cp, got)


# ---------------------------------------------------------------------------------- sunny / cloudy pairs
def _candidates(days: pd.DataFrame, season: str = "heating") -> pd.DataFrame:
    y_col = "runtime_heat_min" if season == "heating" else "runtime_cool_min"
    df = changepoint._usable(days, y_col, season)
    df = df[changepoint._col(df, "sun_kwh").notna()]
    if season == "cooling":   # a day with no cooling at all may simply be a day with the cooling switched off
        df = df[changepoint._col(df, y_col) > 0]
    return df


def _classify(df: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """Clear and overcast dates: the top and bottom of the sun distribution of each calendar month."""
    sun = changepoint._col(df, "sun_kwh")
    clear, cloudy = [], []
    for _, grp in sun.groupby([df.index.year, df.index.month]):
        if len(grp) < MIN_MONTH_DAYS:
            continue
        hi, lo = grp.quantile(CLEAR_PCT), grp.quantile(CLOUDY_PCT)
        if not hi > lo:
            continue
        clear += list(grp.index[grp >= hi])
        cloudy += list(grp.index[grp <= lo])
    return pd.Index(sorted(clear)), pd.Index(sorted(cloudy))


def _pair_up(df: pd.DataFrame, clear: pd.Index, cloudy: pd.Index, max_temp_diff: float) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Greedy matching without reuse, closest dates first (ties: smaller temperature difference)."""
    out_mean = changepoint._col(df, "out_mean")
    options = []
    for c in clear:
        for o in cloudy:
            dt = abs(float(out_mean[c] - out_mean[o]))
            if dt <= max_temp_diff:
                options.append((abs((c - o).days), dt, c, o))
    options.sort(key=lambda t: t[:2] + (t[2],))
    used_c: set = set()
    used_o: set = set()
    pairs = []
    for _, _, c, o in options:
        if c in used_c or o in used_o:
            continue
        used_c.add(c)
        used_o.add(o)
        pairs.append((c, o))
    return sorted(pairs)


def _hourly_views(hours: pd.DataFrame | None, tz: str, clear: list, cloudy: list, season: str = "heating") -> tuple[dict, dict]:
    """(mean runtime by local hour, mean overshoot) for the clear and the overcast days of the pairs."""
    empty_profile = {"clear": None, "cloudy": None}
    empty_over = {"clear": None, "cloudy": None, "n_clear": 0, "n_cloudy": 0}
    if hours is None or len(hours) == 0 or "run_frac" not in hours.columns:
        return empty_profile, empty_over
    local = pd.DatetimeIndex(hours.index).tz_convert(tz)
    date = local.tz_localize(None).normalize()
    hour = np.asarray(local.hour)
    run = pd.to_numeric(hours["run_frac"], errors="coerce").to_numpy(dtype="float64") * 60.0
    indoor = pd.to_numeric(hours["indoor_temp"], errors="coerce").to_numpy(dtype="float64") if "indoor_temp" in hours else np.full(len(hours), np.nan)
    sp_col = "heat_sp" if season == "heating" else "cool_sp"
    sp = pd.to_numeric(hours[sp_col], errors="coerce").to_numpy(dtype="float64") if sp_col in hours else np.full(len(hours), np.nan)
    profile, over, counts = {}, {}, {}
    for name, dates in (("clear", clear), ("cloudy", cloudy)):
        on = np.isin(date, pd.DatetimeIndex(dates).to_numpy())
        prof = []
        for h in range(24):
            m = on & (hour == h) & ~np.isnan(run)
            prof.append(float(run[m].mean()) if m.any() else None)
        profile[name] = prof
        idle = on & np.isin(hour, list(OVERSHOOT_HOURS)) & ~np.isnan(indoor) & ~np.isnan(sp)
        if season == "heating":   # only warmth the heat pump did not supply; in summer the hours it runs are the point
            idle &= run == 0
        per_day = pd.Series((indoor - sp)[idle]).groupby(date[idle]).max()
        over[name] = float(per_day.mean()) if len(per_day) else None
        counts[name] = int(len(per_day))
    return profile, {"clear": over["clear"], "cloudy": over["cloudy"], "n_clear": counts["clear"], "n_cloudy": counts["cloudy"]}


def sunny_cloudy_pairs(
    days: pd.DataFrame, hours: pd.DataFrame | None, max_temp_diff: float = 3.0, tz: str = "America/New_York",
    season: str = "heating",
) -> AnalysisResult:
    """Sunny against cloudy days of one ``season``: heating (kind ``sun_pairs``) or cooling (``sun_pairs_cool``).

    For cooling only days on which the heat pump cooled are used, ``values.runtime_diff_min`` is clear minus
    overcast (positive: the sun adds runtime), and ``overshoot_f`` is the mean of the day's highest
    ``indoor - cool setpoint`` between 12:00 and 17:00, running or not (positive: the house stayed above the
    setting). Humidity is not matched between the days of a pair. The rest is described for heating:

    A clear day has ``sun_kwh`` at or above the 70th percentile of its calendar month, an overcast day at or
    below the 30th (months with fewer than 6 usable heating days are skipped). Each clear day is paired with an
    overcast day whose mean outdoor temperature differs by at most ``max_temp_diff`` degF, nearest dates first,
    no day used twice. ``values.runtime_diff_min`` is the mean of overcast minus clear heating runtime (positive:
    the sun saves runtime) with a block-bootstrap interval; ``runtime_per_kwh`` is that over the mean difference in
    sun. ``details`` has the pairs, ``hourly_profile_clear`` / ``hourly_profile_cloudy`` (mean runtime minutes in each
    local hour 0-23, None where unknown) and ``overshoot_f``: the mean over the pairs' days of the day's highest
    ``indoor - heat setpoint`` among idle hours between 12:00 and 17:00 (negative: never reached the setpoint).
    Refuses with fewer than 5 pairs."""
    kind = SUN_PAIRS if season == "heating" else SUN_PAIRS_COOL
    y_col = "runtime_heat_min" if season == "heating" else "runtime_cool_min"
    df = _candidates(days, season)
    clear, cloudy = _classify(df) if len(df) else (pd.Index([]), pd.Index([]))
    pairs = _pair_up(df, clear, cloudy, max_temp_diff) if len(clear) and len(cloudy) else []
    if len(pairs) < MIN_PAIRS:
        return AnalysisResult.refuse(
            kind,
            f"only {len(pairs)} sunny/cloudy day pairs so far ({len(df)} usable {season} days); the comparison needs at least "
            f"{MIN_PAIRS} pairs of a clear and an overcast day within {max_temp_diff:g} F of each other",
            n=len(pairs),
        )
    sun, rt, out = (changepoint._col(df, c) for c in ("sun_kwh", y_col, "out_mean"))
    c_days, o_days = [p[0] for p in pairs], [p[1] for p in pairs]
    diff = rt[o_days].to_numpy() - rt[c_days].to_numpy()
    if season == "cooling":
        diff = -diff
    sun_diff = sun[c_days].to_numpy() - sun[o_days].to_numpy()
    mean_diff = float(diff.mean())
    values: dict[str, float | None] = {
        "runtime_diff_min": mean_diff,
        "clear_runtime_min": float(rt[c_days].mean()), "cloudy_runtime_min": float(rt[o_days].mean()),
        "sun_diff_kwh": float(sun_diff.mean()),
        "runtime_per_kwh": float(mean_diff / sun_diff.mean()) if sun_diff.mean() > 0 else None,
        "mean_temp_diff_f": float(np.abs(out[c_days].to_numpy() - out[o_days].to_numpy()).mean()),
    }
    intervals: dict[str, tuple[float, float]] = {}
    frame = pd.DataFrame({"diff": diff}, index=pd.DatetimeIndex(c_days))
    try:
        from hvac.analysis.stats import bootstrap_interval, n_blocks
        blocks = n_blocks(frame, "7D")
        draws = block_bootstrap(frame, lambda d: float(d["diff"].mean()), block="7D", n=BOOT_N, min_blocks=2)
        intervals["runtime_diff_min"] = bootstrap_interval(draws, mean_diff, blocks, 0.90) if blocks >= 2 else interval(draws, 0.90)
    except ValueError:
        log.info("%s: no finite bootstrap samples", kind)
    profile, over = _hourly_views(hours, tz, c_days, o_days, season)
    n = len(pairs)
    details = {
        "pairs": [
            {"clear": c.date().isoformat(), "cloudy": o.date().isoformat(), "clear_sun_kwh": float(sun[c]), "cloudy_sun_kwh": float(sun[o]),
             "clear_runtime_min": float(rt[c]), "cloudy_runtime_min": float(rt[o]),
             "clear_out_mean": float(out[c]), "cloudy_out_mean": float(out[o])}
            for c, o in pairs
        ],
        "hourly_profile_clear": profile["clear"], "hourly_profile_cloudy": profile["cloudy"], "overshoot_f": over,
        "max_temp_diff": max_temp_diff, "tz": tz, "mean_date_gap_days": float(np.mean([abs((c - o).days) for c, o in pairs])),
        "usable_days": int(len(df)), "clear_days": int(len(clear)), "cloudy_days": int(len(cloudy)),
    }
    return AnalysisResult(kind=kind, ok=True, n=n, grade="A" if n >= 15 else "B" if n >= 8 else "C",
                          values=values, intervals=intervals, details=details)


def run_sun_pairs(inp) -> AnalysisResult:
    return sunny_cloudy_pairs(inp.days, inp.hours, tz=inp.settings.get("tz") or "America/New_York")


def run_sun_pairs_cool(inp) -> AnalysisResult:
    return sunny_cloudy_pairs(inp.days, inp.hours, tz=inp.settings.get("tz") or "America/New_York", season="cooling")
