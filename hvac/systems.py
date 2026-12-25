"""More than one heat pump.

The main database is the home: it holds heat pump 1 (all history from before there were others), the weather, the
settings, the rooms and the list of heat pumps. Every further heat pump has its own database, ``system-<n>.sqlite3``,
with the same layout, so readings, run periods, days and analyses work for it unchanged. ``sync`` copies what is shared
into it. Heat loss belongs to the home, so it is fitted from all of them added together (``home``).
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from hvac import config, db

log = logging.getLogger("hvac.systems")

SOURCES = ("smarthvac", "home_assistant", "csv")
BACKUPS = ("none", "strips", "furnace")
MAX_SYSTEMS = 6
HOME_DAYS = 365
_OWN_FILE = re.compile(r"^system-(\d+)\.sqlite3$")
# Only these settings belong to the home. Everything else (ratings, model numbers, connection, cached results,
# analysis bookkeeping) is each heat pump's own, so one can never show another's.
_SHARED = (
    "tz", "lat", "lon", "elevation_m", "location_name", "nws_station", "nws_station_name",
    "floor_area_sqft", "housing_type", "duct_efficiency", "electricity_price", "ha_url",
    "unseen_heat", "normals_json", "ntfy_server", "ntfy_topic", "dashboard_url",
    "alerts_muted", "indoor_freeze_f", "indoor_overheat_f",
    "filter_interval_run_hours", "filter_interval_days",
)
_SHARED_PREFIXES = ("house_", "tariff")


def _is_shared_key(key: str) -> bool:
    return key in _SHARED or key.startswith(_SHARED_PREFIXES)


# ---- the list ---------------------------------------------------------------------------------------------------------
def main_path(conn: sqlite3.Connection) -> Path:
    return Path(conn.execute("PRAGMA database_list").fetchone()[2])


def path_of(conn: sqlite3.Connection, system_id: int) -> Path:
    main = main_path(conn)
    return main if system_id == 1 else main.with_name(f"system-{system_id}.sqlite3")


def all_systems(conn: sqlite3.Connection) -> list[dict]:
    rows = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM heat_system ORDER BY id")}
    first = rows.pop(1, None) or {"id": 1, "name": "Heat pump 1", "units": 1, "tons": None, "backup": "none"}
    first.update(source=config.get_setting(conn, "thermostat_source"),
                 entities=config.get_setting(conn, "ha_climate_entity"),
                 device_mac=config.get_setting(conn, "device_mac"),
                 power_entity=config.get_setting(conn, "ha_power_heat_pump"))
    return [first, *rows.values()]


def get(conn: sqlite3.Connection, system_id: int) -> dict | None:
    return next((s for s in all_systems(conn) if s["id"] == system_id), None)


def _checked(name, units, tons, backup) -> tuple[str, int, float | None, str]:
    name = " ".join(str(name or "").split())
    if not name or len(name) > 40:
        raise ValueError("give the heat pump a name of 1 to 40 characters")
    try:
        units = int(units or 1)
        tons = None if tons in (None, "") else float(tons)
    except (TypeError, ValueError):
        raise ValueError("units and tons must be numbers") from None
    if not 1 <= units <= 4:
        raise ValueError("units running together must be 1 to 4")
    if tons is not None and not 0.5 <= tons <= 20:
        raise ValueError("the size must be 0.5 to 20 tons")
    if backup not in BACKUPS:
        raise ValueError("backup heat is none, electric strips or a furnace")
    return name, units, tons, backup


def _connection(source, entities, device_mac, power_entity) -> tuple[str, str, str, str]:
    from hvac.sources import factory

    if source not in SOURCES:
        raise ValueError("choose how its thermostat is read")
    entities = factory.clean_setting("ha_climate_entity", str(entities or ""))
    power_entity = factory.clean_setting("ha_power_heat_pump", str(power_entity or ""))
    device_mac = str(device_mac or "").strip()
    if source == "home_assistant" and not entities:
        raise ValueError("enter its thermostat in Home Assistant, such as climate.upstairs")
    if source == "smarthvac" and not re.fullmatch(r"[0-9A-Fa-f:-]{12,17}", device_mac):
        raise ValueError("choose which MRCOOL thermostat it is")
    return source, entities, device_mac, power_entity


def add(conn: sqlite3.Connection, name, source, *, entities="", device_mac="", power_entity="", units=1, tons=None,
        backup="none") -> dict:
    name, units, tons, backup = _checked(name, units, tons, backup)
    source, entities, device_mac, power_entity = _connection(source, entities, device_mac, power_entity)
    current = all_systems(conn)
    if len(current) >= MAX_SYSTEMS:
        raise ValueError(f"no more than {MAX_SYSTEMS} heat pumps")
    used = [s["id"] for s in current]
    used += [int(m.group(1)) for p in main_path(conn).parent.iterdir() if (m := _OWN_FILE.match(p.name))]
    used += [int(config.get_setting(conn, "highest_system") or 1)]
    system_id = max(used) + 1
    with conn:
        conn.execute("INSERT INTO heat_system(id, name, source, entities, device_mac, power_entity, units, tons, backup) "
                     "VALUES (?,?,?,?,?,?,?,?,?)",
                     (system_id, name, source, entities, device_mac, power_entity, units, tons, backup))
    config.set_setting(conn, "highest_system", str(system_id))
    return get(conn, system_id)


def update(conn: sqlite3.Connection, system_id: int, *, name, units, tons, backup, source=None, entities=None,
           device_mac=None, power_entity=None) -> dict:
    """Change one heat pump. Heat pump 1's connection is set on the Setup page, not here."""
    old = get(conn, system_id)
    if old is None:
        raise ValueError("no such heat pump")
    name, units, tons, backup = _checked(name, units, tons, backup)
    if system_id == 1:
        link = ("", "", "", "")
        config.set_setting(conn, "units", str(units))
        config.set_setting(conn, "backup_heat", backup)
    else:
        link = _connection(*(old[k] if v is None else v for k, v in
                             (("source", source), ("entities", entities), ("device_mac", device_mac),
                              ("power_entity", power_entity))))
    with conn:
        conn.execute("INSERT OR REPLACE INTO heat_system(id, name, source, entities, device_mac, power_entity, units, "
                     "tons, backup) VALUES (?,?,?,?,?,?,?,?,?)", (system_id, name, *link, units, tons, backup))
    return get(conn, system_id)


def remove(conn: sqlite3.Connection, system_id: int) -> None:
    """Take a heat pump off the list. Its readings stay in its file."""
    if system_id == 1:
        raise ValueError("heat pump 1 cannot be removed")
    with conn:
        conn.execute("DELETE FROM heat_system WHERE id = ?", (system_id,))
        conn.execute("UPDATE room_sensor SET system = 1 WHERE system = ?", (system_id,))


def set_unseen(conn: sqlite3.Connection, text: str) -> None:
    """A heat source the app gets no data from (blank = none)."""
    text = " ".join(str(text or "").split())
    if len(text) > 60:
        raise ValueError("at most 60 characters")
    config.set_setting(conn, "unseen_heat", text)


# ---- one heat pump's database -------------------------------------------------------------------------------------------
_SYNC_CACHE_LOCK = threading.Lock()
_SYNC_CACHE: dict[tuple[str, str], tuple] = {}


def _home_sync_signature(main: sqlite3.Connection, system: dict, sys_path: Path) -> tuple:
    """Cheap read-only signature of everything ``sync`` copies from ``main`` into ``other``."""
    settings_sig = tuple(
        main.execute("SELECT key, value FROM setting ORDER BY key").fetchall()
    )
    wx_agg = tuple(
        main.execute(
            "SELECT COUNT(*), MAX(fetched_at), MIN(ts), MAX(ts), "
            "COALESCE(SUM(round(COALESCE(temp, 0) * 10)), 0), "
            "COALESCE(SUM(round(COALESCE(wall_s, 0) * 10)), 0) FROM weather"
        ).fetchone()
    )
    wx_top = main.execute(
        "SELECT ts, temp, ghi, wall_s FROM weather ORDER BY COALESCE(fetched_at, 0) DESC, ts DESC LIMIT 1"
    ).fetchone()
    ty_cnt = main.execute("SELECT COUNT(*) FROM typical_year").fetchone()[0]
    ty_top = main.execute("SELECT ts, temp, wall_s FROM typical_year ORDER BY ts LIMIT 1").fetchone()
    bill_sig = tuple(
        main.execute(
            "SELECT COUNT(*), COALESCE(SUM(round(COALESCE(total, 0) * 100)), 0), "
            "COALESCE(SUM(confirmed), 0), MAX(added_at) FROM bill"
        ).fetchone()
    )
    sensors_rows = tuple(
        tuple(r)
        for r in main.execute(
            "SELECT id, name, place, source, entity, humidity_entity, zone, target_heat, target_cool, system "
            "FROM room_sensor WHERE place = 'outside' OR system = ? ORDER BY id",
            (system["id"],),
        ).fetchall()
    )
    samples_sig = tuple(main.execute("SELECT COUNT(*), MAX(ts) FROM room_sample").fetchone())
    sensor_sig = (sensors_rows, samples_sig)
    log_sig = tuple(
        tuple(r)
        for r in main.execute(
            "SELECT id, date, category, title, details FROM log_entry WHERE auto = 0 ORDER BY id"
        ).fetchall()
    )
    tag_sig = tuple(
        tuple(r)
        for r in main.execute(
            "SELECT date, tag, note, suggested, accepted FROM day_tag "
            "WHERE suggested = 0 OR accepted IS NOT NULL ORDER BY date, tag"
        ).fetchall()
    )
    sys_cfg = (
        system["id"],
        system["source"],
        system["entities"],
        system["device_mac"] or "",
        system["power_entity"],
        system["units"],
        system["backup"],
    )
    try:
        st = sys_path.stat()
        sys_file_sig = (st.st_dev, st.st_ino)
    except OSError:
        sys_file_sig = ()
    return (
        wx_agg[1],      # max_weather_fetched
        wx_agg[0],      # weather_count
        ty_cnt,         # ty_count
        sensor_sig,     # sensor_sig
        log_sig,        # log_sig
        wx_agg[2:],
        tuple(wx_top) if wx_top is not None else (),
        tuple(ty_top) if ty_top is not None else (),
        bill_sig,
        tag_sig,
        settings_sig,
        sys_cfg,
        sys_file_sig,
    )


def sync(main: sqlite3.Connection, other: sqlite3.Connection, system: dict) -> None:
    """Copy the shared settings, weather, typical year and bills into a heat pump's database."""
    home_file = main_path(main)
    sys_file = main_path(other)
    cache_key = (str(home_file.resolve()), str(sys_file.resolve()))
    sig = _home_sync_signature(main, system, sys_file)
    if str(home_file) and str(sys_file):
        with _SYNC_CACHE_LOCK:
            if _SYNC_CACHE.get(cache_key) == sig:
                return

    wanted = {r[0]: r[1] for r in main.execute("SELECT key, value FROM setting") if _is_shared_key(r[0])}
    raw_mac = system["device_mac"] or ""
    wanted.update(thermostat_source=system["source"], ha_climate_entity=system["entities"],
                  device_mac="" if raw_mac.lower() == "removed" else raw_mac,
                  ha_power_heat_pump=system["power_entity"],
                  power_source="home_assistant" if system["power_entity"] else "none",
                  units=str(system["units"]), backup_heat=system["backup"])
    have = {r[0]: r[1] for r in other.execute("SELECT key, value FROM setting")}
    for key in list(have):
        if _is_shared_key(key) and key not in wanted:
            other.execute("DELETE FROM setting WHERE key = ?", (key,))
    for key, value in wanted.items():
        if key != "device_mac" or value:          # a thermostat found by polling stays
            if have.get(key) != value:
                config.set_setting(other, key, value)
    other.commit()
    other.execute("ATTACH DATABASE ? AS home", (str(home_file),))
    try:
        # PRAGMA foreign_keys is ignored inside an active transaction in SQLite; toggle outside BEGIN IMMEDIATE
        other.execute("PRAGMA foreign_keys=OFF")
        try:
            other.execute("BEGIN IMMEDIATE")
            try:
                _copy_weather(other)
                _copy_bills(other)
                _copy_rooms(other, system["id"])
                _copy_log(other)
                changed = _copy_tags(other)
                other.commit()
            except BaseException:
                other.rollback()
                raise
        finally:
            other.execute("PRAGMA foreign_keys=ON")
    finally:
        try:
            if other.in_transaction:
                other.rollback()
            other.execute("DETACH DATABASE home")
        except sqlite3.Error:
            log.debug("could not detach home database cleanly", exc_info=True)
    if changed:
        from hvac.analysis import engine

        for day in sorted(changed):
            with other:
                engine.day_changed(other, day)
    if str(home_file) and str(sys_file):
        new_sig = _home_sync_signature(main, system, sys_file)
        with _SYNC_CACHE_LOCK:
            _SYNC_CACHE[cache_key] = new_sig


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA main.table_info({table})")]


def _fingerprint(conn: sqlite3.Connection, where: str, table: str) -> tuple:
    # measurements are summed as whole thousandths: sums of fractions depend on the order of the rows, which differs
    # between the two files, and would read as a change
    sums = ", ".join(f"total(round({c} * 1000))" if c in db.WEATHER_COLUMNS else f"total({c})"
                     for c in _columns(conn, table))
    return tuple(conn.execute(f"SELECT COUNT(*), {sums} FROM {where}.{table}").fetchone())


def _replace_table(conn: sqlite3.Connection, table: str) -> None:
    names = ", ".join(_columns(conn, table))
    conn.execute(f"DELETE FROM main.{table}")
    conn.execute(f"INSERT INTO main.{table}({names}) SELECT {names} FROM home.{table}")


def _copy_weather(other: sqlite3.Connection) -> None:
    """New rows are added; a row changed in place (sun on the walls recomputed) shows in the totals."""
    since = other.execute("SELECT MAX(fetched_at) FROM main.weather").fetchone()[0]
    names = ", ".join(_columns(other, "weather"))
    other.execute(f"INSERT OR REPLACE INTO main.weather({names}) SELECT {names} FROM home.weather "
                  "WHERE ? IS NULL OR fetched_at IS NULL OR fetched_at >= ?", (since, since))
    # the home drops forecasts that are past; drop the same ones here, or the totals never agree again
    other.execute("DELETE FROM main.weather WHERE source = 'forecast' AND NOT EXISTS (SELECT 1 FROM home.weather h "
                  "WHERE h.ts = main.weather.ts AND h.resolution = main.weather.resolution AND h.source = 'forecast')")
    for table in ("weather", "typical_year"):
        if _fingerprint(other, "main", table) != _fingerprint(other, "home", table):
            _replace_table(other, table)


def _copy_bills(other: sqlite3.Connection) -> None:
    if _fingerprint(other, "main", "bill") != _fingerprint(other, "home", "bill"):
        _replace_table(other, "bill")


def _copy_rooms(other: sqlite3.Connection, system_id: int) -> None:
    """The thermometers that serve this heat pump (and outdoor ones), listed there as its own."""
    names = [c for c in _columns(other, "room_sensor") if c != "system"]
    listed = ", ".join(names)
    other.execute("DELETE FROM main.room_sensor")
    other.execute(f"INSERT INTO main.room_sensor({listed}, system) SELECT {listed}, 1 FROM home.room_sensor "
                  "WHERE place = 'outside' OR system = ?", (system_id,))
    other.execute("DELETE FROM main.room_sample WHERE sensor_id NOT IN (SELECT id FROM main.room_sensor)")
    for (sensor,) in other.execute("SELECT id FROM main.room_sensor").fetchall():
        count, last = other.execute("SELECT COUNT(*), MAX(ts) FROM main.room_sample WHERE sensor_id = ?", (sensor,)).fetchone()
        total = other.execute("SELECT COUNT(*) FROM home.room_sample WHERE sensor_id = ?", (sensor,)).fetchone()[0]
        newer = other.execute("SELECT COUNT(*) FROM home.room_sample WHERE sensor_id = ? AND ts > ?",
                              (sensor, -1 if last is None else last)).fetchone()[0]
        if count + newer != total:                 # history was added or removed: copy it all again
            other.execute("DELETE FROM main.room_sample WHERE sensor_id = ?", (sensor,))
            last = None
        other.execute("INSERT INTO main.room_sample(ts, sensor_id, temp, rh) SELECT ts, sensor_id, temp, rh "
                      "FROM home.room_sample WHERE sensor_id = ? AND ts > ?", (sensor, -1 if last is None else last))


def _copy_log(other: sqlite3.Connection) -> None:
    """The house log is the home's. Its entries keep their numbers, so a comparison started from one finds it here."""
    other.execute("DELETE FROM main.log_entry WHERE auto = 0 AND id NOT IN (SELECT id FROM home.log_entry WHERE auto = 0)")
    colliding = [r[0] for r in other.execute(
        "SELECT id FROM main.log_entry WHERE auto = 1 AND id IN (SELECT id FROM home.log_entry WHERE auto = 0) ORDER BY id"
    ).fetchall()]
    if colliding:
        max_main = other.execute("SELECT COALESCE(MAX(id), 0) FROM main.log_entry").fetchone()[0]
        max_home = other.execute("SELECT COALESCE(MAX(id), 0) FROM home.log_entry").fetchone()[0]
        next_id = max(int(max_main), int(max_home)) + 1
        for old_id in colliding:
            new_id = next_id
            next_id += 1
            other.execute("UPDATE main.log_entry SET id = ? WHERE id = ? AND auto = 1", (new_id, old_id))
            other.execute("UPDATE main.attachment SET log_entry_id = ? WHERE log_entry_id = ?", (new_id, old_id))
    other.execute(
        "INSERT INTO main.log_entry(id, date, category, title, details, auto) "
        "SELECT id, date, category, title, details, auto FROM home.log_entry WHERE auto = 0 "
        "ON CONFLICT(id) DO UPDATE SET date = excluded.date, category = excluded.category, "
        "title = excluded.title, details = excluded.details, auto = excluded.auto"
    )
    other.execute("DELETE FROM main.attachment WHERE log_entry_id NOT IN (SELECT id FROM main.log_entry)")


def _copy_tags(other: sqlite3.Connection) -> set[str]:
    """Day tags a person set or answered count for every heat pump. Returns the days that changed."""
    decided = "SELECT date, tag, note, suggested, accepted FROM {}.day_tag WHERE suggested = 0 OR accepted IS NOT NULL"
    mine = {tuple(r) for r in other.execute(decided.format("main"))}
    theirs = {tuple(r) for r in other.execute(decided.format("home"))}
    if mine == theirs:
        return set()
    other.execute("DELETE FROM main.day_tag WHERE suggested = 0 OR accepted IS NOT NULL")
    other.executemany("INSERT OR REPLACE INTO main.day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,?,?)", theirs)
    return {r[0] for r in mine ^ theirs}


# one heat pump's own database, up to date
def open_system(main: sqlite3.Connection, system_id: int) -> sqlite3.Connection:
    """A connection to one heat pump's readings, with the shared parts up to date. The caller closes it."""
    system = get(main, system_id)
    if system is None:
        raise ValueError("no such heat pump")
    conn = db.connect(path_of(main, system_id))
    if system_id != 1:
        try:
            sync(main, conn, system)
        except sqlite3.OperationalError as exc:      # another writer has the file: what is there will do
            log.warning("heat pump %s: shared data not refreshed (%s)", system_id, exc)
            conn.rollback()
    return conn


# ---- the whole home -----------------------------------------------------------------------------------------------------
def _refusal(why: str) -> dict:
    return {"basis": None, "equal_weights": False, "days": None, "shares": {}, "heat": None, "cool": None,
            "cooled": False, "why": why, "cool_why": why}


def home(main: sqlite3.Connection, now: datetime) -> dict:
    """The home's days with every heat pump added together, and the heat-loss (``heat``) and heat-gain (``cool``)
    fits on them; ``cooled`` says whether any of those days had cooling. ``shares`` are of heating, or of cooling when
    there was no heating. A heat source the app cannot see turns off the heating side only: it does not cool the house,
    so ``cool`` is still fitted.

    ``basis`` is ``"power"`` (summed kWh, when every heat pump has a power monitor) or ``"capacity"`` (run minutes
    weighted by size, or equally when a size is missing)."""
    from hvac.analysis import changepoint, house_temp, power
    from hvac.analysis.frames import _local_tz, load_days

    unseen = config.get_setting(main, "unseen_heat")
    hidden = f"There is a heat source the app cannot see ({unseen}), so a whole-home heat loss would be wrong." if unseen else None
    listed = all_systems(main)
    tz = str(_local_tz(main))
    start = now - timedelta(days=HOME_DAYS)
    frames, energy = {}, {}
    for s in listed:
        conn = open_system(main, s["id"])
        try:
            days = load_days(conn, start, now, thermometers=False)
            if days.empty:
                return _refusal(hidden or f"Waiting for a full day of readings from {s['name']}.")
            frames[s["id"]] = days
            d = power.daily(conn, "heat_pump", days.index[0].date(), days.index[-1].date(), tz)
            energy[s["id"]] = d["kwh"].where(d["coverage"] >= 0.95)
        finally:
            conn.close()
    common = frames[1].index
    for days in frames.values():
        common = common.intersection(days.index)
    if common.empty:
        return _refusal(hidden or "The heat pumps have no days in common yet.")
    frames = {k: v.loc[common] for k, v in frames.items()}
    by_power = all(e.reindex(common).notna().mean() >= 0.9 for e in energy.values())   # else a few metered days would do
    equal = any(s["tons"] is None for s in listed)
    weight = {s["id"]: float(s["units"]) * (1.0 if equal else s["tons"]) for s in listed}
    total = sum(weight.values())

    def column(k: int, name: str) -> pd.Series:
        return pd.to_numeric(frames[k][name], errors="coerce") if name in frames[k] else pd.Series(float("nan"), index=common)

    out = frames[1].copy()
    for name in ("runtime_heat_min", "runtime_cool_min", "indoor_mean"):
        out[name] = sum(column(k, name) * w for k, w in weight.items()) / total
    used = {k: column(k, "runtime_heat_min") * w for k, w in weight.items()}
    out["coverage_pct"] = pd.concat([column(k, "coverage_pct") for k in frames], axis=1).min(axis=1)
    reasons = pd.concat([frames[k]["excluded_reason"] for k in frames], axis=1)
    out["excluded_reason"] = reasons.bfill(axis=1).iloc[:, 0]
    heating = (out["runtime_heat_min"] > out["runtime_cool_min"]) | (
        (out["runtime_heat_min"] == 0) & (out["runtime_cool_min"] == 0) & (column(1, "out_mean") < 60))
    out["season"] = heating.map({True: "heating", False: "cooling"})
    if by_power:
        kwh = {k: energy[k].reindex(common) for k in frames}
        out["runtime_heat_min"] = sum(kwh.values())             # kWh on heating days; the fit only needs a y
        out["runtime_cool_min"] = sum(kwh.values())             # and the same kWh on cooling days
        used = {k: v.where(heating) for k, v in kwh.items()}
    grand = sum(float(v.sum()) for v in used.values())
    if not grand:   # no heating in the window: share out the cooling instead
        used = {k: energy[k].reindex(common).where(~heating) if by_power else column(k, "runtime_cool_min") * w
                for k, w in weight.items()}
        grand = sum(float(v.sum()) for v in used.values())
    shares = {k: float(v.sum()) / grand for k, v in used.items()} if grand else {}
    cooled = any(column(k, "runtime_cool_min").sum() > 0 for k in frames)
    out = house_temp.apply(main, out, tz, base=out, system=None)
    if hidden:   # no cooling to show means nothing at all to show
        return _refusal(hidden) | ({"basis": "power" if by_power else "capacity", "cooled": True, "cool_why": None,
                                    "cool": changepoint.fit_cooling(out)} if cooled else {})
    return {"basis": "power" if by_power else "capacity", "equal_weights": equal and not by_power, "days": out,
            "shares": shares, "heat": changepoint.fit_heating(out), "cool": changepoint.fit_cooling(out),
            "cooled": bool(cooled), "why": None, "cool_why": None}
