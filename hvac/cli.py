"""Command line entry: `python -m hvac <command>`. Commands register themselves."""
from __future__ import annotations

import argparse
from collections.abc import Callable

from hvac import config, db

_COMMANDS: dict[str, tuple[str, Callable[[argparse.ArgumentParser], None], Callable[[argparse.Namespace], int | None]]] = {}


def register(
    name: str,
    help: str,
    add_args_fn: Callable[[argparse.ArgumentParser], None] | None,
    run_fn: Callable[[argparse.Namespace], int | None],
) -> None:
    _COMMANDS[name] = (help, add_args_fn or (lambda p: None), run_fn)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hvac", description="HVAC Insight")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_, add_args, run) in _COMMANDS.items():
        p = sub.add_parser(name, help=help_)
        add_args(p)
        p.set_defaults(_run=run)
    return parser


LOCKED_MESSAGE = (
    "HVAC Insight is running on this data folder; stop it first "
    '(run `python -m hvac stop` or `schtasks /End /TN "HVAC Insight"`), then run this command again.'
)


def exclusive(run_fn: Callable[[argparse.Namespace], int | None]) -> Callable[[argparse.Namespace], int | None]:
    """Wrap a command that writes to the database or talks to the cloud: it takes the same single-instance lock
    as `run`, and refuses (exit code 1) while `run` holds it. Two collectors would store every event twice, and a
    replay or rebuild next to a live app would show half-built data."""

    def wrapper(args: argparse.Namespace) -> int | None:
        from hvac.runner import acquire_instance_lock, release_instance_lock

        lock = acquire_instance_lock(config.data_dir())
        if lock is None:
            print(LOCKED_MESSAGE)
            return 1
        try:
            return run_fn(args)
        finally:
            release_instance_lock(lock)

    wrapper.__name__ = getattr(run_fn, "__name__", "command")
    return wrapper


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args._run(args) or 0


def _init_db(args: argparse.Namespace) -> int:
    conn = db.connect()
    path = conn.execute("PRAGMA database_list").fetchone()["file"]
    conn.close()
    print(f"database ready: {path}")
    return 0


def _settings_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("action", nargs="?", choices=["set"], help="'set KEY VALUE' to change a setting")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")


def _settings(args: argparse.Namespace) -> int:
    conn = db.connect()
    try:
        if args.action == "set":
            if args.key not in config.DEFAULTS:
                print(f"unknown setting: {args.key}")
                return 2
            if args.value is None:
                print("usage: settings set KEY VALUE")
                return 2
            from fastapi import HTTPException

            from hvac.web.api_core import validate_setting  # the same checks as the Settings page

            try:
                value = validate_setting(args.key, args.value)
            except HTTPException as exc:
                print(f"{args.key}: {exc.detail}")
                return 2
            config.set_setting(conn, args.key, value)
            print(f"{args.key} = {value}")
        else:
            for key in config.DEFAULTS:
                print(f"{key} = {config.get_setting(conn, key)}")
    finally:
        conn.close()
    return 0


register("init-db", "create or upgrade the database", None, _init_db)
register("settings", "list settings, or `settings set KEY VALUE`", _settings_args, _settings)


def _login(args: argparse.Namespace) -> int:
    import asyncio
    from datetime import datetime, timezone
    import getpass
    from zoneinfo import ZoneInfo

    import aiohttp

    from hvac.cloud.client import CieloClient, CloudError
    from hvac.runner import build_connector

    email = input("SmartHVAC / MRCOOL account email: ").strip()
    print("Nothing will appear on screen while you type; press Enter when done.")
    password = getpass.getpass("Password: ")

    tz_offset = "-05:00"
    conn = db.connect()
    try:
        tz_name = config.get_setting(conn, "tz") or "America/New_York"
        try:
            zone = ZoneInfo(tz_name)
        except Exception:
            zone = ZoneInfo("America/New_York")
        off = datetime.now(timezone.utc).astimezone(zone).strftime("%z")
        if len(off) == 5:
            tz_offset = f"{off[:3]}:{off[3:]}"
    finally:
        conn.close()

    async def go() -> None:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30), connector=build_connector()
        ) as http:
            await CieloClient(http, config.data_dir() / "session.json").login(email, password, tz=tz_offset)

    try:
        asyncio.run(go())
    except CloudError as exc:
        print(f"Sign-in failed: {exc}")
        return 1
    print("Signed in. The password was not saved.")
    return 0


register("login", "sign in to the thermostat cloud (read-only)", None, _login)


def _password_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--off", action="store_true", help="remove the password")


def _password(args: argparse.Namespace) -> int:
    import getpass
    import warnings

    from hvac.web import auth

    if args.off:
        print("Password removed; the dashboard no longer asks for one." if auth.remove_password()
              else "No password is set.")
        return 0
    print("Nothing will appear on screen while you type; press Enter when done.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)   # never fall back to showing what is typed
            first = getpass.getpass("New dashboard password: ")
            second = getpass.getpass("The same again: ")
    except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
        print("\nNothing changed: the password could not be typed here without showing it, or typing was cancelled.")
        return 1
    if first != second:
        print("Nothing changed: the two did not match.")
        return 1
    if not auth.MIN_LENGTH <= len(first) <= auth.MAX_LENGTH:
        print(f"Nothing changed: use {auth.MIN_LENGTH} to {auth.MAX_LENGTH} characters.")
        return 1
    auth.set_password(first)
    print("Password set. The dashboard asks for it from now on, and anyone signed in is signed out.")
    return 0


register("password", "set a password for the dashboard (typed at a hidden prompt); --off removes it",
         _password_args, _password)


def _collect(args: argparse.Namespace) -> int:
    import asyncio
    import logging

    import aiohttp

    from hvac.sources import factory

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    async def go() -> None:
        from hvac.runner import build_connector

        conn = db.connect()
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30), connector=build_connector()
            ) as http:
                await factory.build_thermostat(conn, http).run(asyncio.Event())
        finally:
            conn.close()

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        print("stopped")
    return 0


def _import_raw_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("path", help="spike .jsonl recording")


def _import_raw(args: argparse.Namespace) -> int:
    from pathlib import Path

    from hvac.collector import import_raw

    conn = db.connect()
    try:
        print(f"imported {import_raw(conn, Path(args.path))} events")
    finally:
        conn.close()
    return 0


def _replay(args: argparse.Namespace) -> int:
    from hvac.collector import replay

    conn = db.connect()
    try:
        for one in _each_heat_pump(conn):
            print(f"replayed {replay(one)} events")
    finally:
        conn.close()
    return 0


def _each_heat_pump(conn):
    """The main database, then each further heat pump's own (printing its name), closed after use."""
    from hvac import systems

    yield conn
    for s in systems.all_systems(conn)[1:]:
        print(f"{s['name']}:")
        other = systems.open_system(conn, s["id"])
        try:
            yield other
        finally:
            other.close()


def _import_csv_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("path", nargs="?", help="CSV file: a thermostat export or an ecobee monthly report")
    p.add_argument("--preset", choices=["auto", "generic", "ecobee"], default="auto")
    p.add_argument("--map", action="append", default=[], metavar="FIELD=COLUMN",
                   help="name a column, e.g. --map indoor_temp=Temperature (repeat for more)")
    p.add_argument("--celsius", action="store_true", help="the generic file's temperatures are in °C")
    p.add_argument("--date-order", choices=["auto", "dmy", "mdy"], default="auto",
                   help="how dates such as 05/01/2026 are read (auto: worked out from the whole file)")
    p.add_argument("--replace", action="store_true",
                   help="first remove readings imported earlier within this file's time range")
    p.add_argument("--remove-imported", action="store_true",
                   help="remove every imported reading (live readings stay); no file is read")


def _import_csv(args: argparse.Namespace) -> int:
    from datetime import datetime

    from hvac.sources import csv_import

    mapping = {}
    for item in args.map:
        field, sep, column = item.partition("=")
        if not sep or not field.strip() or not column.strip():
            print(f"--map takes FIELD=COLUMN, not {item!r}")
            return 2
        mapping[field.strip()] = column.strip()
    if bool(args.path) == args.remove_imported:
        print("give a CSV file, or --remove-imported alone")
        return 2
    conn = db.connect()
    try:
        if args.remove_imported:
            print(csv_import.remove_imported(conn)["message"])
            return 0
        r = csv_import.import_file(conn, args.path, preset=args.preset, mapping=mapping, celsius=args.celsius,
                                   date_order=args.date_order, replace=args.replace)
        print(f"({r['preset']}) {csv_import.describe(r)}")
        if r["changed_from"] is not None:
            csv_import.refresh_after_import(conn, r["changed_from"])
        if r["added"]:
            first, last = (datetime.fromtimestamp(r[k]).date().isoformat() for k in ("first_ts", "last_ts"))
            print(f"For outdoor weather over the imported days run: python -m hvac weather backfill {first} {last}")
            print("The analyses take the new days in at the next nightly run (or run: python -m hvac analyze).")
    except OSError as exc:
        print(f"could not read {args.path}: {exc.strerror or exc}")
        return 1
    except csv_import.CsvError as exc:
        print(f"nothing imported: {exc}")
        return 1
    finally:
        conn.close()
    return 0


register("import-csv", "import past thermostat readings from a CSV file", _import_csv_args, exclusive(_import_csv))
register("collect", "record the thermostat continuously (read-only)", None, exclusive(_collect))
register("import-raw", "import a spike recording (.jsonl)", _import_raw_args, exclusive(_import_raw))
register("replay", "rebuild samples and config changes from raw events", None, exclusive(_replay))


def _weather_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("action", choices=["fetch", "backfill", "normals", "recompute-sun", "station"],
                   help="fetch: last 3 days + forecast; backfill: archive START END; normals: 1991-2020 typical year; "
                        "recompute-sun: rewrite the stored sun and wall columns for the current house settings; "
                        "station: discover nearest NWS airport station and backfill historical METAR observations")
    p.add_argument("start", nargs="?", help="start date (YYYY-MM-DD)")
    p.add_argument("end", nargs="?", help="end date (YYYY-MM-DD)")


def _weather(args: argparse.Namespace) -> int:
    import asyncio
    from datetime import date

    import aiohttp

    from hvac.weather.fetcher import WeatherJobs
    from hvac.weather.typical_year import refresh_normals

    if args.action == "recompute-sun":
        from hvac.house.house import after_geometry_change

        conn = db.connect()
        try:
            result = after_geometry_change(conn)
        finally:
            conn.close()
        print(f"recomputed the sun and wall columns of {result['sun_rows']} weather rows and rebuilt {result['days']} days; "
              f"{', '.join(result['refit'])} will be refitted at the next nightly run")
        return 0
    if args.action == "backfill":
        try:
            start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
        except (TypeError, ValueError):
            print("usage: weather backfill START END   (dates as YYYY-MM-DD)")
            return 2
        if start > end:
            print("START must not be after END")
            return 2

    async def go(conn) -> None:
        from hvac.runner import build_connector

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=60), connector=build_connector()
        ) as http:
            jobs = WeatherJobs(conn, http)
            if args.action == "fetch":
                print(f"stored: {await jobs.refresh_recent()}")
            elif args.action == "normals":
                result = await refresh_normals(conn, http)
                print(
                    f"typical year stored; normals {result['years'][0]}-{result['years'][1]}: "
                    f"HDD65 {result['hdd65_annual']:.0f}, CDD65 {result['cdd65_annual']:.0f}, "
                    f"99% design temperature {result['design_temp_99']:.1f} F"
                )
            elif args.action == "station":
                from datetime import datetime, timezone
                from zoneinfo import ZoneInfo

                try:
                    tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
                except Exception:
                    tz = ZoneInfo("America/New_York")
                today = datetime.now(timezone.utc).astimezone(tz).date()
                if args.start:
                    s_start = date.fromisoformat(args.start)
                    s_end = date.fromisoformat(args.end) if args.end else today
                    if s_start > s_end:
                        raise ValueError("START must not be after END")
                else:
                    first = conn.execute("SELECT MIN(ts) FROM sample").fetchone()[0]
                    s_end = today
                    s_start = datetime.fromtimestamp(first, tz).date() if first is not None else s_end
                hist_counts = await jobs.backfill_station(s_start, s_end)
                rec_counts = await jobs.refresh_station()
                sid = config.get_setting(conn, "nws_station")
                sname = config.get_setting(conn, "nws_station_name")
                if not sid or sid.lower() == "off":
                    print("no NWS station available for this location")
                else:
                    print(f"station {sid} ({sname}): history {s_start}..{s_end} stored {hist_counts}, recent stored {rec_counts}")
            else:
                print(f"stored {await jobs.refresh_archive(start, end)} archive rows")

    conn = db.connect()
    try:
        asyncio.run(go(conn))
    except (LookupError, ValueError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
        print(f"weather {args.action} failed: {exc}")
        return 1
    finally:
        conn.close()
    return 0


register("weather", "weather: `fetch`, `backfill START END`, `normals`, `recompute-sun`, or `station [START END]`", _weather_args, _weather)


def _house_args(p: argparse.ArgumentParser) -> None:
    from hvac.house.cli import add_args

    add_args(p)


def _house(args: argparse.Namespace) -> int:
    from hvac.house.cli import run

    return run(args)


register("house", 'the house: `locate "ADDRESS"`, `pick WAY`, `front DEGREES`, `horizon [--clear]`, `show`', _house_args, _house)


def _run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-web", action="store_true", help="collector and jobs only, no dashboard")
    p.add_argument("--watchdog", action="store_true",
                   help="exit 0 cleanly if another instance already holds hvac.lock (used by Task Scheduler)")
    p.add_argument("--data-dir", default=None, help="override HVAC_DATA data folder for this run")


def _run(args: argparse.Namespace) -> int:
    import os

    from hvac.runner import run_main

    if args.data_dir:
        os.environ["HVAC_DATA"] = args.data_dir
    return run_main(with_web=not args.no_web, watchdog=args.watchdog)


def _stop(args: argparse.Namespace) -> int:
    from hvac.runner import request_stop

    state = request_stop(config.data_dir(), timeout_s=15.0)
    if state == "not_running":
        print("HVAC Insight is not running.")
        return 0
    if state == "stopped":
        print("HVAC Insight stopped cleanly.")
        return 0
    print('HVAC Insight did not stop within 15 seconds (you can also run: schtasks /End /TN "HVAC Insight").')
    return 1


register("run", "run everything: collector, weather, jobs, dashboard", _run_args, _run)
register("stop", "gracefully stop a running HVAC Insight instance on this data folder", None, _stop)


def _install_startup_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--remove", action="store_true", help="remove the startup task instead")
    p.add_argument("--at-boot", action="store_true",
                   help="also start at Windows boot before sign-in (requires an Administrator prompt)")


def _install_startup(args: argparse.Namespace) -> int:
    from hvac import autostart

    try:
        if args.remove:
            print(autostart.remove())
        elif args.at_boot:
            print(autostart.install(at_boot=True))
        else:
            print(autostart.install())
    except autostart.AutostartError as exc:
        print(exc)
        return 1
    return 0


register("install-startup", "start HVAC Insight at sign-in (Windows); --remove undoes it", _install_startup_args, _install_startup)


def _analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rebuild", action="store_true", help="rebuild every cycle and day from the first sample first")


def _print_results(results: dict) -> None:
    for kind, r in results.items():
        if r.ok:
            print(f"{kind}: grade {r.grade} from {r.n} days")
        else:
            print(f"{kind}: not enough data yet: {r.refusal}")


def _analyze(args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    from hvac.analysis import engine

    conn = db.connect()
    try:
        for one in _each_heat_pump(conn):
            _print_results(engine.run_nightly(one, datetime.now(timezone.utc), rebuild=args.rebuild))
    finally:
        conn.close()
    return 0


def _rebuild(args: argparse.Namespace) -> int:
    """Replay the raw events into samples, then rebuild everything derived and re-run the analyses."""
    from datetime import datetime, timezone

    from hvac.analysis import engine
    from hvac.collector import replay

    conn = db.connect()
    try:
        for one in _each_heat_pump(conn):
            print(f"replayed {replay(one)} events")
            _print_results(engine.run_nightly(one, datetime.now(timezone.utc), rebuild=True))
    finally:
        conn.close()
    return 0


register("analyze", "run the analyses now; --rebuild first rebuilds cycles and days from the first sample", _analyze_args, exclusive(_analyze))
register("rebuild", "replay raw events, then rebuild every derived table and re-run the analyses", None, exclusive(_rebuild))


def _specs_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("action", choices=["lookup", "apply", "show"],
                   help="lookup: list ENERGY STAR's certified pairings for MODEL; apply: store one; show: what is stored")
    p.add_argument("model", nargs="?", help="model number from the outdoor (or indoor) unit's label")
    p.add_argument("--indoor", help="apply: the indoor unit's model number (needed when there are several pairings)")
    p.add_argument("--ahri", help="apply: the AHRI certificate number (needed when one indoor unit has several)")


def _fmt_pairing(row: dict) -> str:
    n = lambda v, f="{:,.0f}": "–" if v is None else f.format(v)  # noqa: E731
    refs = ", ".join(row["ahri_refs"]) or "none"
    return (f"indoor {row['indoor_model'] or '(none)'}  AHRI {refs}\n"
            f"    heat {n(row['btuh_47'])} / {n(row['btuh_17'])} / {n(row['btuh_5'])} BTU/h at 47 / 17 / 5 F, "
            f"cooling {n(row['cooling_btuh'])} BTU/h, SEER2 {n(row['seer2'], '{:g}')}, EER2 {n(row['eer2'], '{:g}')}, "
            f"HSPF2 {n(row['hspf2'], '{:g}')}, COP at 5 F {n(row['cop_5f'], '{:g}')}")


def _specs(args: argparse.Namespace) -> int:
    import asyncio

    from hvac import equipment_specs as specs

    if args.action == "show":
        conn = db.connect()
        try:
            cur = specs.current(conn)
            print(specs.answer(cur) or "No heat-pump ratings stored yet.")
            print(f"source: {cur['specs_source'] or ('entered in Settings' if cur['source'] == 'entered' else 'none')}")
            for row in specs.table(cur):
                if row["value"] is not None:
                    print(f"{row['key']} = {row['value']:g}" if isinstance(row["value"], float) else f"{row['key']} = {row['value']}")
        finally:
            conn.close()
        return 0
    try:
        model = specs.clean_model(args.model)
    except ValueError as exc:
        print(f"model: {exc}")
        return 2
    try:
        rows = asyncio.run(specs.lookup(model))
    except specs.SpecsError as exc:
        print(f"lookup failed: {exc}")
        return 1
    if not rows:
        print(f"No ENERGY STAR record matches {model}. Check the model number on the outdoor unit's label.")
        return 1
    if args.action == "lookup":
        print(f"{rows[0]['brand']} {rows[0]['series']}: {len(rows)} certified pairings for {model}")
        for row in rows:
            print(_fmt_pairing(row))
        print(f"Store one with: python -m hvac specs apply {model} --indoor INDOOR [--ahri NUMBER]")
        return 0
    hits = specs.matches(rows, args.indoor, args.ahri)
    if len(hits) != 1:
        if not hits:
            print(f"No certified pairing of {model} matches indoor {args.indoor or '(any)'}" + (f" and AHRI {args.ahri}" if args.ahri else "") + ".")
        else:
            print(f"{len(hits)} pairings match; choose one with --indoor and --ahri:")
            for row in hits:
                print(_fmt_pairing(row))
        return 1
    conn = db.connect()
    try:
        stored = specs.apply(conn, hits[0])
    finally:
        conn.close()
    for key, value in stored.items():
        if not key.startswith("_"):
            print(f"{key} = {value}")
    if stored["_kept"]:
        print(f"not in the record, left as they were: {', '.join(stored['_kept'])}")
    if stored["_recompute"]:
        print("The rated capacities changed: the thermal model's past windows are recomputed on the next nightly run.")
    return 0


def _backup_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", nargs="?", help="the zip to write (default: hvac-backup-DATE-TIME.zip in this folder)")
    p.add_argument("--full", action="store_true",
                   help="keep device MACs, alert topics and local network URLs in the backup (for local recovery)")


def _backup(args: argparse.Namespace) -> int:
    from pathlib import Path

    from hvac import backup

    out = Path(args.file or backup.default_name())
    try:
        made = backup.write_backup(config.data_dir(), out, full=args.full)
    except backup.BackupError as exc:
        print(f"backup failed: {exc}")
        return 1
    print(f"backup written: {out.resolve()} ({made['databases']} database(s), {made['attachments']} attachment(s))")
    if args.full:
        print("Full local backup: device MACs, topics and local URLs were kept (sign-in files are still excluded).")
    else:
        print("Sign-ins, tokens, passwords and the phone alert topic are not in it.")
    return 0


def _restore_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="a zip made by `backup`")
    p.add_argument("--replace", action="store_true",
                   help="restore over recorded data (which is kept in a before-restore-... folder)")


def _restore(args: argparse.Namespace) -> int:
    from hvac import backup

    try:
        done = backup.restore(args.file, config.data_dir(), replace=args.replace)
    except backup.BackupError as exc:
        print(f"nothing restored: {exc}")
        return 1
    print(f"restored {done['databases']} database(s) and {done['attachments']} attachment(s) into {config.data_dir()}")
    if done["moved_to"] is not None:
        print(f"the previous data is in {done['moved_to']}")
    print("Sign-ins are not part of a backup: sign in again if needed, and set the ntfy topic for phone alerts.")
    return 0


register("backup", "write a zip of all recorded data, without sign-ins (the app may be running)", _backup_args, _backup)
register("restore", "restore a backup zip (stop the app first)", _restore_args, exclusive(_restore))


def _demo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--port", type=int, default=8766)


def _demo(args: argparse.Namespace) -> int:
    from hvac import demo

    return demo.run(args.port)


register("demo", "show the dashboard on made-up example data (nothing is recorded or contacted)", _demo_args, _demo)


register("specs", "the heat pump's certified ratings: `specs lookup MODEL`, `specs apply MODEL --indoor INDOOR`, `specs show`",
         _specs_args, _specs)
