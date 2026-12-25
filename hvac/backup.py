"""One-step backup and restore of the data folder.

A backup is a zip of every heat pump's database (copied with SQLite's online backup API, so the app may keep running)
and the attachments. It is meant to be safe to hand to someone else, so only those files are taken (never the sign-in
files, the Home Assistant token, the dashboard password's web_auth.json or the logs), and each copied database is cleaned of passwords, tokens, the thermostat's
PIN codes, the Wi-Fi name, the street address the thermostat cloud reports and the phone-alert topic. The originals are
only read.

Restore checks every entry's name and size before it writes anything, and keeps the data it replaces.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

APP, FORMAT = "hvac-insight", 1
MAX_DB_BYTES = 8 * 1024**3
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024      # what the house log accepts
MAX_TOTAL_BYTES = 20 * 1024**3
MAX_ENTRIES = 100_000
_CHUNK = 1024 * 1024

_DB_NAME = re.compile(r"hvac\.sqlite3|system-[1-9]\d{0,3}\.sqlite3")
_ATTACHMENT = re.compile(r"attachments/\d{1,12}/[A-Za-z0-9_-][A-Za-z0-9._-]{0,150}(?<!\.)")
_RESERVED = re.compile(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?")   # names Windows treats as devices

REMOVED = "removed"
_SECRET_SETTING = re.compile(r"(?i)token|secret|passw|api_?key|pin_?code|^ntfy_topic$|^heartbeat_url$")
_NETWORK_SETTING = re.compile(
    r"(?i)^(device_mac|mrcool_devices|ha_url|ha_climate_entity|ha_power_.*|shelly_host|dashboard_url|web_host|web_allowed_hosts)$"
)
# keys inside stored thermostat messages, compared in lower case without "_" or "-"
_SECRET_FIELD = re.compile(r"token|secret|passw|pincode|apikey|authorization|^(wifiname|ssid|address|apartment|ownername|sessionid|email|userid|phone|mobile|macaddress)$")
_MAY_HOLD_SECRETS = ("token", "secret", "passw", "pin", "api", "authorization", "wifi", "ssid", "address", "apartment",
                     "owner", "session", "email", "userid", "user_id", "phone", "mobile", "macaddress", "mac_address", "eyJ", "@")
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")
_EMAIL = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")   # the cloud account's name
_URL_SIGN_IN = re.compile(r"(?i)\b(https?://)[^/\s\"@]+@")


class BackupError(Exception):
    """A plain reason why the backup or restore was not done."""


def default_name(now: datetime | None = None) -> str:
    return f"hvac-backup-{(now or datetime.now()):%Y-%m-%d-%H%M%S}.zip"


def _databases(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.sqlite3") if _DB_NAME.fullmatch(p.name) and p.is_file())


def _attachments(folder: Path) -> list[tuple[str, Path]]:
    root = folder / "attachments"
    out = []
    for path in sorted(root.glob("*/*")):
        name = path.relative_to(folder).as_posix()
        if _ATTACHMENT.fullmatch(name) and path.is_file() and not path.is_symlink() and root.resolve() in path.resolve().parents:
            out.append((name, path))
    return out


# ---- leaving secrets out ------------------------------------------------------------------------------------------------
def _known_secrets(folder: Path) -> set[str]:
    """The values in the sign-in files, so that a copy of one anywhere in a database is found too."""
    found: set[str] = set()
    with contextlib.suppress(OSError, ValueError, AttributeError):
        session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        found.update(str(v) for k, v in session.items()
                     if k in ("access_token", "refresh_token", "session_id") or (k == "user_id" and "@" in str(v)))
    with contextlib.suppress(OSError, ValueError):   # the dashboard password's hash and session secret
        values = [json.loads((folder / "web_auth.json").read_text(encoding="utf-8"))]
        while values:
            value = values.pop()
            if isinstance(value, dict):
                values.extend(value.values())
            elif isinstance(value, list):
                values.extend(value)
            elif isinstance(value, str) and len(value) >= 16:   # not short labels such as a scheme name
                found.add(value)
    with contextlib.suppress(OSError, ValueError):
        found.add((folder / "ha_token").read_text(encoding="utf-8-sig").split("\n")[0].strip())
    return found


def _clean(value):
    """``value`` (decoded JSON) without secret fields."""
    if isinstance(value, dict):
        return {k: REMOVED if _SECRET_FIELD.search(k.lower().replace("_", "").replace("-", "")) and v not in (None, "")
                else _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, str):
        return _EMAIL.sub(REMOVED, _URL_SIGN_IN.sub(r"\1", _JWT.sub(REMOVED, value)))
    return value


def redact_json_text(text: str) -> str:
    """Return ``text`` with secret JSON fields, JWTs, URL credentials and emails removed."""
    if not text:
        return text
    try:
        payload = json.loads(text)
    except ValueError:
        return _clean(text)
    cleaned = _clean(payload)
    return text if cleaned == payload else json.dumps(cleaned)


def _tables(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]


def _replace_secret_in_json(value, secret: str):
    if isinstance(value, dict):
        return {k: _replace_secret_in_json(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_secret_in_json(v, secret) for v in value]
    if isinstance(value, str):
        return value.replace(secret, REMOVED)
    return value


def _scrub_secret_in_text(text: str, secret: str) -> str:
    """Replace ``secret`` inside ``text`` without ever corrupting JSON syntax or schema keys."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return text.replace(secret, REMOVED)
    if isinstance(parsed, (dict, list, str)):
        cleaned = _replace_secret_in_json(parsed, secret)
        return text if cleaned == parsed else json.dumps(cleaned)
    return text


def _scrub(conn: sqlite3.Connection, known: set[str]) -> None:
    """Remove secrets from a copy of a database, then rewrite the file so that no old page still holds them."""
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA secure_delete=ON")
    tables = _tables(conn)
    topics: set[str] = set()
    with conn:
        if "setting" in tables:
            for key, value in conn.execute("SELECT key, value FROM setting").fetchall():
                if _SECRET_SETTING.search(key) or _NETWORK_SETTING.search(key):
                    if key in ("ntfy_topic", "heartbeat_url") and value:
                        topics.add(value)
                    conn.execute("DELETE FROM setting WHERE key = ?", (key,))
                elif key == "last_config_json" and isinstance(value, str) and value:
                    cleaned = redact_json_text(value)
                    if cleaned != value:
                        conn.execute("UPDATE setting SET value = ? WHERE key = ?", (cleaned, key))
                elif isinstance(value, str) and _URL_SIGN_IN.search(value):
                    conn.execute("UPDATE setting SET value = ? WHERE key = ?", (_URL_SIGN_IN.sub(r"\1", value), key))
        if "heat_system" in tables:
            conn.execute(
                "UPDATE heat_system SET device_mac = CASE WHEN device_mac <> '' THEN ? ELSE '' END, "
                "entities = '', power_entity = ''",
                (REMOVED,),
            )
        if "room_sensor" in tables:
            conn.execute("UPDATE room_sensor SET entity = '', humidity_entity = ''")
        # both tables of stored thermostat messages
        for table in (t for t in ("raw_event", "unrecognized_message") if t in tables):
            where = " OR ".join(["payload_json LIKE ?"] * len(_MAY_HOLD_SECRETS))
            last = 0
            while rows := conn.execute(f"SELECT rowid, payload_json FROM {table} WHERE rowid > ? AND ({where}) "
                                       "ORDER BY rowid LIMIT 1000",
                                       (last, *(f"%{word}%" for word in _MAY_HOLD_SECRETS))).fetchall():
                last = rows[-1][0]
                changed = []
                for row_id, text in rows:
                    try:
                        payload = json.loads(text)
                    except ValueError:
                        payload = text
                    cleaned = _clean(payload)
                    if cleaned != payload:
                        changed.append((json.dumps(cleaned), row_id))
                conn.executemany(f"UPDATE {table} SET payload_json = ? WHERE rowid = ?", changed)
        if "config_change" in tables:
            cols = [r[1] for r in conn.execute('PRAGMA table_info("config_change")') if r[2].upper() == "TEXT"]
            for col in cols:
                for row_id, text in conn.execute(f'SELECT rowid, "{col}" FROM config_change WHERE "{col}" IS NOT NULL').fetchall():
                    cleaned = redact_json_text(text)
                    if cleaned != text:
                        conn.execute(f'UPDATE config_change SET "{col}" = ? WHERE rowid = ?', (cleaned, row_id))
        scrub_values = {s for s in known if len(s) >= 6} | {t for t in topics if len(t) >= 8}
        for secret in scrub_values:
            escaped_secret = json.dumps(secret)[1:-1]
            for table in tables:
                for column in [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")') if r[2].upper() == "TEXT"]:
                    rows = conn.execute(
                        f'SELECT rowid, "{column}" FROM "{table}" '
                        f'WHERE instr("{column}", ?) > 0 OR instr("{column}", ?) > 0',
                        (secret, escaped_secret),
                    ).fetchall()
                    if not rows:
                        continue
                    updates = []
                    for row_id, cell in rows:
                        if isinstance(cell, str):
                            cleaned = _scrub_secret_in_text(cell, secret)
                            if cleaned != cell:
                                updates.append((cleaned, row_id))
                    if updates:
                        try:
                            conn.executemany(f'UPDATE "{table}" SET "{column}" = ? WHERE rowid = ?', updates)
                        except sqlite3.IntegrityError:
                            for val, rid in updates:
                                with contextlib.suppress(sqlite3.IntegrityError):
                                    conn.execute(f'UPDATE "{table}" SET "{column}" = ? WHERE rowid = ?', (val, rid))
    conn.execute("VACUUM")


def _copy_database(source: Path, target: Path, known: set[str], full: bool = False) -> None:
    with contextlib.closing(sqlite3.connect(source, timeout=30)) as src, contextlib.closing(sqlite3.connect(target)) as copy:
        src.backup(copy, pages=500, sleep=0.05)
        if full:
            copy.execute("PRAGMA journal_mode=DELETE")
        else:
            _scrub(copy, known)


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


# ---- backup -------------------------------------------------------------------------------------------------------------
def write_backup(folder: Path, out: Path, full: bool = False) -> dict:
    """Write a backup of the data folder ``folder`` to the new file ``out``.

    By default ``full=False`` scrubs secrets, tokens, topics, URLs and device MACs so the zip is share-safe.
    With ``full=True``, ``_scrub()`` is skipped so local disaster-recovery backups retain full MACs, topics and URLs.
    """
    folder, out = Path(folder), Path(out)
    if out.exists():
        raise BackupError(f"{out} already exists; choose another name")
    databases = _databases(folder)
    if not databases:
        raise BackupError(f"there is nothing to back up yet in {folder}")
    attachments = _attachments(folder)
    known = set() if full else _known_secrets(folder)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    try:
        # the copies are cleaned inside the data folder, never in a shared temporary folder
        with tempfile.TemporaryDirectory(prefix=".backup-", dir=folder, ignore_cleanup_errors=True) as staging:
            checksums: dict[str, str] = {}
            with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for database in databases:
                    copy = Path(staging) / database.name
                    _copy_database(database, copy, known, full=full)
                    checksums[database.name] = _hash_file(copy)
                    z.write(copy, database.name)
                    copy.unlink()
                for name, path in attachments:
                    checksums[name] = _hash_file(path)
                    z.write(path, name)
                manifest = {
                    "app": APP,
                    "format": FORMAT,
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "sha256": checksums,
                }
                if full:
                    manifest["full"] = True
                z.writestr("manifest.json", json.dumps(manifest))
        with contextlib.suppress(OSError):
            import os

            os.chmod(part, 0o600)
        part.replace(out)
    except (OSError, sqlite3.Error, zipfile.LargeZipFile) as exc:
        raise BackupError(f"the backup could not be written: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    return {"databases": len(databases), "attachments": len(attachments), "size": out.stat().st_size, "full": bool(full)}


AUTO_BACKUP_KEEP = 4
AUTO_BACKUP_EVERY_DAYS = 7
_AUTO_BACKUP_RE = re.compile(r"^auto-(\d{4}-\d{2}-\d{2})\.zip$")


def maybe_auto_backup(folder: Path, now: datetime | None = None) -> Path | None:
    """Write a weekly local full backup to ``<folder>/backups/auto-YYYY-MM-DD.zip`` and keep the newest 4."""
    folder = Path(folder)
    if not _databases(folder):
        return None
    today = (now or datetime.now(timezone.utc)).date()
    backups_dir = folder / "backups"
    existing: list[tuple[str, Path]] = []
    if backups_dir.is_dir():
        for p in sorted(backups_dir.glob("auto-*.zip")):
            m = _AUTO_BACKUP_RE.match(p.name)
            if m and p.is_file():
                existing.append((m.group(1), p))
    if existing:
        try:
            newest_date = datetime.strptime(existing[-1][0], "%Y-%m-%d").date()
            if (today - newest_date).days < AUTO_BACKUP_EVERY_DAYS:
                return None
        except ValueError:
            pass
    backups_dir.mkdir(parents=True, exist_ok=True)
    target = backups_dir / f"auto-{today.isoformat()}.zip"
    if target.exists():
        return None
    write_backup(folder, target, full=True)
    all_auto = sorted(p for p in backups_dir.glob("auto-*.zip") if _AUTO_BACKUP_RE.match(p.name) and p.is_file())
    for old in all_auto[:-AUTO_BACKUP_KEEP]:
        with contextlib.suppress(OSError):
            old.unlink(missing_ok=True)
    return target


# ---- restore ------------------------------------------------------------------------------------------------------------
def _read_manifest(z: zipfile.ZipFile) -> dict:
    with z.open("manifest.json") as mf:
        raw_manifest = mf.read(512 * 1024 + 1)
    if len(raw_manifest) > 512 * 1024:
        raise BackupError("manifest.json is too large to be restored")
    manifest = json.loads(raw_manifest)
    if not isinstance(manifest, dict) or manifest.get("app") != APP or manifest.get("format") != FORMAT:
        raise BackupError("this backup is not from HVAC Insight, or is from a newer version")
    return manifest


def _checked_entries(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """The files to restore, after every name and size has been checked."""
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        raise BackupError("the file has too many entries to be a backup")
    names = [i.orig_filename for i in infos]
    if "manifest.json" not in names:
        raise BackupError("this is not an HVAC Insight backup")
    if len({n.lower() for n in names}) != len(names):
        raise BackupError("the backup lists the same file twice")
    total, wanted = 0, []
    for info in infos:
        name = info.orig_filename
        if name == "manifest.json":
            limit = 512 * 1024
        elif _DB_NAME.fullmatch(name):
            limit = MAX_DB_BYTES
        elif _ATTACHMENT.fullmatch(name) and not any(_RESERVED.fullmatch(p) for p in name.split("/")):
            limit = MAX_ATTACHMENT_BYTES
        else:
            raise BackupError(f"the backup holds a file that does not belong in one: {name[:100]!r}")
        total += info.file_size
        if info.file_size > limit or total > MAX_TOTAL_BYTES:
            raise BackupError(f"{name} is too large to be restored")
        if name != "manifest.json":
            wanted.append(info)
    _read_manifest(z)
    if not any(_DB_NAME.fullmatch(i.orig_filename) for i in wanted):
        raise BackupError("the backup holds no database")
    return wanted


def _extract(z: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path, expected_sha256: str | None = None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    digest = hashlib.sha256()
    with z.open(info) as source, target.open("xb") as out:
        while chunk := source.read(_CHUNK):
            written += len(chunk)
            if written > info.file_size:
                raise BackupError(f"{info.orig_filename} is larger than it says")
            digest.update(chunk)
            out.write(chunk)
    actual = digest.hexdigest()
    if expected_sha256 is not None and actual.lower() != str(expected_sha256).lower():
        raise BackupError(f"{info.orig_filename} failed SHA-256 verification")
    return actual


def _check_database(path: Path, full_integrity: bool = False) -> None:
    pragma = "PRAGMA integrity_check" if full_integrity else "PRAGMA quick_check"
    try:
        with contextlib.closing(sqlite3.connect(path)) as conn:
            rows = conn.execute(pragma).fetchall()
            sound = rows == [("ok",)] and "setting" in _tables(conn)
    except sqlite3.Error:
        sound = False
    if not sound:
        raise BackupError(f"{path.name} in the backup is damaged or is not an HVAC Insight database")


def verify_zip(path: Path) -> bool:
    """Verify backup archive integrity: manifest, SHA-256 checksums (when present), and SQLite PRAGMA integrity_check."""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as z:
            wanted = _checked_entries(z)
            manifest = _read_manifest(z)
            sha_map = manifest.get("sha256")
            if sha_map is not None and not isinstance(sha_map, dict):
                return False
            with tempfile.TemporaryDirectory(prefix=".verify-", ignore_cleanup_errors=True) as staging:
                for info in wanted:
                    expected = None
                    if isinstance(sha_map, dict):
                        if info.orig_filename not in sha_map:
                            return False
                        expected = sha_map[info.orig_filename]
                    if _DB_NAME.fullmatch(info.orig_filename):
                        db_path = Path(staging) / info.orig_filename
                        _extract(z, info, db_path, expected_sha256=expected)
                        _check_database(db_path, full_integrity=True)
                    else:
                        digest = hashlib.sha256()
                        written = 0
                        with z.open(info) as source:
                            while chunk := source.read(_CHUNK):
                                written += len(chunk)
                                if written > info.file_size:
                                    return False
                                digest.update(chunk)
                        if expected is not None and digest.hexdigest().lower() != str(expected).lower():
                            return False
        return True
    except (BackupError, zipfile.BadZipFile, ValueError, EOFError, NotImplementedError, RuntimeError, OSError, sqlite3.Error):
        return False


def _existing(folder: Path) -> list[Path]:
    """Recorded data a restore would replace, with SQLite's side files (a stale one would corrupt a restored database)."""
    found = [p for p in folder.iterdir()
             if _DB_NAME.fullmatch(re.sub(r"-(wal|shm|journal)$", "", p.name)) and p.is_file()]
    attachments = folder / "attachments"
    if attachments.is_dir() and any(attachments.iterdir()):
        found.append(attachments)
    return found


def _swap_in(folder: Path, staging: Path, existing: list[Path]) -> Path | None:
    """Move the old data aside and the restored files into place; put everything back if a step fails."""
    aside = None
    if existing:
        stamp, n = f"before-restore-{datetime.now():%Y-%m-%d-%H%M%S}", 1
        aside = folder / stamp
        while aside.exists():
            n += 1
            aside = folder / f"{stamp}-{n}"
        aside.mkdir()
    done: list[tuple[Path, Path]] = []
    try:
        for old in existing:
            old.rename(aside / old.name)
            done.append((old, aside / old.name))
        for new in list(staging.iterdir()):
            target = folder / new.name
            if target.is_dir() and not any(target.iterdir()):
                target.rmdir()
            new.rename(target)
            done.append((new, target))
    except OSError:
        for source, target in reversed(done):
            target.rename(source)
        raise
    return aside


def restore(path: Path, folder: Path, replace: bool = False) -> dict:
    """Restore the backup ``path`` into the data folder ``folder``. Data already there is refused unless ``replace``,
    and is then moved into a ``before-restore-...`` folder, not deleted. Sign-in files are left as they are."""
    path, folder = Path(path), Path(folder)
    try:
        with zipfile.ZipFile(path) as z:
            wanted = _checked_entries(z)
            manifest = _read_manifest(z)
            sha_map = manifest.get("sha256") if isinstance(manifest.get("sha256"), dict) else {}
            folder.mkdir(parents=True, exist_ok=True)
            existing = _existing(folder)
            if existing and not replace:
                raise BackupError(f"{folder} already holds recorded data. Add --replace to restore anyway "
                                  "(the present data is kept in a folder named before-restore-...).")
            if sum(i.file_size for i in wanted) > shutil.disk_usage(folder).free:
                raise BackupError("there is not enough free disk space for this backup")
            with tempfile.TemporaryDirectory(prefix=".restore-", dir=folder, ignore_cleanup_errors=True) as staging:
                for info in wanted:
                    expected = sha_map.get(info.orig_filename)
                    _extract(z, info, Path(staging) / info.orig_filename, expected_sha256=expected)
                databases = [Path(staging) / i.orig_filename for i in wanted if _DB_NAME.fullmatch(i.orig_filename)]
                for database in databases:
                    _check_database(database)
                aside = _swap_in(folder, Path(staging), existing)
    except (zipfile.BadZipFile, ValueError, EOFError, NotImplementedError, RuntimeError) as exc:
        raise BackupError(f"{path} could not be read as a backup ({exc})") from exc
    except OSError as exc:
        raise BackupError(f"the restore did not happen: {exc}") from exc
    return {"databases": len(databases), "attachments": len(wanted) - len(databases), "moved_to": aside}


def remove_stale(folder: Path, older_than_s: float = 24 * 3600) -> None:
    """Drop work folders left by a download that never finished."""
    for left in Path(folder).glob(".backup-*"):
        with contextlib.suppress(OSError):
            if time.time() - left.stat().st_mtime > older_than_s:
                shutil.rmtree(left, ignore_errors=True)
