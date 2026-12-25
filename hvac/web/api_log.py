"""House log (improvements, maintenance, notes), attachments and day tags.

Attachments live at ``<data>/attachments/<log_id>/<uuid4><ext>``: the name on disk is generated, the
extension comes from an allow-list (anything else is ``.bin``), and the client's file name and
content type are never trusted. Only plain images are shown inline (their type comes from the
extension); everything else downloads.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import threading
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath

import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from hvac import config
from hvac.analysis import engine
from hvac.web.app import MAX_UPLOAD_BYTES, db_session, get_tz, now_utc, register_router, time_range, valid_date

log = logging.getLogger(__name__)
router = APIRouter()

LOG_CATEGORIES = (
    "insulation", "air_sealing", "windows", "doors", "roof", "ducts", "equipment", "maintenance",
    "filter_change", "thermostat", "configuration", "note",
)
TAGS = ("guests", "away", "windows_open", "fireplace_or_heater", "power_outage", "cooking", "illness", "other")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".pdf", ".txt", ".csv", ".heic", ".docx", ".xlsx"}
_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp",
    ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8", ".csv": "text/csv; charset=utf-8",
    ".heic": "image/heic",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
_INLINE = {".jpg", ".jpeg", ".png", ".gif", ".webp"}   # browsers show these safely; svg/html are never inline
TITLE_MAX, DETAILS_MAX, NOTE_MAX = 200, 10_000, 500
_CHUNK = 1024 * 1024


def attachments_dir() -> Path:
    return config.data_dir() / "attachments"


# ---- log entries -------------------------------------------------------------------------------------
def _text(payload: dict, key: str, limit: int, *, required: bool = False) -> str | None:
    value = payload.get(key)
    if value is None:
        if required:
            raise HTTPException(422, f"{key} is required")
        return None
    if not isinstance(value, str):
        raise HTTPException(422, f"{key} must be text")
    value = value.strip()
    if required and not value:
        raise HTTPException(422, f"{key} must not be empty")
    if len(value) > limit:
        raise HTTPException(422, f"{key} is too long (at most {limit} characters)")
    return value


def _category(payload: dict) -> str | None:
    value = payload.get("category")
    if value is not None and value not in LOG_CATEGORIES:
        raise HTTPException(422, f"category must be one of: {', '.join(LOG_CATEGORIES)}")
    return value


def _entry(conn: sqlite3.Connection, entry_id: int) -> dict:
    row = conn.execute("SELECT id, date, category, title, details, auto FROM log_entry WHERE id = ?", (entry_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "no such log entry")
    return _with_attachments(conn, [row])[0]


def _with_attachments(conn: sqlite3.Connection, rows) -> list[dict]:
    if not rows:
        return []
    ids = [r["id"] for r in rows]
    files: dict[int, list[dict]] = {}
    marks = ",".join("?" * len(ids))
    for a in conn.execute(
        f"SELECT id, log_entry_id, filename, content_type, size, uploaded_at FROM attachment WHERE log_entry_id IN ({marks}) ORDER BY id", ids
    ):
        files.setdefault(a["log_entry_id"], []).append(
            {"id": a["id"], "filename": a["filename"], "content_type": a["content_type"], "size": a["size"],
             "uploaded_at": None if a["uploaded_at"] is None else a["uploaded_at"] * 1000, "url": f"/api/attachments/{a['id']}"}
        )
    return [
        {"id": r["id"], "date": r["date"], "category": r["category"], "title": r["title"], "details": r["details"] or "",
         "auto": bool(r["auto"]), "attachments": files.get(r["id"], [])}
        for r in rows
    ]


@router.get("/api/log")
def list_log(request: Request, start: str | None = None, end: str | None = None, category: str | None = None,
             limit: int = 200, offset: int = 0):
    """Entries newest first. ``start``/``end`` are local dates (YYYY-MM-DD, inclusive), all optional."""
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    sql, args = "SELECT id, date, category, title, details, auto FROM log_entry WHERE 1=1", []
    for name, op, value in (("start", ">=", start), ("end", "<=", end)):
        if value:
            sql += f" AND date {op} ?"
            args.append(valid_date(value))
    if category:
        sql += " AND category = ?"
        args.append(category)
    with db_session(request) as conn:
        rows = conn.execute(sql + " ORDER BY date DESC, id DESC LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
        return {"categories": list(LOG_CATEGORIES), "entries": _with_attachments(conn, rows)}


@router.post("/api/log", status_code=201)
def add_log(request: Request, payload: dict = Body(...)):
    date_ = valid_date(payload.get("date"))
    category = _category(payload)
    if category is None:
        raise HTTPException(422, f"category must be one of: {', '.join(LOG_CATEGORIES)}")
    title = _text(payload, "title", TITLE_MAX, required=True)
    details = _text(payload, "details", DETAILS_MAX) or ""
    with db_session(request) as conn, conn:
        cur = conn.execute("INSERT INTO log_entry(date, category, title, details, auto) VALUES (?,?,?,?,0)", (date_, category, title, details))
        return _entry(conn, cur.lastrowid)


@router.put("/api/log/{entry_id}")
def edit_log(entry_id: int, request: Request, payload: dict = Body(...)):
    with db_session(request) as conn:
        current = _entry(conn, entry_id)
        date_ = valid_date(payload["date"]) if "date" in payload else current["date"]
        category = _category(payload) or current["category"]
        title = _text(payload, "title", TITLE_MAX, required=True) if "title" in payload else current["title"]
        details = _text(payload, "details", DETAILS_MAX) if "details" in payload else current["details"]
        with conn:
            conn.execute("UPDATE log_entry SET date=?, category=?, title=?, details=? WHERE id=?", (date_, category, title, details or "", entry_id))
        return _entry(conn, entry_id)


@router.delete("/api/log/{entry_id}")
def delete_log(entry_id: int, request: Request):
    with _ATTACHMENT_LOCK:
        with db_session(request) as conn:
            _entry(conn, entry_id)
            with conn:
                conn.execute("DELETE FROM log_entry WHERE id = ?", (entry_id,))  # attachment rows cascade
        shutil.rmtree(attachments_dir() / str(entry_id), ignore_errors=True)
    return {"deleted": entry_id}


# ---- attachments ----------------------------------------------------------------------------------------
def _safe_name(raw: str | None) -> str:
    """The client's file name reduced to a harmless label (kept only in the database)."""
    name = PureWindowsPath(PurePosixPath(raw or "").name).name
    name = re.sub(r'[\x00-\x1f\x7f"\\/<>:|?*]', "_", name).strip(" .")
    return name[:150] or "file"


MAX_ATTACHMENTS_PER_ENTRY = 20
MAX_TOTAL_ATTACHMENT_BYTES = 500 * 1024 * 1024
_ATTACHMENT_LOCK = threading.Lock()
_MAGIC_HEADERS = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".pdf": (b"%PDF-",),
}


def _matches_magic(ext: str, head: bytes) -> bool:
    if ext == ".webp":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    expected = _MAGIC_HEADERS.get(ext)
    if not expected:
        return True
    return any(head.startswith(m) for m in expected)


@router.post("/api/log/{entry_id}/attachments", status_code=201)
def upload_attachment(entry_id: int, request: Request, file: UploadFile):
    # Quick pre-check so invalid entry ids fail fast before streaming up to 25 MB to disk
    with db_session(request) as conn:
        _entry(conn, entry_id)
    display = _safe_name(file.filename)
    ext = PurePosixPath(display).suffix.lower()
    ext = ext if ext in ALLOWED_EXTENSIONS else ".bin"
    root = attachments_dir()
    root.mkdir(parents=True, exist_ok=True)
    tmp_path = root / f".upload-{uuid.uuid4()}.tmp"
    size = 0
    head = b""
    stored: Path | None = None
    try:
        # Stream upload to a staging file OUTSIDE _ATTACHMENT_LOCK so slow uploads never stall other log ops
        with tmp_path.open("xb") as out:
            while chunk := file.file.read(_CHUNK):
                if len(head) < 16:
                    head += chunk[: 16 - len(head)]
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
                out.write(chunk)
        if not _matches_magic(ext, head):
            # Downgrade mismatched extension to generic binary rather than serving misleading type
            ext = ".bin"
        kind = _TYPES.get(ext, "application/octet-stream")
        uploaded_ts = int(now_utc(request).timestamp())
        with _ATTACHMENT_LOCK, db_session(request) as conn:
            _entry(conn, entry_id)  # re-verify entry wasn't concurrently deleted during upload
            cnt = int(conn.execute("SELECT COUNT(*) FROM attachment WHERE log_entry_id = ?", (entry_id,)).fetchone()[0])
            if cnt >= MAX_ATTACHMENTS_PER_ENTRY:
                raise HTTPException(400, f"this entry already has {MAX_ATTACHMENTS_PER_ENTRY} attachments")
            total = int(conn.execute("SELECT COALESCE(SUM(size), 0) FROM attachment").fetchone()[0])
            if total + size > MAX_TOTAL_ATTACHMENT_BYTES:
                raise HTTPException(507, "attachment storage quota reached (500 MB)")
            folder = root / str(entry_id)
            folder.mkdir(parents=True, exist_ok=True)
            stored = folder / f"{uuid.uuid4()}{ext}"
            os.replace(tmp_path, stored)
            tmp_path = None
            with conn:
                cur = conn.execute(
                    "INSERT INTO attachment(log_entry_id, filename, path, content_type, size, uploaded_at) VALUES (?,?,?,?,?,?)",
                    (entry_id, display, f"attachments/{entry_id}/{stored.name}", kind, size, uploaded_ts),
                )
        return {"id": cur.lastrowid, "filename": display, "content_type": kind, "size": size, "url": f"/api/attachments/{cur.lastrowid}"}
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if stored is not None:
            stored.unlink(missing_ok=True)
        raise


def _attachment(conn: sqlite3.Connection, attachment_id: int) -> tuple[sqlite3.Row, Path]:
    row = conn.execute("SELECT id, filename, path, content_type FROM attachment WHERE id = ?", (attachment_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "no such attachment")
    root = attachments_dir().resolve()
    path = (config.data_dir() / row["path"]).resolve()
    if root not in path.parents:  # a tampered database row must not reach outside the attachments folder
        log.warning("attachment %s points outside %s; refusing", attachment_id, root)
        raise HTTPException(404, "no such attachment")
    return row, path


@router.get("/api/attachments/{attachment_id}")
def get_attachment(attachment_id: int, request: Request):
    with db_session(request) as conn:
        row, path = _attachment(conn, attachment_id)
    if not path.is_file():
        raise HTTPException(404, "the file is missing from the data folder")
    ext = path.suffix.lower()
    return FileResponse(
        path, media_type=_TYPES.get(ext, "application/octet-stream"), filename=row["filename"],
        content_disposition_type="inline" if ext in _INLINE else "attachment",
    )


@router.delete("/api/attachments/{attachment_id}")
def delete_attachment(attachment_id: int, request: Request):
    with _ATTACHMENT_LOCK:
        with db_session(request) as conn:
            _, path = _attachment(conn, attachment_id)
            with conn:
                conn.execute("DELETE FROM attachment WHERE id = ?", (attachment_id,))
        path.unlink(missing_ok=True)
    return {"deleted": attachment_id}


# ---- day tags -------------------------------------------------------------------------------------------------
def _state(accepted) -> str:
    return "accepted" if accepted == 1 else "dismissed" if accepted == 0 else "suggested"


def _check_tag(tag: str) -> str:
    if tag not in TAGS:
        raise HTTPException(422, f"tag must be one of: {', '.join(TAGS)}")
    return tag


@router.get("/api/tags")
def list_tags(request: Request, start: str | None = None, end: str | None = None):
    with db_session(request) as conn:
        tz = get_tz(conn)
        t0, t1 = time_range(request, conn, start, end, 90, until_end_of_today=True)
        d0, d1 = t0.tz_convert(tz).date().isoformat(), (t1 - pd.Timedelta(seconds=1)).tz_convert(tz).date().isoformat()
        rows = conn.execute("SELECT date, tag, note, suggested, accepted FROM day_tag WHERE date BETWEEN ? AND ? ORDER BY date, tag", (d0, d1)).fetchall()
    return {
        "allowed": list(TAGS),
        "tags": [{"date": r["date"], "tag": r["tag"], "note": r["note"] or "", "state": _state(r["accepted"])} for r in rows],
    }


@router.post("/api/tags", status_code=201)
def add_tag(request: Request, payload: dict = Body(...)):
    date_ = valid_date(payload.get("date"))
    tag = _check_tag(payload.get("tag") if isinstance(payload.get("tag"), str) else "")
    note = _text(payload, "note", NOTE_MAX) or ""
    with db_session(request) as conn, conn:
        conn.execute(
            "INSERT INTO day_tag(date, tag, note, suggested, accepted) VALUES (?,?,?,0,1) "
            "ON CONFLICT(date, tag) DO UPDATE SET note = excluded.note, accepted = 1",
            (date_, tag, note),
        )
        engine.day_changed(conn, date_)  # the day leaves baselines and comparisons now, not at the next nightly run
    return {"date": date_, "tag": tag, "note": note, "state": "accepted"}


def _set_accepted(request: Request, date_: str, tag: str, accepted: int) -> dict:
    date_, tag = valid_date(date_), _check_tag(tag)
    with db_session(request) as conn, conn:
        cur = conn.execute("UPDATE day_tag SET accepted = ? WHERE date = ? AND tag = ?", (accepted, date_, tag))
        if cur.rowcount == 0:
            raise HTTPException(404, "no such tag on that day")
        engine.day_changed(conn, date_)
    return {"date": date_, "tag": tag, "state": _state(accepted)}


@router.post("/api/tags/{date}/{tag}/accept")
def accept_tag(date: str, tag: str, request: Request):
    return _set_accepted(request, date, tag, 1)


@router.post("/api/tags/{date}/{tag}/dismiss")
def dismiss_tag(date: str, tag: str, request: Request):
    """Keeps the row (accepted = 0) so the suggestion is not made again."""
    return _set_accepted(request, date, tag, 0)


@router.delete("/api/tags/{date}/{tag}")
def delete_tag(date: str, tag: str, request: Request):
    date, tag = valid_date(date), _check_tag(tag)
    with db_session(request) as conn, conn:
        if conn.execute("DELETE FROM day_tag WHERE date = ? AND tag = ?", (date, tag)).rowcount == 0:
            raise HTTPException(404, "no such tag on that day")
        engine.day_changed(conn, date)
    return {"deleted": f"{date}/{tag}"}


register_router(router)
