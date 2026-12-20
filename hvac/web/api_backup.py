"""The Setup page's "Download a backup" button (`hvac.backup`).

It is a POST although it changes nothing: `_Guard` then refuses it from another site's page, as it does every write,
and a link or an address typed by someone else cannot start the download.
"""
from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from hvac import backup, config
from hvac.web.app import register_router

router = APIRouter()
_BACKUP_LOCK = threading.Lock()


@router.post("/api/setup/backup")
def download_backup():
    if not _BACKUP_LOCK.acquire(blocking=False):
        raise HTTPException(409, "a backup is already being prepared; try again in a moment")
    work = None
    try:
        folder = config.data_dir()
        db_bytes = sum(p.stat().st_size for p in backup._databases(folder))
        if shutil.disk_usage(folder).free < 2 * db_bytes + 10 * 1024 * 1024:
            raise HTTPException(507, "not enough free disk space to prepare a backup")
        backup.remove_stale(folder)
        work = Path(tempfile.mkdtemp(prefix=".backup-", dir=folder))
        name = backup.default_name()
        backup.write_backup(folder, work / name)
        return FileResponse(work / name, media_type="application/zip", filename=name, headers={"Cache-Control": "no-store"},
                            background=BackgroundTask(shutil.rmtree, work, ignore_errors=True))
    except backup.BackupError as exc:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(500, str(exc)) from None
    except BaseException:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        raise
    finally:
        _BACKUP_LOCK.release()


register_router(router)
