"""An optional password for the dashboard. Off unless the owner sets one with ``python -m hvac password``.

The password is kept only as a salted scrypt hash, in ``web_auth.json`` in the data folder, next to a random
secret that signs the session cookies. Setting a password makes a new secret, which ends every session. The
file is read on each request, so a running app sees a change at once. Deleting it turns the password off; a
file that is there but cannot be read keeps the dashboard locked until the password is set again.

This does not encrypt anything: the dashboard is plain HTTP.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection

from hvac import config, db

FILE_NAME = "web_auth.json"
COOKIE = "hvac_session"
SESSION_S = 30 * 24 * 3600
MIN_LENGTH = 8
MAX_LENGTH = 1024
FREE_TRIES = 5      # wrong passwords from one address before it has to wait
MAX_WAIT_S = 60     # the wait doubles from 1 s up to this, so the owner is never shut out for long
_SCRYPT = {"n": 2**15, "r": 8, "p": 1}
_MAXMEM = 64 * 1024 * 1024
# what the sign-in page itself loads (the manifest and icons are fetched without cookies)
_OPEN_PATHS = {"/login", "/static/app.css", "/static/manifest.json",
               "/static/icon-180.png", "/static/icon-192.png", "/static/icon-512.png"}
_BROKEN: dict = {}   # what `load` gives for a file it cannot use: no password matches it, no cookie either

_time = time.time            # tests replace these two
_monotonic = time.monotonic


_CACHE_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_LOAD_CACHE: tuple[tuple[Path, int, int], dict] | None = None


def _write_auth_file(stored: dict) -> None:
    """Atomically write ``web_auth.json`` under ``_WRITE_LOCK`` using a unique temp filename."""
    with _WRITE_LOCK:
        path = _path()
        part = path.with_name(f"web_auth.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
        try:
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(stored, f)
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        _invalidate_cache()


# ---- the stored password -----------------------------------------------------------------------------
def _path() -> Path:
    return config.data_dir() / FILE_NAME


def _invalidate_cache() -> None:
    global _LOAD_CACHE
    with _CACHE_LOCK:
        _LOAD_CACHE = None


def load() -> dict | None:
    """What is stored: None when no password is set, an empty dict when the file is there but unusable."""
    global _LOAD_CACHE
    path = _path()
    try:
        st = path.stat()
    except FileNotFoundError:
        _invalidate_cache()
        return None
    except OSError:
        return _BROKEN
    key = (path, st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        if _LOAD_CACHE is not None and _LOAD_CACHE[0] == key:
            cached = _LOAD_CACHE[1]
            return _BROKEN if cached is _BROKEN else dict(cached)
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        for k in ("salt", "hash", "secret"):
            if len(bytes.fromhex(stored[k])) < 16:
                stored = _BROKEN
                break
        else:
            if not all(isinstance(stored[k], int) for k in _SCRYPT):
                stored = _BROKEN
    except FileNotFoundError:
        _invalidate_cache()
        return None
    except (OSError, ValueError, KeyError, TypeError):
        stored = _BROKEN
    with _CACHE_LOCK:
        _LOAD_CACHE = (key, _BROKEN if stored is _BROKEN else dict(stored))
    return _BROKEN if stored is _BROKEN else dict(stored)


def _digest(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    data = unicodedata.normalize("NFC", password).encode("utf-8", "surrogatepass")
    return hashlib.scrypt(data, salt=salt, n=n, r=r, p=p, maxmem=_MAXMEM, dklen=32)


def set_password(password: str) -> None:
    salt = secrets.token_bytes(16)
    stored = {"salt": salt.hex(), "hash": _digest(password, salt, **_SCRYPT).hex(),
              "secret": secrets.token_hex(32), **_SCRYPT}
    _write_auth_file(stored)


def remove_password() -> bool:
    """Turn the password off; False if none was set."""
    with _WRITE_LOCK:
        try:
            _path().unlink()
        except FileNotFoundError:
            _invalidate_cache()
            return False
        _invalidate_cache()
        return True


def verify(password: str, stored: dict) -> bool:
    if not stored or len(password) > MAX_LENGTH:
        return False
    try:
        got = _digest(password, bytes.fromhex(stored["salt"]), stored["n"], stored["r"], stored["p"])
    except (ValueError, MemoryError, OverflowError):
        return False
    return hmac.compare_digest(got, bytes.fromhex(stored["hash"]))


# ---- sessions ----------------------------------------------------------------------------------------
def _sign(text: str, stored: dict) -> str:
    return hmac.new(bytes.fromhex(stored["secret"]), text.encode("utf-8"), "sha256").hexdigest()


def new_session(stored: dict) -> str:
    text = f"{int(_time()) + SESSION_S}.{secrets.token_hex(8)}"
    return f"{text}.{_sign(text, stored)}"


def valid_session(token: str, stored: dict) -> bool:
    text, _, mac = token.rpartition(".")
    expires = text.partition(".")[0]
    if not stored or not (token.isascii() and expires.isdigit() and len(expires) < 15):
        return False
    return hmac.compare_digest(mac, _sign(text, stored)) and int(expires) > _time()


# ---- slowing down guesses ----------------------------------------------------------------------------
class Throttle:
    """Wrong passwords per client address. An attempt is counted before it is checked, so that many sent at once
    cannot all get through, and uncounted again when it turns out right."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seen: dict[str, tuple[int, float, float]] = {}   # address -> (failures, not before, last seen)
        self.checking = threading.Lock()                        # one scrypt at a time: each takes 32 MB

    def attempt(self, who: str) -> int:
        """0 if this address may try now (and counts the try), else the seconds it has to wait."""
        with self._lock:
            now = _monotonic()
            failures, not_before, _ = self._seen.get(who, (0, 0.0, 0.0))
            if now < not_before:
                return math.ceil(not_before - now)
            failures += 1
            wait = min(MAX_WAIT_S, 2 ** min(failures - FREE_TRIES, 10)) if failures >= FREE_TRIES else 0
            if len(self._seen) >= 1000 and who not in self._seen:
                expired = [
                    addr for addr, (_, nb, ls) in self._seen.items()
                    if now >= nb and (now - ls) > 900.0
                ]
                for addr in expired:
                    self._seen.pop(addr, None)
                if len(self._seen) >= 1000:
                    victim = next((addr for addr, (_, nb, _) in self._seen.items() if now >= nb), None)
                    self._seen.pop(victim if victim is not None else next(iter(self._seen)), None)
            self._seen[who] = (failures, now + wait, now)
            return 0

    def succeeded(self, who: str) -> None:
        with self._lock:
            self._seen.pop(who, None)


# ---- the gate ----------------------------------------------------------------------------------------
class RequireLogin:
    """Pure ASGI middleware, inside `_Guard`: while a password is set, every request and websocket needs a
    signed-in session, apart from the sign-in page and what it loads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        stored = load() if scope["type"] in ("http", "websocket") else None
        if stored is None:
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        signed_in = valid_session(connection.cookies.get(COOKIE, ""), stored)
        if scope["type"] == "websocket":
            from hvac.web.app import origin_matches_host

            origin = connection.headers.get("origin")
            if signed_in and (origin is None or origin_matches_host(origin, connection.headers.get("host", ""))):
                await self.app(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        path = scope["path"]
        if not signed_in and stored and scope["method"] == "POST" and path == "/api/sensors/reading":
            auth_hdr = connection.headers.get("authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                given = auth_hdr[7:].strip()
                if given and given.isascii():
                    app_obj = scope.get("app")
                    ctx = getattr(getattr(app_obj, "state", None), "ctx", None)
                    conn = ctx.conn_factory() if ctx is not None else db.connect()
                    try:
                        expected = config.get_setting(conn, "sensor_token").strip()
                    finally:
                        conn.close()
                    if expected and expected.isascii() and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8")):
                        signed_in = True

        async def send_private(message):
            if message["type"] == "http.response.start" and not path.startswith("/static/"):
                h = MutableHeaders(scope=message)
                # `no-referrer` would make the browser post our forms with `Origin: null`, which `_Guard` refuses
                h.setdefault("Referrer-Policy", "same-origin")
                h.setdefault("Cache-Control", "no-store")
            await send(message)

        if signed_in or path in _OPEN_PATHS:
            await self.app(scope, receive, send_private)
        elif scope["method"] in ("GET", "HEAD") and not path.startswith(("/api/", "/static/")):
            await RedirectResponse("/login", status_code=303)(scope, receive, send_private)
        else:
            from hvac.web.app import SafeJSONResponse

            await SafeJSONResponse({"detail": "sign in first"}, status_code=401)(scope, receive, send_private)


# ---- the sign-in page --------------------------------------------------------------------------------
router = APIRouter()


def _form(request: Request, status: int = 200, message: str = "", headers: dict | None = None) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request, "login.html", {"message": message}, status_code=status, headers=headers)


@router.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_page(request: Request):
    stored = load()
    if stored is None or valid_session(request.cookies.get(COOKIE, ""), stored):
        return RedirectResponse("/", status_code=303)
    return _form(request)


def _cookie_secure(request: Request) -> bool:
    return request.url.scheme == "https" or os.environ.get("HVAC_COOKIE_SECURE") == "1"


def _rotate_session_secret() -> None:
    with _WRITE_LOCK:
        stored = load()
        if not stored:
            return
        updated = {**stored, "secret": secrets.token_hex(32)}
        path = _path()
        part = path.with_name(f"web_auth.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
        try:
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(updated, f)
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        _invalidate_cache()


@router.post("/login", include_in_schema=False)
def login(request: Request, password: str = Form("")):
    stored = load()
    if stored is None:
        return RedirectResponse("/", status_code=303)
    if not stored:
        return _form(request, 401, "The stored password cannot be read. On the computer running HVAC Insight, "
                                   "set it again with: python -m hvac password")
    throttle: Throttle = request.app.state.throttle
    who = request.client.host if request.client else ""
    wait = throttle.attempt(who)
    if wait:
        return _form(request, 429, f"Too many wrong tries. Wait {wait} seconds, then try again.",
                     {"Retry-After": str(wait)})
    with throttle.checking:
        right = verify(password, stored)
    if not right:
        return _form(request, 401, "That is not the password.")
    throttle.succeeded(who)
    response = RedirectResponse("/", status_code=303)   # always the front page: nothing to redirect elsewhere
    response.set_cookie(COOKIE, new_session(stored), max_age=SESSION_S, path="/", httponly=True, samesite="strict",
                        secure=_cookie_secure(request))
    return response


@router.post("/logout", include_in_schema=False)
def logout(request: Request):
    _rotate_session_secret()
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict", secure=_cookie_secure(request))
    return response
