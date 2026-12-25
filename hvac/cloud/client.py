"""Read-only client for the SmartHVAC / Cielo cloud used by the MRCOOL app.

Protocol details follow the Apache-2.0 Home Assistant integration
https://github.com/bodyscape/cielo_home. It is unofficial and can break whenever
MRCOOL / Cielo change their app. This module only reads: it signs in, refreshes
the token, lists devices and opens the websocket. It never builds a command frame.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

import aiohttp
from yarl import URL

API = "https://api.smartcielo.com"
WSS = "wss://wss.smartcielo.com/websocket/"
ORIGIN = "https://home.cielowigle.com"
IOS_X_API_KEY = "T90bwfODtWaIUreVJtroN3itKWquNnUGRYiYUsf0"
WEB_X_API_KEY = "3iCWYuBqpY2g7yRq3yyTk1XCS4CMjt1n9ECCjdpd"
IOS_USER_AGENT = "MRCOOL SmartHVAC/4.3.0 (com.smarthvac; build:2; iOS 26.5.0) Alamofire/5.9.1"
WEB_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 6.0; Nexus 5 Build/MRA58N) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/116.0.0.0 Mobile Safari/537.36"
)
REFRESH_AFTER_S = 3000  # the integration refreshes at 3300 s; stay a bit earlier
AUTH_RETRY_S = 6 * 3600  # a rejected sign-in is tried once more this often, in case the rejection was the cloud's fault
_monotonic = time.monotonic


class CloudError(Exception):
    """The cloud could not be reached or answered with an unexpected result."""


class AuthError(CloudError):
    """Sign-in or token refresh was rejected; the user must run `login` again."""


_SECRET_FIELD = re.compile(
    r"""((?:token|password|authorization|secret|session_?id|api[-_]?key)["']?\s*[:=]\s*["']?(?:Bearer\s+)?)"""
    r"""[^\s"',&;}<>]+""", re.IGNORECASE)
_LONG_RUN = re.compile(r"[A-Za-z0-9_\-+/=.]{24,}")


def redact(text: str) -> str:
    """Take out anything that could be a token before an error text is logged or shown: the value of a field named
    like a secret, and any long unbroken run with a digit in it."""
    text = _SECRET_FIELD.sub(r"\1[removed]", text)
    return _LONG_RUN.sub(lambda m: "[removed]" if any(c.isdigit() for c in m[0]) else m[0], text)


async def _read_text(r, limit: int = 2 * 1024 * 1024) -> str:
    if hasattr(r, "content") and hasattr(r.content, "read"):
        raw = await r.content.read(limit + 1)
        if len(raw) > limit:
            raise CloudError("cloud reply was too large")
        return raw.decode("utf-8", errors="replace")
    return await r.text()


def _parse(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _check_auth_reply(what: str, status: int, data: dict) -> None:
    """Only an explicit 401/403 (HTTP, or the JSON status of a 200 reply) is a rejection; anything else that is
    not a clean 200 (rate limit, maintenance page) is a cloud problem that passes by itself."""
    if status in (401, 403):
        raise AuthError(f"{what}: HTTP {status}; run `python -m hvac login` again")
    if status != 200:
        raise CloudError(f"{what}: HTTP {status}")
    if str(data.get("status")) in ("401", "403"):
        raise AuthError(f"{what}: rejected (status {data.get('status')}); run `python -m hvac login` again")
    if data.get("status") != 200:
        raise CloudError(f"{what}: unexpected reply (status {data.get('status')})")


async def ping(ws) -> None:
    """Keep-alive for the websocket: the only message this app ever sends."""
    await ws.send_str("ping")


async def pong(ws, data: bytes) -> None:
    """Answer a websocket protocol ping. A transport frame: nothing in it reaches the thermostat."""
    await ws.pong(data)


class CieloClient:
    def __init__(self, http: aiohttp.ClientSession, session_path: Path):
        self.http = http
        self.file = Path(session_path)
        self.s: dict = {}
        self._stamp = None  # (mtime_ns, size) of session.json as last read or written by us
        # a refresh was rejected: do not ask the cloud again until session.json changes or AUTH_RETRY_S has passed
        self._auth_blocked = False
        self._blocked_at = 0.0
        self._lock = asyncio.Lock()  # one token refresh at a time (the websocket loop and the poll loop share this client)
        self.reload_if_changed()

    # ---- session -------------------------------------------------------
    def _file_stamp(self):
        try:
            st = os.stat(self.file)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def reload_if_changed(self) -> bool:
        """Re-read session.json when it was rewritten by someone else (for example `python -m hvac login` while
        the app runs). If session.json was deleted from disk, clear the cached session in memory so revoked
        credentials do not linger. A reload clears the "sign-in rejected" block. True when the session state changed."""
        stamp = self._file_stamp()
        if stamp is None:
            if self._stamp is not None:
                self.s = {}
                self._stamp = None
                self._auth_blocked = False
                return True
            return False
        if stamp == self._stamp:
            return False
        try:
            loaded = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False  # unreadable or half-written: try again next time
        if not isinstance(loaded, dict):
            return False
        self.s = loaded
        self._stamp = stamp
        self._auth_blocked = False
        return True

    def _save(self) -> None:
        import tempfile

        self.file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.file.parent, prefix=self.file.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.s, indent=2))
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
            for attempt in range(5):
                try:
                    os.replace(tmp_name, self.file)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._stamp = self._file_stamp()

    def _block(self) -> None:
        self._auth_blocked = True
        self._blocked_at = _monotonic()

    def _check_usable(self) -> None:
        """Pick up a new session.json; refuse without touching the cloud when we are signed out or were rejected."""
        self.reload_if_changed()
        if not self.logged_in:
            raise AuthError("not signed in: run `python -m hvac login` first")
        if self._auth_blocked and _monotonic() - self._blocked_at >= AUTH_RETRY_S:
            self._auth_blocked = False   # one more try; another rejection blocks it again
        if self._auth_blocked:
            raise AuthError(
                "the cloud rejected the saved sign-in: run `python -m hvac login` again "
                "(the running app picks up the new sign-in within a few minutes; no restart needed)"
            )

    @property
    def logged_in(self) -> bool:
        token = self.s.get("access_token")
        return isinstance(token, str) and bool(token)

    def _require_token(self) -> str:
        token = self.s.get("access_token")
        if not isinstance(token, str) or not token:
            raise AuthError("session.json is missing access_token: run `python -m hvac login` again")
        return token

    def needs_refresh(self) -> bool:
        try:
            token_time = float(self.s.get("token_time", 0))
        except (TypeError, ValueError):
            token_time = 0.0
        return time.time() - token_time > REFRESH_AFTER_S

    def _ios_headers(self, auth: bool = False) -> dict:
        h = {
            "accept": "*/*",
            "content-type": "application/json",
            "x-api-key": IOS_X_API_KEY,
            "user-agent": IOS_USER_AGENT,
        }
        if auth:
            h["authorization"] = self._require_token()
        return h

    def _web_headers(self) -> dict:
        return {
            "content-type": "application/json; charset=UTF-8",
            "referer": ORIGIN + "/",
            "origin": ORIGIN + "/",
            "user-agent": WEB_USER_AGENT,
            "authorization": self._require_token(),
            "x-api-key": WEB_X_API_KEY,
        }

    async def login(self, email: str, password: str, tz: str = "-05:00") -> None:
        body = {
            "user": {
                "isDeviceCountRequired": 1,
                "isSmartHVAC": 1,
                "ipAddress": "",
                "deviceTokenId": "N/A",
                "mobileDeviceId": uuid.uuid4().hex[:8].upper(),
                "deviceType": "iPhone17,1",
                "appType": "iOS",
                "userId": email,
                "password": hashlib.sha256(password.encode("utf-8")).hexdigest(),
                "timeZone": tz,
                "mobileDeviceName": "iPhone",
                "locale": "en",
                "appVersion": "4.3.0",
            }
        }
        try:
            async with self.http.post(
                f"{API}/user/smarthvac/login/1", json=body, headers=self._ios_headers()
            ) as r:
                text = await _read_text(r)
                status = r.status
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise CloudError(f"login failed: {redact(repr(exc))}") from exc
        data = _parse(text)
        _check_auth_reply("login failed", status, data)
        try:
            u = data["data"]["user"]
            self.s = {
                "access_token": u["accessToken"],
                "refresh_token": u["refreshToken"],
                "user_id": u.get("userId") or email,
                "session_id": u.get("sessionId") or f"hvac-{int(time.time() * 1000)}",
                "token_time": time.time(),
            }
        except (KeyError, TypeError) as exc:
            raise AuthError("login reply had no tokens") from exc
        self._auth_blocked = False
        self._save()

    async def refresh(self, seen_token: str | None = None, only_if_stale: bool = False) -> None:
        """Refresh the access token, one caller at a time. ``seen_token``: the token the caller just had rejected;
        if another task already replaced it, nothing more is sent. ``only_if_stale``: skip when it is not due."""
        async with self._lock:
            self.reload_if_changed()
            if seen_token is not None and self.s.get("access_token") != seen_token:
                return
            if only_if_stale and not self.needs_refresh():
                return
            if self._auth_blocked:   # rejected while this caller was waiting its turn
                raise AuthError("the cloud rejected the saved sign-in: run `python -m hvac login` again")
            try:
                await self._refresh_locked()
            except AuthError:
                self._block()
                raise

    async def _refresh_locked(self) -> None:
        if not self.s.get("refresh_token"):
            raise AuthError("not signed in: run `python -m hvac login` first")
        try:
            async with self.http.post(
                f"{API}/user/token/refresh",
                json={"refreshToken": self.s["refresh_token"]},
                headers=self._ios_headers(auth=True),
            ) as r:
                text = await _read_text(r)
                status = r.status
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise CloudError(f"token refresh failed: {redact(repr(exc))}") from exc
        data = _parse(text)
        _check_auth_reply("token refresh failed", status, data)
        try:
            d = data["data"]
            self.s["access_token"] = d["accessToken"]
        except (KeyError, TypeError) as exc:
            raise CloudError("token refresh reply had no token") from exc
        self.s["refresh_token"] = d.get("refreshToken", self.s["refresh_token"])
        self.s["token_time"] = time.time()
        self._save()

    async def ensure_fresh(self) -> None:
        self._check_usable()
        if self.needs_refresh():
            await self.refresh(only_if_stale=True)

    async def _get(self, url: str) -> dict:
        await self.ensure_fresh()
        for attempt in range(2):
            token = self._require_token()
            try:
                async with self.http.get(URL(url, encoded=True), headers=self._web_headers()) as r:
                    text = await _read_text(r)
                    status = r.status
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                raise CloudError(f"GET {url} failed: {redact(repr(exc))}") from exc
            if status in (401, 403, 498) and attempt == 0:  # 498: token expired or invalid
                await self.refresh(seen_token=token)
                continue
            if status in (401, 403):
                self._block()
                raise AuthError(f"GET {url} unauthorized after refresh")
            if status != 200:
                raise CloudError(f"GET {url} -> HTTP {status}: {redact(text)[:300]}")
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise CloudError(f"GET {url}: reply was not JSON") from exc
            if isinstance(data, dict) and str(data.get("status")) in ("401", "403", "498"):
                j_status = str(data.get("status"))
                if attempt == 0:
                    await self.refresh(seen_token=token)
                    continue
                if j_status in ("401", "403"):
                    self._block()
                    raise AuthError(f"GET {url} unauthorized after refresh (status {j_status})")
                raise CloudError(f"GET {url} -> JSON status {j_status}: {redact(text)[:300]}")
            return data
        raise AuthError(f"GET {url} unauthorized after refresh")

    async def devices_raw(self) -> dict:
        return await self._get(f"{API}/web/devices?limit=420")

    async def ws_connect(self) -> aiohttp.ClientWebSocketResponse:
        await self.ensure_fresh()
        for attempt in range(2):
            token = self._require_token()
            try:
                return await self._ws_connect()
            except aiohttp.WSServerHandshakeError as exc:
                if exc.status in (401, 403, 498) and attempt == 0:  # refresh once before blocking on 401/403
                    await self.refresh(seen_token=token)
                    continue
                if exc.status in (401, 403):
                    self._block()
                    raise AuthError(f"websocket rejected: HTTP {exc.status}; run `python -m hvac login` again") from exc
                raise CloudError(f"websocket handshake failed: HTTP {exc.status}") from exc
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                raise CloudError(f"websocket connect failed: {redact(repr(exc))}") from exc

    async def _ws_connect(self) -> aiohttp.ClientWebSocketResponse:
        token = self._require_token()
        session_id = self.s.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise AuthError("session.json is missing session_id: run `python -m hvac login` again")
        return await self.http.ws_connect(
            WSS,
            params={"sessionId": session_id, "token": token},
            headers={
                "Host": "wss.smartcielo.com",
                "Cache-control": "no-cache",
                "Pragma": "no-cache",
                "User-agent": WEB_USER_AGENT,
            },
            origin=ORIGIN,
            compress=15,
            autoping=False,
        )
