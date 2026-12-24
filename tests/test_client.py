import hashlib
import json
import re
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from hvac import collector
from hvac.cloud import client
from hvac.cloud.client import AuthError, CieloClient


async def _serve(monkeypatch, routes):
    app = web.Application()
    for method, path, handler in routes:
        app.router.add_route(method, path, handler)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(client, "API", str(server.make_url("")).rstrip("/"))
    return server


async def test_login_hashes_password_and_saves_tokens(monkeypatch, tmp_path):
    seen = {}

    async def login(request):
        seen["body"] = await request.json()
        seen["key"] = request.headers.get("x-api-key")
        return web.json_response(
            {"status": 200, "data": {"user": {"accessToken": "a", "refreshToken": "r", "userId": "u"}}}
        )

    server = await _serve(monkeypatch, [("POST", "/user/smarthvac/login/1", login)])
    path = tmp_path / "session.json"
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            assert not c.logged_in
            await c.login("me@example.com", "pw")
            assert c.logged_in
    finally:
        await server.close()
    assert seen["body"]["user"]["password"] == hashlib.sha256(b"pw").hexdigest()
    assert seen["key"] == client.IOS_X_API_KEY
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["access_token"] == "a"
    assert saved["refresh_token"] == "r"
    assert not any("password" in k.lower() for k in saved)
    assert "pw" not in path.read_text(encoding="utf-8")


async def test_login_failure_raises_autherror(monkeypatch, tmp_path):
    async def login(request):
        return web.json_response({"status": 401, "message": "bad"}, status=401)

    server = await _serve(monkeypatch, [("POST", "/user/smarthvac/login/1", login)])
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, tmp_path / "session.json")
            with pytest.raises(AuthError):
                await c.login("me@example.com", "pw")
            assert not c.logged_in
    finally:
        await server.close()


async def test_refresh_updates_token(monkeypatch, tmp_path):
    async def refresh(request):
        body = await request.json()
        assert body == {"refreshToken": "r0"}
        return web.json_response(
            {"status": 200, "data": {"accessToken": "a2", "refreshToken": "r2"}}
        )

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh)])
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps({"access_token": "a0", "refresh_token": "r0", "user_id": "u",
                    "session_id": "s", "token_time": 0}),
        encoding="utf-8",
    )
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            assert c.needs_refresh()
            await c.ensure_fresh()
            assert not c.needs_refresh()
    finally:
        await server.close()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["access_token"] == "a2"
    assert saved["refresh_token"] == "r2"
    assert saved["user_id"] == "u"


async def test_refresh_failure_raises_autherror(monkeypatch, tmp_path):
    async def refresh(request):
        return web.json_response({"status": 401}, status=401)

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh)])
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps({"access_token": "a0", "refresh_token": "r0", "token_time": 0}),
        encoding="utf-8",
    )
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(AuthError):
                await CieloClient(http, path).ensure_fresh()
    finally:
        await server.close()


async def test_ensure_fresh_requires_login(tmp_path):
    async with aiohttp.ClientSession() as http:
        with pytest.raises(AuthError):
            await CieloClient(http, tmp_path / "session.json").ensure_fresh()


async def test_devices_retries_once_on_401(monkeypatch, tmp_path):
    calls = {"devices": 0, "refresh": 0}

    async def devices(request):
        calls["devices"] += 1
        assert request.query_string == "limit=420"
        if request.headers["authorization"] == "old":
            return web.Response(status=401, text="expired")
        assert request.headers["x-api-key"] == client.WEB_X_API_KEY
        return web.json_response({"data": {"listDevices": [1]}})

    async def refresh(request):
        calls["refresh"] += 1
        return web.json_response({"status": 200, "data": {"accessToken": "new"}})

    server = await _serve(
        monkeypatch,
        [("GET", "/web/devices", devices), ("POST", "/user/token/refresh", refresh)],
    )
    import time

    path = tmp_path / "session.json"
    path.write_text(
        json.dumps({"access_token": "old", "refresh_token": "r", "token_time": time.time()}),
        encoding="utf-8",
    )
    try:
        async with aiohttp.ClientSession() as http:
            out = await CieloClient(http, path).devices_raw()
    finally:
        await server.close()
    assert out == {"data": {"listDevices": [1]}}
    assert calls == {"devices": 2, "refresh": 1}


async def test_devices_http_error_is_clouderror(monkeypatch, tmp_path):
    async def devices(request):
        return web.Response(status=500, text="boom")

    server = await _serve(monkeypatch, [("GET", "/web/devices", devices)])
    import time

    path = tmp_path / "session.json"
    path.write_text(
        json.dumps({"access_token": "t", "refresh_token": "r", "token_time": time.time()}),
        encoding="utf-8",
    )
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(client.CloudError):
                await CieloClient(http, path).devices_raw()
    finally:
        await server.close()


def test_client_is_read_only():
    for module in (client, collector):
        source = Path(module.__file__).read_text(encoding="utf-8")
        sends = re.findall(r"send_str\(([^)]*)\)", source)
        assert source.count("send_str(") == len(sends)
        if module is collector:
            assert "send_str" not in source
        else:
            assert all(arg.strip() == '"ping"' for arg in sends)
        for word in ("actionControl", "actionType", "actionValue"):
            assert word not in source


async def _signed_in(tmp_path, **extra):
    import time

    path = tmp_path / "session.json"
    path.write_text(
        json.dumps({"access_token": "t", "refresh_token": "r", "session_id": "s",
                    "token_time": time.time(), **extra}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "status,body,exc",
    [
        (503, {"status": 503}, client.CloudError),
        (500, {}, client.CloudError),
        (401, {"status": 401}, AuthError),
        (403, {}, AuthError),
        (200, {"status": 401}, AuthError),
    ],
)
async def test_login_error_classification(monkeypatch, tmp_path, status, body, exc):
    async def login(request):
        return web.json_response(body, status=status)

    server = await _serve(monkeypatch, [("POST", "/user/smarthvac/login/1", login)])
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(exc) as info:
                await CieloClient(http, tmp_path / "session.json").login("a", "b")
            assert (type(info.value) is AuthError) == (exc is AuthError)
    finally:
        await server.close()


async def test_refresh_5xx_is_clouderror_not_autherror(monkeypatch, tmp_path):
    async def refresh(request):
        return web.Response(status=502, text="bad gateway")

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh)])
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "token_time": 0}), encoding="utf-8")
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(client.CloudError) as info:
                await CieloClient(http, path).ensure_fresh()
            assert type(info.value) is client.CloudError
    finally:
        await server.close()


async def test_timeout_is_clouderror(monkeypatch, tmp_path):
    import asyncio

    async def devices(request):
        await asyncio.sleep(1)
        return web.json_response({})

    server = await _serve(monkeypatch, [("GET", "/web/devices", devices)])
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.05)) as http:
            with pytest.raises(client.CloudError):
                await CieloClient(http, path).devices_raw()
    finally:
        await server.close()


@pytest.mark.parametrize("status,exc", [(401, AuthError), (403, AuthError), (500, client.CloudError)])
async def test_ws_handshake_errors(monkeypatch, tmp_path, status, exc):
    async def ws(request):
        return web.Response(status=status)

    async def refresh(request):
        return web.json_response({"status": 200, "data": {"accessToken": "new"}})

    server = await _serve(monkeypatch, [("GET", "/websocket/", ws), ("POST", "/user/token/refresh", refresh)])
    monkeypatch.setattr(client, "WSS", str(server.make_url("/websocket/")).replace("http", "ws"))
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(exc) as info:
                await CieloClient(http, path).ws_connect()
            assert (type(info.value) is AuthError) == (exc is AuthError)
    finally:
        await server.close()


@pytest.mark.parametrize("reject_status", [401, 403])
async def test_ws_401_and_403_refresh_once_and_recover_without_lockout(monkeypatch, tmp_path, reject_status):
    calls = {"ws": 0, "refresh": 0}

    async def ws(request):
        calls["ws"] += 1
        if request.query["token"] == "t":
            return web.Response(status=reject_status)
        sock = web.WebSocketResponse()
        await sock.prepare(request)
        await sock.close()
        return sock

    async def refresh(request):
        calls["refresh"] += 1
        return web.json_response({"status": 200, "data": {"accessToken": "fresh-tok"}})

    server = await _serve(monkeypatch, [("GET", "/websocket/", ws), ("POST", "/user/token/refresh", refresh)])
    monkeypatch.setattr(client, "WSS", str(server.make_url("/websocket/")).replace("http", "ws"))
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            sock = await c.ws_connect()
            await sock.close()
            c._check_usable()
    finally:
        await server.close()
    assert calls == {"ws": 2, "refresh": 1}


async def test_ws_connection_refused_is_clouderror(monkeypatch, tmp_path):
    monkeypatch.setattr(client, "WSS", "ws://127.0.0.1:1/websocket/")
    path = await _signed_in(tmp_path)
    async with aiohttp.ClientSession() as http:
        with pytest.raises(client.CloudError):
            await CieloClient(http, path).ws_connect()


async def test_corrupt_session_file_starts_signed_out(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("{ not json", encoding="utf-8")
    async with aiohttp.ClientSession() as http:
        c = CieloClient(http, path)
        assert not c.logged_in
        with pytest.raises(AuthError):
            await c.ensure_fresh()
    path.write_text("[1]", encoding="utf-8")
    async with aiohttp.ClientSession() as http:
        assert not CieloClient(http, path).logged_in


async def test_save_is_atomic(tmp_path, monkeypatch):
    import os

    path = tmp_path / "session.json"
    calls = []
    real = os.replace
    monkeypatch.setattr(client.os, "replace", lambda a, b: (calls.append((str(a), str(b))), real(a, b))[1])
    async with aiohttp.ClientSession() as http:
        c = CieloClient(http, path)
        c.s = {"access_token": "x"}
        c._save()
    assert calls and calls[0][1] == str(path) and calls[0][0] != str(path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"access_token": "x"}
    assert [p.name for p in tmp_path.iterdir()] == ["session.json"]


async def test_ping_sends_only_ping():
    sent = []

    class W:
        async def send_str(self, data):
            sent.append(data)

    await client.ping(W())
    assert sent == ["ping"]


# ---- final fix wave: a new sign-in takes effect without a restart ------------------------------------------
def _write_session(path, **kw):
    import os
    import time

    data = {"access_token": "t", "refresh_token": "r", "session_id": "s", "token_time": time.time(), **kw}
    path.write_text(json.dumps(data), encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # a file clock that surely moved
    return data


async def test_rejected_refresh_stops_asking_until_session_file_changes(monkeypatch, tmp_path):
    calls = {"refresh": 0, "devices": []}

    async def refresh(request):
        calls["refresh"] += 1
        return web.json_response({"status": 401}, status=401)

    async def devices(request):
        calls["devices"].append(request.headers["authorization"])
        return web.json_response({"data": {"listDevices": []}})

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh), ("GET", "/web/devices", devices)])
    path = tmp_path / "session.json"
    _write_session(path, token_time=0, access_token="old", refresh_token="dead")
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            with pytest.raises(AuthError):
                await c.devices_raw()
            assert calls["refresh"] == 1
            for _ in range(3):  # the dead token is not sent again
                with pytest.raises(AuthError):
                    await c.devices_raw()
            assert calls["refresh"] == 1
            # the owner signs in again (another process rewrites session.json): the same client uses it at once
            import time

            _write_session(path, access_token="new", refresh_token="good", token_time=time.time())
            assert await c.devices_raw() == {"data": {"listDevices": []}}
            assert calls["devices"] == ["new"] and calls["refresh"] == 1
    finally:
        await server.close()


async def test_collector_recovers_after_login_without_restart(monkeypatch, tmp_path, conn):
    import time

    async def refresh(request):
        return web.json_response({"status": 401}, status=401)

    async def devices(request):
        return web.json_response({"data": {"listDevices": [{"macAddress": "AA:BB", "deviceType": "THERMOSTAT-ECO"}]}})

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh), ("GET", "/web/devices", devices)])
    path = tmp_path / "session.json"
    _write_session(path, token_time=0, access_token="old", refresh_token="dead")
    try:
        async with aiohttp.ClientSession() as http:
            col = collector.Collector(conn, CieloClient(http, path), "AA:BB")
            with pytest.raises(AuthError):
                await col.poll_once()
            col._note_error(AuthError("x"))
            assert col.status["auth_failed"]
            _write_session(path, access_token="new", refresh_token="good", token_time=time.time())
            await col.poll_once()  # no new Collector, no new client
            assert col.status["auth_failed"] is False
    finally:
        await server.close()


async def test_concurrent_refreshes_send_one_request(monkeypatch, tmp_path):
    import asyncio

    calls = {"n": 0}

    async def refresh(request):
        calls["n"] += 1
        await asyncio.sleep(0.05)
        return web.json_response({"status": 200, "data": {"accessToken": "a2", "refreshToken": "r2"}})

    server = await _serve(monkeypatch, [("POST", "/user/token/refresh", refresh)])
    path = tmp_path / "session.json"
    _write_session(path, token_time=0, access_token="a0", refresh_token="r0")
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            await asyncio.gather(c.ensure_fresh(), c.ensure_fresh(), c.refresh(seen_token="a0"))
    finally:
        await server.close()
    assert calls["n"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))["access_token"] == "a2"


def test_nothing_outside_the_cloud_client_can_write_to_the_thermostat():
    """Scan the whole package: only cloud/client.py, cloud/control.py, and collector.py may send websocket frames."""
    root = Path(client.__file__).parent.parent
    offenders = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        for word in ("actionControl", "actionType", "actionValue"):
            if word in source:
                offenders.append((rel, word))
        if rel in ("cloud/client.py", "cloud/control.py", "collector.py"):
            continue
        for word in ("send_str(", "send_json(", "send_bytes(", "smartcielo", "cielowigle"):
            if word in source:
                offenders.append((rel, word))
        if ".ws_connect(" in source:
            offenders.append((rel, "ws_connect"))
    assert offenders == []
    sends = re.findall(r"send_(?:str|json|bytes)\(([^)]*)\)", Path(client.__file__).read_text(encoding="utf-8"))
    assert sends == ['"ping"']


# ---- HTTP 498 ("invalid or expired token") ------------------------------------------------------------------
@pytest.mark.parametrize("still_498", [False, True])
async def test_devices_498_refreshes_once_and_never_locks_out(monkeypatch, tmp_path, still_498):
    calls = {"devices": 0, "refresh": 0}

    async def devices(request):
        calls["devices"] += 1
        if still_498 or request.headers["authorization"] == "t":
            return web.Response(status=498, text="invalid or expired token")
        return web.json_response({"data": {"listDevices": []}})

    async def refresh(request):
        calls["refresh"] += 1
        return web.json_response({"status": 200, "data": {"accessToken": "new"}})

    server = await _serve(monkeypatch, [("GET", "/web/devices", devices), ("POST", "/user/token/refresh", refresh)])
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            if still_498:
                with pytest.raises(client.CloudError) as info:
                    await c.devices_raw()
                assert type(info.value) is client.CloudError
                c._check_usable()  # not blocked
            else:
                assert await c.devices_raw() == {"data": {"listDevices": []}}
    finally:
        await server.close()
    assert calls == {"devices": 2, "refresh": 1}


@pytest.mark.parametrize("still_498", [False, True])
async def test_ws_498_refreshes_once_and_never_locks_out(monkeypatch, tmp_path, still_498):
    calls = {"ws": 0, "refresh": 0}

    async def ws(request):
        calls["ws"] += 1
        if still_498 or request.query["token"] == "t":
            return web.Response(status=498)
        sock = web.WebSocketResponse()
        await sock.prepare(request)
        await sock.close()
        return sock

    async def refresh(request):
        calls["refresh"] += 1
        return web.json_response({"status": 200, "data": {"accessToken": "new"}})

    server = await _serve(monkeypatch, [("GET", "/websocket/", ws), ("POST", "/user/token/refresh", refresh)])
    monkeypatch.setattr(client, "WSS", str(server.make_url("/websocket/")).replace("http", "ws"))
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession() as http:
            c = CieloClient(http, path)
            if still_498:
                with pytest.raises(client.CloudError) as info:
                    await c.ws_connect()
                assert type(info.value) is client.CloudError
                c._check_usable()
            else:
                await (await c.ws_connect()).close()
    finally:
        await server.close()
    assert calls == {"ws": 2, "refresh": 1}


# ---- tokens never reach logs or status messages ---------------------------------------------------------------
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJlMTIzNDU2"


@pytest.mark.parametrize("body", [
    '{"message": "expired", "accessToken": "abc123", "refreshToken":"def456"}',
    "invalid token " + JWT,
    "GET /websocket/?sessionId=abc123&token=def456 failed",
    "Authorization: " + JWT,
    "x" * 290 + " " + JWT,  # cut off by the length limit: no half token either
])
async def test_error_body_is_redacted(monkeypatch, tmp_path, body):
    async def devices(request):
        return web.Response(status=500, text=body)

    server = await _serve(monkeypatch, [("GET", "/web/devices", devices)])
    path = await _signed_in(tmp_path)
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(client.CloudError) as info:
                await CieloClient(http, path).devices_raw()
    finally:
        await server.close()
    message = str(info.value)
    for secret in ("abc123", "def456", JWT[:8]):
        assert secret not in message
    assert "HTTP 500" in message


def test_redact_keeps_ordinary_error_text():
    for text in ('{"message": "Internal server error"}', "invalid or expired token",
                 "ClientConnectorCertificateError(ConnectionKey(host='wss.smartcielo.com', port=443))"):
        assert client.redact(text) == text
