"""The optional dashboard password. Every password here is made up for the test."""
import asyncio
import json
import warnings

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Mount
from starlette.websockets import WebSocket, WebSocketDisconnect

from hvac import cli, config, db, runner
from hvac.web import app as webapp
from hvac.web import auth

PASSWORD = "made-up-test-password"
OTHER = "another-made-up-password"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    db.connect(tmp_path / "hvac.sqlite3").close()
    return tmp_path


def make_app(data_dir):
    path = data_dir / "hvac.sqlite3"
    return webapp.create_app(runner.AppContext(conn_factory=lambda: db.connect(path), http=None, collector=None,
                                               stop=asyncio.Event()))


def client_for(app):
    return TestClient(app, raise_server_exceptions=False, follow_redirects=False)


@pytest.fixture
def client(data_dir):
    return client_for(make_app(data_dir))


def sign_in(client, password=PASSWORD, **kwargs):
    return client.post("/login", data={"password": password}, **kwargs)


def every_route(app):
    """(method, path) for every route the app has, with path parameters filled in."""
    import re

    def walk(routes):
        for route in routes:
            inner = getattr(route, "original_router", None)
            if inner is not None:
                yield from walk(inner.routes)
            elif not isinstance(route, Mount):
                for method in sorted(getattr(route, "methods", None) or {"GET"}):
                    yield method, re.sub(r"\{[^}]+\}", "1", route.path)

    return sorted(set(walk(app.routes)))


# ---- off by default -------------------------------------------------------------------------------------
def test_without_a_password_nothing_changes(client, data_dir):
    for path in ("/", "/settings", "/api/settings", "/static/app.js"):
        r = client.get(path)
        assert r.status_code == 200, path
        if path.startswith("/api/"):
            assert r.headers["referrer-policy"] == "same-origin"
            assert r.headers["cache-control"] == "no-store"
        else:
            assert r.headers["referrer-policy"] == "no-referrer"
    assert "Sign out" not in client.get("/").text
    assert client.get("/login").headers["location"] == "/"
    assert sign_in(client).headers["location"] == "/"
    assert "set-cookie" not in sign_in(client).headers
    assert not (data_dir / auth.FILE_NAME).exists()


# ---- storage --------------------------------------------------------------------------------------------
def test_password_is_stored_only_as_a_salted_hash(data_dir):
    auth.set_password(PASSWORD)
    first = (data_dir / auth.FILE_NAME).read_text(encoding="utf-8")
    assert PASSWORD not in first
    auth.set_password(PASSWORD)
    second = json.loads((data_dir / auth.FILE_NAME).read_text(encoding="utf-8"))
    first = json.loads(first)
    assert first["salt"] != second["salt"] and first["hash"] != second["hash"] and first["secret"] != second["secret"]
    assert auth.verify(PASSWORD, auth.load()) and not auth.verify(OTHER, auth.load())
    assert auth.remove_password() is True
    assert auth.load() is None and auth.remove_password() is False


# ---- everything needs a session ------------------------------------------------------------------------
def test_every_route_needs_a_session(data_dir):
    app = make_app(data_dir)
    auth.set_password(PASSWORD)
    client = client_for(app)
    routes = every_route(app)
    assert len(routes) > 60 and ("POST", "/api/sensors/reading") in routes
    for method, path in routes:
        if path == "/login":
            continue
        r = client.request(method, path)
        if path.startswith("/api/") or method not in ("GET", "HEAD"):
            assert r.status_code == 401, (method, path, r.status_code)
        else:
            assert r.status_code == 303 and r.headers["location"] == "/login", (method, path, r.status_code)


def test_downloads_static_and_unknown_paths_need_a_session(client):
    auth.set_password(PASSWORD)
    for path in ("/api/export/days.csv", "/api/attachments/1", "/api/nothing"):
        assert client.get(path).status_code == 401, path
    for path in ("/static/app.js", "/static/echarts.min.js", "/nothing", "/static/../api/settings", "/login/x"):
        assert client.get(path).status_code in (303, 401), path
    for path in ("/login", "/static/app.css", "/static/icon-192.png", "/static/manifest.json"):
        assert client.get(path).status_code == 200, path


def test_websockets_need_a_session(data_dir):
    app = make_app(data_dir)

    @app.websocket("/ws-test")
    async def echo(ws: WebSocket):
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    auth.set_password(PASSWORD)
    client = client_for(app)
    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect("/ws-test"):
            pass
    assert refused.value.code == 1008
    sign_in(client)
    with client.websocket_connect("/ws-test") as ws:
        assert ws.receive_text() == "hello"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws-test", headers={"origin": "http://localhost:3000"}):
            pass


# ---- signing in and out -------------------------------------------------------------------------------
def test_sign_in_sets_a_strict_cookie_and_sign_out_ends_it(client):
    auth.set_password(PASSWORD)
    r = sign_in(client)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and f"max-age={auth.SESSION_S}" in cookie
    page = client.get("/")
    assert page.status_code == 200 and "Sign out" in page.text
    assert page.headers["cache-control"] == "no-store"
    assert client.get("/api/settings").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/login").headers["location"] == "/"
    out = client.post("/logout")
    assert out.status_code == 303 and out.headers["location"] == "/login"
    assert client.get("/api/settings").status_code == 401


def test_wrong_password_shows_the_form_again(client):
    auth.set_password(PASSWORD)
    r = sign_in(client, OTHER)
    assert r.status_code == 401 and "not the password" in r.text and "set-cookie" not in r.headers
    assert OTHER not in r.text
    assert sign_in(client, "x" * 5000).status_code == 401
    assert client.post("/login").status_code == 401


def test_sign_in_never_redirects_elsewhere(client):
    auth.set_password(PASSWORD)
    r = client.post("/login?next=https://evil.example", data={"password": PASSWORD, "next": "//evil.example"})
    assert r.headers["location"] == "/"


def test_cross_site_sign_in_and_out_are_refused(client):
    auth.set_password(PASSWORD)
    for origin in ("https://evil.example", "null"):
        assert sign_in(client, headers={"origin": origin}).status_code == 403
    assert sign_in(client, headers={"origin": "http://testserver"}).status_code == 303
    assert client.post("/logout", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/settings").status_code == 200
    assert client.get("/logout").status_code == 405


def test_pages_with_forms_let_the_browser_send_its_origin(client):
    """Under `no-referrer` a browser posts a form with `Origin: null`, which the guard refuses."""
    auth.set_password(PASSWORD)
    assert client.get("/login").headers["referrer-policy"] == "same-origin"
    sign_in(client)
    assert client.get("/").headers["referrer-policy"] == "same-origin"


def test_unknown_host_is_refused_before_anything(client):
    auth.set_password(PASSWORD)
    for path in ("/", "/login"):
        assert client.get(path, headers={"host": "evil.example"}).status_code == 403


def test_a_program_can_sign_in_and_send_a_reading(client):
    auth.set_password(PASSWORD)
    body = {"sensor": "den", "temperature": 66.5}
    assert client.post("/api/sensors/reading", json=body).status_code == 401
    sign_in(client)
    assert client.post("/api/sensors/reading", json=body).status_code == 404   # signed in; no such thermometer yet


def test_sensor_reading_bearer_token_allows_stateless_push(data_dir):
    from hvac.sources import rooms

    app = make_app(data_dir)
    auth.set_password(PASSWORD)
    conn = db.connect(data_dir / "hvac.sqlite3")
    rooms.add(conn, "Den", "inside", "push")
    config.set_setting(conn, "sensor_token", "esp32-secret-token-99")
    conn.close()
    c = client_for(app)
    body = {"sensor": "den", "temperature": 67.2}
    assert c.post("/api/sensors/reading", json=body).status_code == 401
    assert c.post("/api/sensors/reading", json=body, headers={"Authorization": "Bearer wrong-token"}).status_code == 401
    ok = c.post("/api/sensors/reading", json=body, headers={"Authorization": "Bearer esp32-secret-token-99"})
    assert ok.status_code == 200 and ok.json()["stored"] is True
    # The sensor token grants access ONLY to POST /api/sensors/reading, never other endpoints
    assert c.get("/api/settings", headers={"Authorization": "Bearer esp32-secret-token-99"}).status_code == 401


# ---- sessions end -------------------------------------------------------------------------------------
def test_changing_the_password_ends_sessions_without_a_restart(client):
    auth.set_password(PASSWORD)
    sign_in(client)
    auth.set_password(OTHER)
    assert client.get("/api/settings").status_code == 401
    assert sign_in(client, OTHER).status_code == 303
    auth.remove_password()
    client.cookies.clear()
    assert client.get("/api/settings").status_code == 200


def test_sessions_expire(client, monkeypatch):
    auth.set_password(PASSWORD)
    now = [1_800_000_000.0]
    monkeypatch.setattr(auth, "_time", lambda: now[0])
    sign_in(client)
    now[0] += auth.SESSION_S - 10
    assert client.get("/api/settings").status_code == 200
    now[0] += 20
    assert client.get("/api/settings").status_code == 401


@pytest.mark.parametrize("value", ["", "x", "1.2.3", "99999999999.aa.bb", "9" * 500 + ".a.b", "a.b.c.d", "é.é.é"])
def test_forged_cookies_are_refused(client, value):
    auth.set_password(PASSWORD)
    header = f"{auth.COOKIE}={value}".encode("utf-8")
    assert client.get("/api/settings", headers={"cookie": header}).status_code == 401


def test_a_damaged_password_file_stays_locked_and_can_be_reset(client, data_dir):
    for text in ("", "{", "[]", '{"salt": "zz"}'):
        (data_dir / auth.FILE_NAME).write_text(text, encoding="utf-8")
        assert client.get("/api/settings").status_code == 401, text
        r = sign_in(client)
        assert r.status_code == 401 and "python -m hvac password" in r.text, text
    auth.set_password(PASSWORD)
    assert sign_in(client).status_code == 303


# ---- guessing is slowed --------------------------------------------------------------------------------
def test_repeated_wrong_passwords_are_slowed(client, monkeypatch):
    auth.set_password(PASSWORD)
    now = [1000.0]
    monkeypatch.setattr(auth, "_monotonic", lambda: now[0])
    for _ in range(auth.FREE_TRIES):
        assert sign_in(client, OTHER).status_code == 401
    r = sign_in(client)   # even the right one has to wait
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    for _ in range(20):   # keep failing: the wait grows, but never past the cap
        now[0] += auth.MAX_WAIT_S + 1
        assert sign_in(client, OTHER).status_code == 401
    assert 1 < int(sign_in(client).headers["retry-after"]) <= auth.MAX_WAIT_S
    now[0] += auth.MAX_WAIT_S + 1
    assert sign_in(client).status_code == 303
    assert sign_in(client, OTHER).status_code == 401   # a success starts the count again


def test_throttle_prunes_expired_entries_before_active_lockouts(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(auth, "_monotonic", lambda: now[0])
    t = auth.Throttle()
    for i in range(999):
        assert t.attempt(f"10.0.{i // 250}.{i % 250}") == 0
    now[0] = 2000.0  # > 900s idle for the 999 old entries
    for _ in range(auth.FREE_TRIES):
        assert t.attempt("attacker") == 0
    assert t.attempt("attacker") > 0  # attacker is actively locked out
    assert t.attempt("new-visitor") == 0  # triggers pruning of the 999 idle entries
    assert t.attempt("attacker") > 0  # active lockout was preserved, not evicted!


# ---- the command ----------------------------------------------------------------------------------------
def typed(monkeypatch, *answers):
    import getpass

    remaining = list(answers)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": remaining.pop(0))


def test_password_command_sets_and_removes(data_dir, monkeypatch, capsys):
    typed(monkeypatch, PASSWORD, PASSWORD)
    assert cli.main(["password"]) == 0
    assert auth.verify(PASSWORD, auth.load())
    assert PASSWORD not in capsys.readouterr().out
    assert cli.main(["password", "--off"]) == 0
    assert auth.load() is None
    assert cli.main(["password", "--off"]) == 0


def test_password_command_refuses_a_mismatch_or_a_short_one(data_dir, monkeypatch, capsys):
    typed(monkeypatch, PASSWORD, OTHER)
    assert cli.main(["password"]) == 1
    typed(monkeypatch, "short", "short")
    assert cli.main(["password"]) == 1
    assert auth.load() is None


def test_password_command_never_takes_the_password_as_an_argument(data_dir, capsys):
    with pytest.raises(SystemExit):
        cli.main(["password", PASSWORD])
    assert auth.load() is None


def test_password_command_will_not_echo_what_is_typed(data_dir, monkeypatch, capsys):
    import getpass

    def visible(prompt=""):
        warnings.warn("cannot hide", getpass.GetPassWarning)
        return PASSWORD

    monkeypatch.setattr(getpass, "getpass", visible)
    assert cli.main(["password"]) == 1
    assert auth.load() is None
    assert config.data_dir() == data_dir
