"""The dashboard: FastAPI + Jinja2, served by uvicorn from the runner (`web_job`).

Pages are thin HTML shells (templates/*.html + static/app.js) that draw from the JSON API, so the
page code and the API share one set of numbers. Rules every response follows:

* No NaN or None-as-text, no stack trace: JSON goes through `SafeJSONResponse` (NaN/inf become
  null), unhandled errors become a plain "internal error" body, and an analysis that refused
  shows its human-readable reason (`render_result`).
* Read-only toward the thermostat: nothing in this package talks to the cloud.
* No CDN at runtime (ECharts is vendored), no interactive docs, a strict Content-Security-Policy.
* The dashboard has no login unless the owner sets a password (`hvac.web.auth`), and it listens on
  127.0.0.1 unless the `web_host` setting (or the
  `HVAC_WEB_HOST` environment variable, used by Docker) says otherwise; writes from another
  site's page (a browser `Origin` that is not this host) are refused.
* Every request, reads included, must ask for a name the app knows in its `Host` header, so that a
  web page whose own domain name has been pointed at this PC (DNS rebinding) gets nothing. See
  `host_allowed`; further names go in the `web_allowed_hosts` setting or `HVAC_ALLOWED_HOSTS`.

Later tasks add a page with `register_router(router, ("/path", "Nav label"))` and render it with
`render_page`.
"""
from __future__ import annotations

import asyncio
import contextlib
import html
import ipaddress
import json
import logging
import os
import re
import socket
import time
from collections.abc import Callable, Iterator
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import uvicorn
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException

from hvac import bills, config, db, systems
from hvac.analysis.frames import as_utc_ts, local_day_bounds
from hvac.analysis.stats import AnalysisResult, _clean
from hvac.web import auth

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent
DEFAULT_TZ = "America/New_York"
JSON_BODY_LIMIT = 1024 * 1024                # every write except an attachment upload
SMARTHUB_CSV_LIMIT = 10 * 1024 * 1024        # utility hourly/daily usage CSV export
MAX_UPLOAD_BYTES = 25 * 1024 * 1024          # one attachment
UPLOAD_PATH = re.compile(r"^/api/(log/\d+/attachments|setup/import-csv|systems/\d+/import|sensors/import)$")
UPLOAD_OVERHEAD = 1024 * 1024                # multipart framing allowed on top of the file itself
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


# ---- JSON that can never carry NaN ---------------------------------------------------------------
class SafeJSONResponse(JSONResponse):
    """Strict JSON: NaN/inf/NaT/NA become null, timestamps become ISO strings, numpy scalars Python ones."""

    def render(self, content) -> bytes:
        text = json.dumps(_clean(content), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        return text.encode("utf-8", "replace")   # a lone surrogate echoed back must not crash the answer


def _intervals(intervals: dict) -> dict:
    """Intervals with both ends finite, as [lo, hi] lists."""
    out = {}
    for key, (lo, hi) in intervals.items():
        pair = [_clean(lo), _clean(hi)]
        if all(isinstance(x, (int, float)) for x in pair):
            out[str(key)] = pair
    return out


def _early(result: AnalysisResult) -> dict | None:
    """An early estimate (fitted on fewer days than a full result needs): ``{"days_have", "days_needed"}``, else None."""
    d = result.details if isinstance(result.details, dict) else {}
    if not d.get("early"):
        return None
    have, need = _clean(d.get("days_have")), _clean(d.get("days_needed"))
    return {"days_have": int(have) if isinstance(have, (int, float)) else None,
            "days_needed": int(need) if isinstance(need, (int, float)) else None}


def render_result(result: AnalysisResult | None) -> dict:
    """An analysis result as the pages show it: values with intervals and a grade, or the reason it
    refused. ``message`` is the line to display for a refusal ("not enough data yet: ...")."""
    if result is None:
        reason = "this analysis has not run yet"
    elif not result.ok:
        reason = (result.refusal or "").strip() or "no reason was given"
    else:
        return {
            "ok": True,
            "refusal": None,
            "message": None,
            "values": _clean(result.values),
            "intervals": _intervals(result.intervals),
            "grade": result.grade,
            "n": int(result.n),
            "early": _early(result),
        }
    message = reason if reason.lower().startswith("not enough data") else f"not enough data yet: {reason}"
    return {
        "ok": False, "refusal": reason, "message": message, "values": {}, "intervals": {},
        "grade": "insufficient", "n": int(result.n) if result is not None else 0, "early": None,
    }


# ---- per-request helpers -----------------------------------------------------------------------
# what belongs to the home; everything else shows the heat pump picked at the top of the page
_HOME_API = ("/api/settings", "/api/setup", "/api/systems", "/api/sensors", "/api/bills", "/api/house",
             "/api/alerts", "/api/control", "/api/log", "/api/attachments", "/api/tags")
_PICKED_PAGES = ("/power", "/report")   # pages whose first render reads the picked heat pump's data


def chosen_system(request: Request) -> int:
    value = request.query_params.get("system") or request.cookies.get("system") or "1"
    return int(value) if value.isascii() and value.isdigit() and len(value) < 4 else 1


def served_system(request: Request) -> int:
    """The heat pump whose database answers this request (1: the home's)."""
    number, path = chosen_system(request), request.url.path
    if number == 1 or path.startswith(_HOME_API) or not (path.startswith("/api/") or path in _PICKED_PAGES):
        return 1
    ctx = request.app.state.ctx
    main = ctx.conn_factory() if ctx is not None else db.connect()
    try:
        return number if systems.get(main, number) is not None else 1
    finally:
        main.close()


def connection_factory(request: Request) -> Callable:
    """A way to open the database this request reads: the home's, or the picked heat pump's."""
    ctx = request.app.state.ctx
    base = ctx.conn_factory if ctx is not None else db.connect
    number = served_system(request)
    if number == 1:
        return base

    def open_picked():
        main = base()
        if systems.get(main, number) is None:
            return main
        try:
            return systems.open_system(main, number)
        finally:
            main.close()

    return open_picked


@contextlib.contextmanager
def main_session(request: Request) -> Iterator:
    """The home's database, whichever heat pump is picked."""
    ctx = request.app.state.ctx
    conn = ctx.conn_factory() if ctx is not None else db.connect()
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def db_session(request: Request) -> Iterator:
    """A database connection for the length of one request (opened in the thread that uses it)."""
    conn = connection_factory(request)()
    try:
        yield conn
    finally:
        conn.close()


def now_utc(request: Request) -> pd.Timestamp:
    return as_utc_ts(request.app.state.now())


def get_tz(conn) -> ZoneInfo:
    name = config.get_setting(conn, "tz") or DEFAULT_TZ
    try:
        return ZoneInfo(name)
    except Exception:
        log.warning("invalid tz setting %r; using %s", name, DEFAULT_TZ)
        return ZoneInfo(DEFAULT_TZ)


def epoch_ms(ts) -> int | None:
    if ts is None or ts is pd.NaT or pd.isna(ts):
        return None
    return int(as_utc_ts(ts).timestamp() * 1000)


_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_YEARS = (1900, 2200)   # outside this, date arithmetic (a day earlier, 90 days back) can leave the calendar


def parse_when(value: str, tz: ZoneInfo, name: str, *, end: bool = False) -> pd.Timestamp:
    """A query-string time as a UTC instant. A bare date means that local day (its start, or for an
    ``end`` its end); a time without an offset is local; anything unreadable is a 422."""
    text = value.strip()
    try:
        if text[:4].isdigit() and not _YEARS[0] <= int(text[:4]) <= _YEARS[1]:
            raise ValueError("year out of range")
        if _DATE_ONLY.match(text):
            a, b = local_day_bounds(date.fromisoformat(text), tz)
            return b if end else a
        t = pd.Timestamp(datetime.fromisoformat(text))
        if t.tzinfo is None:
            t = t.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
        return t.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(422, f"{name}: could not read {text[:40]!r} as a date or time (use YYYY-MM-DD or an ISO time)") from None


def time_range(
    request: Request, conn, start: str | None, end: str | None, default_days: int, until_end_of_today: bool = False
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end] as UTC instants. Defaults: ``default_days`` back from now (or to the end of today)."""
    tz = get_tz(conn)
    now = now_utc(request)
    t_end = parse_when(end, tz, "end", end=True) if end else (
        local_day_bounds(now.tz_convert(tz).date(), tz)[1] if until_end_of_today else now
    )
    t_start = parse_when(start, tz, "start") if start else t_end - pd.Timedelta(days=default_days)
    if t_start >= t_end:
        raise HTTPException(422, "start must be before end")
    return t_start, t_end


def valid_date(value) -> str:
    """A real calendar date as YYYY-MM-DD, else a 422."""
    if isinstance(value, str) and _DATE_ONLY.match(value.strip()):
        try:
            day = date.fromisoformat(value.strip())
            if _YEARS[0] <= day.year <= _YEARS[1]:
                return day.isoformat()
        except ValueError:
            pass
    raise HTTPException(422, "date must be a real calendar date written YYYY-MM-DD")


# ---- page and router registry ---------------------------------------------------------------------
_ROUTERS: list[APIRouter] = []
_PAGES: list[tuple[str, str]] = []


def register_router(router: APIRouter, page: tuple[str, str] | None = None) -> None:
    """Add a router to every app made by `create_app`; ``page`` = (path, nav label) adds a nav entry."""
    if router not in _ROUTERS:
        _ROUTERS.append(router)
    if page is not None and page not in _PAGES:
        _PAGES.append(page)


def registered_pages() -> list[tuple[str, str]]:
    return list(_PAGES)


# The menu: five groups; a page no group lists joins the last one.
_GROUPS = [
    ("Now", ["/"]),
    ("History", ["/timeline", "/days", "/log"]),
    ("House", ["/performance", "/rooms", "/sun", "/humidity", "/house", "/compare", "/whatif"]),
    ("Equipment", ["/equipment", "/cold", "/setbacks", "/systems", "/heatpump", "/power"]),
    ("Setup", ["/setup", "/settings", "/bills", "/health"]),
]


def nav_groups(path: str) -> list[dict]:
    """The menu for the page at ``path``: each group's label, its pages and whether ``path`` is in it."""
    labels = dict(_PAGES)
    listed = {href for _, hrefs in _GROUPS for href in hrefs}
    out = []
    for label, hrefs in _GROUPS:
        if label == _GROUPS[-1][0]:
            hrefs = hrefs + [p for p in labels if p not in listed]
        pages = [(href, labels[href]) for href in hrefs if href in labels]
        if pages:
            out.append({"label": label, "pages": pages, "active": any(href == path for href, _ in pages)})
    return out


def render_page(request: Request, template: str, title: str, **extra) -> HTMLResponse:
    with main_session(request) as conn:
        tz = get_tz(conn).key
        listed = [{"id": s["id"], "name": s["name"]} for s in systems.all_systems(conn)]
        unseen = config.get_setting(conn, "unseen_heat")
    picked = chosen_system(request)
    context = {
        "systems": listed, "picked": picked if any(s["id"] == picked for s in listed) else 1, "unseen": unseen,
        "nav": nav_groups(request.url.path), "title": title, "tz": tz, "path": request.url.path,
        "page": template.removesuffix(".html"), "password_set": auth.load() is not None,
        "demo": getattr(request.app.state, "demo", False), **extra,
    }
    return request.app.state.templates.TemplateResponse(request, template, context)


def _page(path: str, template: str, label: str, title: str) -> None:
    router = APIRouter()

    @router.get(path, response_class=HTMLResponse, include_in_schema=False, name=f"page_{template}")
    def show(request: Request):
        return render_page(request, template, title)

    register_router(router, (path, label))


_page("/", "now.html", "Now", "Now")
_page("/timeline", "timeline.html", "Timeline", "Timeline")
_page("/days", "days.html", "Days", "Days")
_page("/log", "log.html", "Log", "House log")
_page("/health", "health.html", "Data health", "Data health")
_page("/settings", "settings.html", "Settings", "Settings")


# ---- which host names are answered -----------------------------------------------------------------
_HOST_HEADER = re.compile(r"^(\[[0-9A-Fa-f:.%A-Za-z]+\]|[^\[\]:/@\\?#\s]+)(:\d{1,5})?$")


def _host_name(header: str) -> str | None:
    """The name in a Host header, lower-cased, without port, brackets or final dot; None if it is not one."""
    m = _HOST_HEADER.match(header)
    return None if m is None else m[1].strip("[]").lower().rstrip(".") or None


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def host_allowed(header: str, configured: Callable[[], list[str]]) -> bool:
    """Whether a request that asks for ``header`` is answered: an IP address (which cannot be rebound), localhost,
    this PC's own name, a Tailscale ``*.ts.net`` name, or one of ``configured`` (only looked up if needed)."""
    name = _host_name(header)
    if name is None:
        return False
    own = socket.gethostname().lower()
    if name == "localhost" or _is_ip(name) or name.endswith(".ts.net") or name in (own, f"{own}.local"):
        return True
    return any(name == entry or (entry.startswith("*.") and name.endswith(entry[1:])) for entry in configured())


def _configured_hosts(ctx) -> list[str]:
    """Names from the environment and the settings `web_allowed_hosts`, `dashboard_url` and `web_host`."""
    listed = [os.environ.get("HVAC_ALLOWED_HOSTS", ""), os.environ.get("HVAC_WEB_HOST", "")]
    conn = ctx.conn_factory() if ctx is not None else db.connect()
    try:
        listed += [config.get_setting(conn, "web_allowed_hosts"), config.get_setting(conn, "web_host")]
        url = config.get_setting(conn, "dashboard_url")
    finally:
        conn.close()
    try:
        listed.append(urlparse(url).hostname or "")
    except ValueError:
        pass
    out = []
    for entry in re.split(r"[,\s]+", ",".join(listed).lower()):
        entry = re.sub(r":\d+$", "", entry).rstrip(".")
        if entry:
            out.append(entry)
    return out


def _refused_host(header: str) -> str:
    shown = re.sub(r"[^A-Za-z0-9.:_\[\]-]", "?", header[:100])
    name = _host_name(header) or "the-name"
    name = re.sub(r"[^a-z0-9._-]", "", name)[:100]
    return (f"This dashboard does not answer to the name '{shown}'. Open it by its IP address or as "
            f"http://localhost:8765. To allow the name, set the environment variable HVAC_ALLOWED_HOSTS={name} "
            "(Docker: under 'environment' in docker-compose.yml) and restart, or run "
            f"python -m hvac settings set web_allowed_hosts {name} (separate several names with commas).")


def _normalize_host_port(netloc: str, scheme: str) -> str:
    """Lower-case host[:port], removing the default :80 (http) or :443 (https) port."""
    value = netloc.strip().lower()
    if not value:
        return ""
    default_port = ":443" if scheme == "https" else ":80" if scheme == "http" else ""
    if default_port and value.endswith(default_port):
        host_part = value[:-len(default_port)]
        if host_part and (host_part.endswith("]") or ":" not in host_part):
            return host_part
    return value


def origin_matches_host(origin: str, host: str) -> bool:
    """True when ``Origin`` refers to the same host and port as ``Host`` (normalizing default :80/:443)."""
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        return False
    norm_origin = _normalize_host_port(parsed.netloc, scheme)
    norm_host = _normalize_host_port(host, scheme)
    return bool(norm_origin) and norm_origin == norm_host


# ---- security and size guard ------------------------------------------------------------------------
class _Guard:
    """Pure ASGI middleware: refuses requests for a host name it does not know and writes from another site, caps
    request bodies (streamed, so an oversize upload is cut off instead of buffered whole), adds the security
    headers, and logs slow requests (>500 ms) and 5xx responses."""

    def __init__(self, app, hosts: Callable[[], list[str]] = list):
        self.app = app
        self.hosts = hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.monotonic()
        status_code = 0
        exceeded = False
        method = scope.get("method", "")
        path = scope.get("path", "")

        async def send_with_headers(message):
            nonlocal status_code
            if exceeded and not final:
                return  # the app is failing because we cut its body off; its response is replaced by ours
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 0))
                h = MutableHeaders(scope=message)
                h.setdefault("X-Content-Type-Options", "nosniff")
                h.setdefault("Content-Security-Policy", _CSP)
                if path.startswith("/api/"):
                    h.setdefault("Cache-Control", "no-store")
                    h.setdefault("Referrer-Policy", "same-origin")
                else:
                    h.setdefault("Referrer-Policy", "no-referrer")
                if path.startswith("/static/"):
                    h.setdefault("Cache-Control", "no-cache")   # ask again each time, so an update is seen at once
            await send(message)

        final = False

        async def refuse(status: int, detail: str):
            nonlocal final
            final = True
            await SafeJSONResponse({"detail": detail}, status_code=status, headers={"Connection": "close"})(scope, receive, send_with_headers)

        wrapped = receive
        headers = Headers(scope=scope)
        asked = headers.getlist("host")
        if len(asked) != 1 or not host_allowed(asked[0], self.hosts):
            await refuse(403, _refused_host(asked[0] if asked else ""))
            return
        if method not in _SAFE_METHODS:
            if headers.get("sec-fetch-site", "").lower() == "cross-site":
                await refuse(403, "cross-site request refused")
                return
            origin = headers.get("origin")
            if origin is not None and not origin_matches_host(origin, headers.get("host", "")):
                await refuse(403, "cross-site request refused")
                return
            limit = MAX_UPLOAD_BYTES + UPLOAD_OVERHEAD if UPLOAD_PATH.match(path) else JSON_BODY_LIMIT
            if path == "/api/bills/read":   # a bill PDF (hvac.bills refuses anything over its own limit)
                limit = bills.MAX_PDF_BYTES + UPLOAD_OVERHEAD
            elif path == "/api/bills/smarthub":
                limit = SMARTHUB_CSV_LIMIT + UPLOAD_OVERHEAD
            declared = headers.get("content-length", "")
            if declared.isdigit() and int(declared) > limit:
                await refuse(413, "request body too large")
                return
            counted = 0

            async def limited():
                nonlocal counted, exceeded
                if exceeded:
                    return {"type": "http.disconnect"}
                message = await receive()
                if message["type"] == "http.request":
                    counted += len(message.get("body", b""))
                    if counted > limit:
                        exceeded = True  # stop reading; whatever the app does next is discarded
                        return {"type": "http.disconnect"}
                return message

            wrapped = limited

        try:
            await self.app(scope, wrapped, send_with_headers)
        except Exception:
            if not exceeded:
                status_code = status_code or 500
                raise
        finally:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if status_code >= 500:
                log.error("5xx response: %s %s -> %d (%.0f ms)", method, path, status_code, elapsed_ms)
            elif elapsed_ms > 500.0 and path != "/api/events":
                log.warning("slow request: %s %s -> %d (%.0f ms)", method, path, status_code, elapsed_ms)
        if exceeded:
            await refuse(413, "request body too large")


# ---- the app --------------------------------------------------------------------------------------------
def _is_api(request: Request) -> bool:
    return request.url.path.startswith("/api/")


def _error_page(status: int, message: str) -> HTMLResponse:
    text = html.escape(message)
    return HTMLResponse(
        f'<!doctype html><meta charset="utf-8"><title>{status}</title>'
        f'<link rel="stylesheet" href="/static/app.css"><main class="error"><h1>{status}</h1><p>{text}</p>'
        '<p><a href="/">Back to Now</a></p></main>',
        status_code=status,
    )


def create_app(ctx=None, now: Callable[[], datetime] | None = None) -> FastAPI:
    """The dashboard for an `AppContext` (None: open the default database per request).
    ``now`` replaces the clock (tests)."""
    from hvac.web import api_systems  # noqa: F401  (the Heat pumps page)
    from hvac.web import api_house  # noqa: F401  (the Your house page)
    from hvac.web import api_sensors  # noqa: F401  (the Rooms page)
    from hvac.web import api_core, api_humidity, api_log, api_performance  # noqa: F401  (importing registers their routers)
    from hvac.web import api_setbacks  # noqa: F401
    from hvac.web import api_sun  # noqa: F401
    from hvac.web import api_equipment  # noqa: F401
    from hvac.web import api_control  # noqa: F401
    from hvac.web import api_cold  # noqa: F401
    from hvac.web import api_compare  # noqa: F401
    from hvac.web import api_whatif  # noqa: F401
    from hvac.web import api_rail  # noqa: F401
    from hvac.web import api_heatpump  # noqa: F401
    from hvac.web import api_setup  # noqa: F401  (connections)
    from hvac.web import api_bills  # noqa: F401  (the Electric bills page)
    from hvac.web import api_power  # noqa: F401  (the Power and cost page)
    from hvac.web import api_backup  # noqa: F401  (Setup: download a backup)

    app = FastAPI(
        title="HVAC Insight", docs_url=None, redoc_url=None, openapi_url=None, default_response_class=SafeJSONResponse
    )
    app.state.ctx = ctx
    app.state.now = now or (lambda: datetime.now(timezone.utc))
    app.state.templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))
    from hvac.web.jobs import Jobs
    app.state.jobs = Jobs()   # one background worker for the slow pages (compare, what-if)
    for router in _ROUTERS:
        app.include_router(router)
    app.include_router(auth.router)

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"ok": True}

    app.state.throttle = auth.Throttle()
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if _is_api(request):
            return SafeJSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)
        return _error_page(exc.status_code, "Page not found." if exc.status_code == 404 else str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        parts = [f"{'.'.join(str(p) for p in e['loc'][1:]) or e['loc'][0]}: {e['msg']}" for e in exc.errors()]
        return SafeJSONResponse({"detail": "; ".join(parts)[:300] or "invalid request"}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        if _is_api(request):
            return SafeJSONResponse({"detail": "internal error; see the log"}, status_code=500)
        return _error_page(500, "Something went wrong; the details are in the log.")

    @app.exception_handler(OverflowError)
    @app.exception_handler(UnicodeEncodeError)
    async def unusable_value(request: Request, exc: Exception):   # a 400-digit number or id, a lone surrogate
        log.info("unusable value on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return SafeJSONResponse({"detail": "a number is too large, or a text is not valid Unicode"}, status_code=422)

    app.add_middleware(auth.RequireLogin)   # added first, so `_Guard` runs before it
    app.add_middleware(_Guard, hosts=lambda: _configured_hosts(ctx))
    return app


# ---- serving from the runner -------------------------------------------------------------------------
def bind_address(conn) -> tuple[str, int]:
    """Host and port to serve on: env HVAC_WEB_HOST (Docker) or the `web_host` setting (default
    127.0.0.1), and the `web_port` setting (default 8765)."""
    host = (os.environ.get("HVAC_WEB_HOST") or config.get_setting(conn, "web_host") or "127.0.0.1").strip()
    try:
        port = int(config.get_setting(conn, "web_port"))
    except ValueError:
        port = int(config.DEFAULTS["web_port"])
    return host, port


def can_listen(host: str) -> bool:
    """Whether this PC can serve on ``host``: an address of its own (or 0.0.0.0 / ::), or a name for one."""
    if re.fullmatch(r"[\d.]+", host) and not _is_ip(host):
        return False   # "127.0.0" would be read as some other address
    try:
        found = socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except (OSError, UnicodeError):
        return False
    for family, kind, proto, _, address in found:
        try:
            with socket.socket(family, kind, proto) as s:
                s.bind(address)
                return True
        except OSError:
            continue
    return False


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        yield  # the runner owns Ctrl+C / SIGTERM; it sets ctx.stop and web_job asks this server to exit


_RECHECK_HOST_S = 60


async def web_job(ctx) -> None:
    """Runner job: serve the dashboard until ``ctx.stop`` is set, then shut the server down cleanly.
    A port that cannot be bound raises RuntimeError, so the supervisor logs it and retries later. An address this PC
    does not have (a typo, or a network that is not up yet) does not lock the owner out: the dashboard is served on
    127.0.0.1, and restarted once the address appears."""
    conn = ctx.conn_factory()
    try:
        host, port = bind_address(conn)
    finally:
        conn.close()
    wanted = None
    if not await asyncio.to_thread(can_listen, host):
        log.error("web_host %r is not an address of this computer; serving on 127.0.0.1 only. Fix it on the Settings "
                  "page or with: python -m hvac settings set web_host 127.0.0.1", host)
        wanted, host = host, "127.0.0.1"
    app_instance = create_app(ctx)
    trusted_proxies = os.environ.get("HVAC_TRUSTED_PROXIES", "").strip()
    cfg = uvicorn.Config(
        app_instance, host=host, port=port, log_config=None, access_log=False, lifespan="off", ws="none",
        timeout_graceful_shutdown=3,
        proxy_headers=bool(trusted_proxies),
        forwarded_allow_ips=trusted_proxies or "127.0.0.1",
    )
    server = _Server(cfg)

    async def serve() -> None:
        try:
            await server.serve()
        except SystemExit:  # uvicorn exits the process when it cannot bind; keep that to this job
            raise RuntimeError(f"could not start the web server on {host}:{port} (is the port in use?)") from None

    task = asyncio.create_task(serve(), name="web-server")
    waiter = asyncio.create_task(ctx.stop.wait())
    appeared = False
    try:
        while True:
            done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED,
                                         timeout=None if wanted is None else _RECHECK_HOST_S)
            if done:
                break
            if await asyncio.to_thread(can_listen, wanted):
                appeared = True
                break
    except asyncio.CancelledError:
        server.should_exit = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    finally:
        waiter.cancel()
        app_instance.state.jobs.shutdown()
    server.should_exit = True
    await task
    if appeared:
        raise RuntimeError(f"{wanted} is available now; restarting the web server to serve on it")
