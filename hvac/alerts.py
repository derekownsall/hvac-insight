"""Phone alerts: a small rules registry, de-duplication, cooldowns and ntfy delivery (spec section 7).

A rule looks at a `RuleContext` and returns the alerts that are true right now. `evaluate` decides what
actually goes out:

* one notification per *episode*: while a condition stays true after it was announced, nothing more is
  sent; the rule is "active" (kept in the `setting` table as ``alert_active:<kind>``) until it returns
  nothing again;
* a cooldown on top: a condition that clears and comes back sooner than the rule's cooldown is not
  announced a second time;
* muted kinds (setting ``alerts_muted``) are recorded with ``muted=1`` and never sent;
* a rule may have a ``resolve_fn``; when an active rule's condition is gone it returns the "all clear";
* an all-clear that cannot be sent is retried, and does not stop the same condition from being announced again;
* a connection outage that could not be sent and ended meanwhile is reported late.

Nothing here talks to the thermostat cloud: the only network call is the POST to the ntfy server.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import aiohttp
import numpy as np
import pandas as pd

from hvac import config
from hvac.analysis.frames import load_samples
from hvac.collector import CLOCK_SLACK_S, offline_since

log = logging.getLogger(__name__)

CHECK_EVERY_S = 300
NTFY_TIMEOUT_S = 15
FAILED_ROW_EVERY_S = 3600  # an undeliverable alert is retried every run but written to the history this often

HEAT_WINDOW_MIN = 45
BEHIND_BY_F = 2.0
RECOVERY_SUPPRESS_MIN = 90
WEATHER_STALE_S = 6 * 3600
ANALYSIS_STALE_S = 36 * 3600
ANALYSIS_MIN_SAMPLE_SPAN_S = 3 * 86400
SILENT_AFTER_S = 20 * 60
PARSE_ERRORS_PER_HOUR = 10
HUMID_HIGH, HUMID_HIGH_H = 60.0, 24
HUMID_LOW, HUMID_LOW_H = 25.0, 48
FRESH_S = 10 * 60  # a window is only "known" if the thermostat was heard from this recently
LATE_KINDS = ("connection_down",)   # reported afterwards if they could not be sent while true
LATE_MAX_S = 7 * 86400


@dataclass
class Alert:
    kind: str
    title: str
    message: str
    priority: int = 3
    click_path: str = "/"


@dataclass
class RuleContext:
    conn: sqlite3.Connection
    now: datetime
    samples_24h: pd.DataFrame
    collector_status: dict
    settings: dict
    samples_48h: pd.DataFrame | None = None  # only the 48-hour dryness rule needs it
    _pending_settings: dict[str, str] | None = None  # deferred writes collected during read-only compute_outcomes()


@dataclass
class Rule:
    kind: str
    fn: Callable[[RuleContext], list[Alert]]
    cooldown_s: int
    resolve_fn: Callable[[RuleContext], Alert | None] | None = None


RULES: dict[str, Rule] = {}


def register_rule(
    kind: str,
    fn: Callable[[RuleContext], list[Alert]],
    cooldown_s: int,
    resolve_fn: Callable[[RuleContext], Alert | None] | None = None,
) -> None:
    RULES[kind] = Rule(kind, fn, cooldown_s, resolve_fn)


# ---- delivery ----------------------------------------------------------------------------------------
_TAGS = {"falling_behind": "warning,thermometer", "connection_down": "rotating_light", "connection_restored": "white_check_mark",
         "humidity": "droplet", "test": "bell"}
_warned_no_topic = False


def _safe_zone(name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo((name or "").strip() or "America/New_York")
    except Exception:
        return ZoneInfo("America/New_York")


def _safe_header_title(title: str) -> str:
    """Sanitize and ASCII-encode the ntfy Title header so aiohttp never raises UnicodeEncodeError."""
    s = (title or "").replace("\u2014", "-").replace("\u2013", "-").replace("\u2212", "-")
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\r", " ").replace("\n", " ")
    return s.encode("ascii", errors="ignore").decode("ascii").strip() or "HVAC Insight alert"


async def send_ntfy(http, server: str, topic: str, alert: Alert, dashboard_url: str) -> bool:
    """POST the alert to ``{server}/{topic}``. False (never an exception) if there is no topic or it fails."""
    global _warned_no_topic
    if not topic:
        if not _warned_no_topic:
            log.warning("no ntfy topic is set, so phone alerts are not sent (Settings > ntfy topic)")
            _warned_no_topic = True
        return False
    headers = {
        "Title": _safe_header_title(alert.title),
        "Priority": str(alert.priority),
        "Tags": _TAGS.get(alert.kind, "house"),
        "Click": dashboard_url.rstrip("/") + alert.click_path,
    }
    post_kwargs: dict = {
        "data": alert.message.encode("utf-8"),
        "headers": headers,
        "timeout": aiohttp.ClientTimeout(total=NTFY_TIMEOUT_S),
        "allow_redirects": False,
    }
    try:
        sig = inspect.signature(http.post)
        if "allow_redirects" not in sig.parameters and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            post_kwargs.pop("allow_redirects", None)
    except (TypeError, ValueError):
        pass
    try:
        async with http.post(f"{server.rstrip('/')}/{topic}", **post_kwargs) as resp:
            if resp.status < 300:
                return True
            log.warning("ntfy answered %s for alert %r", resp.status, alert.kind)
    except (aiohttp.ClientError, TimeoutError, OSError, UnicodeError) as exc:
        log.warning("could not send alert %r to ntfy: %s", alert.kind, fmt_exc(exc))
    return False


def fmt_exc(exc: BaseException) -> str:
    """Format an exception cleanly even when ``str(exc)`` is empty (e.g. ``TimeoutError()``)."""
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


# ---- bookkeeping in the database ---------------------------------------------------------------------
def _active_key(kind: str) -> str:
    return f"alert_active:{kind}"


def _is_active(conn: sqlite3.Connection, kind: str) -> bool:
    return config.get_setting(conn, _active_key(kind)) == "1"


def _set_active(conn: sqlite3.Connection, kind: str, active: bool) -> None:
    config.set_setting(conn, _active_key(kind), "1" if active else "")


def _record(conn: sqlite3.Connection, alert: Alert, ts: int, sent: bool, muted: bool) -> None:
    with conn:
        conn.execute(
            "INSERT INTO alert(kind, ts, message, sent, muted) VALUES (?,?,?,?,?)",
            (alert.kind, ts, f"{alert.title}: {alert.message}", int(sent), int(muted)),
        )


def _in_cooldown(conn: sqlite3.Connection, kind: str, now_s: int, cooldown_s: int, *, has_topic: bool = True) -> bool:
    if has_topic:
        row = conn.execute(
            "SELECT 1 FROM alert WHERE kind = ? AND ts > ? AND ts <= ? AND (sent = 1 OR muted = 1) LIMIT 1",
            (kind, now_s - cooldown_s, now_s),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT 1 FROM alert WHERE kind = ? AND ts > ? AND ts <= ? LIMIT 1",
            (kind, now_s - cooldown_s, now_s),
        ).fetchone()
    return row is not None


def _recently_failed(conn: sqlite3.Connection, kind: str, now_s: int) -> bool:
    row = conn.execute("SELECT sent, muted, ts FROM alert WHERE kind = ? ORDER BY id DESC LIMIT 1", (kind,)).fetchone()
    return row is not None and not row["sent"] and not row["muted"] and 0 <= now_s - row["ts"] < FAILED_ROW_EVERY_S


def _cleared_key(kind: str) -> str:   # the condition is gone but its all-clear has not been sent yet
    return f"alert_cleared:{kind}"


def _late_key(kind: str) -> str:      # an alert that could not be sent: "<first failure ts>|<message>"
    return f"alert_undelivered:{kind}"


async def _send_late(conn: sqlite3.Connection, ctx: RuleContext, http, rule_kind: str) -> Alert | None:
    """The condition is over and was never announced: say that it happened."""
    since, _, message = config.get_setting(conn, _late_key(rule_kind)).partition("|")
    if not since.isdigit() or int(ctx.now.timestamp()) - int(since) > LATE_MAX_S:
        config.set_setting(conn, _late_key(rule_kind), "")
        return None
    zone = _safe_zone(ctx.settings.get("tz"))
    when = datetime.fromtimestamp(int(since), zone).strftime("%a %b %d %H:%M")
    late = Alert("connection_restored", "Data connection was down",
                 f"From about {when}: {message} It is working again. (This alert is delivered late: it could not be "
                 "sent at the time.)", priority=3, click_path="/health")
    if not await _deliver(conn, ctx, http, late, rule_kind):
        return None
    config.set_setting(conn, _late_key(rule_kind), "")
    return late


def muted_kinds(settings: dict) -> set[str]:
    return {k.strip().lower() for k in str(settings.get("alerts_muted") or "").split(",") if k.strip()}


async def _deliver(conn: sqlite3.Connection, ctx: RuleContext, http, alert: Alert, rule_kind: str) -> bool:
    """Send (or mute) one alert and write its row. True if the episode counts as announced."""
    now_s = int(ctx.now.timestamp())
    s = ctx.settings
    muted = muted_kinds(s)
    if "all" in muted or rule_kind.lower() in muted or alert.kind.lower() in muted:
        _record(conn, alert, now_s, sent=False, muted=True)
        return True
    sent = await send_ntfy(http, s.get("ntfy_server", ""), s.get("ntfy_topic", ""), alert, s.get("dashboard_url", ""))
    if sent:
        _record(conn, alert, now_s, sent=True, muted=False)
        config.set_setting(conn, "ntfy_last_error", "")
        return True
    if not s.get("ntfy_topic"):
        _record(conn, alert, now_s, sent=False, muted=False)  # nowhere to send it: do not retry every run
        return True
    config.set_setting(conn, "ntfy_last_error", f"Could not deliver {alert.kind} alert via {s.get('ntfy_server') or 'ntfy'}")
    if not _recently_failed(conn, alert.kind, now_s):
        _record(conn, alert, now_s, sent=False, muted=False)
    return False  # try again at the next run


def _rule_outcome(ctx: RuleContext, rule, active: bool) -> tuple[list[Alert] | None, Alert | None, bool]:
    """Run one rule: (alerts, all-clear alert, all-clear check failed). ``alerts`` is None if the rule crashed.
    Pure reading, no sending: it can run in a worker thread with its own database connection."""
    try:
        alerts = rule.fn(ctx)
    except Exception:
        log.exception("alert rule %r failed", rule.kind)
        return None, None, False
    if alerts is None or alerts or not active or not rule.resolve_fn:
        return alerts, None, False
    try:
        return alerts, rule.resolve_fn(ctx), False
    except Exception:
        log.exception("alert rule %r could not check that it cleared", rule.kind)
        return alerts, None, True


def compute_outcomes(conn: sqlite3.Connection, ctx: RuleContext) -> dict[str, tuple[list[Alert] | None, Alert | None, bool]]:
    """Every rule's outcome (see ``_rule_outcome``). ``ctx.conn`` and ``conn`` must belong to the calling thread.
    Strictly read-only: any setting caches computed by rules are staged in ``ctx._pending_settings`` for ``evaluate``."""
    if isinstance(ctx, RuleContext) and ctx._pending_settings is None:
        ctx._pending_settings = {}
    return {rule.kind: _rule_outcome(ctx, rule, _is_active(conn, rule.kind) or bool(config.get_setting(conn, _late_key(rule.kind))))
            for rule in list(RULES.values())}


def _reannounce_unsent(conn: sqlite3.Connection, ctx: RuleContext) -> None:
    """When a topic has been set since an episode was recorded with nowhere to send it (the history shows it as
    "not sent"), end that episode, so a condition that is still true is announced now instead of never."""
    if not ctx.settings.get("ntfy_topic"):
        return
    for kind in list(RULES):
        if not _is_active(conn, kind):
            continue
        row = conn.execute("SELECT sent, muted FROM alert WHERE kind = ? ORDER BY id DESC LIMIT 1", (kind,)).fetchone()
        if row is not None and not row["sent"] and not row["muted"]:
            _set_active(conn, kind, False)


async def evaluate(
    conn: sqlite3.Connection,
    ctx: RuleContext,
    http,
    outcomes: dict | None = None,
    *,
    send_digest: bool = True,
    system_name: str | None = None,
) -> list[Alert]:
    """Run every rule; return the alerts announced (sent or muted) in this run. ``outcomes``: the result of
    ``compute_outcomes`` made elsewhere (the alert job computes in a worker thread so the collector's event loop
    is not held up); otherwise the rules run here."""
    announced: list[Alert] = []
    now_s = int(ctx.now.timestamp())
    _reannounce_unsent(conn, ctx)
    if outcomes is None:
        outcomes = compute_outcomes(conn, ctx)
    pending = getattr(ctx, "_pending_settings", None)
    if isinstance(pending, dict) and pending:
        for k, v in list(pending.items()):
            config.set_setting(conn, k, v)
        pending.clear()
    for rule in list(RULES.values()):
        if rule.kind not in outcomes:
            continue
        alerts, all_clear, resolve_failed = outcomes[rule.kind]
        if alerts is None:
            continue  # the rule crashed (logged)
        if system_name and all_clear is not None:
            all_clear = replace(all_clear, title=f"{system_name}: {all_clear.title}")
        active = _is_active(conn, rule.kind)
        if not alerts:
            if active:
                if resolve_failed:
                    continue
                if all_clear is not None:
                    if await _deliver(conn, ctx, http, all_clear, rule.kind):
                        announced.append(all_clear)
                        _set_active(conn, rule.kind, False)
                        config.set_setting(conn, _cleared_key(rule.kind), "")
                    else:
                        config.set_setting(conn, _cleared_key(rule.kind), "1")
                else:
                    _set_active(conn, rule.kind, False)
                    config.set_setting(conn, _cleared_key(rule.kind), "")
            elif all_clear is not None and rule.kind in LATE_KINDS:
                late = await _send_late(conn, ctx, http, rule.kind)
                if late is not None:
                    announced.append(late)
            continue
        cooling_down = _in_cooldown(conn, rule.kind, now_s, rule.cooldown_s, has_topic=bool(ctx.settings.get("ntfy_topic")))
        if active and config.get_setting(conn, _cleared_key(rule.kind)) and not cooling_down:
            _set_active(conn, rule.kind, False)   # it had cleared and is back: a new episode
            config.set_setting(conn, _cleared_key(rule.kind), "")
            active = False
        if active or cooling_down:
            continue  # same ongoing condition, or it only just cleared and came back
        delivered_any = False
        for alert in alerts:
            tagged = replace(alert, title=f"{system_name}: {alert.title}") if system_name else alert
            if await _deliver(conn, ctx, http, tagged, rule.kind):
                announced.append(tagged)
                delivered_any = True
        if delivered_any:
            _set_active(conn, rule.kind, True)
            config.set_setting(conn, _late_key(rule.kind), "")
        elif rule.kind in LATE_KINDS and not config.get_setting(conn, _late_key(rule.kind)):
            config.set_setting(conn, _late_key(rule.kind), f"{now_s}|{alerts[0].message}")
    if send_digest:
        await maybe_send_digest(conn, http, ctx.now)
    return announced


# ---- daily morning phone digest ----------------------------------------------------------------------
def morning_digest(conn: sqlite3.Connection, now: datetime) -> Alert | None:
    """Build a concise morning summary of yesterday's runtime/cost and tonight's low, or None if no data."""
    from hvac import cost
    from hvac.analysis import coldlimit

    tz = _safe_zone(config.get_setting(conn, "tz"))
    local_now = now.astimezone(tz)
    yday_date = local_now.date() - timedelta(days=1)
    yday = yday_date.isoformat()
    row = conn.execute("SELECT data_json, coverage_pct FROM day WHERE date = ?", (yday,)).fetchone()
    if row is None or not row[0]:
        return None
    try:
        d = json.loads(row[0])
    except ValueError:
        return None
    cov_pct = float(row[1]) if row[1] is not None else 100.0
    heat_m = float(d.get("runtime_heat_min") or 0.0)
    cool_m = float(d.get("runtime_cool_min") or 0.0)
    aux_m = float(d.get("runtime_aux_min") or 0.0)
    if (heat_m + cool_m) <= 0 and cov_pct < 50:
        return None

    def _fmt_hm(m: float) -> str:
        hrs, rem = divmod(int(round(m)), 60)
        return f"{hrs}h {rem:02d}m"

    mode_bits: list[str] = []
    est_cost = 0.0
    has_cost = False
    if heat_m >= 1.0 or (cool_m < 1.0):
        mode_bits.append(f"{_fmt_hm(heat_m)} heating")
        hr = cost.per_running_hour(conn, yday_date)
        if hr and hr.get("per_hour"):
            est_cost += (heat_m / 60.0) * float(hr["per_hour"])
            has_cost = True
    if cool_m >= 1.0:
        mode_bits.append(f"{_fmt_hm(cool_m)} cooling")
        cr = cost.per_cooling_hour(conn, yday_date)
        if cr and cr.get("per_hour"):
            est_cost += (cool_m / 60.0) * float(cr["per_hour"])
            has_cost = True
    if aux_m >= 1.0:
        mode_bits.append(f"{_fmt_hm(aux_m)} backup heat")

    summary = f"Yesterday ({yday}): {' + '.join(mode_bits)}"
    if has_cost:
        summary += f" (~${est_cost:.2f})"
    out_mean = d.get("out_mean")
    if isinstance(out_mean, (int, float)) and math.isfinite(out_mean):
        summary += f", avg {out_mean:.0f} °F out"
    if cov_pct < 95.0:
        summary += f" ({cov_pct:.0f}% data coverage)"
    parts = [summary + "."]

    try:
        cold = coldlimit.now_summary(conn, pd.Timestamp(now), tz.key)
        tonight = cold.get("tonight") if isinstance(cold, dict) else None
        lim = cold.get("limit") if isinstance(cold, dict) else None
        if tonight and tonight.get("ok") and tonight.get("low_f") is not None:
            line = f"Tonight's low: {float(tonight['low_f']):.0f} °F"
            if lim and lim.get("limit_f") is not None:
                kind_w = "continuous run" if lim.get("limit_kind") == "continuous_run" else "cold limit"
                line += f" ({kind_w} ~{float(lim['limit_f']):.0f} °F)"
            parts.append(line + ".")
    except Exception:
        log.debug("could not include cold-limit forecast in morning digest", exc_info=True)

    return Alert(
        kind="daily_digest",
        priority=2,
        title="HVAC Insight morning summary",
        message=" ".join(parts),
        click_path="/",
    )


async def maybe_send_digest(conn: sqlite3.Connection, http, now: datetime) -> bool:
    """Send the daily morning digest once per local day within ``[digest_hour, min(24, digest_hour + 4))``."""
    raw_hour = (config.get_setting(conn, "digest_hour") or "").strip().lower()
    if not raw_hour or raw_hour == "off":
        return False
    try:
        target_hour = int(raw_hour)
    except ValueError:
        return False
    if not 0 <= target_hour <= 23:
        return False
    topic = config.get_setting(conn, "ntfy_topic")
    if not topic:
        return False
    muted = {m.strip().lower() for m in (config.get_setting(conn, "alerts_muted") or "").split(",") if m.strip()}
    if "daily_digest" in muted or "all" in muted:
        return False
    tz = _safe_zone(config.get_setting(conn, "tz"))
    local_now = now.astimezone(tz)
    if not (target_hour <= local_now.hour < min(24, target_hour + 4)):
        return False
    today_iso = local_now.date().isoformat()
    if config.get_setting(conn, "digest_last_date") == today_iso:
        return False
    alert = morning_digest(conn, now)
    if alert is None:
        return False
    s = {k: config.get_setting(conn, k) for k in ("ntfy_server", "ntfy_topic", "dashboard_url", "alerts_muted", "tz")}
    ctx = RuleContext(conn=conn, now=now, settings=s, collector_status={}, samples_24h=None)
    delivered = await _deliver(conn, ctx, http, alert, "daily_digest")
    if delivered:
        config.set_setting(conn, "digest_last_date", today_iso)
    return delivered


# ---- building the context ----------------------------------------------------------------------------
def build_context(conn: sqlite3.Connection, now: datetime, collector_status: dict | None) -> RuleContext:
    now = now.astimezone(timezone.utc)
    return RuleContext(
        conn=conn,
        now=now,
        samples_24h=load_samples(conn, now - timedelta(hours=24), now),
        collector_status=dict(collector_status or {}),
        settings={k: config.get_setting(conn, k) for k in config.DEFAULTS},
        samples_48h=load_samples(conn, now - timedelta(hours=HUMID_LOW_H), now),
    )


async def run_once(
    conn: sqlite3.Connection,
    http,
    collector_status: dict | None,
    now: datetime | None = None,
    conn_factory=None,
    *,
    send_digest: bool = True,
    system_name: str | None = None,
) -> list[Alert]:
    """One check. With ``conn_factory`` the rules (which read samples and the model cache) run in a worker thread
    on a connection of their own; only the sending happens on the event loop."""
    now = now or datetime.now(timezone.utc)
    if conn_factory is None:
        return await evaluate(
            conn, build_context(conn, now, collector_status), http, send_digest=send_digest, system_name=system_name
        )
    status = dict(collector_status or {})   # copied here: the collector keeps changing it on this thread

    def work() -> tuple[RuleContext, dict]:
        worker = conn_factory()
        try:
            built = build_context(worker, now, status)
            return built, compute_outcomes(worker, built)
        finally:
            worker.close()

    # the context is built once, in the worker: reading two days of samples here would stall the collector
    built, outcomes = await asyncio.to_thread(work)
    return await evaluate(
        conn, replace(built, conn=conn), http, outcomes=outcomes, send_digest=send_digest, system_name=system_name
    )


def _valid_heartbeat_url(raw: str) -> str | None:
    text = (raw or "").strip()
    if not text or any(c.isspace() or ord(c) < 32 for c in text):
        return None
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return text


async def maybe_ping_heartbeat(
    conn: sqlite3.Connection,
    http,
    *,
    collector_status: dict | None = None,
    now: datetime | None = None,
) -> bool:
    """Ping ``heartbeat_url`` with a lightweight GET when configured and neither ``connection_down`` nor
    ``weather_stale`` is active or currently failing live (even if ntfy delivery is down)."""
    if http is None:
        return False
    url = _valid_heartbeat_url(config.get_setting(conn, "heartbeat_url"))
    if not url:
        return False
    if _is_active(conn, "connection_down") or _is_active(conn, "weather_stale"):
        return False
    now_dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    live_settings = {k: config.get_setting(conn, k) for k in ("lat", "lon", "tz", "thermostat_source")}
    if collector_status is not None:
        st = dict(collector_status)
    elif live_settings.get("thermostat_source") == "csv":
        st = {"live": False}
    else:
        st = {}
    live_ctx = RuleContext(conn=conn, now=now_dt, samples_24h=None, collector_status=st, settings=live_settings)
    if _connection_problem(live_ctx) is not None or bool(weather_stale(live_ctx)):
        return False
    try:
        async with http.get(url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            return resp.status < 400
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        log.warning("heartbeat ping failed (%s)", type(exc).__name__)
        return False


async def check_secondary_systems(conn: sqlite3.Connection, http, ctx=None, now: datetime | None = None) -> list[Alert]:
    """Run alert checks across secondary heat pumps (``systems.all_systems(conn)[1:]``)."""
    from hvac import db, systems

    now = now or datetime.now(timezone.utc)
    announced: list[Alert] = []
    statuses = getattr(ctx, "system_statuses", {}) if ctx is not None else {}
    for s in systems.all_systems(conn)[1:]:
        other = None
        try:
            other = systems.open_system(conn, s["id"])
            sys_path = systems.path_of(conn, s["id"])
            if s["source"] == "csv":
                sec_status: dict = {"live": False}
            else:
                sec_status = dict(statuses.get(s["id"], {}))
            factory = (lambda p=sys_path: db.connect(p)) if str(sys_path) and str(sys_path) != ":memory:" else None
            got = await run_once(
                other, http, sec_status, now=now, conn_factory=factory, send_digest=False, system_name=s["name"]
            )
            announced.extend(got)
        except Exception:
            log.warning("alert check failed for heat pump %s", s["id"], exc_info=True)
        finally:
            if other is not None:
                other.close()
    return announced


async def alerts_job(ctx) -> None:
    """Runner job: check the rules every 5 minutes until ``ctx.stop`` is set. The first check comes one
    interval after start-up, so the collector has had time to connect before "no data" is judged."""
    hb = getattr(ctx, "job_heartbeats", None)
    if isinstance(hb, dict):
        hb["alerts"] = time.time()
    conn = ctx.conn_factory()
    try:
        while True:
            try:
                await asyncio.wait_for(ctx.stop.wait(), CHECK_EVERY_S)
                return
            except TimeoutError:
                pass
            try:
                status = ctx.collector.status if ctx.collector is not None else {}
                await run_once(conn, ctx.http, status, conn_factory=ctx.conn_factory)
                await check_secondary_systems(conn, ctx.http, ctx=ctx)
                await maybe_ping_heartbeat(conn, ctx.http, collector_status=status)
                if isinstance(hb, dict):
                    hb["alerts"] = time.time()
            except Exception:
                log.exception("alert check failed; will try again in %d s", CHECK_EVERY_S)
    finally:
        conn.close()


# ---- helpers for the rules ---------------------------------------------------------------------------
def heard_ts(ctx: RuleContext) -> int | None:
    """When the thermostat was last heard from: the collector's own clock, or the newest raw event. Stamps from the
    future (a wrong PC clock) do not count, nor do messages about a thermostat that is offline."""
    limit = int(ctx.now.timestamp()) + CLOCK_SLACK_S
    seen = []
    last = ctx.collector_status.get("last_event_ts")
    if last is not None and int(last) <= limit:
        seen.append(int(last))
    row = ctx.conn.execute("SELECT MAX(received_at) FROM raw_event WHERE received_at <= ?", (limit,)).fetchone()
    if row is not None and row[0] is not None:
        seen.append(int(row[0]))
    if not seen:
        return None
    offline = offline_since(ctx.conn)
    return max(seen) if offline is None else min(max(seen), offline)


def _window(ctx: RuleContext, frame: pd.DataFrame | None, minutes: float) -> pd.DataFrame | None:
    """The thermostat's state over the last ``minutes``: one row per change, the first stamped at the window
    start. None if that is not fully known (nothing before the window, a gap in it, or no recent news)."""
    if frame is None or len(frame) == 0:
        return None
    end = pd.Timestamp(ctx.now)
    start = end - pd.Timedelta(minutes=minutes)
    prior = frame[frame.index <= start]
    if len(prior) == 0:
        return None
    heard = heard_ts(ctx)
    if heard is None or heard < end.timestamp() - FRESH_S:
        return None
    gap = ctx.conn.execute(
        "SELECT 1 FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?) LIMIT 1",
        (int(end.timestamp()), int(start.timestamp())),
    ).fetchone()
    if gap is not None:
        return None
    first = prior.iloc[[-1]].copy()
    first.index = pd.DatetimeIndex([start], name=frame.index.name)
    return pd.concat([first, frame[(frame.index > start) & (frame.index <= end)]])


def _frame(ctx: RuleContext, hours: int) -> pd.DataFrame | None:
    if hours <= 24:
        return ctx.samples_24h
    if ctx.samples_48h is not None:
        return ctx.samples_48h
    return load_samples(ctx.conn, ctx.now - timedelta(hours=hours), ctx.now)


# ---- rule: falling behind ----------------------------------------------------------------------------
def _setpoint_rose_recently(ctx: RuleContext, end: pd.Timestamp) -> bool:
    """True when ``heat_sp`` stepped up within the last ``RECOVERY_SUPPRESS_MIN`` minutes in ``ctx.samples_24h``."""
    frame = ctx.samples_24h
    if frame is None or len(frame) == 0 or "heat_sp" not in frame.columns:
        return False
    lookback = end - pd.Timedelta(minutes=RECOVERY_SUPPRESS_MIN)
    prior = frame[frame.index <= lookback]
    recent = frame[(frame.index > lookback) & (frame.index <= end)]
    combined = pd.concat([prior.iloc[[-1]], recent]) if len(prior) else recent
    sp = combined["heat_sp"].dropna()
    if len(sp) < 2:
        return False
    return bool((sp.diff() > 1e-6).any())


def _looks_like_defrost_dip(win: pd.DataFrame) -> bool:
    """True when a brief mid-window indoor temperature dip or transient aux pulse looks like a defrost cycle."""
    temps = win["indoor_temp"].to_numpy(dtype="float64")
    if len(temps) >= 3:
        trough = float(np.nanmin(temps))
        if trough < min(float(temps[0]), float(temps[-1])) - 0.2 and float(temps[-1]) >= float(temps[0]) - 0.5:
            return True
    if "aux_power" in win.columns:
        aux = win["aux_power"].fillna(False).astype(bool)
        if bool(aux.any()) and not bool(aux.all()) and len(temps) >= 2 and float(temps[-1]) >= float(temps[0]) - 1.0:
            return True
    return False


def falling_behind(ctx: RuleContext) -> list[Alert]:
    win = _window(ctx, ctx.samples_24h, HEAT_WINDOW_MIN)
    if win is None:
        return []
    heating = (win["mode_name"] == "heat") & (win["equipment_status"] == 1).fillna(False).astype(bool)
    short = (win["indoor_temp"] <= win["heat_sp"] - BEHIND_BY_F).fillna(False).astype(bool)
    if not bool((heating & short).all()):
        return []
    end = pd.Timestamp(ctx.now)
    if _setpoint_rose_recently(ctx, end) or _looks_like_defrost_dip(win):
        return []
    t = np.append((win.index - win.index[0]).total_seconds().to_numpy() / 3600.0, (end - win.index[0]).total_seconds() / 3600.0)
    y = np.append(win["indoor_temp"].to_numpy(dtype="float64"), win["indoor_temp"].iloc[-1])
    slope = float(np.polyfit(t, y, 1)[0])  # degF per hour over the window
    if not slope <= 1e-9:  # a flat window can fit as a hair above zero
        return []
    last = win.iloc[-1]
    behind = float(last["heat_sp"] - last["indoor_temp"])
    return [Alert(
        "falling_behind", "House is falling behind",
        f"The heat has run for {HEAT_WINDOW_MIN} minutes straight and the house is {behind:.1f} degrees below its "
        f"{last['heat_sp']:.0f} F setting ({last['indoor_temp']:.1f} F now) and not warming up.",
        priority=4, click_path="/",
    )]


# ---- rule: data connection ---------------------------------------------------------------------------
def _connection_problem(ctx: RuleContext) -> str | None:
    now_s = int(ctx.now.timestamp())
    status = ctx.collector_status
    if status.get("live") is False:
        return None
    if status.get("auth_failed"):
        if status.get("sign_in_hint"):
            return status["sign_in_hint"]
        return "The thermostat cloud refused the sign-in. Run \"python -m hvac login\" on the PC; the running app picks it up within a few minutes."
    heard = heard_ts(ctx)
    if heard is not None and now_s - heard > SILENT_AFTER_S:
        if offline_since(ctx.conn) is not None:
            return f"The thermostat has been offline (no Wi-Fi or power) for {(now_s - heard) // 60} minutes."
        return f"Nothing has arrived from the thermostat for {(now_s - heard) // 60} minutes."
    errors = [t for t in status.get("parse_error_ts") or [] if now_s - 3600 < int(t) <= now_s]
    if len(errors) > PARSE_ERRORS_PER_HOUR:
        return f"{len(errors)} messages from the thermostat could not be read in the last hour."
    return None


def connection_down(ctx: RuleContext) -> list[Alert]:
    problem = _connection_problem(ctx)
    if problem is None:
        return []
    return [Alert("connection_down", "Thermostat data connection down", problem, priority=4, click_path="/health")]


def connection_restored(ctx: RuleContext) -> Alert | None:
    if ctx.collector_status.get("live") is False or _connection_problem(ctx) is not None or offline_since(ctx.conn) is not None:
        return None
    return Alert("connection_restored", "Data connection restored", "Readings from the thermostat are arriving again.",
                 priority=3, click_path="/health")


def _window_with_coverage(
    ctx: RuleContext, frame: pd.DataFrame | None, minutes: float, min_coverage: float = 0.85
) -> pd.DataFrame | None:
    """Like ``_window``, but tolerates brief cloud gaps as long as recorded coverage is >= ``min_coverage``."""
    if frame is None or len(frame) == 0:
        return None
    end = pd.Timestamp(ctx.now)
    start = end - pd.Timedelta(minutes=minutes)
    prior = frame[frame.index <= start]
    if len(prior) == 0:
        return None
    heard = heard_ts(ctx)
    if heard is None or heard < end.timestamp() - FRESH_S:
        return None
    start_s, end_s = int(start.timestamp()), int(end.timestamp())
    gap_rows = ctx.conn.execute(
        "SELECT start_ts, end_ts FROM gap WHERE start_ts < ? AND (end_ts IS NULL OR end_ts > ?)",
        (end_s, start_s),
    ).fetchall()
    gap_s = 0.0
    for g in gap_rows:
        gs = max(start_s, int(g["start_ts"]))
        ge = end_s if g["end_ts"] is None else min(end_s, int(g["end_ts"]))
        if ge > gs:
            gap_s += ge - gs
    win_s = max(1.0, float(end_s - start_s))
    if (win_s - gap_s) / win_s < min_coverage:
        return None
    first = prior.iloc[[-1]].copy()
    first.index = pd.DatetimeIndex([start], name=frame.index.name)
    return pd.concat([first, frame[(frame.index > start) & (frame.index <= end)]])


def _setpoint_dropped_recently(ctx: RuleContext, end: pd.Timestamp) -> bool:
    """True when ``cool_sp`` stepped down within the last ``RECOVERY_SUPPRESS_MIN`` minutes."""
    frame = ctx.samples_24h
    if frame is None or len(frame) == 0 or "cool_sp" not in frame.columns:
        return False
    lookback = end - pd.Timedelta(minutes=RECOVERY_SUPPRESS_MIN)
    prior = frame[frame.index <= lookback]
    recent = frame[(frame.index > lookback) & (frame.index <= end)]
    combined = pd.concat([prior.iloc[[-1]], recent]) if len(prior) else recent
    sp = combined["cool_sp"].dropna()
    if len(sp) < 2:
        return False
    return bool((sp.diff() < -1e-6).any())


# ---- rule: humidity ----------------------------------------------------------------------------------
def humidity(ctx: RuleContext) -> list[Alert]:
    for hours, test, text in (
        (HUMID_HIGH_H, lambda rh: rh > HUMID_HIGH, f"above {HUMID_HIGH:.0f}%"),
        (HUMID_LOW_H, lambda rh: rh < HUMID_LOW, f"below {HUMID_LOW:.0f}%"),
    ):
        win = _window_with_coverage(ctx, _frame(ctx, hours), hours * 60, min_coverage=0.85)
        if win is None:
            continue
        rh = win["indoor_rh"]
        if bool(test(rh).fillna(False).astype(bool).all()):
            now_rh = float(rh.iloc[-1])
            word = "humid" if "above" in text else "dry"
            return [Alert("humidity", f"Indoor air is too {word}",
                          f"Indoor humidity has stayed {text} for {hours} hours (now {now_rh:.0f}%).",
                          priority=3, click_path="/humidity")]
    return []


register_rule("falling_behind", falling_behind, cooldown_s=3 * 3600)
register_rule("connection_down", connection_down, cooldown_s=3600, resolve_fn=connection_restored)
register_rule("humidity", humidity, cooldown_s=24 * 3600)


# ---- rule: unusual day -------------------------------------------------------------------------------
UNUSUAL_FROM_HOUR, UNUSUAL_UNTIL_HOUR = 7, 12  # local; the window rather than one minute, so a late start-up still announces it


def _fmt_minutes(minutes: float) -> str:
    return f"{minutes / 60:.1f} h" if minutes >= 90 else f"{minutes:.0f} min"


def unusual_day(ctx: RuleContext) -> list[Alert]:
    """From 07:00 local: yesterday's runtime was outside what the weather explains (expected-vs-actual flagged
    it) and nobody has tagged the day. One announcement per day (the cooldown also covers a restart)."""
    from hvac.analysis import engine

    tz = _zone(ctx)
    local = ctx.now.astimezone(tz)
    if not UNUSUAL_FROM_HOUR <= local.hour < UNUSUAL_UNTIL_HOUR:
        return []
    yesterday = (local.date() - timedelta(days=1)).isoformat()
    result = engine.latest(ctx.conn, "expected")
    if result is None or not result.ok:
        return []
    entry = next((d for d in result.details.get("days", []) if d.get("date") == yesterday and d.get("flag")), None)
    if entry is None or entry["flag"] != "high":
        return []  # a push only for a day that ran MORE than the weather explains; a quiet day is on the Days page
    if ctx.conn.execute("SELECT 1 FROM day_tag WHERE date = ? AND accepted = 1 LIMIT 1", (yesterday,)).fetchone():
        return []
    word = "heating" if entry.get("mode", result.details.get("mode")) == "heat" else "cooling"   # results stored before both modes were kept
    more = entry["flag"] == "high"
    text = (
        f"Yesterday ({yesterday}) the {word} ran {_fmt_minutes(entry['actual'])}, "
        f"{'more' if more else 'less'} than expected for the weather: about {_fmt_minutes(entry['expected'])} "
        f"(usual range {_fmt_minutes(entry['lo'])} to {_fmt_minutes(entry['hi'])})."
    )
    hints = [r["tag"].replace("_", " ") for r in ctx.conn.execute(
        "SELECT tag FROM day_tag WHERE date = ? AND suggested = 1 AND accepted IS NULL AND tag <> 'other' ORDER BY tag", (yesterday,))]
    if hints:
        text += f" Possible cause: {', '.join(hints)}. Open the Days page to confirm."
    else:
        text += " Open the Days page to tag it if you know why."
    return [Alert("unusual_day", "Unusual day yesterday", text, priority=3, click_path="/days")]


register_rule("unusual_day", unusual_day, cooldown_s=20 * 3600)


# ---- rule: equipment trend ---------------------------------------------------------------------------
EQUIPMENT_ALERT_HOUR = 8       # Mondays from 08:00 local
EQUIPMENT_RECENT_DAYS = 14     # an alarm raised within this many days is "new"
EQUIPMENT_EPISODE_GAP_DAYS = 42  # alarms of one series closer than this are one episode of the same change


def _equipment_episodes(alarms: list[dict]) -> list[dict]:
    """Group the stored alarms of each series into episodes (gaps under 42 days): ``label`` (the series), ``start`` (first
    detection date), ``last`` (latest detection date) and ``direction`` (of the latest alarm)."""
    from hvac.analysis.equipment import SERIES_LABEL

    out: list[dict] = []
    for series in sorted({a["series"] for a in alarms}):
        rows = sorted((a for a in alarms if a["series"] == series), key=lambda a: a["detected"])
        cur = None
        for a in rows:
            d = pd.Timestamp(a["detected"]).date()
            if cur is None or (d - cur["last"]).days > EQUIPMENT_EPISODE_GAP_DAYS:
                cur = {"series": series, "label": SERIES_LABEL.get(series, series), "start": d, "last": d, "direction": a.get("direction")}
                out.append(cur)
            else:
                cur["last"], cur["direction"] = d, a.get("direction")
    return out


def _announced_text(ctx: RuleContext, kind: str) -> str:
    """The text of every announcement of ``kind`` that went out, was muted, or had nowhere to go (no ntfy topic)."""
    rows = ctx.conn.execute("SELECT message, sent, muted FROM alert WHERE kind = ?", (kind,)).fetchall()
    no_topic = not ctx.settings.get("ntfy_topic")
    return "\n".join(r["message"] for r in rows if r["sent"] or r["muted"] or no_topic)


def equipment_trend(ctx: RuleContext) -> list[Alert]:
    """Mondays from 08:00 local: a heat-pump trend alarm (capacity or recovery speed, heating or cooling) raised in the last 14 days that has not
    been announced yet. Only drops are announced (a rise is no reason to service the unit). Alarms of the same series
    within 42 days of each other are one episode, announced once."""
    from hvac.analysis import engine

    zone = _zone(ctx)
    local = pd.Timestamp(ctx.now).tz_convert(zone)
    if local.weekday() != 0 or local.hour < EQUIPMENT_ALERT_HOUR:
        return []
    result = engine.latest(ctx.conn, "equipment")
    if result is None or not result.ok:
        return []
    today = local.date()
    seen = _announced_text(ctx, "equipment_trend")
    out = []
    # only a drop is worth a service visit: a recovery index that rises (spring warming it faster) is information, not a fault
    drops = [a for a in (result.details.get("alarms") or []) if a.get("direction") == "down"]
    for ep in _equipment_episodes(drops):
        if not 0 <= (today - ep["last"]).days <= EQUIPMENT_RECENT_DAYS:
            continue
        key = f"{ep['label']} changed (noticed {ep['start'].isoformat()})"
        if key in seen:
            continue
        coils = "both coils (indoor and outdoor)" if ep["series"].startswith("cool_") else "the outdoor coil"
        out.append(Alert(
            "equipment_trend", "Heat pump trend", f"{key}: it now looks lower than in the first weeks of data. "
            f"Worth checking the filter, {coils} and the log of maintenance.", priority=3, click_path="/equipment",
        ))
    return out


register_rule("equipment_trend", equipment_trend, cooldown_s=7 * 24 * 3600)


# ---- rule: the forecast says the house won't keep up -------------------------------------------------
_TAGS["wont_keep_up"] = "warning,snowflake"


def wont_keep_up(ctx: RuleContext) -> list[Alert]:
    """The thermal model, run through the next 24 hours of the weather forecast under the usual setpoints, leaves the
    house more than 2 F below its setting. One alert per episode: the rule stays quiet (and the episode open) while
    the data needed to judge is missing, so an alert is not repeated just because the thermostat went quiet for a
    while; a forecast without a shortfall ends the episode."""
    from zoneinfo import ZoneInfo

    from hvac.analysis import coldlimit, engine
    from hvac.analysis.direction import effective_mode_name

    tz = ctx.settings.get("tz") or "America/New_York"
    heard = heard_ts(ctx)
    outlook = None
    if heard is not None and heard >= int(ctx.now.timestamp()) - FRESH_S:
        row = ctx.conn.execute(
            "SELECT mode, action_source FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
            (int(ctx.now.timestamp()),),
        ).fetchone()
        if row is not None and effective_mode_name(row["mode"], row["action_source"]) in ("cool", "off", "auto"):
            return []
        outlook = coldlimit.outlook_cached(ctx.conn, ctx.now, tz)
    if outlook is None:
        if _is_active(ctx.conn, "wont_keep_up"):
            return None  # keep active episode open without emitting a fake alert
        return []
    deficit = float(outlook.get("max_deficit_f") or 0.0)
    if deficit <= coldlimit.DEFICIT_ALERT_F:
        return []
    # Cross-check against empirical cold limit when available: do not panic if forecast is >10 F warmer than empirical limit
    emp = engine.latest(ctx.conn, coldlimit.EMPIRICAL)
    if emp is not None and emp.ok and emp.values.get("limit_f") is not None:
        if float(outlook.get("to_f", -999.0)) > float(emp.values["limit_f"]) + 10.0:
            return []
    when = pd.Timestamp(outlook["when"]).tz_convert(_zone(ctx))
    return [Alert(
        "wont_keep_up", "Heat may not keep up",
        f"The forecast says the house will fall behind: around {when.strftime('%a %H:%M')} it would be about "
        f"{outlook['indoor_f']:.0f} F, {deficit:.1f} degrees below the {outlook['setpoint_f']:.0f} F setting, with "
        f"{outlook['to_f']:.0f} F outside.",
        priority=4, click_path="/cold",
    )]


register_rule("wont_keep_up", wont_keep_up, cooldown_s=6 * 3600)


# ---- the same two rules for cooling ------------------------------------------------------------------
_TAGS["falling_behind_cool"] = "warning,thermometer"
_TAGS["wont_keep_up_cool"] = "warning,sunny"


def falling_behind_cool(ctx: RuleContext) -> list[Alert]:
    """Cooling has run the whole window, the house is at least 2 F above its setting and not cooling down."""
    win = _window(ctx, ctx.samples_24h, HEAT_WINDOW_MIN)
    if win is None:
        return []
    cooling = (win["mode_name"] == "cool") & (win["equipment_status"] == 1).fillna(False).astype(bool)
    over = (win["indoor_temp"] >= win["cool_sp"] + BEHIND_BY_F).fillna(False).astype(bool)
    if not bool((cooling & over).all()):
        return []
    end = pd.Timestamp(ctx.now)
    if _setpoint_dropped_recently(ctx, end):
        return []
    t = np.append((win.index - win.index[0]).total_seconds().to_numpy() / 3600.0, (end - win.index[0]).total_seconds() / 3600.0)
    y = np.append(win["indoor_temp"].to_numpy(dtype="float64"), win["indoor_temp"].iloc[-1])
    slope = float(np.polyfit(t, y, 1)[0])  # degF per hour over the window
    if not slope >= -1e-9:  # a flat window can fit as a hair below zero
        return []
    last = win.iloc[-1]
    behind = float(last["indoor_temp"] - last["cool_sp"])
    return [Alert(
        "falling_behind_cool", "House is falling behind",
        f"The cooling has run for {HEAT_WINDOW_MIN} minutes straight and the house is {behind:.1f} degrees above its "
        f"{last['cool_sp']:.0f} F setting ({last['indoor_temp']:.1f} F now) and not cooling down.",
        priority=4, click_path="/",
    )]


register_rule("falling_behind_cool", falling_behind_cool, cooldown_s=3 * 3600)


def wont_keep_up_cool(ctx: RuleContext) -> list[Alert]:
    """``wont_keep_up`` for cooling: the next 24 hours of forecast leave the house more than 2 F above its setting.
    The episode ends when the thermostat is no longer set to cool."""
    from zoneinfo import ZoneInfo

    from hvac.analysis import hotlimit
    from hvac.analysis.direction import effective_mode_name

    kind = "wont_keep_up_cool"
    tz = ctx.settings.get("tz") or "America/New_York"
    heard = heard_ts(ctx)
    outlook = None
    if heard is not None and heard >= int(ctx.now.timestamp()) - FRESH_S:
        row = ctx.conn.execute(
            "SELECT mode, action_source FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
            (int(ctx.now.timestamp()),),
        ).fetchone()
        if row is not None and effective_mode_name(row["mode"], row["action_source"]) in ("heat", "off", "auto"):
            return []
        outlook = hotlimit.outlook_cached(ctx.conn, ctx.now, tz)
    if outlook is None:
        if _is_active(ctx.conn, kind):
            return None  # keep active episode open without emitting a fake alert
        return []
    over = float(outlook.get("max_over_f") or 0.0)
    if over <= hotlimit.DEFICIT_ALERT_F:
        return []
    when = pd.Timestamp(outlook["when"]).tz_convert(_zone(ctx))
    return [Alert(
        kind, "Cooling may not keep up",
        f"The forecast says the house will fall behind: around {when.strftime('%a %H:%M')} it would be about "
        f"{outlook['indoor_f']:.0f} F, {over:.1f} degrees above the {outlook['setpoint_f']:.0f} F setting, with "
        f"{outlook['to_f']:.0f} F outside.",
        priority=4, click_path="/cold",
    )]


register_rule("wont_keep_up_cool", wont_keep_up_cool, cooldown_s=6 * 3600)


# ---- slow problems, judged on whole days: backup heat in mild weather, short cycling, rising idle power -----------
#
# All three thresholds are deliberately cautious STARTING POINTS, not validated values: tune them after a season of real
# data. The ideas come from two MIT projects written for European water-based heat pumps, whose own numbers do not carry
# over to a ducted US unit: waermewacht/integration (health.py ``aux_mild_weather``, health_extra.py ``standby_rise``) and
# VB-Builds/heatpump-cop-doctor (detect.py: backup-heater and short-cycling rules, debounced over several days).
# No code was copied.
#
# Each rule looks at complete local days before today, needs several bad ones to start an episode, and ends it only when
# (almost) none are left. When there is not enough data to judge, an open episode stays open and nothing new is said.
DAY_ALERT_FROM, DAY_ALERT_UNTIL = 9, 20    # local hours: none of these is worth waking someone for

AUX_MILD_F = 40.0           # outdoor temperature at or above which backup heat should hardly be needed
AUX_DAY_MIN = 30.0          # minutes of it in a day: defrosts and a setback recovery stay under this
AUX_WINDOW_DAYS = 7
AUX_BAD_DAYS = 3
AUX_STRIP_W = 2500.0        # an air handler drawing this much is running its heat strips (a blower draws far less)

SHORT_WINDOW_DAYS = 10
SHORT_BAD_DAYS = 4
SHORT_RUNS_PER_DAY = 6      # a bad day has this many short runs ...
SHORT_SHARE = 0.5           # ... and they are at least this share of its runs
SHORT_DATA_DAYS = 4         # days with runs needed before an open episode can be called over

IDLE_RECENT_DAYS = 7
IDLE_BAD_DAYS = 5
IDLE_HISTORY_DAYS = 120
IDLE_MIN_REFERENCE_DAYS = 14   # earlier days at a similar outdoor temperature (a crankcase heater runs only in the cold)
IDLE_MATCH_F = 8.0
IDLE_USUAL_PCT = 90         # "usual" is the top of the earlier range, so a heater that cycles with the weather is not news
IDLE_MIN_H = 2.0            # a day's idle draw needs this much idle time
IDLE_RISE_W = 15.0          # a day is high when it is this much over the usual idle draw ...
IDLE_RISE_SHARE = 0.5       # ... and this share over it

_TAGS.update(backup_heat_mild="warning,fire", short_cycling="warning,repeat", standby_rise="warning,electric_plug")


def _zone(ctx: RuleContext) -> ZoneInfo:
    return _safe_zone(ctx.settings.get("tz"))


def _day_bounds(today, days_ago: int, zone: ZoneInfo) -> tuple[int, int]:
    """Epoch seconds of the start and end of the local day ``days_ago`` days before ``today``."""
    day = today - timedelta(days=days_ago)
    return tuple(int(datetime(d.year, d.month, d.day, tzinfo=zone).timestamp()) for d in (day, day + timedelta(days=1)))


def _daytime_rule(ctx: RuleContext, kind: str, title: str, click_path: str, judge) -> list[Alert]:
    """``judge(ctx, zone, today, active)`` returns the message while the problem is there, "" when it is not and None
    when that cannot be told. Outside the daytime hours, and when it cannot be told, an open episode is left as it is."""
    zone = _zone(ctx)
    local = ctx.now.astimezone(zone)
    active = _is_active(ctx.conn, kind)
    text = judge(ctx, zone, local.date(), active) if DAY_ALERT_FROM <= local.hour < DAY_ALERT_UNTIL else None
    if text is None:
        return None if active else []  # unknown state: keep active episode open without emitting a fake alert
    return [Alert(kind, title, text, priority=3, click_path=click_path)] if text else []


def _held(times: np.ndarray, values: np.ndarray, at: np.ndarray, max_age: float) -> np.ndarray:
    """The last value at or before each of ``at``; NaN before the first one or when it is older than ``max_age``."""
    if len(times) == 0:
        return np.full(len(at), np.nan)
    i = np.searchsorted(times, at, side="right") - 1
    j = np.clip(i, 0, None)
    return np.where((i >= 0) & (at - times[j] <= max_age), values[j], np.nan)


def _backup_heat(ctx: RuleContext, zone: ZoneInfo, today, active: bool) -> str | None:
    """Minutes of backup heat per day while it was mild outside, from the thermostat's aux flag and (strips only) the
    power drawn by the air handler; the larger of the two counts."""
    from hvac.analysis.frames import load_gaps, merged_gaps, secs
    from hvac.analysis.power import MAX_GAP_S, load_power
    from hvac.weather.store import load_weather

    start, end = _day_bounds(today, AUX_WINDOW_DAYS, zone)[0], _day_bounds(today, 1, zone)[1]
    first, last = pd.Timestamp(start, unit="s", tz="UTC"), pd.Timestamp(end, unit="s", tz="UTC")
    outdoor = load_weather(ctx.conn, first, last, "1h")["temp"].dropna()
    if len(outdoor) == 0:
        return None
    grid = np.arange(start, end, 60, dtype="float64")  # one point a minute
    hours = secs(outdoor.index)
    temp = np.interp(grid, hours, outdoor.to_numpy(dtype="float64"))
    near = np.abs(_held(hours, hours, grid, 7200) - grid) <= 7200
    mild = near & (temp >= AUX_MILD_F)

    by_thermostat = np.zeros(len(grid), dtype=bool)
    told = np.zeros(len(grid), dtype=bool)
    samples = load_samples(ctx.conn, first, last)
    if len(samples):
        known_until = samples.attrs.get("known_until")
        stamps = secs(samples.index)
        until = stamps[-1] if known_until is None else max(stamps[-1], known_until.timestamp())
        aux = samples["aux_power"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
        running = (samples["equipment_status"] == 1).fillna(False).to_numpy(dtype=bool)
        heating = running & (samples["mode_name"] != "cool").to_numpy(dtype=bool)
        state = _held(stamps, np.where(np.isnan(aux), np.nan, (aux == 1) & heating), grid, np.inf)
        state[grid > until] = np.nan
        gs, ge = merged_gaps(load_gaps(ctx.conn, first, last), horizon=until)
        for a, b in zip(gs, ge):
            state[(grid > a) & (grid < b)] = np.nan
        told = ~np.isnan(state)
        by_thermostat = state == 1

    by_power = np.zeros(len(grid), dtype=bool)
    metered = np.zeros(len(grid), dtype=bool)
    furnace = config.get_setting(ctx.conn, "backup_heat") == "furnace"   # its blower is not a heat strip
    if not furnace:
        ts, watts = load_power(ctx.conn, "air_handler", first, last)
        drawn = _held(ts, watts, grid, MAX_GAP_S)
        metered = ~np.isnan(drawn)
        by_power = metered & (drawn >= AUX_STRIP_W)

    bad, judged, used_power, used_thermostat = [], 0, False, False
    for ago in range(1, AUX_WINDOW_DAYS + 1):
        a, b = _day_bounds(today, ago, zone)
        day = (grid >= a) & (grid < b)
        if near[day].any() and (told[day].any() or metered[day].any()):
            judged += 1
        said, seen = int((by_thermostat & mild & day).sum()), int((by_power & mild & day).sum())
        if max(said, seen) >= AUX_DAY_MIN:
            bad.append(max(said, seen))
            used_power = used_power or seen >= AUX_DAY_MIN
            used_thermostat = used_thermostat or said >= AUX_DAY_MIN
    if len(bad) < (1 if active else AUX_BAD_DAYS):
        return "" if judged >= AUX_BAD_DAYS else None
    source = " and ".join(n for n, on in (("the thermostat", used_thermostat), ("the power monitor", used_power)) if on)
    return (
        f"Backup heat ran for {AUX_DAY_MIN:.0f} minutes or more while it was {AUX_MILD_F:.0f} F or warmer outside on "
        f"{len(bad)} of the last {AUX_WINDOW_DAYS} days ({_fmt_minutes(sum(bad))} in all, according to {source}). It costs far "
        "more than the heat pump. Check for emergency heat being selected, large setpoint jumps and the outdoor unit."
    )


def backup_heat_mild(ctx: RuleContext) -> list[Alert]:
    return _daytime_rule(ctx, "backup_heat_mild", "Backup heat in mild weather", "/days", _backup_heat)


def _short_cycling(ctx: RuleContext, zone: ZoneInfo, today, active: bool) -> str | None:
    """Days on which many of the complete heating or cooling runs were very short."""
    from hvac.analysis.equipment import VERY_SHORT_MIN, compressor_min_on_minutes

    min_on = compressor_min_on_minutes(ctx.conn)
    limit = max(VERY_SHORT_MIN, min_on + 1.0) if min_on else float(VERY_SHORT_MIN)   # compressor wear alert threshold
    bad, judged, short_total, runs_total = 0, 0, 0, 0
    for ago in range(1, SHORT_WINDOW_DAYS + 1):
        rows = ctx.conn.execute(
            "SELECT end_ts - start_ts FROM cycle WHERE start_ts >= ? AND start_ts < ? AND complete = 1 AND end_ts IS NOT NULL"
            " AND mode IN ('heat', 'cool')", _day_bounds(today, ago, zone)).fetchall()
        short = sum(1 for r in rows if r[0] < limit * 60)
        judged += bool(rows)
        if short >= SHORT_RUNS_PER_DAY and short >= SHORT_SHARE * len(rows):
            bad, short_total, runs_total = bad + 1, short_total + short, runs_total + len(rows)
    if bad < (2 if active else SHORT_BAD_DAYS):
        return "" if judged >= SHORT_DATA_DAYS else None
    return (
        f"The heat pump started and stopped in under {limit:.0f} minutes again and again on {bad} of the last "
        f"{SHORT_WINDOW_DAYS} days ({short_total} of {runs_total} runs on those days). That wears the compressor. Check the "
        "filter and vents first; if it keeps on, have it looked at."
    )


def short_cycling(ctx: RuleContext) -> list[Alert]:
    return _daytime_rule(ctx, "short_cycling", "Heat pump is short cycling", "/equipment", _short_cycling)


def _idle_figures(ctx: RuleContext, zone: ZoneInfo, today) -> list[dict]:
    """Per circuit that can be judged: how many of the latest days idled high, against the unit's own earlier days at a
    similar outdoor temperature."""
    from hvac.analysis.power import AIR_IDLE_W, MAX_QUANTILE, load_power, observed_max, running_threshold, standby
    from hvac.weather.store import load_weather

    first = pd.Timestamp(_day_bounds(today, IDLE_HISTORY_DAYS, zone)[0], unit="s", tz="UTC")
    last = pd.Timestamp(_day_bounds(today, 1, zone)[1], unit="s", tz="UTC")
    temp = load_weather(ctx.conn, first, last, "1h")["temp"].dropna()
    if len(temp) == 0:
        return []
    daily_temp = temp.groupby(temp.index.tz_convert(zone).date).agg(["mean", "count"])
    daily_temp = daily_temp[daily_temp["count"] >= 18]["mean"].to_dict()
    out = []
    for circuit, name in (("heat_pump", "outdoor unit"), ("air_handler", "air handler")):
        ts, watts = load_power(ctx.conn, circuit, first, last)
        if len(ts) == 0:
            continue
        threshold = AIR_IDLE_W if circuit == "air_handler" else running_threshold(observed_max(ts, watts))
        days = {}  # days ago -> (idle watts, outdoor mean)
        for ago in range(1, IDLE_HISTORY_DAYS + 1):
            a, b = _day_bounds(today, ago, zone)
            lo, hi = np.searchsorted(ts, [a - 600, b + 600])
            idle = standby(ts[lo:hi], watts[lo:hi], threshold, pd.Timestamp(a, unit="s", tz="UTC"), pd.Timestamp(b, unit="s", tz="UTC"))
            outside = daily_temp.get(today - timedelta(days=ago))
            if idle and idle["hours"] >= IDLE_MIN_H and outside is not None:
                days[ago] = (idle["watts"], outside)
        recent = [v for ago, v in days.items() if ago <= IDLE_RECENT_DAYS]
        if len(recent) < IDLE_BAD_DAYS:
            continue
        outside = float(np.mean([t for _, t in recent]))
        earlier = [w for ago, (w, t) in days.items() if ago > IDLE_RECENT_DAYS and abs(t - outside) <= IDLE_MATCH_F]
        if len(earlier) < IDLE_MIN_REFERENCE_DAYS:
            continue
        usual = float(np.percentile(earlier, IDLE_USUAL_PCT))
        high = [w for w, _ in recent if w - usual >= max(IDLE_RISE_W, IDLE_RISE_SHARE * usual)]
        out.append({"name": name, "usual": usual, "now": float(np.median(high)) if high else None,
                    "high": len(high), "days": len(recent)})
    return out


def _standby_rise(ctx: RuleContext, zone: ZoneInfo, today, active: bool) -> str | None:
    pending = getattr(ctx, "_pending_settings", None)
    raw_cached = (
        pending["idle_power_figures"]
        if isinstance(pending, dict) and "idle_power_figures" in pending
        else config.get_setting(ctx.conn, "idle_power_figures")
    )
    try:
        cached = json.loads(raw_cached or "null")
    except ValueError:
        cached = None
    if cached and cached.get("date") == today.isoformat():
        figures = cached["figures"]
    else:   # months of power readings: worked out once a day, not every five minutes
        figures = _idle_figures(ctx, zone, today)
        payload = json.dumps({"date": today.isoformat(), "figures": figures})
        if isinstance(pending, dict):
            pending["idle_power_figures"] = payload
        else:
            config.set_setting(ctx.conn, "idle_power_figures", payload)
    if not figures:
        return None
    high = [f for f in figures if f["high"] >= (2 if active else IDLE_BAD_DAYS)]
    if not high:
        return ""
    parts = [f"the {f['name']} drew about {f['now']:.0f} W while idle on {f['high']} of the last {f['days']} days, against "
             f"no more than about {f['usual']:.0f} W on nearly all earlier days at a similar outdoor temperature" for f in high]
    return ("Idle power has gone up: " + "; ".join(parts) + ". Something may be staying on, such as a crankcase heater, "
            "fan or relay. Worth mentioning at the next service visit.")


def standby_rise(ctx: RuleContext) -> list[Alert]:
    return _daytime_rule(ctx, "standby_rise", "Idle power has gone up", "/power", _standby_rise)


register_rule("backup_heat_mild", backup_heat_mild, cooldown_s=7 * 24 * 3600)
register_rule("short_cycling", short_cycling, cooldown_s=7 * 24 * 3600)
register_rule("standby_rise", standby_rise, cooldown_s=7 * 24 * 3600)


# ---- rules: weather and nightly analysis liveness -----------------------------------------------------
_TAGS.update(weather_stale="warning,cloud", analysis_stale="warning,chart_with_downwards_trend")


def weather_stale(ctx: RuleContext) -> list[Alert]:
    """Alert when a location is set and no fresh weather row exists within the last 6 hours."""
    lat = str(ctx.settings.get("lat") or "").strip()
    lon = str(ctx.settings.get("lon") or "").strip()
    if not lat or not lon:
        return []
    now_s = int(ctx.now.timestamp())
    cutoff = now_s - WEATHER_STALE_S
    limit = now_s + CLOCK_SLACK_S
    fresh = ctx.conn.execute(
        "SELECT 1 FROM weather WHERE "
        "(source <> 'forecast' AND ts BETWEEN ? AND ?) "
        "OR (source = 'forecast' AND ts BETWEEN ? AND ? AND fetched_at IS NOT NULL AND fetched_at >= ?) "
        "LIMIT 1",
        (cutoff, limit, cutoff, limit, cutoff),
    ).fetchone()
    if fresh is not None:
        return []
    newest = ctx.conn.execute(
        "SELECT MAX(ts) FROM weather WHERE source <> 'forecast' AND ts <= ?", (limit,)
    ).fetchone()
    last_ts = newest[0] if newest is not None else None
    if last_ts is not None:
        hrs = max(6, (now_s - int(last_ts)) // 3600)
        msg = f"No new weather observations have been stored for {hrs} hours. Check the internet connection or the Health page."
    else:
        msg = "No weather observations have been stored in the last 6 hours despite a configured location. Check the Health page."
    return [Alert("weather_stale", "Weather data is stale", msg, priority=3, click_path="/health")]


def analysis_stale(ctx: RuleContext) -> list[Alert]:
    """Alert when ``last_analysis_run`` is older than 36 hours and > 3 days of samples exist."""
    now_s = int(ctx.now.timestamp())
    limit = now_s + CLOCK_SLACK_S
    span_row = ctx.conn.execute("SELECT MIN(ts), MAX(ts) FROM sample WHERE ts <= ?", (limit,)).fetchone()
    if span_row is None or span_row[0] is None or span_row[1] is None:
        return []
    if int(span_row[1]) - int(span_row[0]) <= ANALYSIS_MIN_SAMPLE_SPAN_S:
        return []

    raw_last = str(config.get_setting(ctx.conn, "last_analysis_run") or "").strip()
    last_at: int | None = None
    last_err: str | None = None
    if raw_last:
        if raw_last.isdigit():
            last_at = int(raw_last)
        else:
            try:
                parsed = json.loads(raw_last)
                if isinstance(parsed, dict):
                    if parsed.get("at") is not None:
                        last_at = int(parsed["at"])
                    if parsed.get("error"):
                        last_err = str(parsed["error"]).strip()
            except (ValueError, TypeError):
                pass
    if last_err:
        return [Alert(
            "analysis_stale", "Nightly analysis failed",
            f"The latest nightly analysis reported an error: {last_err[:180]}. Check the Health page.",
            priority=3, click_path="/health",
        )]
    if last_at is None:
        mf = ctx.conn.execute("SELECT MAX(created_at) FROM model_fit WHERE created_at <= ?", (limit,)).fetchone()
        if mf is not None and mf[0] is not None:
            last_at = int(mf[0])

    if last_at is not None and now_s - last_at <= ANALYSIS_STALE_S:
        return []
    if last_at is None:
        msg = "More than 3 days of thermostat readings are stored, but the nightly analysis has not completed yet."
    else:
        hrs = max(36, (now_s - last_at) // 3600)
        msg = f"The nightly analyses have not run for {hrs} hours (they should run every night at 2 AM). Check the Health page."
    return [Alert("analysis_stale", "Nightly analysis is stale", msg, priority=3, click_path="/health")]


register_rule("weather_stale", weather_stale, cooldown_s=6 * 3600)
register_rule("analysis_stale", analysis_stale, cooldown_s=24 * 3600)


# ---- rule: indoor freeze / overheat safety guardrail -------------------------------------------------
_TAGS["indoor_extreme"] = "rotating_light,thermometer"
_TAGS["filter_due"] = "wrench"


def _setting_float(settings: dict, key: str, default: float) -> float:
    try:
        v = float(settings.get(key) or "")
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def indoor_extreme(ctx: RuleContext) -> list[Alert]:
    """Safety guardrail regardless of thermostat mode: indoor temp stays <= indoor_freeze_f or >= indoor_overheat_f
    across at least 2 consecutive recent readings in 30 min OR held at the latest reading for >= 10 min while
    telemetry is fresh and online (handling state deduplication when temperature stops changing)."""
    heard = heard_ts(ctx)
    now_s = int(ctx.now.timestamp())
    if heard is None or heard < now_s - 30 * 60 or offline_since(ctx.conn) is not None:
        return []
    end = pd.Timestamp(ctx.now)
    frame = ctx.samples_24h
    valid = (
        frame[frame.index <= end]["indoor_temp"].dropna()
        if frame is not None and len(frame) > 0 and "indoor_temp" in frame.columns
        else pd.Series(dtype="float64")
    )
    if len(valid) == 0:
        row = ctx.conn.execute(
            "SELECT ts, indoor_temp FROM sample WHERE ts <= ? AND indoor_temp IS NOT NULL ORDER BY ts DESC, rowid DESC LIMIT 1",
            (now_s,),
        ).fetchone()
        if row is None:
            return []
        valid = pd.Series(
            [float(row["indoor_temp"])],
            index=pd.DatetimeIndex([pd.Timestamp(int(row["ts"]), unit="s", tz="UTC")]),
            dtype="float64",
        )
    latest_ts = valid.index[-1]
    latest_val = float(valid.iloc[-1])
    held_s = (end - latest_ts).total_seconds()
    recent = valid[valid.index >= end - pd.Timedelta(minutes=30)]
    freeze_f = _setting_float(ctx.settings, "indoor_freeze_f", 52.0)
    overheat_f = _setting_float(ctx.settings, "indoor_overheat_f", 88.0)

    freeze_hit = latest_val <= freeze_f and (
        (len(recent) >= 2 and bool((recent.iloc[-2:] <= freeze_f).all())) or held_s >= 10 * 60
    )
    if freeze_hit:
        return [Alert(
            "indoor_extreme", "Indoor temperature dangerously low",
            f"Indoor temperature has stayed at or below {freeze_f:.0f} °F (now {latest_val:.1f} °F). Check heat, power, and pipes.",
            priority=5, click_path="/",
        )]
    overheat_hit = latest_val >= overheat_f and (
        (len(recent) >= 2 and bool((recent.iloc[-2:] >= overheat_f).all())) or held_s >= 10 * 60
    )
    if overheat_hit:
        return [Alert(
            "indoor_extreme", "Indoor temperature dangerously high",
            f"Indoor temperature has stayed at or above {overheat_f:.0f} °F (now {latest_val:.1f} °F). Check cooling and ventilation.",
            priority=5, click_path="/",
        )]
    return []


def filter_status(conn: sqlite3.Connection, now: datetime) -> dict:
    """Cumulative heating + cooling runtime hours and days since the most recent ``filter_change`` log entry."""
    interval_h = config.get_float(conn, "filter_interval_run_hours") or 350.0
    interval_d = config.get_float(conn, "filter_interval_days") or 90.0
    row = conn.execute(
        "SELECT id, date, title FROM log_entry WHERE category = 'filter_change' ORDER BY date DESC, id DESC LIMIT 1"
    ).fetchone()
    if row is None or not row["date"]:
        return {
            "tracked": False, "last_date": None, "last_title": None,
            "run_hours": 0.0, "days": 0.0,
            "interval_hours": interval_h, "interval_days": interval_d,
            "pct_hours": 0.0, "pct_days": 0.0, "due": False,
        }
    tz = _safe_zone(config.get_setting(conn, "tz"))
    try:
        last_dt = datetime.fromisoformat(str(row["date"])[:10]).replace(tzinfo=tz)
        last_ts = int(last_dt.timestamp())
    except ValueError:
        return {
            "tracked": False, "last_date": None, "last_title": None,
            "run_hours": 0.0, "days": 0.0,
            "interval_hours": interval_h, "interval_days": interval_d,
            "pct_hours": 0.0, "pct_days": 0.0, "due": False,
        }
    now_s = int(now.timestamp())
    days = max(0.0, (now_s - last_ts) / 86400.0)
    cyc = conn.execute(
        "SELECT COALESCE(SUM(CASE WHEN end_ts IS NOT NULL AND end_ts > start_ts THEN end_ts - start_ts ELSE 0 END), 0) "
        "FROM cycle WHERE start_ts >= ? AND start_ts <= ?",
        (last_ts, now_s),
    ).fetchone()
    run_h = float(cyc[0] or 0.0) / 3600.0
    pct_h = min(100.0, round(100.0 * run_h / max(1.0, interval_h), 1))
    pct_d = min(100.0, round(100.0 * days / max(1.0, interval_d), 1))
    due = (run_h >= interval_h) or (days >= interval_d)
    return {
        "tracked": True, "last_date": str(row["date"])[:10], "last_title": row["title"] or "Filter change",
        "run_hours": round(run_h, 1), "days": round(days, 1),
        "interval_hours": interval_h, "interval_days": interval_d,
        "pct_hours": pct_h, "pct_days": pct_d, "due": due,
    }


def filter_due(ctx: RuleContext) -> list[Alert] | None:
    """Daytime reminder when runtime hours or days since the last logged filter change exceed the configured interval."""
    local_now = ctx.now.astimezone(_zone(ctx))
    if not (9 <= local_now.hour < 20):
        return None
    st = filter_status(ctx.conn, ctx.now)
    if not st["tracked"] or not st["due"]:
        return []
    return [Alert(
        "filter_due", "Air filter change due",
        f"The system has run {st['run_hours']:.0f} h over {st['days']:.0f} days since the last logged filter change "
        f"(interval: {st['interval_hours']:.0f} h or {st['interval_days']:.0f} days). Log the change on Equipment when done.",
        priority=2, click_path="/equipment",
    )]


register_rule("indoor_extreme", indoor_extreme, cooldown_s=3 * 3600)
register_rule("filter_due", filter_due, cooldown_s=7 * 86400)


RULE_META: dict[str, tuple[str, str]] = {
    "falling_behind": ("Heating falling behind", "Heat ran 45+ min straight while indoor temp stayed >=2 °F below setpoint and not rising."),
    "falling_behind_cool": ("Cooling falling behind", "Cooling ran 45+ min straight while indoor temp stayed >=2 °F above setpoint and not dropping."),
    "wont_keep_up": ("Cold-weather forecast shortfall", "24 h thermal forecast predicts indoor temp dropping >2 °F below heating setpoint."),
    "wont_keep_up_cool": ("Hot-weather forecast shortfall", "24 h thermal forecast predicts indoor temp rising >2 °F above cooling setpoint."),
    "indoor_extreme": ("Freeze / overheat safety", "Indoor temperature reaches dangerous freeze or overheat thresholds regardless of mode."),
    "connection_down": ("Thermostat connection down", "No thermostat readings for 20+ min (or cloud sign-in rejected), with all-clear when restored."),
    "humidity": ("Indoor humidity extremes", "Indoor humidity stays above 60% for 24 h or below 25% for 48 h."),
    "unusual_day": ("Unusually high daily runtime", "Yesterday's runtime exceeded the expected weather-normalized range."),
    "equipment_trend": ("Equipment performance drop", "Weekly check for sustained drops in delivered capacity or setback recovery speed."),
    "backup_heat_mild": ("Backup heat in mild weather", "Auxiliary/strip heat ran >=30 min/day at >=40 °F outside on 3+ days in a week."),
    "short_cycling": ("Frequent short cycles", "High share of brief compressor cycles across multiple days."),
    "standby_rise": ("Standby power rise", "Idle electrical draw rose noticeably above its baseline (requires power monitor)."),
    "filter_due": ("Air filter change due", "Runtime hours or days since your last logged filter change reached the reminder interval."),
    "weather_stale": ("Weather feed stale", "No new weather observations stored for 6+ hours."),
    "analysis_stale": ("Nightly analysis stale / failed", "Nightly analysis has not run for 36+ hours or reported an error."),
    "daily_digest": ("Morning summary digest", "Daily morning summary of yesterday's runtime, estimated cost, and tonight's low."),
}


def rules_summary(conn: sqlite3.Connection) -> list[dict]:
    """Metadata, mute state, active episode flag, and latest firing for every alert rule (including daily_digest)."""
    muted = muted_kinds({"alerts_muted": config.get_setting(conn, "alerts_muted")})
    all_muted = "all" in muted
    kinds = list(RULES.keys()) + ["daily_digest"]
    last_rows = {
        r["kind"]: {"ts": int(r["ts"]) * 1000, "state": "muted" if r["muted"] else "sent" if r["sent"] else "not_sent"}
        for r in conn.execute(
            "SELECT a.kind, a.ts, a.sent, a.muted FROM alert a "
            "INNER JOIN (SELECT kind, MAX(id) AS max_id FROM alert GROUP BY kind) m ON a.id = m.max_id"
        ).fetchall()
    }
    out: list[dict] = []
    for k in kinds:
        label, desc = RULE_META.get(k, (k.replace("_", " ").title(), ""))
        cd = RULES[k].cooldown_s if k in RULES else 86400
        last = last_rows.get(k)
        out.append({
            "kind": k,
            "label": label,
            "description": desc,
            "cooldown_h": round(cd / 3600.0, 1),
            "muted": all_muted or (k in muted),
            "active": _is_active(conn, k) if k in RULES else False,
            "last_ts": last["ts"] if last else None,
            "last_state": last["state"] if last else None,
        })
    return out
