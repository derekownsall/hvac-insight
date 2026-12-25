"""Physics-driven Thermal Autopilot for SmartHVAC / MRCOOL variable-speed heat pumps.

Uses everything HVAC Insight has measured about the specific house and equipment:
- Change-point balance point (Tb), heat-loss index (HLI), wind infiltration (`wind_coef`), and solar sensitivity (`sun_coef`)
- Empirical & physical cold/hot limits (`cold_limit_emp` / `cold_limit_phys`)
- Thermal coast time constant (`tau_h` from `rc_heat` when Grade C+, conservative HUD/site prior otherwise)
- RESNET/AHRI variable-speed COP curves (`expected.py`) for true COP-vs-envelope energy balance
- Outdoor defrost-zone awareness (`30–42 °F` + high outdoor RH) & indoor dew-point dehumidification (`psychro.py`)
- Regime-aware inactive-rail pinning (never sends winter commands just to move `cool_sp`, or summer commands for `heat_sp`)
- Adaptive overnight setback & pre-wake staged recovery scaled to dawn capacity margin
- Direction-aware ±1 °F smooth inverter ramping + anti-short-cycling rate limiting (45 min, 60 min in defrost zone)
- Automatic manual-override detection (yields whenever the homeowner adjusts the wall thermostat or phone app)

Operates in three modes via ``setting.autopilot_mode``:
- ``off``: evaluates on demand for display only; never sends commands
- ``dry_run`` (default): evaluates every minute and logs decisions when targets change without touching the thermostat
- ``live``: evaluates every minute and sends verified ``thermostatActions`` commands (rate-limited between nudges)
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from hvac import collector, config, cost
from hvac.analysis import coldlimit, engine, expected, rc_model
from hvac.analysis.direction import effective_mode_name
from hvac.cloud import control
from hvac.cloud.parse import mac_matches, mode_name
from hvac.weather import psychro

log = logging.getLogger(__name__)

MIN_AUTOPILOT_INTERVAL_S = 45 * 60   # anti-short-cycling: at least 45 min between automated nudges
DEFROST_INTERVAL_S = 60 * 60         # gentler 60-min spacing on heating ramps inside the outdoor frost zone
SHOULDER_DEADBAND_F = 4.0            # prevent morning-heat -> afternoon-AC fighting on mild sunny days
MAX_SAMPLE_AGE_S = 15 * 60           # refuse to act if thermostat telemetry is older than 15 min
MAX_WEATHER_AGE_S = 2 * 3600         # refuse to act if outdoor weather is older than 2 hours
MAX_STEP_F = 1.0                     # smooth inverter ramp: at most +1 °F heat / -1 °F cool per load-increasing step
DEWPOINT_ON_F = 60.0                 # indoor dew-point latch ON threshold (feels muggy above ~60 °F DP)
DEWPOINT_OFF_F = 56.5                # indoor dew-point latch OFF threshold (hysteresis band)
HUMIDITY_CEILING_RH = 64.0           # safety RH% ceiling for dehumidification even at cool indoor temps
HUMIDITY_RELEASE_RH = 60.0
DEHUM_FLOOR_F = 70.0                 # never overcool below 70 °F trying to dehumidify
DEFROST_LOW_F = 30.0
DEFROST_HIGH_F = 42.0
DEFROST_RH_PCT = 78.0
DEFAULT_BALANCE_F = 58.0
DEFAULT_COLD_LIMIT_F = 29.0


@dataclass(frozen=True)
class AutopilotDecision:
    ts: int
    autopilot_mode: str              # off | dry_run | live
    action: str                      # hold | adjust | override_yield | no_data
    strategy: str                    # schedule | preheat_freeze | freeze_hold | prewake_recovery | solar_coast | shoulder_deadband | precool | humidity_guard | override | off_hold | away_hold | stale_data | stale_weather
    target_mode: str
    target_heat_sp: float
    target_cool_sp: float
    current_mode: str
    current_heat_sp: float
    current_cool_sp: float
    headline: str
    plain: str
    tech: str
    changed: bool
    override_until: int | None = None
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts * 1000,
            "autopilot_mode": self.autopilot_mode,
            "action": self.action,
            "strategy": self.strategy,
            "target_mode": self.target_mode,
            "target_heat_sp": self.target_heat_sp,
            "target_cool_sp": self.target_cool_sp,
            "current_mode": self.current_mode,
            "current_heat_sp": self.current_heat_sp,
            "current_cool_sp": self.current_cool_sp,
            "headline": self.headline,
            "plain": self.plain,
            "tech": self.tech,
            "changed": self.changed,
            "override_until": self.override_until * 1000 if self.override_until else None,
            "signals": self.signals,
        }


def _cfg_f(conn: sqlite3.Connection, key: str, default: float) -> float:
    v = config.get_float(conn, key)
    return float(v) if v is not None and math.isfinite(v) else default


def _cfg_i(conn: sqlite3.Connection, key: str, default: int) -> int:
    raw = config.get_setting(conn, key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return default


def _is_sleep_hour(hour: int, start_h: int, end_h: int) -> bool:
    if start_h == end_h:
        return False
    if start_h < end_h:
        return start_h <= hour < end_h
    return hour >= start_h or hour < end_h


def _mins_until_wake(local_now: datetime, sleep_start: int, sleep_end: int) -> int | None:
    """Minutes remaining until ``sleep_end:00`` while inside the sleep window, else None."""
    if not _is_sleep_hour(local_now.hour, sleep_start, sleep_end):
        return None
    wake = local_now.replace(hour=sleep_end, minute=0, second=0, microsecond=0)
    if wake <= local_now:
        wake = wake + timedelta(days=1)
    return max(0, int((wake - local_now).total_seconds() // 60))


def _forecast_window(conn: sqlite3.Connection, now_s: int, hours_ahead: int) -> pd.DataFrame:
    rows = conn.execute(
        "SELECT ts, temp, ghi, wind, rh FROM weather WHERE source = 'forecast' AND ts >= ? AND ts <= ? ORDER BY ts",
        (now_s - 1800, now_s + hours_ahead * 3600),
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["ts", "temp", "ghi", "wind", "rh"])
    return pd.DataFrame([dict(r) for r in rows])


def _last_sent_autopilot_ts(conn: sqlite3.Connection) -> int | None:
    row = conn.execute(
        "SELECT MAX(ts) FROM control_log "
        "WHERE source IN ('autopilot', 'autopilot_apply') AND dry_run = 0 AND status IN ('sent', 'sent_ack')"
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def _wind_slope_and_ref(cp_heat, rc_usable, is_hud: bool) -> tuple[float, float]:
    """Return ``(frac_per_mph, wind_ref_mph)`` for wind-driven heating load increase.

    From ``changepoint.py``: ``runtime = b0 + b1*HDD + b_wind*(U - U_ref)*HDD/24``,
    so fractional load shift per mph above ``U_ref`` is ``b_wind / (24 * b1)``.
    """
    if cp_heat is not None and cp_heat.ok:
        b1 = cp_heat.values.get("heat_loss_index")
        bw = cp_heat.values.get("wind_coef")
        wref = (cp_heat.details or {}).get("wind_ref")
        if (
            b1 is not None and bw is not None
            and math.isfinite(float(b1)) and math.isfinite(float(bw))
            and float(b1) > 5.0 and 0.0 < float(bw) < 250.0
        ):
            slope = min(0.05, float(bw) / (24.0 * float(b1)))
            ref = float(wref) if (wref is not None and math.isfinite(float(wref))) else 8.0
            return slope, ref
    if rc_usable is not None:
        k_ua = getattr(rc_usable, "k_ua", None)
        k_inf = getattr(rc_usable, "k_inf", None)
        if k_ua and k_inf and math.isfinite(k_ua) and math.isfinite(k_inf) and k_ua > 0 and k_inf > 0:
            return min(0.05, float(k_inf) / float(k_ua)), 8.0
    # Conservative prior for HUD manufactured homes (exposed belly board / higher infiltration)
    return (0.012, 8.0) if is_hud else (0.0, 8.0)


def _effective_outdoor_f(
    temp_f: float | None,
    wind_mph: float | None,
    tb: float,
    wind_slope: float,
    wind_ref: float,
) -> float | None:
    """Wind-adjusted effective outdoor temperature (degF) for heating load."""
    if temp_f is None or not math.isfinite(temp_f):
        return None
    if wind_mph is None or not math.isfinite(wind_mph) or wind_slope <= 0.0 or temp_f >= tb:
        return float(temp_f)
    delta_load_frac = wind_slope * (float(wind_mph) - wind_ref)
    shift_f = max(-6.0, min(12.0, delta_load_frac * max(0.0, tb - float(temp_f))))
    return float(temp_f) - shift_f


def _in_defrost_zone(temp_f: float | None, rh_pct: float | None) -> bool:
    """True when outdoor air sits in the peak evaporator frosting zone (30–42 °F & RH >= 78%)."""
    if temp_f is None or rh_pct is None:
        return False
    if not (math.isfinite(temp_f) and math.isfinite(rh_pct)):
        return False
    return DEFROST_LOW_F <= temp_f <= DEFROST_HIGH_F and rh_pct >= DEFROST_RH_PCT


def _heating_cop_at(conn: sqlite3.Connection, temp_f: float, *, speed: str = "normal") -> float:
    """Estimate heating COP at outdoor ``temp_f`` using RESNET/AHRI ratings (or variable-speed default)."""
    rat = expected._ratings(conn)
    b47 = config.get_float(conn, "rated_btuh_47")
    b17 = config.get_float(conn, "rated_btuh_17")
    b5 = config.get_float(conn, "rated_btuh_5")
    if rat is not None and b47 and b17 and b47 > 0 and b17 > 0:
        cap5 = b5 if (b5 and b5 > 0) else b17 * 0.78
        if temp_f < 17.0:
            cap = cap5 + (b17 - cap5) * (temp_f - 5.0) / 12.0
        else:
            cap = b17 + (b47 - b17) * (temp_f - 17.0) / 30.0
        cap = max(cap5 * 0.5, cap)
        w_lo, w_full, w_hi = expected.at(rat["points"], temp_f)
        # During a forced pre-heat boost, an inverter runs closer to high speed (lower part-load COP);
        # during steady holding it modulates between low and full.
        watts = w_hi if speed == "boost" else w_full
        if watts > 50.0:
            cop = cap / (watts * cost.BTUH_PER_WATT)
            # Inverter high-speed boost incurs ~8% part-load penalty relative to steady modulation
            if speed == "boost" and rat["kind"] == "variable":
                cop *= 0.92
            return max(1.1, min(6.0, float(cop)))
    # Fallback cold-climate variable-speed heat-pump curve
    base = 2.0 + max(0.0, (temp_f - 5.0)) * (1.8 / 42.0)
    base = max(1.3, min(4.8, base))
    return base * 0.92 if speed == "boost" else base


def _preheat_saves_energy(
    conn: sqlite3.Connection,
    out_now: float,
    trough_f: float,
    boost_f: float,
    hold_h: float,
    tau_h: float,
    home_heat: float,
) -> tuple[bool, float, float]:
    """First-law 1R1C check: does COP gain beat extra envelope heat loss on a flat electric rate?

    Returns ``(passes, cop_ratio, required_ratio)``.
    """
    cop_warm = _heating_cop_at(conn, out_now, speed="boost")
    cop_cold = _heating_cop_at(conn, trough_f, speed="normal")
    cop_ratio = cop_warm / max(1.0, cop_cold)
    dt_env = max(10.0, home_heat - out_now)
    t_coast = (boost_f * max(3.0, tau_h)) / dt_env
    required = 1.0 + (hold_h + 0.5 * t_coast) / max(3.0, tau_h)
    return (cop_ratio > required and out_now >= trough_f + 10.0), cop_ratio, required


def _detect_external_override(
    conn: sqlite3.Connection, now_s: int, override_hours: float, device_mac: str = ""
) -> tuple[int | None, str | None]:
    """Detect manual setpoint/mode changes made on the wall thermostat or MRCOOL mobile app (iOS/Android/Device)."""
    window_s = int(max(0.5, override_hours) * 3600)
    raw_cleared = (config.get_setting(conn, "autopilot_override_cleared_at") or "").strip()
    cleared_at = int(raw_cleared) if raw_cleared.isdigit() else 0
    # Query newest first so an active WebSocket stream never truncates the most recent manual change, then reverse.
    rows = conn.execute(
        "SELECT received_at, payload_json FROM raw_event "
        "WHERE source = 'live' AND received_at >= ? AND received_at <= ? "
        "ORDER BY received_at DESC, id DESC LIMIT 2000",
        (now_s - window_s - 3600, now_s + 60),
    ).fetchall()
    rows.reverse()
    prev_sig: tuple | None = None
    last_ext_ts: int | None = None
    last_ext_src: str | None = None
    for r in rows:
        try:
            p = json.loads(r["payload_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(p, dict) or p.get("message_type") != "StateUpdate":
            continue
        if device_mac and p.get("mac_address") and not mac_matches(p.get("mac_address"), device_mac):
            continue
        act = p.get("action")
        if not isinstance(act, dict):
            continue
        ms = act.get("manual_settings") if isinstance(act.get("manual_settings"), dict) else {}
        sig = (
            act.get("mode"),
            ms.get("heat_set_point"),
            ms.get("cool_set_point"),
            ms.get("auto_heat_set_point"),
            ms.get("auto_cool_set_point"),
        )
        ts = int(r["received_at"])
        src = str(act.get("action_source") or "").strip()
        if prev_sig is not None and sig != prev_sig and ts > cleared_at and ts >= now_s - window_s:
            src_low = src.lower()
            if src_low and not src_low.startswith("web") and not src_low.startswith("direction:"):
                # Make sure this isn't an echo of an autopilot command sent in the last 90 seconds
                ap_echo = conn.execute(
                    "SELECT 1 FROM control_log WHERE source IN ('autopilot', 'autopilot_apply') "
                    "AND dry_run = 0 AND ts BETWEEN ? AND ? LIMIT 1",
                    (ts - 90, ts + 15),
                ).fetchone()
                if ap_echo is None:
                    last_ext_ts = ts
                    last_ext_src = src
        prev_sig = sig
    if last_ext_ts is not None and last_ext_ts + window_s > now_s:
        return last_ext_ts + window_s, last_ext_src
    return None, None


def decide(conn: sqlite3.Connection, now: datetime | None = None, *, persist: bool = False) -> AutopilotDecision:
    """Compute the optimal physics-driven thermostat decision for ``now`` without sending any command.

    Read-only by default (``persist=False``) so ``GET /api/control`` never takes a SQLite write lock;
    ``autopilot.step()`` passes ``persist=True`` to latch detected overrides and humidity hysteresis.
    """
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_s = int(now_dt.timestamp())
    tz = ZoneInfo(config.get_setting(conn, "tz") or "America/New_York")
    local_now = now_dt.astimezone(tz)
    ap_mode = (config.get_setting(conn, "autopilot_mode") or "dry_run").strip().lower()
    if ap_mode not in ("off", "dry_run", "live"):
        ap_mode = "dry_run"

    # Latest live thermostat reading
    sample = conn.execute(
        "SELECT ts, indoor_temp, indoor_rh, heat_sp, cool_sp, mode, preset_id, action_source, equipment_status "
        "FROM sample WHERE ts <= ? ORDER BY ts DESC, rowid DESC LIMIT 1",
        (now_s + 300,),
    ).fetchone()
    if sample is None or sample["indoor_temp"] is None:
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="no_data", strategy="schedule",
            target_mode="heat", target_heat_sp=68.0, target_cool_sp=73.0,
            current_mode="heat", current_heat_sp=68.0, current_cool_sp=73.0,
            headline="Waiting for live thermostat reading",
            plain="No recent thermostat reading is available yet.",
            tech="sample table empty or missing indoor_temp.",
            changed=False,
        )

    # IMPORTANT: preserve the thermostat's actual mode (3 -> "auto", 0 -> "off", 1 -> "heat", 2 -> "cool").
    # Never replace "auto" with effective_mode_name(), which collapses Auto into heat/cool for analytics!
    cur_mode = mode_name(sample["mode"]) or "heat"
    if cur_mode not in ("off", "heat", "cool", "auto"):
        cur_mode = "heat"
    active_regime = effective_mode_name(sample["mode"], sample["action_source"]) or cur_mode
    cur_heat = float(sample["heat_sp"] if sample["heat_sp"] is not None else 68.0)
    cur_cool = float(sample["cool_sp"] if sample["cool_sp"] is not None else 73.0)
    indoor_f = float(sample["indoor_temp"])
    indoor_rh = float(sample["indoor_rh"]) if sample["indoor_rh"] is not None else None
    raw_dp = psychro.dew_point_f(indoor_f, indoor_rh) if indoor_rh is not None else float("nan")
    indoor_dp = float(raw_dp) if math.isfinite(raw_dp) else None

    # Freshness guard on thermostat telemetry:
    # `sample` only inserts on state change (deduplicated via same_state), while `raw_event` records every 5-min
    # heartbeat/poll. Check both offline_since() and the newest live/record raw_event timestamp!
    if collector.offline_since(conn) is not None:
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="no_data", strategy="stale_data",
            target_mode=cur_mode, target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode=cur_mode, current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline="Thermostat is offline — holding hands-off",
            plain="The thermostat is currently reported offline, so Autopilot is waiting for it to reconnect.",
            tech="Telemetry freshness guard triggered: collector.offline_since() is open.",
            changed=False,
        )
    last_raw = conn.execute(
        "SELECT MAX(received_at) FROM raw_event WHERE source IN ('live', 'record') AND received_at <= ?",
        (now_s + 300,),
    ).fetchone()
    last_heard_ts = max(int(sample["ts"]), int(last_raw[0]) if last_raw and last_raw[0] is not None else 0)
    telemetry_age_s = now_s - last_heard_ts
    if telemetry_age_s > MAX_SAMPLE_AGE_S:
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="no_data", strategy="stale_data",
            target_mode=cur_mode, target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode=cur_mode, current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline="Telemetry is stale — holding hands-off",
            plain=f"The last message from the thermostat is {telemetry_age_s // 60} min old, so Autopilot is waiting for fresh data.",
            tech=f"Telemetry freshness guard triggered: last_heard age {telemetry_age_s}s > {MAX_SAMPLE_AGE_S}s.",
            changed=False,
        )

    # Safety hold: never turn an OFF thermostat back ON, and never override Away or Vacation
    dev = control._latest_device_context(conn)
    preset_id = int(sample["preset_id"]) if sample["preset_id"] is not None else int(dev.get("preset_id") or 0)
    hold_active = int(dev.get("hold_settings_active") or 0)
    if cur_mode == "off":
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="hold", strategy="off_hold",
            target_mode="off", target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode="off", current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline="Thermostat is Off — holding hands-off",
            plain="Your thermostat is switched Off, so Thermal Autopilot will not turn it back on.",
            tech="OFF safety guard: cur_mode='off'; Autopilot never powers a turned-off system back on.",
            changed=False,
        )
    if preset_id == 2 or hold_active == 4:
        label = "Vacation" if hold_active == 4 else "Away"
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="hold", strategy="away_hold",
            target_mode=cur_mode, target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode=cur_mode, current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline=f"{label} mode active — holding hands-off",
            plain=f"Your thermostat is in {label} mode, so Thermal Autopilot is holding hands-off until you return.",
            tech=f"{label} safety guard: preset_id={preset_id}, hold_settings_active={hold_active}.",
            changed=False,
        )

    # Base schedule config
    home_heat = _cfg_f(conn, "autopilot_home_heat", 68.0)
    sleep_heat = _cfg_f(conn, "autopilot_sleep_heat", 66.0)
    home_cool = _cfg_f(conn, "autopilot_home_cool", 73.0)
    sleep_cool = _cfg_f(conn, "autopilot_sleep_cool", 72.0)
    sleep_start = _cfg_i(conn, "autopilot_sleep_start", 22)
    sleep_end = _cfg_i(conn, "autopilot_sleep_end", 6)
    override_hours = _cfg_f(conn, "autopilot_override_hours", 3.0)
    max_boost = min(3.0, max(0.0, _cfg_f(conn, "autopilot_max_boost_f", 2.0)))
    is_sleep = _is_sleep_hour(local_now.hour, sleep_start, sleep_end)
    mins_to_wake = _mins_until_wake(local_now, sleep_start, sleep_end)

    # Layer 0: Manual override respect (both web UI and external wall/iOS/Android changes)
    raw_ovr = (config.get_setting(conn, "autopilot_override_until") or "").strip()
    override_until = int(raw_ovr) if raw_ovr.isdigit() else None
    ext_until, ext_src = _detect_external_override(conn, now_s, override_hours, device_mac=dev.get("mac_address", ""))
    ovr_source = "dashboard"
    if ext_until and (override_until is None or ext_until > override_until):
        override_until = ext_until
        ovr_source = ext_src or "thermostat"
        if persist:
            config.set_setting(conn, "autopilot_override_until", str(override_until))
    if override_until and override_until > now_s:
        until_str = datetime.fromtimestamp(override_until, tz).strftime("%I:%M %p").lstrip("0")
        via = f" ({ovr_source})" if ovr_source != "dashboard" else ""
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="override_yield", strategy="override",
            target_mode=cur_mode, target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode=cur_mode, current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline=f"Yielding to your manual change{via} until {until_str}",
            plain=f"You adjusted the thermostat manually{via}, so Thermal Autopilot is holding hands-off until {until_str}.",
            tech=f"Manual override lock active (source={ovr_source}, override_until={override_until}, remaining={(override_until - now_s)//60} min).",
            changed=False, override_until=override_until,
        )

    # Pull learned house & equipment physics
    cp_heat = engine.latest(conn, "cp_heat")
    tb = float(cp_heat.values["balance_point"]) if (cp_heat and cp_heat.ok and cp_heat.values.get("balance_point") is not None) else DEFAULT_BALANCE_F
    hli = float(cp_heat.values["heat_loss_index"]) if (cp_heat and cp_heat.ok and cp_heat.values.get("heat_loss_index") is not None) else None
    sun_coef = float(cp_heat.values["sun_coef"]) if (cp_heat and cp_heat.ok and cp_heat.values.get("sun_coef") is not None) else None

    cold_info = coldlimit.now_summary(conn, pd.Timestamp(now_dt), tz.key)
    lim = cold_info.get("limit") if isinstance(cold_info, dict) else None
    cold_limit_f = float(lim["limit_f"]) if (lim and lim.get("limit_f") is not None) else DEFAULT_COLD_LIMIT_F
    cold_limit_kind = lim.get("limit_kind") if lim else "continuous_run"

    rc_res = engine.latest(conn, "rc_heat")
    rc_usable = rc_model.usable_fit(rc_res, "heat")
    tau_h = float(rc_usable.tau_h) if (rc_usable is not None and math.isfinite(rc_usable.tau_h)) else None
    is_hud = (config.get_setting(conn, "housing_type") or "").strip().lower() == "manufactured_hud"
    eff_tau_h = tau_h if tau_h is not None else (6.0 if is_hud else 10.0)
    wind_slope, wind_ref = _wind_slope_and_ref(cp_heat, rc_usable, is_hud)

    # Current outdoor weather (latest observation at or before now, never a future forecast row!) + 24h forecast
    wx_now = conn.execute(
        "SELECT ts, temp, ghi, wind, rh FROM weather WHERE temp IS NOT NULL AND source <> 'forecast' AND ts <= ? "
        "ORDER BY ts DESC LIMIT 1",
        (now_s + 900,),
    ).fetchone()
    if wx_now is None:
        wx_now = conn.execute(
            "SELECT ts, temp, ghi, wind, rh FROM weather WHERE temp IS NOT NULL AND ts <= ? ORDER BY ts DESC LIMIT 1",
            (now_s + 1800,),
        ).fetchone()
    if wx_now is None or (now_s - int(wx_now["ts"])) > MAX_WEATHER_AGE_S:
        wx_age_m = ((now_s - int(wx_now["ts"])) // 60) if wx_now is not None else None
        return AutopilotDecision(
            ts=now_s, autopilot_mode=ap_mode, action="no_data", strategy="stale_weather",
            target_mode=cur_mode, target_heat_sp=cur_heat, target_cool_sp=cur_cool,
            current_mode=cur_mode, current_heat_sp=cur_heat, current_cool_sp=cur_cool,
            headline="Waiting for fresh outdoor weather — holding",
            plain="Outdoor weather data is missing or older than 2 hours, so Autopilot is holding until weather updates.",
            tech=f"Weather freshness guard triggered (age_min={wx_age_m}, max={MAX_WEATHER_AGE_S // 60}m).",
            changed=False,
        )
    out_now = float(wx_now["temp"]) if wx_now["temp"] is not None else None
    wind_now = float(wx_now["wind"]) if wx_now["wind"] is not None else None
    out_rh_now = float(wx_now["rh"]) if wx_now["rh"] is not None else None
    ghi_now = float(wx_now["ghi"]) if wx_now["ghi"] is not None else 0.0
    if wind_now is None:
        w_row = conn.execute(
            "SELECT wind FROM weather WHERE wind IS NOT NULL AND ts BETWEEN ? AND ? ORDER BY ABS(ts - ?) LIMIT 1",
            (now_s - MAX_WEATHER_AGE_S, now_s + 3600, now_s),
        ).fetchone()
        if w_row and w_row["wind"] is not None:
            wind_now = float(w_row["wind"])
    if out_rh_now is None:
        rh_row = conn.execute(
            "SELECT rh FROM weather WHERE rh IS NOT NULL AND ts BETWEEN ? AND ? ORDER BY ABS(ts - ?) LIMIT 1",
            (now_s - MAX_WEATHER_AGE_S, now_s + 3600, now_s),
        ).fetchone()
        if rh_row and rh_row["rh"] is not None:
            out_rh_now = float(rh_row["rh"])
    out_eff_now = _effective_outdoor_f(out_now, wind_now, tb, wind_slope, wind_ref)
    defrost_now = _in_defrost_zone(out_now, out_rh_now)

    fc18 = _forecast_window(conn, now_s, 18)
    fc4 = _forecast_window(conn, now_s, 4)
    fc24 = _forecast_window(conn, now_s, 24)
    low_18 = float(fc18["temp"].min()) if len(fc18) and fc18["temp"].notna().any() else out_now
    high_18 = float(fc18["temp"].max()) if len(fc18) and fc18["temp"].notna().any() else out_now
    high_4 = float(fc4["temp"].max()) if len(fc4) and fc4["temp"].notna().any() else out_now
    ghi_4 = float(fc4["ghi"].max()) if len(fc4) and fc4["ghi"].notna().any() else ghi_now
    low_24 = float(fc24["temp"].min()) if len(fc24) and fc24["temp"].notna().any() else low_18
    high_24 = float(fc24["temp"].max()) if len(fc24) and fc24["temp"].notna().any() else high_18

    # Wind-adjusted effective forecast series for heating capacity & cold-snap timing
    fc18_eff: list[tuple[int, float]] = []
    for _, row in fc18.iterrows():
        t_val = float(row["temp"]) if pd.notna(row["temp"]) else None
        w_val = float(row["wind"]) if pd.notna(row["wind"]) else None
        e_val = _effective_outdoor_f(t_val, w_val, tb, wind_slope, wind_ref)
        if e_val is not None:
            fc18_eff.append((int(row["ts"]), e_val))
    low_18_eff = min((v for _, v in fc18_eff), default=out_eff_now)
    # Find soonest forecast crossing below cold_limit_f (for targeted 1-2h capacity-protection pre-heat)
    next_limit_cross_h: float | None = None
    for ts_f, e_val in fc18_eff:
        if e_val <= cold_limit_f and ts_f >= now_s:
            next_limit_cross_h = (ts_f - now_s) / 3600.0
            break
    # Estimate wind-adjusted effective temp at wake-up (sleep_end) for adaptive setback / pre-wake staging
    dawn_eff = low_18_eff
    if mins_to_wake is not None and fc18_eff:
        wake_ts = now_s + mins_to_wake * 60
        near_wake = [v for ts_f, v in fc18_eff if abs(ts_f - wake_ts) <= 7200]
        if near_wake:
            dawn_eff = min(near_wake)

    # Layer 1: Base schedule target (always preserves current thermostat mode)
    tgt_mode = cur_mode
    tgt_heat = sleep_heat if is_sleep else home_heat
    tgt_cool = sleep_cool if is_sleep else home_cool
    strategy = "schedule"
    reasons_plain: list[str] = []
    reasons_tech: list[str] = [
        f"Base {'sleep' if is_sleep else 'home'} schedule ({tgt_heat:.0f}°/{tgt_cool:.0f}°), mode={cur_mode}, "
        f"Tb={tb:.1f}°F, T_limit={cold_limit_f:.1f}°F ({cold_limit_kind}), "
        f"T_eff={out_eff_now:.1f}°F (dry {out_now:.1f}°F, wind {wind_now:.0f} mph)" if (out_eff_now is not None and wind_now is not None) else
        f"Base {'sleep' if is_sleep else 'home'} schedule ({tgt_heat:.0f}°/{tgt_cool:.0f}°), mode={cur_mode}, "
        f"Tb={tb:.1f}°F, T_limit={cold_limit_f:.1f}°F ({cold_limit_kind}), τ={'%.1fh' % tau_h if tau_h else 'prior %.0fh' % eff_tau_h}."
    ]
    if defrost_now:
        reasons_tech.append(f"Defrost zone active ({out_now:.1f}°F, {out_rh_now:.0f}% RH): boosts suppressed & 60m ramp spacing.")

    # Layer 2: Capacity-Protection Pre-Heat, Wind-Aware Freeze Hold & Adaptive Pre-Wake Staged Recovery
    diurnal_swing = (high_18 - low_18) if (high_18 is not None and low_18 is not None) else 0.0
    cold_eff = low_18_eff if low_18_eff is not None else low_18

    if tgt_mode in ("heat", "auto") and cold_eff is not None:
        # 2A. Targeted Pre-Heating (1-2h before capacity shortfall, OR verified first-law COP-vs-envelope gain)
        if not is_sleep and not defrost_now and max_boost >= 1.0 and eff_tau_h >= 5.0 and out_now is not None:
            capacity_imminent = (
                next_limit_cross_h is not None
                and 0.25 <= next_limit_cross_h <= 2.5
                and (out_eff_now is None or out_eff_now > cold_limit_f)
            )
            boost_cand = min(max_boost, 2.0 if cold_eff <= cold_limit_f - 4.0 else 1.0)
            cop_saves, cop_ratio, req_ratio = _preheat_saves_energy(
                conn, out_now, cold_eff, boost_cand, hold_h=1.5, tau_h=eff_tau_h, home_heat=home_heat
            )
            if capacity_imminent:
                tgt_heat = home_heat + boost_cand
                strategy = "preheat_freeze"
                reasons_plain.append(
                    f"Banking +{boost_cand:.0f} °F now ({out_now:.0f} °F outside) about {next_limit_cross_h:.1f} h before "
                    f"wind-adjusted lows drop to {cold_eff:.0f} °F (below your {cold_limit_f:.0f} °F steady-run limit)."
                )
                reasons_tech.append(
                    f"Capacity-protection pre-heat +{boost_cand:.0f}°F: T_eff crosses T_limit ({cold_limit_f:.1f}°F) in {next_limit_cross_h:.1f}h "
                    f"(min T_eff={cold_eff:.1f}°F, COP ratio={cop_ratio:.2f})."
                )
            elif cop_saves and cold_eff <= cold_limit_f + 2.0:
                tgt_heat = home_heat + boost_cand
                strategy = "preheat_freeze"
                reasons_plain.append(
                    f"Banking +{boost_cand:.0f} °F now ({out_now:.0f} °F outside) before temperatures drop to {cold_eff:.0f} °F — "
                    "higher afternoon efficiency beats the extra envelope heat loss."
                )
                reasons_tech.append(
                    f"First-law COP-shift pre-heat +{boost_cand:.0f}°F: COP ratio {cop_ratio:.2f} > required {req_ratio:.2f} (τ={eff_tau_h:.1f}h)."
                )

        # 2B. Adaptive Overnight Setback & Pre-Wake Staged Recovery
        if is_sleep and sleep_heat < home_heat:
            dawn_t = dawn_eff if dawn_eff is not None else cold_eff
            margin = (dawn_t - cold_limit_f) / max(10.0, tb - cold_limit_f)
            if cold_eff <= cold_limit_f + 2.0 or margin <= 0.15:
                tgt_heat = home_heat
                strategy = "freeze_hold"
                reasons_plain.append(
                    f"Holding steady at {home_heat:.0f} °F overnight instead of setting back — wind-adjusted lows hit "
                    f"{cold_eff:.0f} °F (near your {cold_limit_f:.0f} °F steady-run limit), avoiding a low-efficiency dawn recovery."
                )
                reasons_tech.append(
                    f"Sleep setback suppressed: min T_eff={cold_eff:.1f}°F (dry {low_18:.1f}°F), dawn margin={margin:.2f} <= 0.15; holding {home_heat:.0f}°F."
                )
            else:
                # Choose optimal overnight setback depth from dawn capacity margin & diurnal swing
                tight_margin = margin <= 0.35 or (cold_eff <= 35.0 and diurnal_swing >= 18.0)
                allowed_setback = min(1.0, home_heat - sleep_heat) if tight_margin else (home_heat - sleep_heat)
                night_heat = home_heat - allowed_setback
                if mins_to_wake is not None and mins_to_wake <= 90:
                    if allowed_setback <= 1.0:
                        if mins_to_wake <= 60:
                            tgt_heat = home_heat
                            strategy = "prewake_recovery"
                            reasons_plain.append(
                                f"Starting gentle pre-wake warmup to {home_heat:.0f} °F ({mins_to_wake} min before wake-up) "
                                "so the inverter stays in its efficient mid-speed band."
                            )
                            reasons_tech.append(f"Pre-wake recovery: {mins_to_wake}m to sleep_end, margin={margin:.2f}, stepping to {home_heat:.0f}°F.")
                        else:
                            tgt_heat = night_heat
                            if tight_margin and night_heat > sleep_heat:
                                strategy = "freeze_hold"
                                reasons_plain.append(f"Limiting overnight setback to 1 °F ({night_heat:.0f} °F) for an easy dawn recovery.")
                                reasons_tech.append(f"Adaptive 1°F setback cap: margin={margin:.2f}, min T_eff={cold_eff:.1f}°F.")
                    else:
                        # 2+ °F setback: stage +1 °F at 90-45 min before wake, then full home_heat inside 45 min
                        tgt_heat = home_heat if mins_to_wake <= 45 else min(home_heat, night_heat + 1.0)
                        strategy = "prewake_recovery"
                        reasons_plain.append(
                            f"Staging pre-wake warmup to {tgt_heat:.0f} °F ({mins_to_wake} min before wake-up) so the house "
                            f"reaches {home_heat:.0f} °F comfortably at high efficiency."
                        )
                        reasons_tech.append(
                            f"Staged pre-wake recovery: {mins_to_wake}m to sleep_end, night={night_heat:.0f}°F -> {tgt_heat:.0f}°F (margin={margin:.2f})."
                        )
                else:
                    tgt_heat = night_heat
                    if tight_margin and night_heat > sleep_heat:
                        strategy = "freeze_hold"
                        reasons_plain.append(
                            f"Limiting overnight setback to 1 °F ({night_heat:.0f} °F) — dawn capacity margin is tight at {cold_eff:.0f} °F effective."
                        )
                        reasons_tech.append(f"Adaptive 1°F setback cap: margin={margin:.2f}, ΔT={diurnal_swing:.1f}°F, min T_eff={cold_eff:.1f}°F.")

    # Layer 3: Solar-Gain Coast (uses rc_heat solar aperture or cp_heat sun_coef; never fires as a no-op)
    if strategy == "schedule" and not is_sleep and (9 <= local_now.hour < 12 or (7 <= local_now.hour < 12 and ghi_now >= 150.0)) and tgt_mode in ("heat", "auto"):
        a_s = getattr(rc_usable, "a_s", None) if rc_usable is not None else None
        solar_gain_est = (float(a_s) * ghi_4 * 2.0) if (a_s is not None and math.isfinite(a_s) and a_s > 0) else None
        strong_sun = (
            (solar_gain_est is not None and solar_gain_est >= 0.8)
            or (ghi_4 >= 350.0 and (sun_coef is None or sun_coef <= -10.0))
        )
        warming_past_tb = high_4 is not None and high_4 >= tb - 3.0
        house_warm = indoor_f >= home_heat - 0.5
        cand_heat = max(sleep_heat, home_heat - 1.0)
        if strong_sun and warming_past_tb and house_warm and cand_heat < home_heat:
            tgt_heat = cand_heat
            strategy = "solar_coast"
            reasons_plain.append(
                f"Trimming heat by 1 °F to {tgt_heat:.0f} °F — sunny skies and {high_4:.0f} °F are arriving within 4 hours, "
                "so letting solar gain warm the house saves runtime and avoids triggering AC later."
            )
            reasons_tech.append(
                f"Solar coast: 4h T_max={high_4:.1f}°F >= Tb-3 ({tb-3:.1f}°F), max GHI={ghi_4:.0f} W/m², T_in={indoor_f:.1f}°F, sun_coef={sun_coef}."
            )

    # Layer 4: Summer Pre-Cooling (12:00–15:00) & Indoor Dew-Point Humidity Guard (flattened if/elif!)
    in_cooling_regime = (
        tgt_mode == "cool"
        or (tgt_mode == "auto" and (
            active_regime == "cool"
            or (out_now is not None and out_now >= tb + 4.0)
            or (high_18 is not None and high_18 >= 76.0)
        ))
    )
    hum_latched = config.get_setting(conn, "autopilot_humidity_active") == "1"
    if indoor_rh is not None:
        dp_high = (indoor_dp is not None and indoor_dp >= DEWPOINT_ON_F) or indoor_rh >= HUMIDITY_CEILING_RH
        dp_low = (indoor_dp is None or indoor_dp <= DEWPOINT_OFF_F) and indoor_rh <= HUMIDITY_RELEASE_RH
        if dp_high and in_cooling_regime and out_now is not None and out_now >= 68.0:
            hum_latched = True
            if persist:
                config.set_setting(conn, "autopilot_humidity_active", "1")
        elif dp_low or not in_cooling_regime or (out_now is not None and out_now < 65.0):
            if hum_latched and persist:
                config.set_setting(conn, "autopilot_humidity_active", "0")
            hum_latched = False

    precool_window = (
        tgt_mode in ("cool", "auto")
        and high_18 is not None and high_18 >= 86.0
        and 12 <= local_now.hour < 15
        and out_now is not None and out_now <= high_18 - 5.0
    )
    if precool_window:
        tgt_cool = home_cool - 1.0
        strategy = "precool"
        reasons_plain.append(
            f"Pre-cooling 1 °F to {tgt_cool:.0f} °F while it's {out_now:.0f} °F outside before this afternoon's {high_18:.0f} °F peak."
        )
        reasons_tech.append(f"Summer pre-cool (12:00–15:00): T_out={out_now:.1f}°F vs peak {high_18:.1f}°F (higher EER2 window).")
    elif hum_latched and in_cooling_regime and indoor_rh is not None and indoor_f >= DEHUM_FLOOR_F:
        dehum_target = max(DEHUM_FLOOR_F, home_cool - 2.0, tgt_cool - 1.0)
        if dehum_target < tgt_cool:
            tgt_cool = dehum_target
            strategy = "humidity_guard"
            dp_txt = f"{indoor_dp:.0f} °F dew point / " if indoor_dp is not None else ""
            reasons_plain.append(
                f"Indoor air feels muggy ({dp_txt}{indoor_rh:.0f}% RH) — nudging cooling to {tgt_cool:.0f} °F until dew point drops to {DEWPOINT_OFF_F:.0f} °F."
            )
            reasons_tech.append(
                f"Dew-point humidity guard latched (on>={DEWPOINT_ON_F:.0f}°F DP / {HUMIDITY_CEILING_RH:.0f}% RH, off<={DEWPOINT_OFF_F:.1f}°F DP): "
                f"DP={indoor_dp:.1f}°F, RH={indoor_rh:.0f}%, T_out={out_now:.1f}°F." if indoor_dp is not None else
                f"Humidity guard latched: RH={indoor_rh:.0f}%, T_out={out_now:.1f}°F."
            )

    # Regime-Aware Inactive-Rail Pinning (kills pointless winter cool_sp / summer heat_sp churn in Auto mode!)
    heating_only = (
        high_24 is not None and high_24 < tb - 2.0
        and (out_now is None or out_now < tb - 2.0)
    )
    cooling_only = (
        low_24 is not None and low_24 > tb + 4.0
        and (out_now is None or out_now > tb + 4.0)
    )
    if tgt_mode == "auto":
        if heating_only:
            pinned_cool = min(control.COOL_MAX_F, max(control.COOL_MIN_F, cur_cool, tgt_heat + control.MIN_AUTO_DELTA_F))
            if abs(pinned_cool - tgt_cool) >= 0.5:
                reasons_tech.append(f"Heating-only weather (24h max {high_24:.1f}°F < Tb-2): pinning unused cool_sp at {pinned_cool:.0f}°F.")
            tgt_cool = pinned_cool
        elif cooling_only:
            pinned_heat = max(control.HEAT_MIN_F, min(control.HEAT_MAX_F, cur_heat, tgt_cool - control.MIN_AUTO_DELTA_F))
            if abs(pinned_heat - tgt_heat) >= 0.5:
                reasons_tech.append(f"Cooling-only weather (24h min {low_24:.1f}°F > Tb+4): pinning unused heat_sp at {pinned_heat:.0f}°F.")
            tgt_heat = pinned_heat

    # Shoulder-Season Deadband (only on true shoulder days straddling Tb; enforced AFTER humidity guard)
    shoulder_day = (
        not heating_only and not cooling_only
        and low_24 is not None and high_24 is not None
        and low_24 < tb - 5.0 and high_24 > tb + 2.0
    )
    if tgt_mode == "auto" and shoulder_day:
        if tgt_cool < tgt_heat + SHOULDER_DEADBAND_F:
            tgt_cool = tgt_heat + SHOULDER_DEADBAND_F
            if strategy in ("schedule", "humidity_guard"):
                strategy = "shoulder_deadband"
            reasons_plain.append(
                f"Widening Auto deadband to {tgt_heat:.0f}–{tgt_cool:.0f} °F on this mild shoulder day "
                f"({low_24:.0f}° to {high_24:.0f} °F) so heating and cooling don't fight each other."
            )
            reasons_tech.append(f"Shoulder deadband >= {SHOULDER_DEADBAND_F:.0f}°F across Tb={tb:.1f}°F (24h {low_24:.1f}–{high_24:.1f}°F).")

    # Hard safety clamps
    tgt_mode, tgt_heat, tgt_cool = control.clamp_and_validate(tgt_mode, tgt_heat, tgt_cool, outdoor_f=out_now)

    # Direction-aware smooth inverter ramp:
    # Cap ONLY load-increasing moves (+1 °F heat, -1 °F cool) to protect variable-speed COP;
    # load-decreasing moves (entering sleep setback, ending pre-heat) step cleanly in one command.
    desired_heat, desired_cool = tgt_heat, tgt_cool
    ramped = False
    heating_increase = tgt_mode in ("heat", "auto") and tgt_heat > cur_heat + 0.5
    if tgt_mode in ("heat", "auto") and tgt_heat > cur_heat + MAX_STEP_F:
        tgt_heat = round(cur_heat + MAX_STEP_F, 0)
        ramped = True
    if tgt_mode in ("cool", "auto") and tgt_cool < cur_cool - MAX_STEP_F:
        tgt_cool = round(cur_cool - MAX_STEP_F, 0)
        ramped = True
    if ramped:
        tgt_mode, tgt_heat, tgt_cool = control.clamp_and_validate(tgt_mode, tgt_heat, tgt_cool, outdoor_f=out_now)
        reasons_tech.append(
            f"Direction-aware ±{MAX_STEP_F:.0f}°F inverter ramp: stepping {cur_heat:.0f}°/{cur_cool:.0f}° -> {tgt_heat:.0f}°/{tgt_cool:.0f}° "
            f"(toward {desired_heat:.0f}°/{desired_cool:.0f}°)."
        )

    # Layer 5: Anti-short-cycling / no-op check (60 min spacing for heating ramps inside defrost zone)
    same_mode = (tgt_mode == cur_mode)
    same_heat = abs(tgt_heat - cur_heat) < 0.5
    same_cool = abs(tgt_cool - cur_cool) < 0.5
    needs_change = not (
        same_mode and (
            (tgt_mode == "heat" and same_heat)
            or (tgt_mode == "cool" and same_cool)
            or (tgt_mode == "auto" and same_heat and same_cool)
        )
    )

    if not reasons_plain:
        if needs_change:
            reasons_plain.append(
                f"Aligning to your {'sleep' if is_sleep else 'home'} comfort target ({tgt_heat:.0f}° / {tgt_cool:.0f} °F) "
                f"with {out_now:.0f} °F outside." if out_now is not None else
                f"Aligning to your {'sleep' if is_sleep else 'home'} comfort target ({tgt_heat:.0f}° / {tgt_cool:.0f} °F)."
            )
        else:
            reasons_plain.append(
                f"Right on target ({cur_mode}, {cur_heat:.0f}° / {cur_cool:.0f} °F) for current conditions."
            )

    last_ap = _last_sent_autopilot_ts(conn)
    req_interval_s = DEFROST_INTERVAL_S if (defrost_now and heating_increase) else MIN_AUTOPILOT_INTERVAL_S
    rate_limited = bool(needs_change and last_ap is not None and (now_s - last_ap) < req_interval_s)
    if rate_limited:
        rem_m = max(1, (req_interval_s - (now_s - last_ap)) // 60)
        reasons_tech.append(f"Anti-short-cycle rate limit active ({rem_m} min remaining; interval {req_interval_s // 60}m).")

    action = "adjust" if (needs_change and not rate_limited) else "hold"
    if strategy == "preheat_freeze":
        headline = f"Pre-heat to {tgt_heat:.0f} °F before {cold_eff:.0f} °F effective freeze"
    elif strategy == "freeze_hold":
        headline = f"Hold {tgt_heat:.0f} °F steady — skip deep setback"
    elif strategy == "prewake_recovery":
        headline = f"Pre-wake warmup to {tgt_heat:.0f} °F"
    elif strategy == "solar_coast":
        headline = f"Solar coast at {tgt_heat:.0f} °F before sunny afternoon"
    elif strategy == "shoulder_deadband":
        headline = f"Shoulder-day deadband ({tgt_heat:.0f}–{tgt_cool:.0f} °F)"
    elif strategy == "precool":
        headline = f"Pre-cool to {tgt_cool:.0f} °F before {high_18:.0f} °F peak"
    elif strategy == "humidity_guard":
        dp_lbl = f"{indoor_dp:.0f} °F DP" if indoor_dp is not None else f"{indoor_rh:.0f}% RH"
        headline = f"Dehumidify nudge to {tgt_cool:.0f} °F ({dp_lbl})"
    else:
        headline = f"{'Adjust to' if action == 'adjust' else 'Holding'} {tgt_heat:.0f}° / {tgt_cool:.0f} °F ({'sleep' if is_sleep else 'home'})"

    return AutopilotDecision(
        ts=now_s,
        autopilot_mode=ap_mode,
        action=action,
        strategy=strategy,
        target_mode=tgt_mode,
        target_heat_sp=tgt_heat,
        target_cool_sp=tgt_cool,
        current_mode=cur_mode,
        current_heat_sp=cur_heat,
        current_cool_sp=cur_cool,
        headline=headline,
        plain=" ".join(reasons_plain),
        tech=" ".join(reasons_tech),
        changed=needs_change,
        signals={
            "indoor_f": round(indoor_f, 1),
            "indoor_rh": round(indoor_rh, 0) if indoor_rh is not None else None,
            "indoor_dp_f": round(indoor_dp, 1) if indoor_dp is not None else None,
            "outdoor_f": round(out_now, 1) if out_now is not None else None,
            "outdoor_eff_f": round(out_eff_now, 1) if out_eff_now is not None else None,
            "wind_now_mph": round(wind_now, 1) if wind_now is not None else None,
            "defrost_zone": defrost_now,
            "low_18_f": round(low_18, 1) if low_18 is not None else None,
            "low_18_eff_f": round(low_18_eff, 1) if low_18_eff is not None else None,
            "high_18_f": round(high_18, 1) if high_18 is not None else None,
            "balance_point_f": round(tb, 1),
            "cold_limit_f": round(cold_limit_f, 1),
            "hli": round(hli, 1) if hli is not None else None,
            "tau_h": round(tau_h, 1) if tau_h is not None else None,
            "ghi_now": round(ghi_now, 0),
        },
    )


async def step(
    conn: sqlite3.Connection,
    http,
    now: datetime | None = None,
    *,
    collector: Any = None,
) -> tuple[AutopilotDecision, control.CommandResult | None]:
    """Evaluate Thermal Autopilot and either log (dry_run) or execute (live) when action == 'adjust'."""
    d = decide(conn, now, persist=True)
    if d.autopilot_mode == "off" or d.action != "adjust":
        return d, None
    is_dry = d.autopilot_mode != "live"
    # In dry_run, avoid spamming identical log rows every minute: only log when target/strategy changed from last row
    if is_dry:
        last = conn.execute(
            "SELECT mode, heat_sp, cool_sp, reason, dry_run FROM control_log WHERE source = 'autopilot' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if (
            last is not None and last["dry_run"] == 1
            and last["mode"] == d.target_mode
            and last["heat_sp"] == d.target_heat_sp
            and last["cool_sp"] == d.target_cool_sp
            and last["reason"] == d.headline
        ):
            return d, None
    res = await control.send_thermostat_command(
        conn, http,
        mode=d.target_mode,
        heat_sp=d.target_heat_sp,
        cool_sp=d.target_cool_sp,
        source="autopilot",
        reason=d.headline,
        dry_run=is_dry,
        collector=collector,
    )
    return d, res
