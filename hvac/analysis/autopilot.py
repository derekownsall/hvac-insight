"""Physics-driven Thermal Autopilot for SmartHVAC / MRCOOL heat pumps.

Uses everything HVAC Insight has measured about the specific house and equipment:
- Change-point balance point (Tb), heat-loss index (HLI), wind & south-wall solar sensitivity (cp_heat)
- Empirical & physical cold/hot limits (cold_limit_emp / cold_limit_phys)
- Thermal coast time constant (tau_h from rc_heat when Grade C+, conservative HUD/site prior otherwise)
- Live indoor temp, RH, thermostat mode/setpoints, outdoor weather (NWS station + 48h forecast + GHI)
- Cycling health & anti-short-cycling rate limiting (min 45 min between automated nudges)
- Automatic manual-override detection (yields whenever the homeowner adjusts the thermostat)

Operates in three modes via ``setting.autopilot_mode``:
- ``off``: evaluates on demand for display only; never sends commands
- ``dry_run`` (default): evaluates every minute and logs decisions when targets change without touching the thermostat
- ``live``: evaluates every minute and sends verified ``thermostatActions`` commands (rate-limited to 45 min between nudges)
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
from hvac.analysis import coldlimit, engine, rc_model
from hvac.analysis.direction import effective_mode_name
from hvac.cloud import control
from hvac.cloud.parse import mac_matches, mode_name

log = logging.getLogger(__name__)

MIN_AUTOPILOT_INTERVAL_S = 45 * 60   # anti-short-cycling: at least 45 min between automated nudges
SHOULDER_DEADBAND_F = 4.0            # prevent morning-heat -> afternoon-AC fighting on mild sunny days
MAX_SAMPLE_AGE_S = 15 * 60           # refuse to act if thermostat telemetry is older than 15 min
MAX_WEATHER_AGE_S = 2 * 3600         # refuse to act if outdoor weather is older than 2 hours
MAX_STEP_F = 1.0                     # smooth inverter ramp: at most ±1 °F per automated step
HUMIDITY_ON_RH = 62.0
HUMIDITY_OFF_RH = 57.0
DEFAULT_BALANCE_F = 58.0
DEFAULT_COLD_LIMIT_F = 29.0


@dataclass(frozen=True)
class AutopilotDecision:
    ts: int
    autopilot_mode: str              # off | dry_run | live
    action: str                      # hold | adjust | override_yield | no_data
    strategy: str                    # schedule | preheat_freeze | freeze_hold | solar_coast | shoulder_deadband | precool | humidity_guard | override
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
    try:
        return int(float(config.get_setting(conn, key) or default))
    except (TypeError, ValueError):
        return default


def _is_sleep_hour(hour: int, start_h: int, end_h: int) -> bool:
    if start_h == end_h:
        return False
    if start_h < end_h:
        return start_h <= hour < end_h
    return hour >= start_h or hour < end_h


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
    ghi_now = float(wx_now["ghi"]) if wx_now["ghi"] is not None else 0.0

    fc18 = _forecast_window(conn, now_s, 18)
    fc4 = _forecast_window(conn, now_s, 4)
    fc24 = _forecast_window(conn, now_s, 24)
    low_18 = float(fc18["temp"].min()) if len(fc18) and fc18["temp"].notna().any() else out_now
    high_18 = float(fc18["temp"].max()) if len(fc18) and fc18["temp"].notna().any() else out_now
    high_4 = float(fc4["temp"].max()) if len(fc4) and fc4["temp"].notna().any() else out_now
    ghi_4 = float(fc4["ghi"].max()) if len(fc4) and fc4["ghi"].notna().any() else ghi_now
    low_24 = float(fc24["temp"].min()) if len(fc24) and fc24["temp"].notna().any() else low_18
    high_24 = float(fc24["temp"].max()) if len(fc24) and fc24["temp"].notna().any() else high_18

    # Layer 1: Base schedule target (always preserves current thermostat mode)
    tgt_mode = cur_mode
    tgt_heat = sleep_heat if is_sleep else home_heat
    tgt_cool = sleep_cool if is_sleep else home_cool
    strategy = "schedule"
    reasons_plain: list[str] = []
    reasons_tech: list[str] = [
        f"Base {'sleep' if is_sleep else 'home'} schedule ({tgt_heat:.0f}°/{tgt_cool:.0f}°), mode={cur_mode}, Tb={tb:.1f}°F, T_limit={cold_limit_f:.1f}°F ({cold_limit_kind}), τ={'%.1fh' % tau_h if tau_h else 'prior %.0fh' % eff_tau_h}."
    ]

    # Layer 2: COP-aware Cold-Snap Pre-Heating & Overnight Setback Suppression
    # Shifted to 14:00-18:00 so a HUD home (tau ~ 6h) retains banked heat into the pre-dawn trough.
    freeze_ahead = low_18 is not None and low_18 <= cold_limit_f + 2.0
    diurnal_swing = (high_18 - low_18) if (high_18 is not None and low_18 is not None) else 0.0

    if freeze_ahead and tgt_mode in ("heat", "auto"):
        in_afternoon = (14 <= local_now.hour < 18) and not is_sleep
        warm_afternoon = out_now is not None and low_18 is not None and (out_now >= low_18 + 8.0 or ghi_now >= 200.0)
        if in_afternoon and warm_afternoon and max_boost >= 1.0 and eff_tau_h >= 5.0:
            boost = min(max_boost, 2.0 if low_18 <= cold_limit_f - 3.0 else 1.0)
            tgt_heat = home_heat + boost
            strategy = "preheat_freeze"
            reasons_plain.append(
                f"Banking +{boost:.0f} °F now ({out_now:.0f} °F outside) before tonight's {low_18:.0f} °F cold snap — "
                f"your heat pump runs at higher efficiency in afternoon air and avoids fighting a cold dawn."
            )
            reasons_tech.append(
                f"COP-shift pre-heat +{boost:.0f}°F (14:00–18:00 window): T_out={out_now:.1f}°F vs 18h T_min={low_18:.1f}°F <= T_limit+2 ({cold_limit_f+2:.1f}°F), GHI={ghi_now:.0f} W/m²."
            )
        elif is_sleep and sleep_heat < home_heat:
            tgt_heat = home_heat
            strategy = "freeze_hold"
            reasons_plain.append(
                f"Holding steady at {home_heat:.0f} °F overnight instead of setting back — lows hit {low_18:.0f} °F "
                f"(near your {cold_limit_f:.0f} °F steady-run threshold), so skipping setback prevents a low-efficiency dawn recovery."
            )
            reasons_tech.append(
                f"Sleep setback suppressed: 18h T_min={low_18:.1f}°F <= {cold_limit_f+2:.1f}°F; holding {home_heat:.0f}°F."
            )
    elif is_sleep and low_18 is not None and low_18 <= 35.0 and diurnal_swing >= 18.0 and (home_heat - sleep_heat) > 1.0:
        tgt_heat = home_heat - 1.0
        strategy = "freeze_hold"
        reasons_plain.append(
            f"Limiting overnight setback to 1 °F ({tgt_heat:.0f} °F) due to a {diurnal_swing:.0f} °F temperature drop tonight."
        )
        reasons_tech.append(f"Large diurnal swing ΔT={diurnal_swing:.1f}°F with T_min={low_18:.1f}°F; setback capped at 1°F.")

    # Layer 3: Solar-Gain Coast (require late morning >= 9 AM or active sun >= 150 W/m², and house already warm)
    if strategy == "schedule" and not is_sleep and (9 <= local_now.hour < 12 or (7 <= local_now.hour < 12 and ghi_now >= 150.0)) and tgt_mode in ("heat", "auto"):
        strong_sun = (ghi_4 >= 350.0) and (sun_coef is None or sun_coef <= -10.0)
        warming_past_tb = high_4 is not None and high_4 >= tb - 3.0
        house_warm = indoor_f >= home_heat - 0.5
        if strong_sun and warming_past_tb and house_warm:
            tgt_heat = max(sleep_heat, home_heat - 1.0)
            strategy = "solar_coast"
            reasons_plain.append(
                f"Trimming heat by 1 °F to {tgt_heat:.0f} °F — sunny skies and {high_4:.0f} °F are arriving within 4 hours, "
                "so letting solar gain warm the house saves runtime and avoids triggering AC later."
            )
            reasons_tech.append(
                f"Solar coast: 4h T_max={high_4:.1f}°F >= Tb-3 ({tb-3:.1f}°F), max GHI={ghi_4:.0f} W/m², T_in={indoor_f:.1f}°F, sun_coef={sun_coef}."
            )

    # Layer 4: Summer Pre-Cooling & Humidity Guard (with hysteresis + cooling-regime guard)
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
        if indoor_rh >= HUMIDITY_ON_RH and in_cooling_regime and out_now is not None and out_now >= 68.0:
            hum_latched = True
            if persist:
                config.set_setting(conn, "autopilot_humidity_active", "1")
        elif indoor_rh <= HUMIDITY_OFF_RH or not in_cooling_regime or (out_now is not None and out_now < 65.0):
            if hum_latched and persist:
                config.set_setting(conn, "autopilot_humidity_active", "0")
            hum_latched = False

    if tgt_mode in ("cool", "auto") and high_18 is not None and high_18 >= 86.0:
        if 9 <= local_now.hour < 13 and out_now is not None and out_now <= high_18 - 6.0:
            tgt_cool = home_cool - 1.0
            strategy = "precool"
            reasons_plain.append(
                f"Pre-cooling 1 °F to {tgt_cool:.0f} °F while it's {out_now:.0f} °F outside before this afternoon's {high_18:.0f} °F peak."
            )
            reasons_tech.append(f"Summer pre-cool: T_out={out_now:.1f}°F vs peak {high_18:.1f}°F (higher EER2 window).")
    elif hum_latched and in_cooling_regime and indoor_rh is not None:
        tgt_cool = tgt_cool - 1.0
        strategy = "humidity_guard"
        reasons_plain.append(
            f"Indoor humidity is {indoor_rh:.0f}% — nudging cooling to {tgt_cool:.0f} °F until RH drops to {HUMIDITY_OFF_RH:.0f}%."
        )
        reasons_tech.append(f"Humidity guard latched (on>={HUMIDITY_ON_RH:.0f}%, off<={HUMIDITY_OFF_RH:.0f}%): RH={indoor_rh:.0f}%, T_out={out_now:.1f}°F.")

    # Shoulder-Season Deadband (enforced AFTER humidity guard so AC never fights morning heat)
    shoulder_day = (
        low_24 is not None and high_24 is not None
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

    # Smooth inverter ramp: cap every automated setpoint move to ±1 °F per step to protect variable-speed COP
    desired_heat, desired_cool = tgt_heat, tgt_cool
    ramped = False
    if tgt_mode in ("heat", "auto") and abs(tgt_heat - cur_heat) > MAX_STEP_F:
        tgt_heat = round(cur_heat + (MAX_STEP_F if tgt_heat > cur_heat else -MAX_STEP_F), 0)
        ramped = True
    if tgt_mode in ("cool", "auto") and abs(tgt_cool - cur_cool) > MAX_STEP_F:
        tgt_cool = round(cur_cool + (MAX_STEP_F if tgt_cool > cur_cool else -MAX_STEP_F), 0)
        ramped = True
    if ramped:
        tgt_mode, tgt_heat, tgt_cool = control.clamp_and_validate(tgt_mode, tgt_heat, tgt_cool, outdoor_f=out_now)
        reasons_tech.append(
            f"Smooth ±{MAX_STEP_F:.0f}°F inverter ramp: stepping {cur_heat:.0f}°/{cur_cool:.0f}° -> {tgt_heat:.0f}°/{tgt_cool:.0f}° "
            f"(toward {desired_heat:.0f}°/{desired_cool:.0f}°)."
        )

    # Layer 5: Anti-short-cycling / no-op check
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
    rate_limited = bool(needs_change and last_ap is not None and (now_s - last_ap) < MIN_AUTOPILOT_INTERVAL_S)
    if rate_limited:
        rem_m = max(1, (MIN_AUTOPILOT_INTERVAL_S - (now_s - last_ap)) // 60)
        reasons_tech.append(f"Anti-short-cycle rate limit active ({rem_m} min remaining).")

    action = "adjust" if (needs_change and not rate_limited) else "hold"
    if strategy == "preheat_freeze":
        headline = f"Pre-heat to {tgt_heat:.0f} °F before tonight's {low_18:.0f} °F freeze"
    elif strategy == "freeze_hold":
        headline = f"Hold {tgt_heat:.0f} °F steady — skip deep setback"
    elif strategy == "solar_coast":
        headline = f"Solar coast at {tgt_heat:.0f} °F before sunny afternoon"
    elif strategy == "shoulder_deadband":
        headline = f"Shoulder-day deadband ({tgt_heat:.0f}–{tgt_cool:.0f} °F)"
    elif strategy == "precool":
        headline = f"Pre-cool to {tgt_cool:.0f} °F before {high_18:.0f} °F peak"
    elif strategy == "humidity_guard":
        headline = f"Dehumidify nudge to {tgt_cool:.0f} °F ({indoor_rh:.0f}% RH)"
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
            "outdoor_f": round(out_now, 1) if out_now is not None else None,
            "low_18_f": round(low_18, 1) if low_18 is not None else None,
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
    # In dry_run, avoid spamming identical log rows every 15 min: only log when target/strategy changed from last row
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
