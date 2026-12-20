"""Phone alerts for backup heat in mild weather, frequent short cycling and rising idle power. Synthetic data only."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import synth
import synth_power

from hvac import alerts, config
from hvac.alerts import RuleContext, evaluate
from hvac.analysis.cycles import rebuild_cycles
from hvac.analysis.frames import samples_frame
from hvac.weather.store import upsert_weather

ZONE = ZoneInfo("America/New_York")
TODAY = datetime(2027, 3, 1, tzinfo=ZONE)
NOON = TODAY.replace(hour=12).astimezone(timezone.utc)
NEW_KINDS = ("backup_heat_mild", "short_cycling", "standby_rise")


def at(days_ago: int, hour: float = 0.0) -> int:
    return int((TODAY - timedelta(days=days_ago) + timedelta(hours=hour)).timestamp())


def weather(conn, temp_f, days: int = 130):
    """Hourly weather up to now; ``temp_f`` is a number or a function of "days ago"."""
    index = pd.date_range(pd.Timestamp(at(days), unit="s", tz="UTC"), pd.Timestamp(NOON) + pd.Timedelta(hours=1), freq="1h", name="ts")
    today = TODAY.date()
    ago = [(today - d.date()).days for d in index.tz_convert(ZONE)]
    temp = [float(temp_f(a)) if callable(temp_f) else float(temp_f) for a in ago]
    upsert_weather(conn, pd.DataFrame({"temp": temp}, index=index), "1h", "archive")


def sample(conn, ts: int, running: int, aux: int | None = 0, mode: int = 1):
    with conn:
        conn.execute(
            "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, stage, fan_running, aux_power,"
            " preset_id, hold_active, action_source, status_changed_ts) VALUES (?,68,40,?,68,78,?,1,?,?,1,0,'t',NULL)",
            (ts, mode, running, running, aux))


def heard(conn, ts: int):
    with conn:
        conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (?,'live','{}')", (ts,))


def thermostat_days(conn, aux_minutes: dict[int, float], days: int = 10, aux_field: bool = True):
    """One 90-minute heating run a day at 06:00, the first ``aux_minutes[days_ago]`` of it with backup heat."""
    sample(conn, at(days + 1), 0)
    for ago in range(days, 0, -1):
        minutes = aux_minutes.get(ago, 0)
        sample(conn, at(ago, 6), 1, (1 if minutes else 0) if aux_field else None)
        if minutes:
            sample(conn, at(ago, 6) + int(minutes * 60), 1, 0)
        sample(conn, at(ago, 7.5), 0, 0 if aux_field else None)
    heard(conn, int(NOON.timestamp()) - 30)


def cycles(conn, per_day: dict[int, list[float]], mode: str = "heat", gap_min: float = 20):
    """Stored complete cycles: ``per_day[days_ago]`` lists the run lengths in minutes."""
    with conn:
        for ago, runs in per_day.items():
            t = at(ago, 1)
            for minutes in runs:
                conn.execute("INSERT INTO cycle(start_ts, end_ts, mode, stage, aux, complete) VALUES (?,?,?,1,0,1)",
                             (t, t + int(minutes * 60), mode))
                t += int((minutes + gap_min) * 60)


def idle_power(conn, idle_w, circuit: str = "heat_pump", days: int = 60, run_w: float = 2500.0):
    """A reading every 2 minutes: ``idle_w(days_ago)`` watts, except a run of 4 hours a day."""
    rows = []
    for ago in range(days, 0, -1):
        for k in range(720):
            running = 180 <= k < 300
            rows.append((at(ago) + k * 120, run_w if running else float(idle_w(ago))))
    synth_power.insert(conn, circuit, rows)


async def check(conn, kind: str, now: datetime = NOON):
    ctx = RuleContext(conn=conn, now=now, samples_24h=samples_frame([], []), collector_status={},
                      settings={k: config.get_setting(conn, k) for k in config.DEFAULTS})
    saved = alerts.RULES
    alerts.RULES = {kind: saved[kind]}
    try:
        return await evaluate(conn, ctx, None)
    finally:
        alerts.RULES = saved


def history(conn, kind):
    return conn.execute("SELECT message, muted FROM alert WHERE kind = ?", (kind,)).fetchall()


def test_the_new_rules_are_registered():
    for kind in NEW_KINDS:
        assert alerts.RULES[kind].cooldown_s == 7 * 24 * 3600


# ---- backup heat in mild weather ----------------------------------------------------------------------------
async def test_backup_heat_on_several_mild_days_is_announced_once(conn):
    weather(conn, 48)
    thermostat_days(conn, {1: 45, 3: 40, 5: 60})
    out = await check(conn, "backup_heat_mild")
    assert [a.kind for a in out] == ["backup_heat_mild"]
    assert "3 of the last 7 days" in out[0].message and "40 F" in out[0].message and "nan" not in out[0].message
    assert await check(conn, "backup_heat_mild", NOON + timedelta(minutes=5)) == []
    assert len(history(conn, "backup_heat_mild")) == 1


@pytest.mark.parametrize("aux, temp", [
    ({1: 45, 3: 40}, 48),                                 # only two days
    ({1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10}, 48),     # short bursts, as around a defrost or a setpoint change
    ({1: 90, 2: 90, 3: 90, 4: 90}, 25),                   # cold weather: backup heat is expected
    ({9: 90, 10: 90, 8: 90}, 48),                         # long ago
    ({}, 48),
])
async def test_backup_heat_stays_quiet(conn, aux, temp):
    weather(conn, temp)
    thermostat_days(conn, aux)
    assert await check(conn, "backup_heat_mild") == []


async def test_backup_heat_is_silent_without_weather_or_any_source(conn):
    thermostat_days(conn, {1: 60, 2: 60, 3: 60})
    assert await check(conn, "backup_heat_mild") == []
    weather(conn, 48)
    conn.execute("DELETE FROM sample")
    thermostat_days(conn, {}, aux_field=False)
    assert await check(conn, "backup_heat_mild") == []


async def test_backup_heat_is_not_counted_across_a_gap_or_while_cooling(conn):
    weather(conn, 60)
    for ago in (1, 2, 3):
        sample(conn, at(ago, 6), 1, 1)
        sample(conn, at(ago, 20), 0, 0)
        conn.execute("INSERT INTO gap(start_ts, end_ts, cause) VALUES (?,?,'cloud')", (at(ago, 6), at(ago, 20)))
    for ago in (4, 5, 6):
        sample(conn, at(ago, 6), 1, 1, mode=2)
        sample(conn, at(ago, 8), 0, 0, mode=2)
    heard(conn, int(NOON.timestamp()) - 30)
    assert await check(conn, "backup_heat_mild") == []


async def test_backup_heat_seen_only_by_the_power_monitor(conn):
    weather(conn, 48)
    rows = []
    for ago in range(8, 0, -1):
        rows += [(at(ago) + k * 120, 7000.0 if ago <= 3 and 180 <= k < 210 else 6.0) for k in range(720)]
    synth_power.insert(conn, "air_handler", rows)
    out = await check(conn, "backup_heat_mild")
    assert len(out) == 1 and "power monitor" in out[0].message


async def test_backup_furnace_draw_is_not_read_as_strips(conn):
    weather(conn, 48)
    config.set_setting(conn, "backup_heat", "furnace")
    synth_power.insert(conn, "air_handler", [(at(ago) + k * 120, 3000.0) for ago in (3, 2, 1) for k in range(720)])
    assert await check(conn, "backup_heat_mild") == []


async def test_backup_heat_muted_and_waits_for_daytime(conn):
    weather(conn, 48)
    thermostat_days(conn, {1: 45, 2: 45, 3: 45})
    night = TODAY.replace(hour=3).astimezone(timezone.utc)
    assert await check(conn, "backup_heat_mild", night) == []
    config.set_setting(conn, "alerts_muted", "backup_heat_mild")
    assert len(await check(conn, "backup_heat_mild")) == 1
    assert [r["muted"] for r in history(conn, "backup_heat_mild")] == [1]
    # the night does not end the episode
    later = NOON + timedelta(days=8)
    assert alerts._is_active(conn, "backup_heat_mild")
    await check(conn, "backup_heat_mild", later.replace(hour=8))
    assert alerts._is_active(conn, "backup_heat_mild")


# ---- short cycling -----------------------------------------------------------------------------------------
BAD_DAY = [3.0] * 8 + [15.0] * 2
GOOD_DAY = [14.0] * 10


async def test_short_cycling_on_several_days_is_announced_once(conn):
    cycles(conn, {ago: BAD_DAY if ago in (1, 2, 4, 7) else GOOD_DAY for ago in range(1, 12)})
    out = await check(conn, "short_cycling")
    assert len(out) == 1 and "4 of the last 10 days" in out[0].message
    assert await check(conn, "short_cycling", NOON + timedelta(hours=1)) == []


@pytest.mark.parametrize("days", [
    {1: [3.0] * 30},                                                  # one very bad day
    {ago: BAD_DAY for ago in (1, 2, 3)},                              # three days
    {ago: [3.0] * 3 for ago in range(1, 11)},                         # a few short runs a day
    {ago: [3.0] * 6 + [15.0] * 12 for ago in range(1, 11)},           # short runs are a minority
    {ago: BAD_DAY for ago in range(11, 20)},                          # long ago
])
async def test_short_cycling_stays_quiet(conn, days):
    cycles(conn, {**{ago: GOOD_DAY for ago in range(1, 11)}, **days})
    assert await check(conn, "short_cycling") == []


async def test_short_cycling_episode_holds_until_it_has_clearly_stopped(conn):
    cycles(conn, {ago: BAD_DAY for ago in range(1, 5)})
    assert len(await check(conn, "short_cycling")) == 1
    conn.execute("DELETE FROM cycle")       # no data at all: the episode stays open
    await check(conn, "short_cycling", NOON + timedelta(days=1))
    assert alerts._is_active(conn, "short_cycling")
    cycles(conn, {ago: GOOD_DAY for ago in range(1, 11)})
    await check(conn, "short_cycling")
    assert not alerts._is_active(conn, "short_cycling")


# ---- idle power --------------------------------------------------------------------------------------------
async def test_idle_power_rise_is_announced_once(conn):
    weather(conn, 45)
    idle_power(conn, lambda ago: 60 if ago <= 7 else 12)
    out = await check(conn, "standby_rise")
    assert len(out) == 1
    assert "outdoor unit" in out[0].message and "60 W" in out[0].message and "12 W" in out[0].message
    assert await check(conn, "standby_rise", NOON + timedelta(hours=1)) == []


async def test_idle_power_rise_on_the_air_handler(conn):
    weather(conn, 45)
    idle_power(conn, lambda ago: 28 if ago <= 7 else 6, circuit="air_handler", run_w=300.0)
    out = await check(conn, "standby_rise")
    assert len(out) == 1 and "air handler" in out[0].message


@pytest.mark.parametrize("idle", [
    lambda ago: 60 if ago <= 2 else 12,      # two days
    lambda ago: 22 if ago <= 7 else 12,      # under 15 W more
    lambda ago: 80 if ago <= 7 else 60,      # under half as much again
    lambda ago: 12,
])
async def test_idle_power_stays_quiet(conn, idle):
    weather(conn, 45)
    idle_power(conn, idle)
    assert await check(conn, "standby_rise") == []


async def test_idle_power_needs_history_at_the_same_outdoor_temperature(conn):
    weather(conn, lambda ago: 30 if ago <= 7 else 65)     # the first cold week: a crankcase heater comes on
    idle_power(conn, lambda ago: 65 if ago <= 7 else 12)
    assert await check(conn, "standby_rise") == []


async def test_idle_power_needs_weather_history_and_a_monitor(conn):
    assert await check(conn, "standby_rise") == []
    idle_power(conn, lambda ago: 60 if ago <= 7 else 12)
    assert await check(conn, "standby_rise") == []                      # no weather
    conn.execute("DELETE FROM setting")
    conn.execute("DELETE FROM power")
    weather(conn, 45)
    idle_power(conn, lambda ago: 60 if ago <= 7 else 12, days=16)      # under two weeks of earlier days
    assert await check(conn, "standby_rise") == []


# ---- a normal house ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed, mean_f, setback", [(1, 30, False), (2, 45, True), (3, 55, False)])
async def test_a_normal_house_raises_none_of_them(conn, seed, mean_f, setback):
    """Six weeks of the synthetic house, checked every day at noon: a heat pump with a crankcase heater in the cold,
    ten minutes of backup heat on each cold day and after a morning setback."""
    days = 42
    start = pd.Timestamp("2027-01-04", tz="UTC")
    wx = synth.make_weather(days, "2027-01-04", seed=seed, mean_f=mean_f, swing_f=14, noise_f=7.0)
    stamps = [start + pd.Timedelta(days=d, hours=h) for d in range(days) for h in ((4, 11) if setback else (4,))]
    values = [v for _ in range(days) for v in ((62.0, 68.0) if setback else (68.0,))]
    res = synth.simulate(synth.House(), wx, pd.Series(values, index=pd.DatetimeIndex(stamps)), seed=seed)
    samples = res.samples.copy()
    first_on = samples[(samples["equipment_status"] == 1)].groupby(lambda t: t.date()).head(1).index
    aux = samples["aux_power"].astype("boolean")
    aux[:] = False
    aux[first_on] = True            # backup heat from the day's first start ...
    samples["aux_power"] = aux
    off = first_on + pd.Timedelta(minutes=10)   # ... for ten minutes
    extra = samples.loc[first_on].copy()
    extra.index = off
    extra["aux_power"] = False
    res.samples = pd.concat([samples, extra]).sort_index()
    synth.write_to_db(conn, res, wx)
    for circuit, rows in synth_power.house_rows(res.truth, seed=seed, step_min=2).items():
        if circuit == "heat_pump":
            to = res.truth["To"].iloc[::2].to_numpy()
            rows = [(t, w + 45.0 if w < 100 and temp < 45 else w) for (t, w), temp in zip(rows, to)]
        synth_power.insert(conn, circuit, rows)
    rebuild_cycles(conn, start, start + pd.Timedelta(days=days))
    assert conn.execute("SELECT COUNT(*) FROM cycle WHERE complete = 1").fetchone()[0] > 100
    assert conn.execute("SELECT COUNT(*) FROM sample WHERE aux_power = 1").fetchone()[0] > 20
    for day in range(14, days):
        now = (start + pd.Timedelta(days=day, hours=17)).to_pydatetime()
        heard(conn, int(now.timestamp()) - 30)
        for kind in NEW_KINDS:
            assert await check(conn, kind, now) == [], (kind, day, np.round(mean_f))
