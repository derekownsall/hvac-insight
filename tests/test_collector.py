import asyncio
import copy
import json
from pathlib import Path

import aiohttp
import pytest

from hvac import collector
from hvac.cloud.client import AuthError, CloudError
from hvac.collector import Collector, import_raw, ingest, replay, store_raw

FIX = Path(__file__).parent / "fixtures"
MAC = "AABBCCDDEE00"
T0 = 1797193540


def _live():
    return json.loads((FIX / "live_state_update.json").read_text(encoding="utf-8"))


def _record():
    return json.loads((FIX / "device_record.json").read_text(encoding="utf-8"))


def feed(conn, source, payload, ts):
    raw_id = store_raw(conn, source, payload, ts)
    ingest(conn, raw_id, source, payload, ts, MAC)
    return raw_id


def n(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---- fakes --------------------------------------------------------------------
def text(data):
    return aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, data if isinstance(data, str) else json.dumps(data), None)


CLOSE = aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)


class FakeWs:
    def __init__(self, messages, on_empty=None):
        self.messages = list(messages)
        self.on_empty = on_empty
        self.pings = []
        self.closed = False

    async def receive(self, timeout=None):
        if self.messages:
            return self.messages.pop(0)
        if self.on_empty:
            self.on_empty()
        await asyncio.sleep(0)
        raise asyncio.TimeoutError

    async def send_str(self, data):
        self.pings.append(data)

    async def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, connect, devices=None):
        self.connect = connect  # callable -> FakeWs, or raises
        self.devices = devices
        self.devices_calls = 0

    def needs_refresh(self):
        return False

    async def ws_connect(self):
        return self.connect()

    async def devices_raw(self):
        self.devices_calls += 1
        if callable(self.devices):
            return self.devices()
        return self.devices or {"data": {"listDevices": []}}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.t += s
        await asyncio.sleep(0)


# ---- tests --------------------------------------------------------------------
def test_raw_stored_before_parse(conn, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("parser bug")

    monkeypatch.setattr(collector, "parse_live", boom)
    col = Collector(conn, FakeClient(lambda: None), MAC, now=lambda: T0)
    col.handle("live", _live())  # must not raise
    assert n(conn, "raw_event") == 1
    assert n(conn, "sample") == 0
    assert "parser bug" in col.status["last_error"]
    with pytest.raises(RuntimeError):
        ingest(conn, 1, "live", _live(), T0, MAC)


def test_sample_dedup(conn):
    feed(conn, "live", _live(), T0)
    feed(conn, "live", _live(), T0 + 10)
    assert n(conn, "raw_event") == 2 and n(conn, "sample") == 1
    changed = _live()
    changed["action"]["equipment_status"] = 0
    changed["action"]["equipment_status_timestamp"] = 1797193600
    feed(conn, "live", changed, T0 + 70)
    rows = conn.execute("SELECT equipment_status FROM sample ORDER BY ts").fetchall()
    assert [r[0] for r in rows] == [1, 0]


def test_config_change_logged(conn):
    rec = _record()
    rec["equipmentSettings"]["heatPumpStages"] = "1"
    feed(conn, "record", rec, T0)
    assert n(conn, "config_change") == 0 and n(conn, "log_entry") == 0  # first snapshot only stored
    rec2 = copy.deepcopy(rec)
    rec2["equipmentSettings"]["heatPumpStages"] = "2"
    feed(conn, "record", rec2, T0 + 300)
    rows = conn.execute("SELECT * FROM config_change").fetchall()
    assert [r["field"] for r in rows] == ["equipmentSettings"]
    assert json.loads(rows[0]["old"])["heatPumpStages"] == "1"
    assert json.loads(rows[0]["new"])["heatPumpStages"] == "2"
    logs = conn.execute("SELECT * FROM log_entry").fetchall()
    assert len(logs) == 1 and logs[0]["auto"] == 1 and logs[0]["category"] == "configuration"
    assert logs[0]["title"] == "Thermostat configuration changed: equipmentSettings"
    feed(conn, "record", rec2, T0 + 600)
    assert n(conn, "config_change") == 1 and n(conn, "log_entry") == 1


def test_preset_reorder_is_not_a_config_change(conn):
    rec = _record()
    feed(conn, "record", rec, T0)
    rec2 = copy.deepcopy(rec)
    rec2["presets"].reverse()
    feed(conn, "record", rec2, T0 + 300)
    assert n(conn, "config_change") == 0


async def test_gap_recorded_with_cause(conn):
    clock = Clock(T0)
    seen = {}
    state = {"calls": 0}
    stop = asyncio.Event()

    def connect():
        state["calls"] += 1
        if state["calls"] == 1:
            return FakeWs([text(_live()), CLOSE])
        if clock.t < T0 + 900:
            raise AuthError("rejected")
        seen["auth_failed"] = col.status["auth_failed"]
        changed = _live()
        changed["action"]["equipment_status"] = 0
        changed["action"]["equipment_status_timestamp"] = 1797194000
        return FakeWs([text(changed)], on_empty=stop.set)

    def devices():
        raise AuthError("rejected")

    col = Collector(conn, FakeClient(connect, devices), MAC, now=clock, sleep=clock.sleep)
    await asyncio.wait_for(col.run(stop), 10)
    assert seen["auth_failed"] is True
    gap = conn.execute("SELECT * FROM gap").fetchall()
    assert len(gap) == 1
    assert gap[0]["cause"] == "sign-in"
    assert gap[0]["start_ts"] == T0 and gap[0]["end_ts"] >= T0 + 900
    assert col.status["auth_failed"] is False  # recovered


@pytest.mark.parametrize(
    "exc,cause", [(CloudError("503"), "cloud"), (OSError("down"), "network")]
)
async def test_gap_cause_mapping(conn, exc, cause):
    clock = Clock(T0)
    stop = asyncio.Event()
    state = {"calls": 0}

    def connect():
        state["calls"] += 1
        if state["calls"] == 1:
            return FakeWs([text(_live()), CLOSE])
        if clock.t < T0 + 700:
            raise exc
        return FakeWs([text(_live())], on_empty=stop.set)

    col = Collector(
        conn, FakeClient(connect, lambda: (_ for _ in ()).throw(exc)), MAC, now=clock, sleep=clock.sleep
    )
    await asyncio.wait_for(col.run(stop), 10)
    assert conn.execute("SELECT cause FROM gap").fetchone()[0] == cause


async def test_collector_survives_garbage(conn):
    other = _live()
    other["mac_address"] = "AABBCCDDEEFF"
    older = _live()
    older["action"]["equipment_status"] = 0
    older["action"]["equipment_status_timestamp"] = 1797193000
    stop = asyncio.Event()
    msgs = [text("not json {"), text({}), text([1, 2]), text(other), text(_live()), text(older)]
    col = Collector(
        conn, FakeClient(lambda: FakeWs(msgs, on_empty=stop.set)), MAC, now=lambda: T0
    )
    await asyncio.wait_for(col.run(stop), 10)
    # the record poll found no device and stored nothing; three of the six were not thermostat updates
    assert (n(conn, "raw_event"), n(conn, "unrecognized_message")) == (3, 3)
    assert n(conn, "sample") == 1
    assert conn.execute("SELECT equipment_status FROM sample").fetchone()[0] == 1


async def test_collector_picks_device_and_polls_records(conn):
    stop = asyncio.Event()
    rec = _record()
    devs = {"data": {"listDevices": [{"deviceType": "OTHER", "macAddress": "X"}, rec]}}
    def devices():
        stop.set()
        return devs

    col = Collector(conn, FakeClient(lambda: FakeWs([]), devices), "", now=lambda: T0)
    await asyncio.wait_for(col.run(stop), 10)
    assert col.mac == MAC
    from hvac import config

    assert config.get_setting(conn, "device_mac") == MAC
    assert n(conn, "sample") == 1


async def test_ping_is_sent_every_240s(conn):
    clock = Clock(T0)
    stop = asyncio.Event()
    ws = FakeWs([])

    async def receive(timeout=None):
        clock.t += 100
        if clock.t > T0 + 700:
            stop.set()
        raise asyncio.TimeoutError

    ws.receive = receive
    col = Collector(conn, FakeClient(lambda: ws), MAC, now=clock, sleep=clock.sleep)
    await asyncio.wait_for(col.run(stop), 10)
    assert ws.pings == ["ping", "ping"]


def test_import_spike_file(conn):
    assert import_raw(conn, FIX / "spike_sample.jsonl") == 3
    assert n(conn, "sample") >= 1
    ts = [r[0] for r in conn.execute("SELECT received_at FROM raw_event ORDER BY id")]
    # 2026-12-13T15:25:34 America/New_York (EST, UTC-5) = 20:25:34 UTC
    assert 1797193534 in ts
    src = {r[0] for r in conn.execute("SELECT source FROM raw_event")}
    assert src == {"import"}
    payload = json.loads(conn.execute("SELECT payload_json FROM raw_event ORDER BY id").fetchone()[0])
    assert payload["kind"] == "discover_device" and "data" in payload
    assert import_raw(conn, FIX / "spike_sample.jsonl") == 0  # idempotent


def test_replay_rebuilds_identically(conn):
    rec = _record()
    rec["equipmentSettings"]["heatPumpStages"] = "1"
    rec2 = copy.deepcopy(rec)
    rec2["equipmentSettings"]["heatPumpStages"] = "2"
    off = _live()
    off["action"]["equipment_status"] = 0
    off["action"]["equipment_status_timestamp"] = 1797193700
    feed(conn, "record", rec, T0)
    feed(conn, "live", _live(), T0 + 5)
    feed(conn, "live", off, T0 + 200)
    feed(conn, "record", rec2, T0 + 300)
    feed(conn, "live", "garbage", T0 + 310)
    store_raw(conn, "import", {"kind": "ws_in", "data": _live()}, T0 + 400)

    def snapshot():
        cols = "ts, indoor_temp, equipment_status, mode, fan_running, status_changed_ts, raw_event_id"
        return (
            [tuple(r) for r in conn.execute(f"SELECT {cols} FROM sample ORDER BY ts, rowid")],
            [tuple(r)[1:] for r in conn.execute("SELECT * FROM config_change ORDER BY id")],
            [tuple(r)[1:] for r in conn.execute("SELECT * FROM log_entry ORDER BY id")],
        )

    before = snapshot()
    assert before[0] and before[1] and before[2]
    assert replay(conn) == 6
    assert snapshot() == before
    assert n(conn, "raw_event") == 6


async def test_a_silent_websocket_is_replaced(conn):
    clock = Clock(T0)
    stop = asyncio.Event()
    made = []

    def connect():
        ws = FakeWs([])

        async def receive(timeout=None):
            clock.t += 100
            if len(made) >= 2:
                stop.set()
            raise asyncio.TimeoutError

        ws.receive = receive
        made.append(ws)
        return ws

    col = Collector(conn, FakeClient(connect), MAC, now=clock, sleep=clock.sleep)
    await asyncio.wait_for(col.run(stop), 10)
    assert len(made) >= 2 and made[0].closed  # reconnected after the silence, the old socket was closed


# ---- connection handling --------------------------------------------------------------------------------------
async def test_backoff_resets_only_after_a_connection_has_lasted(conn):
    clock = Clock(T0)
    stop = asyncio.Event()
    waits = []
    lasts = [0, 0, 0, collector.STABLE_S, 0]  # how long each connection stays up

    def connect():
        life = lasts.pop(0)
        ws = FakeWs([])

        async def receive(timeout=None):
            clock.t += life
            return CLOSE

        ws.receive = receive
        return ws

    async def sleep(s):
        if s != 10**6:  # the record poll is parked
            waits.append(s)
            if not lasts:
                stop.set()
        await asyncio.sleep(0)

    col = Collector(conn, FakeClient(connect), MAC, record_every_s=10**6, now=clock, sleep=sleep)
    await asyncio.wait_for(col._ws_loop(stop), 10)
    assert waits == [10, 20, 40, 10, 20]


@pytest.mark.parametrize("junk", ['{"message": "Internal server error"}', "pong", "[1]", "{}"])
def test_a_reply_that_is_not_an_update_is_stored_but_not_heard(conn, junk):
    clock = Clock(T0)
    col = Collector(conn, FakeClient(lambda: None), MAC, now=clock)
    col.handle("live", _live())
    col._note_error(CloudError("503"))
    clock.t = T0 + 900
    try:
        payload = json.loads(junk)
    except ValueError:
        payload = junk
    col.handle("live", payload)
    assert n(conn, "raw_event") == 1
    kept = conn.execute("SELECT received_at, payload_json FROM unrecognized_message").fetchone()
    assert (kept[0], json.loads(kept[1])) == (T0 + 900, payload)
    assert col.status["last_event_ts"] == T0
    assert col.status["last_error"] == "CloudError: 503"
    clock.t = T0 + 1000
    col.handle("live", _live())
    gap = conn.execute("SELECT * FROM gap").fetchone()
    assert (gap["start_ts"], gap["end_ts"], gap["cause"]) == (T0, T0 + 1000, "cloud")


async def test_protocol_pings_are_answered(conn):
    stop = asyncio.Event()
    ws = FakeWs([aiohttp.WSMessage(aiohttp.WSMsgType.PING, b"abc", None)], on_empty=stop.set)
    pongs = []

    async def pong(data):
        pongs.append(data)

    ws.pong = pong
    col = Collector(conn, FakeClient(lambda: ws), MAC, now=lambda: T0)
    await asyncio.wait_for(col._ws_loop(stop), 10)
    assert pongs == [b"abc"]
    assert n(conn, "raw_event") == 0 and col.status["last_event_ts"] is None


def test_status_message_carries_no_token(conn):
    col = Collector(conn, FakeClient(lambda: None), MAC)
    col._note_error(OSError("failed: wss://host/websocket/?sessionId=s1&token=secret99"))
    assert "secret99" not in col.status["last_error"]


async def test_poll_once_writes_compact_heartbeat_and_replays_cleanly(conn):
    from hvac import config

    clock = Clock(T0)
    rec = _record()
    col = Collector(conn, FakeClient(lambda: None, lambda: {"data": {"listDevices": [rec]}}), MAC, now=clock)

    # First poll writes full record; next 11 five-minute polls (< 3600s) write ~65-byte compact heartbeats
    for i in range(13):
        clock.t = T0 + i * 300
        await col.poll_once()

    rows = conn.execute("SELECT received_at, payload_json FROM raw_event ORDER BY id").fetchall()
    assert len(rows) == 13
    assert "equipmentSettings" in rows[0][1]
    for r in rows[1:12]:
        assert len(r[1]) < 120
        parsed = json.loads(r[1])
        assert parsed["heartbeat"] is True and parsed["macAddress"] == MAC
    # At T0 + 3600 (i=12), a full record is stored again
    assert "equipmentSettings" in rows[12][1]
    assert n(conn, "sample") == 1
    assert n(conn, "config_change") == 0
    assert n(conn, "gap") == 0
    saved_cfg = config.get_setting(conn, "last_config_json")
    assert saved_cfg

    # Replay must preserve the single sample, zero config_change rows, last_config_json, and zero gaps
    assert replay(conn, now=T0 + 3700) == 13
    assert n(conn, "sample") == 1
    assert n(conn, "config_change") == 0
    assert n(conn, "gap") == 0
    assert config.get_setting(conn, "last_config_json") == saved_cfg


def test_smarthvac_auto_mode_carries_direction_across_idle_samples(conn):
    from hvac.analysis.frames import load_samples
    from datetime import datetime, timezone

    msg_on = _live()
    msg_on["action"]["mode"] = 3
    msg_on["action"]["equipment_status"] = 1
    msg_on["action"]["manual_settings"]["auto_heat_set_point"] = "68.0"
    msg_on["action"]["manual_settings"]["auto_cool_set_point"] = "75.0"
    msg_on["lat_env_var"]["temperature"] = "67.0"
    feed(conn, "live", msg_on, T0)

    msg_idle = copy.deepcopy(msg_on)
    msg_idle["action"]["equipment_status"] = 0
    msg_idle["action"]["equipment_status_timestamp"] = T0 + 180
    msg_idle["lat_env_var"]["temperature"] = "68.0"
    feed(conn, "live", msg_idle, T0 + 200)

    df = load_samples(conn, datetime.fromtimestamp(T0, timezone.utc), datetime.fromtimestamp(T0 + 300, timezone.utc))
    assert list(df["mode_name"]) == ["heat", "heat"]
