"""The Shelly power monitor source against a fake device (no network)."""
import asyncio

import pytest

from hvac.sources import shelly
from tests.fakes_sources import FakeHTTP

H = "http://192.168.1.50"


def gen2(status):
    return {f"{H}/shelly": {"gen": 2, "model": "SPEM-003CEBEU"}, f"{H}/rpc/Shelly.GetStatus": status}


def gen1(status):
    return {f"{H}/shelly": {"type": "SHEM-3", "mac": "AA"}, f"{H}/status": status}


CH = {"heat_pump": "0", "air_handler": "1"}


@pytest.mark.parametrize("status,expected", [
    ({"em:0": {"a_act_power": 1500.5, "b_act_power": 110, "c_act_power": 0, "total_act_power": 1610.5}},
     {"heat_pump": 1500.5, "air_handler": 110.0}),
    ({"em1:0": {"act_power": 900}, "em1:1": {"act_power": 80}}, {"heat_pump": 900.0, "air_handler": 80.0}),
    ({"switch:0": {"apower": 640.2}, "switch:1": {"apower": 55}}, {"heat_pump": 640.2, "air_handler": 55.0}),
    ({"pm1:0": {"apower": 7}}, {"heat_pump": 7.0}),
    ({"sys": {}}, {}),
])
async def test_gen2_components(status, expected):
    http = FakeHTTP(gen2(status))
    assert await shelly.ShellyClient(http, H[7:]).read(CH) == expected
    assert http.urls == [f"{H}/shelly", f"{H}/rpc/Shelly.GetStatus"]
    assert all(k["allow_redirects"] is False for _, k in http.calls)


async def test_the_total_of_a_three_phase_meter():
    status = {"em:0": {"a_act_power": 1, "b_act_power": 2, "c_act_power": 3, "total_act_power": 6}}
    assert await shelly.ShellyClient(FakeHTTP(gen2(status)), H).read({"heat_pump": "total"}) == {"heat_pump": 6.0}


@pytest.mark.parametrize("status,expected", [
    ({"emeters": [{"power": 1200.0}, {"power": 90}]}, {"heat_pump": 1200.0, "air_handler": 90.0}),
    ({"meters": [{"power": 33}]}, {"heat_pump": 33.0}),
    ({"emeters": [{"power": "bad"}, {"is_valid": False, "power": 5}]}, {}),
    ({}, {}),
])
async def test_gen1_status(status, expected):
    assert await shelly.ShellyClient(FakeHTTP(gen1(status)), H[7:]).read(CH) == expected


async def test_an_unused_channel_is_not_read():
    status = {"switch:0": {"apower": 10}, "switch:1": {"apower": 20}}
    assert await shelly.ShellyClient(FakeHTTP(gen2(status)), H).read({"heat_pump": "1", "air_handler": ""}) == {"heat_pump": 20.0}


def test_hosts_and_channels():
    assert shelly.clean_host(" http://192.168.1.50/ ") == "192.168.1.50"
    assert shelly.clean_host("shelly-em.local:8080") == "shelly-em.local:8080"
    for bad in ("", "a b", "host/path", "user@host", "host?x=1", "ftp://host"):
        with pytest.raises(ValueError):
            shelly.clean_host(bad)
    assert shelly.clean_channel(" A ") == "a" and shelly.clean_channel("") == "" and shelly.clean_channel("total") == "total"
    for bad in ("-1", "x", "0.5", "100"):
        with pytest.raises(ValueError):
            shelly.clean_channel(bad)


@pytest.mark.parametrize("answer,words", [
    (OSError("no route"), "reach"), ((401, {}), "password"), ((302, {}), "302"), ((200, ValueError("x")), "understand"),
])
async def test_errors_are_plain(answer, words):
    with pytest.raises(shelly.ShellyError, match=words):
        await shelly.ShellyClient(FakeHTTP({f"{H}/shelly": answer}), H).read(CH)


async def test_the_job_writes_power_and_survives_errors(conn):
    http = FakeHTTP(gen2({"switch:0": {"apower": 640}}))
    meter = shelly.ShellyPower(conn, shelly.ShellyClient(http, H), CH, poll_s=0.01, now=lambda: 500)
    stop = asyncio.Event()
    task = asyncio.create_task(meter.run(stop))
    await asyncio.sleep(0.05)
    http.routes[f"{H}/rpc/Shelly.GetStatus"] = OSError("gone")
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(task, 2)
    first = conn.execute("SELECT ts, circuit, watts FROM power LIMIT 1").fetchone()
    assert tuple(first) == (500, "heat_pump", 640.0)
    assert "reach" in meter.status["last_error"]
