"""Runner job: read every further heat pump. Heat pump 1 is read by the collector and power jobs as before.

One task per heat pump for its thermostat and one for its power sensor. The list is looked at every minute, so a heat
pump added, changed or removed takes effect without a restart. Everything here only reads.
"""
from __future__ import annotations

import asyncio
import logging

from hvac import config, db, systems
from hvac.sources import home_assistant as ha
from hvac.sources.factory import _ha_client

log = logging.getLogger("hvac.sources.systems")

CHECK_S = 60
POLL_RECORD_S = 120


async def _read(ctx, system: dict) -> None:
    """Read one heat pump until cancelled."""
    main = ctx.conn_factory()
    power_conn = None
    try:
        conn = systems.open_system(main, system["id"])
        sys_path = systems.path_of(main, system["id"])
        url = config.get_setting(main, "ha_url")
        api = _ha_client(main, ctx.http)
        if system["power_entity"] and api is not None:
            power_conn = db.connect(sys_path)
    finally:
        main.close()
    statuses = getattr(ctx, "system_statuses", None)
    if statuses is None:
        statuses = {}
        ctx.system_statuses = statuses
    my_status = None
    try:
        async with asyncio.TaskGroup() as tg:
            if system["source"] == "home_assistant":
                token = ha.load_token(url, saved_url=url) if url else None
                thermostat = ha.HomeAssistantThermostat(conn, ctx.http, url, token, system["entities"])
                my_status = thermostat.status
                statuses[system["id"]] = my_status
                tg.create_task(thermostat.run(ctx.stop))
            elif system["source"] == "smarthvac":
                from hvac.cloud.client import CieloClient
                from hvac.collector import Collector

                if getattr(ctx, "cielo_client", None) is None:
                    ctx.cielo_client = getattr(ctx.collector, "client", None) or CieloClient(ctx.http, config.data_dir() / "session.json")

                class _SharedClient:
                    def __getattr__(self, name):
                        return getattr(ctx.cielo_client, name)

                collector = Collector(conn, _SharedClient(), system["device_mac"], record_every_s=POLL_RECORD_S)
                my_status = collector.status
                statuses[system["id"]] = my_status
                tg.create_task(collector.run_polling(ctx.stop))
            if power_conn is not None and system["power_entity"] and api is not None:
                tg.create_task(ha.HomeAssistantPower(power_conn, api, {"heat_pump": system["power_entity"]}).run(ctx.stop))
            tg.create_task(ctx.stop.wait())
    finally:
        if my_status is not None and statuses.get(system["id"]) is my_status:
            statuses.pop(system["id"], None)
        conn.close()
        if power_conn is not None:
            power_conn.close()


def _wanted(ctx) -> dict[tuple, dict]:
    main = ctx.conn_factory()
    try:
        ha_url = config.get_setting(main, "ha_url")
        return {(s["id"], s["source"], s["entities"], s["device_mac"], s["power_entity"], ha_url): s
                for s in systems.all_systems(main)[1:]}
    finally:
        main.close()


async def run(ctx) -> None:
    running: dict[tuple, asyncio.Task] = {}
    try:
        while not ctx.stop.is_set():
            try:
                wanted = _wanted(ctx)
            except Exception:
                log.warning("could not read heat pump list; keeping current readers", exc_info=True)
                wanted = {k: None for k in running}
            stopped: list[asyncio.Task] = []
            for key in [k for k in running if k not in wanted or running[k].done()]:
                task = running.pop(key)
                if task.done() and not task.cancelled() and task.exception() is not None:
                    log.error("heat pump %s stopped", key[0], exc_info=task.exception())
                if not task.done():
                    task.cancel()
                stopped.append(task)
            if stopped:
                await asyncio.gather(*stopped, return_exceptions=True)
            for key, system in wanted.items():
                if key not in running and system is not None:
                    running[key] = asyncio.create_task(_read(ctx, system))
            try:
                await asyncio.wait_for(ctx.stop.wait(), CHECK_S)
            except TimeoutError:
                pass
    finally:
        for task in running.values():
            task.cancel()
        await asyncio.gather(*running.values(), return_exceptions=True)
