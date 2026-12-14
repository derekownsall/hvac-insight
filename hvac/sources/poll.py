"""The polling loop the local sources share: ask every ``interval`` seconds, ask less often while it fails."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

MAX_BACKOFF_S = 300.0  # below the 10-minute gap rule, so a short outage is noticed as soon as it ends


async def poll_forever(stop: asyncio.Event, poll_once: Callable[[], Awaitable[bool]], interval: float) -> None:
    """Run ``poll_once`` until ``stop`` is set. It reports success and never raises."""
    delay = interval
    while not stop.is_set():
        ok = await poll_once()
        delay = interval if ok else min(delay * 2, max(MAX_BACKOFF_S, interval))
        try:
            await asyncio.wait_for(stop.wait(), delay)
        except TimeoutError:
            pass
