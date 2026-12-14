"""The polling loop the local sources share: ask every ``interval`` seconds, ask less often while it fails."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

MAX_BACKOFF_S = 300.0  # below the 10-minute gap rule, so a short outage is noticed as soon as it ends


async def poll_forever(stop: asyncio.Event, poll_once: Callable[[], Awaitable[bool]], interval: float,
                       changed: Callable[[], bool] | None = None) -> None:
    """Run ``poll_once`` until ``stop`` is set. It reports success and never raises. While waiting longer after
    failures, ``changed`` is asked every ``interval``; True (a new access token) means ask again at once."""
    delay = interval
    while not stop.is_set():
        ok = await poll_once()
        delay = interval if ok else min(delay * 2, max(MAX_BACKOFF_S, interval))
        left = delay
        while left > 0 and not stop.is_set():
            step = left if changed is None else min(left, interval)
            try:
                await asyncio.wait_for(stop.wait(), step)
            except TimeoutError:
                pass
            left -= step
            if changed is not None and left > 0 and changed():
                delay = interval
                break
