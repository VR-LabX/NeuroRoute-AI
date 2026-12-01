"""In-memory event bus with per-run queues for SSE streaming.

Events are emitted by the executor and consumed by the /events endpoint.
"""

import asyncio
from typing import Dict, Optional

from packages.shared_schemas.schemas import Event


class EventBus:
    """Simple pub/sub event bus keyed by run_id."""

    def __init__(self) -> None:
        self._queues: Dict[str, asyncio.Queue[Optional[Event]]] = {}
        self._lock = asyncio.Lock()

    async def _get_queue(self, run_id: str) -> asyncio.Queue[Optional[Event]]:
        async with self._lock:
            if run_id not in self._queues:
                self._queues[run_id] = asyncio.Queue()
            return self._queues[run_id]

    async def publish(self, event: Event) -> None:
        queue = await self._get_queue(event.run_id)
        await queue.put(event)

    async def subscribe(self, run_id: str) -> asyncio.Queue[Optional[Event]]:
        return await self._get_queue(run_id)

    async def close(self, run_id: str) -> None:
        queue = await self._get_queue(run_id)
        await queue.put(None)  # sentinel to end the stream


# Singleton bus used by executor and router
event_bus = EventBus()
