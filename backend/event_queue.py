"""
EchoGuard — Async Event Queue
Internal asynchronous queue that buffers incoming AI events and processes
them in a background worker. This prevents blocking under high-frequency
event bursts from the audio/vision pipelines.

Architecture:
    REST endpoint → push to queue → background worker → store + broadcast + decision engine
"""

import asyncio
from datetime import datetime
from typing import Optional, Callable, Awaitable
from utils.logger import get_logger

log = get_logger("QUEUE")


class EventQueue:
    """
    Async event queue with a background consumer worker.

    Usage:
        queue = EventQueue()
        queue.set_handlers(on_audio=..., on_vision=..., on_alert=...)
        await queue.start()
        await queue.push_audio(event_dict)
        await queue.push_vision(event_dict)
        await queue.stop()
    """

    def __init__(self, max_size: int = 500):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_size)
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False

        # Counters for health monitoring
        self.total_enqueued = 0
        self.total_processed = 0
        self.total_dropped = 0

        # Handler callbacks (set by server.py)
        self._on_audio: Optional[Callable] = None
        self._on_vision: Optional[Callable] = None

    def set_handlers(
        self,
        on_audio: Callable[..., Awaitable] = None,
        on_vision: Callable[..., Awaitable] = None,
    ):
        """Set async handler functions for each event type."""
        self._on_audio = on_audio
        self._on_vision = on_vision

    async def start(self):
        """Start the background worker that processes queued events."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._worker())
        log.info(f"Event queue started (max_size={self._queue.maxsize})")

    async def stop(self):
        """Gracefully stop the worker after draining remaining events."""
        self._running = False
        if self._worker_task:
            # Push a sentinel to unblock the worker
            await self._queue.put(None)
            await self._worker_task
            self._worker_task = None
        log.info("Event queue stopped")

    async def push_audio(self, event_data: dict):
        """Push an audio event into the queue. Non-blocking — drops if full."""
        return await self._push("audio", event_data)

    async def push_vision(self, event_data: dict):
        """Push a vision event into the queue. Non-blocking — drops if full."""
        return await self._push("vision", event_data)

    async def _push(self, event_type: str, data: dict):
        """Internal push with overflow protection."""
        item = {"event_type": event_type, "data": data, "queued_at": datetime.now().isoformat()}
        try:
            self._queue.put_nowait(item)
            self.total_enqueued += 1
            return True
        except asyncio.QueueFull:
            self.total_dropped += 1
            log.warning(f"Queue full — dropped {event_type} event (total dropped: {self.total_dropped})")
            return False

    async def _worker(self):
        """
        Background worker — continuously pulls events from the queue
        and dispatches them to the appropriate handler.
        """
        log.info("Queue worker started — processing events")
        while self._running:
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=1.0)

                # Sentinel check
                if item is None:
                    break

                event_type = item["event_type"]
                data = item["data"]

                if event_type == "audio" and self._on_audio:
                    await self._on_audio(data)
                elif event_type == "vision" and self._on_vision:
                    await self._on_vision(data)
                else:
                    log.warning(f"No handler for event type: {event_type}")

                self.total_processed += 1
                self._queue.task_done()

            except asyncio.TimeoutError:
                # No events in queue — just loop again
                continue
            except Exception as e:
                log.error(f"Queue worker error: {e}")

        log.info(f"Queue worker stopped — processed {self.total_processed} events total")

    @property
    def pending(self) -> int:
        """Number of events waiting in the queue."""
        return self._queue.qsize()

    @property
    def stats(self) -> dict:
        """Queue statistics for health monitoring."""
        return {
            "pending": self.pending,
            "total_enqueued": self.total_enqueued,
            "total_processed": self.total_processed,
            "total_dropped": self.total_dropped,
            "running": self._running,
        }
