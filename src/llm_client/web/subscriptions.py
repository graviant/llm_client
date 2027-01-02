"""SSE после проверки доступа в HTTP. Не держим транзакции и потоки на подписчика."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from .events import EventBuffer


async def subscribe(buffer: EventBuffer, operation_id: str, last_event_id: str | None = None,
                    terminal: bool = False, *, generation: int | None = None) -> AsyncIterator[bytes]:
    cursor = last_event_id
    if cursor is None:
        cursor = buffer.cursor(operation_id, generation=generation or 0).partition(":")[0] + ":0"
    loop = asyncio.get_running_loop()
    heartbeat = loop.time()
    while True:
        # Не откладываем копию диапазона у медленного читателя: если за время
        # передачи потеряли поколение или диапазон, следующим придёт reset.
        events = buffer.replay(operation_id, cursor, terminal=terminal, first_only=True,
                               generation=generation)
        if events:
            event = events[0]
            cursor = event.id
            yield event.encode()
            if event.type in {"reset", "done", "error"}:
                return
            heartbeat = loop.time() + 15
        elif terminal:
            return
        else:
            if loop.time() >= heartbeat:
                yield b": keep-alive\n\n"
                heartbeat = loop.time() + 15
            await asyncio.sleep(0.05)
