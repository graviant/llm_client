"""Краткоживущие метаданные SSE. Текст ответа доступен только через снимок ядра."""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
import json
import re
from threading import Lock
from types import MappingProxyType
from uuid import UUID, uuid4


_TYPES = frozenset({"status", "usage", "step_started", "step_completed",
                    "cancel_requested", "done", "error"})
_STATUSES = frozenset({"PENDING", "READY", "QUEUED", "RUNNING", "CANCEL_REQUESTED",
                       "COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED", "UNKNOWN", "LIMIT", "PAUSED"})
_COUNTERS = ("input_tokens", "output_tokens", "total_tokens", "prompt_tokens",
             "completion_tokens", "cost_usd_nano", "step", "attempt", "elapsed_ms",
             "queue_ms", "execution_ms", "revision")


@dataclass(frozen=True)
class Event:
    operation_id: str
    stream_id: str
    seq: int
    type: str
    payload: Mapping[str, int | str | None]

    @property
    def id(self) -> str:
        return f"{self.stream_id}:{self.seq}"

    def encode(self) -> bytes:
        data = json.dumps(dict(operation_id=self.operation_id, stream_id=self.stream_id,
                               seq=self.seq, type=self.type, payload=dict(self.payload)),
                          separators=(",", ":"))
        return f"id: {self.id}\nevent: {self.type}\ndata: {data}\n\n".encode()


def _metadata(payload: Mapping):
    # Копируем только известные скаляры. Не сериализуем исходный объект даже для журнала.
    safe = {}
    status = payload.get("status")
    if isinstance(status, str) and status in _STATUSES:
        safe["status"] = status
    for name in _COUNTERS:
        if name in payload:
            value = payload[name]
            if value is None or (type(value) is int and 0 <= value < 2**63):
                safe[name] = value
    return MappingProxyType(safe)


class _Stream:
    def __init__(self, capacity: int):
        self.id = uuid4().hex
        self.generation = 0
        self.seq = 0
        self.events: deque[Event] = deque(maxlen=capacity)

    def offset(self, cursor: str | None) -> int | None:
        if cursor is None:
            number = 0
        else:
            if len(cursor) > 52:
                return None
            stream_id, _, raw = cursor.partition(":")
            if stream_id != self.id or not re.fullmatch(r"0|[1-9][0-9]{0,18}", raw):
                return None
            number = int(raw)
        first = self.seq - len(self.events)
        return number - first if first <= number <= self.seq else None


class EventBuffer:
    """Ограничение и по числу операций, и по глубине повтора одной операции."""

    def __init__(self, capacity: int = 128, max_operations: int = 256):
        if any(type(n) is not int or n < 1 for n in (capacity, max_operations)):
            raise ValueError("Размеры буфера должны быть положительными")
        self._capacity = capacity
        self._maximum = max_operations
        self._streams: OrderedDict[str, _Stream] = OrderedDict()
        self._lock = Lock()

    def _stream(self, key: str, generation: int = 0) -> _Stream:
        if key in self._streams:
            self._streams.move_to_end(key)
        else:
            if len(self._streams) >= self._maximum:
                self._streams.popitem(last=False)
            self._streams[key] = _Stream(self._capacity)
        stream = self._streams[key]
        if generation > stream.generation:
            # У продолжения прежний terminal больше не описывает корень.
            # Теряем диапазон намеренно; stream_id не равен поколению захвата.
            if stream.generation:
                stream = self._streams[key] = _Stream(self._capacity)
            stream.generation = generation
        return stream

    def cursor(self, operation_id: str, *, generation: int = 0) -> str:
        """Фиксировать ДО чтения снимка, чтобы не пропустить изменение во время чтения."""
        key = str(UUID(str(operation_id)))
        with self._lock:
            stream = self._stream(key, generation)
            return f"{stream.id}:{stream.seq}"

    def publish(self, operation_id: str, kind: str, payload: Mapping | None = None) -> Event | None:
        if kind == "progress":
            kind = "status"
        if kind not in _TYPES:
            return None
        key = str(UUID(str(operation_id)))
        payload = payload or {}
        generation = payload.get("generation", 1)
        if type(generation) is not int or not 0 < generation < 2**63:
            return None
        data = _metadata(payload)
        with self._lock:
            stream = self._stream(key, generation)
            if generation < stream.generation:
                return None
            if stream.events and stream.events[-1].type in {"done", "error"}:
                return None
            event = Event(key, stream.id, stream.seq + 1, kind, data)
            stream.events.append(event)
            stream.seq = event.seq
            return event

    def replay(self, operation_id: str, last_event_id: str | None = None, *,
               terminal: bool = False, first_only: bool = False,
               generation: int | None = None) -> tuple[Event, ...]:
        key = str(UUID(str(operation_id)))
        with self._lock:
            stream = self._stream(key, generation or 0)
            offset = stream.offset(last_event_id)
            stale = generation is not None and generation != stream.generation
            ended = stream.events and stream.events[-1].type in {"done", "error"}
            if stale or offset is None or (terminal and not ended):
                # Указатель замены представления только для этого читателя.
                return (Event(key, stream.id, stream.seq, "reset", MappingProxyType({})),)
            if offset == len(stream.events):
                return ()
            if first_only:
                return (stream.events[offset],)
            return tuple(stream.events)[offset:]
