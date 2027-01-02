"""Доставка UUID уже принятых заданий текущего экземпляра."""
from __future__ import annotations

from collections.abc import Callable, Iterable
import logging
import math
from threading import Event, Lock, Thread

from .pool import GenerationPool


class Dispatcher:
    """Ядро владеет очередью, сроками, захватом и результатом исполнения."""

    def __init__(self, pending: Callable[[], Iterable[str]], execute: Callable[[str], None],
                 *, workers: int = 2, interval: float = 0.1):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Нужен положительный интервал проверки")
        self._pending = pending
        self._pool = GenerationPool(execute, workers)
        self._interval = interval
        self._wake = Event()
        self._stop = Event()
        self._lock = Lock()
        self._thread = Thread(target=self._run, name="llmc-dispatcher", daemon=True)

    def start(self) -> None:
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("Диспетчер уже закрыт")
            if self._thread.ident is None:
                self._thread.start()

    def notify(self) -> None:
        """Необязательное ускорение после фиксации; сами задания здесь не хранятся."""
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                # Обход нужен и при полном пуле: ядро проверяет сроки ожидающих.
                for identifier in dict.fromkeys(self._pending()):
                    if self._stop.is_set():
                        return
                    self._pool.offer(identifier)
            except Exception:
                logging.getLogger(__name__).error("Не удалось доставить ожидающие задания")
            if not self._stop.is_set():
                self._wake.wait(self._interval)

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            self._wake.set()
        if self._thread.ident is not None:
            self._thread.join()
        self._pool.close()
