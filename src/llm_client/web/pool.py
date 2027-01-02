"""Потоки только для корневых запусков; очередь ожидания остаётся в ядре."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import logging
from threading import Lock


class GenerationPool:
    def __init__(self, execute: Callable[[str], None], workers: int = 2):
        if type(workers) is not int or workers < 1:
            raise ValueError("Нужно положительное число исполнителей")
        self._execute = execute
        self._workers = workers
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llmc-root")
        self._lock = Lock()
        self._active: set[str] = set()
        self._closed = False

    def offer(self, identifier: str) -> bool:
        """Без ожидания. Не подавать в executor больше работ, чем есть потоков."""
        with self._lock:
            if self._closed or len(self._active) >= self._workers or identifier in self._active:
                return False
            self._active.add(identifier)
            try:
                self._executor.submit(self._run, identifier)
            except BaseException:
                self._active.remove(identifier)
                raise
            return True

    def _run(self, identifier: str) -> None:
        try:
            self._execute(identifier)
        except Exception:
            # Диагностика SDK и решение о судьбе захвата не принадлежат Web.
            logging.getLogger(__name__).error("Ошибка исполнения принятого задания")
        finally:
            with self._lock:
                self._active.remove(identifier)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
