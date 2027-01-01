"""Безопасная диагностика и повтор только после явного отказа HTTP 429."""
from __future__ import annotations

import math
import random
import time
from contextlib import contextmanager
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from typing import Callable, TypeVar

from openai import APIStatusError

from .base import RateLimitEvent

T = TypeVar("T")
_observer: ContextVar[Callable[[RateLimitEvent, int], None] | None] = ContextVar(
    "rate_limit_observer", default=None)
_REASONS = {
    "request_rate": "лимит частоты запросов",
    "token_rate": "лимит расхода токенов",
    "overloaded": "перегрузка модели",
    "unknown": "причина не определена",
}


class RateLimitExceeded(RuntimeError):
    """Безопасное сообщение вместо тела HTTP-ответа SDK."""

    def __init__(self, event: RateLimitEvent, attempts: int):
        self.event = event
        super().__init__(describe(event, attempts))


@contextmanager
def observe_rate_limits(callback: Callable[[RateLimitEvent, int], None]):
    """Обработчик действует только во время одного вызова провайдера."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def _reason(body: object) -> str:
    if not isinstance(body, dict):
        return "unknown"
    error = body.get("error", body)
    if not isinstance(error, dict):
        return "unknown"
    message = error.get("message")
    text = message.strip().lower() if isinstance(message, str) else ""
    if text.startswith("request rate limit exceeded"):
        return "request_rate"
    if text.startswith("token rate limit exceeded"):
        return "token_rate"
    if text.startswith("upstream model is overloaded"):
        return "overloaded"
    return "unknown"


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                return None
            seconds = max(0.0, date.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def describe(event: RateLimitEvent, attempts: int) -> str:
    after = "нет" if event.retry_after is None else f"{event.retry_after:g} с"
    action = "попытки исчерпаны" if event.delay is None else f"повтор через {event.delay:.2f} с"
    return (f"HTTP 429 | {_REASONS[event.reason]} | попытка {event.attempt}/{attempts} | "
            f"Retry-After: {after} | {action}")


_dispatch_guard: ContextVar[Callable[[], None] | None] = ContextVar("dispatch_guard", default=None)


@contextmanager
def guard_dispatch(callback: Callable[[], None] | None):
    """Проверка контекста перед каждой физической попыткой текущего запроса."""
    token = _dispatch_guard.set(callback)
    try:
        yield
    finally:
        _dispatch_guard.reset(token)


# Сам таймаут вычисляется адаптером после защитной проверки, непосредственно
# перед обращением к транспорту. Обычные запросы не получают переопределения.
_timeout_remaining: ContextVar[Callable[[], float | None] | None] = ContextVar(
    "dispatch_timeout_remaining", default=None)


@contextmanager
def limit_dispatch_timeout(callback: Callable[[], float | None]):
    token = _timeout_remaining.set(callback)
    try:
        yield
    finally:
        _timeout_remaining.reset(token)


def dispatch_timeout(default: int | float) -> int | float | None:
    """Последний рубеж перед транспортом, даже если время не ограничено.

    У адаптеров с dispatch_at_transport вызов регистрирует попытку цепочки.
    После него не должно оставаться локальных этапов подготовки запроса.
    """
    callback = _timeout_remaining.get()
    left = callback() if callback is not None else None
    return min(default, left) if left is not None else None


_attempt_limit: ContextVar[int | None] = ContextVar("retry_attempt_limit", default=None)


@contextmanager
def limit_retries(attempts: int):
    """Ограничение попыток только текущего вызова цепочки."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError("Лимит попыток должен быть положительным")
    token = _attempt_limit.set(attempts)
    try:
        yield
    finally:
        _attempt_limit.reset(token)


def with_retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 2.0,
               log: Callable[[str], None] = print) -> T:
    cap = _attempt_limit.get()
    if cap is not None:
        attempts = min(attempts, cap)
    for i in range(1, attempts + 1):
        guard = _dispatch_guard.get()
        if guard is not None:
            guard()
        try:
            return fn()
        except APIStatusError as e:
            if e.status_code != 429:
                raise
            headers = e.response.headers
            after = _retry_after(headers.get("retry-after") or headers.get("Retry-After"))
            reason = _reason(e.body)
        delay = None
        if i < attempts:
            delay = after if after is not None else base_delay * 2 ** (i - 1) + random.uniform(0, 1)
        event = RateLimitEvent(i, reason, after, delay)
        observer = _observer.get()
        if observer is None:
            log(f"[retry] {describe(event, attempts)}")
        else:
            observer(event, attempts)
        if delay is None:
            raise RateLimitExceeded(event, attempts)
        time.sleep(delay)
    raise RuntimeError("недостижимо")
