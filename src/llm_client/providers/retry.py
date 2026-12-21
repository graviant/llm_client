"""Повторы запроса при временных сбоях."""
from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

from openai import APIConnectionError, APIStatusError  # APITimeoutError — подкласс APIConnectionError

T = TypeVar("T")
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def with_retry(fn: Callable[[], T], attempts: int = 3, base_delay: float = 2.0,
               log: Callable[[str], None] = print) -> T:
    for i in range(1, attempts + 1):
        try:
            return fn()
        except APIStatusError as e:
            if e.status_code not in RETRY_STATUS or i == attempts:
                raise
            reason = f"HTTP {e.status_code}"
            after = e.response.headers.get("retry-after")
            delay = float(after) if after and after.isdigit() else None
        except APIConnectionError as e:
            if i == attempts:
                raise
            reason, delay = type(e).__name__, None
        delay = delay or base_delay * 2 ** (i - 1) + random.uniform(0, 1)
        log(f"[retry] {reason}, попытка {i}/{attempts}, пауза {delay:.1f} c")
        time.sleep(delay)
    raise RuntimeError("недостижимо")
