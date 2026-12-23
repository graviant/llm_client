"""Общие типы для всех провайдеров."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from llm_client.settings.profiles import ModelProfile


@dataclass(frozen=True)
class RateLimitEvent:
    attempt: int
    reason: str
    retry_after: float | None
    delay: float | None


@dataclass
class Usage:
    prompt: int | None = None
    completion: int | None = None
    total: int | None = None
    reasoning: int | None = None
    cached: int | None = field(default=None, repr=False)  # часть prompt, прочитанная из кеша

    def legacy_json(self) -> dict[str, int]:
        """Сохранить прежнее представление статистики только для JSON формата 2."""
        return {"prompt": self.prompt or 0, "completion": self.completion or 0, "total": self.total or 0}

    def update_from_api(self, data) -> None:
        """Поток может уточнять отдельные счётчики. Значения не суммируются."""
        incoming = self.from_api(data)
        for name in ("prompt", "completion", "total", "reasoning", "cached"):
            value = getattr(incoming, name)
            if value is not None:
                setattr(self, name, value)

    @classmethod
    def from_api(cls, u) -> "Usage":
        def value(obj, key):
            return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

        def counter(obj, key) -> int | None:
            count = value(obj, key)
            return count if type(count) is int and count >= 0 else None

        reasoning = counter(value(u, "completion_tokens_details"), "reasoning_tokens")
        if reasoning is None:
            reasoning = counter(u, "reasoning_tokens")
        return cls(counter(u, "prompt_tokens"), counter(u, "completion_tokens"),
                   counter(u, "total_tokens"), reasoning, counter(value(u, "prompt_tokens_details"), "cached_tokens"))


@dataclass
class ChatResult:
    content: str
    finish_reason: str | None
    usage: Usage = field(default_factory=Usage)
    reasoning: str = ""
    elapsed: float = 0.0  # секунды


class Provider(Protocol):
    profile: ModelProfile

    def chat(self, messages: list[dict],
             on_token: Callable[[str], None] | None = None,
             **overrides) -> ChatResult: ...
