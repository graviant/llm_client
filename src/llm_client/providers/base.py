"""Общие типы для всех провайдеров."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from llm_client.settings.profiles import ModelProfile


@dataclass
class Usage:
    prompt: int | None = None
    completion: int | None = None
    total: int | None = None
    reasoning: int | None = None

    def legacy_json(self) -> dict[str, int]:
        """Сохранить прежнее представление статистики только для JSON формата 2."""
        return {"prompt": self.prompt or 0, "completion": self.completion or 0, "total": self.total or 0}

    def update_from_api(self, data) -> None:
        """Поток может уточнять отдельные счётчики. Значения не суммируются."""
        incoming = self.from_api(data)
        for name in ("prompt", "completion", "total", "reasoning"):
            value = getattr(incoming, name)
            if value is not None:
                setattr(self, name, value)

    @classmethod
    def from_api(cls, u) -> "Usage":
        def value(obj, key):
            return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

        reasoning = value(value(u, "completion_tokens_details"), "reasoning_tokens")
        if reasoning is None:
            reasoning = value(u, "reasoning_tokens")
        return cls(value(u, "prompt_tokens"), value(u, "completion_tokens"),
                   value(u, "total_tokens"), reasoning)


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
