"""Общие типы для всех провайдеров."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from llm_client.settings.profiles import ModelProfile


@dataclass
class Usage:
    prompt: int = 0
    completion: int = 0
    total: int = 0

    @classmethod
    def from_api(cls, u) -> "Usage":
        if u is None:
            return cls()
        return cls(u.prompt_tokens or 0, u.completion_tokens or 0, u.total_tokens or 0)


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
