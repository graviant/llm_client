"""Общие типы для всех провайдеров."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit
import math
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

    tool_tokens: int | None = None
    adapter: str = field(default="legacy", compare=False)
    raw: dict = field(default_factory=dict, repr=False, compare=False)
    invalid_fields: tuple[str, ...] = field(default=(), compare=False)
    raw_conflicts: dict = field(default_factory=dict, repr=False, compare=False)

    requires_reported_total: bool = field(default=False, compare=False)
    observed_minimum: int | None = field(default=None, compare=False)  # нижняя граница из промежуточных счётчиков

    def for_endpoint(self, provider: str, model: str, endpoint: str, *,
                     tariff_provider: str | None = None) -> "Usage":
        # Совместимый Gemini может не включать все оплачиваемые категории в completion.
        if (provider == "openai_compat" and self.reasoning_in_completion
                and (model.lower().startswith("gemini-") or (tariff_provider or "").lower() == "gemini"
                     or urlsplit(endpoint).hostname == "generativelanguage.googleapis.com")):
            return replace(self, requires_reported_total=True)
        return self

    @property
    def reasoning_in_completion(self) -> bool:
        return self.adapter != "gemini_native"

    def legacy_json(self) -> dict[str, int]:
        """Сохраняем совместимость JSON формата 2."""
        return {"prompt": self.prompt or 0, "completion": self.completion or 0, "total": self.total or 0}

    @classmethod
    def _parse(cls, data, adapter, mapping):
        def read(obj, key):
            if isinstance(obj, dict):
                return obj.get(key)
            return getattr(obj, key, None)

        result = cls(adapter=adapter)
        invalid = []
        for name, paths in mapping.items():
            valid = []
            for path in paths:
                value = data
                for key in path.split("."):
                    value = read(value, key)
                if value is None:
                    continue
                if type(value) is int and 0 <= value < 2**63:
                    result.raw[path] = value
                    valid.append(value)
                    continue
                # Недопустимые данные не участвуют в учёте. Сохраняем только числовые значения.
                if type(value) in (int, float):
                    if type(value) is int and value.bit_length() <= 128:
                        result.raw[path] = value
                    elif type(value) is float and math.isfinite(value):
                        result.raw[path] = value
                invalid.append(name)
            if valid:
                setattr(result, name, max(valid))
                if min(valid) != max(valid):
                    result.raw_conflicts[name] = [max(valid), min(valid)]
                    invalid.append(name)
        result.invalid_fields = tuple(dict.fromkeys(invalid))
        return result

    @classmethod
    def from_api(cls, data) -> "Usage":
        return cls._parse(data, "openai_compat", {
            "prompt": ("prompt_tokens",), "completion": ("completion_tokens",),
            "total": ("total_tokens",),
            "reasoning": ("completion_tokens_details.reasoning_tokens", "reasoning_tokens"),
            "cached": ("prompt_tokens_details.cached_tokens",),
        })

    @classmethod
    def from_native(cls, data) -> "Usage":
        return cls._parse(data, "gemini_native", {
            "prompt": ("promptTokenCount",), "completion": ("candidatesTokenCount",),
            "total": ("totalTokenCount",), "reasoning": ("thoughtsTokenCount",),
            "cached": ("cachedContentTokenCount",), "tool_tokens": ("toolUsePromptTokenCount",),
        })

    def _update(self, incoming):
        self.adapter = incoming.adapter
        self.requires_reported_total |= incoming.requires_reported_total
        for name, conflict in incoming.raw_conflicts.items():
            prior = self.raw_conflicts.get(name, conflict)
            self.raw_conflicts[name] = [max(prior[0], conflict[0]), min(prior[1], conflict[1])]
        invalid = set(self.invalid_fields) | set(incoming.invalid_fields)
        for name in ("prompt", "completion", "total", "reasoning", "cached", "tool_tokens"):
            value = getattr(incoming, name)
            if value is not None:
                prior = getattr(self, name)
                peak = max((n for n in (prior, self.raw_conflicts.get(name, [None])[0]) if n is not None), default=None)
                if peak is not None and value < peak:
                    self.raw_conflicts[name] = [peak, value]
                    invalid.add(name)
                    # Рассуждения OpenAI входят в completion; сохраняем последнее значение API.
                    if name == "reasoning" and self.reasoning_in_completion:
                        setattr(self, name, value)
                    continue
                setattr(self, name, value)
                if name not in incoming.invalid_fields and name not in self.raw_conflicts:
                    invalid.discard(name)
        self.raw.update(incoming.raw)
        self.invalid_fields = tuple(sorted(invalid))

    def update_from_api(self, data) -> None:
        self._update(self.from_api(data))

    def update_from_native(self, data) -> "Usage":
        """Обновить накопительные счётчики и вернуть поля текущего события."""
        incoming = self.from_native(data)
        self._update(incoming)
        return incoming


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


@dataclass(frozen=True)
class TransportCapabilities:
    """Гарантии адаптера в выбранном режиме, а не результат опроса сервера."""

    stream: bool = False
    stop_reading: bool = False
    interrupt_connection: bool = False
    confirm_generation_stopped: bool = False
    interim_usage: bool = False
    final_usage: bool = False  # умеет разобрать при наличии, полнота не гарантирована
    request_stream_usage: bool = False


@dataclass(frozen=True)
class TransportProgress:
    """Сигнал для наблюдателя ядра. Непроверенные фрагменты не покидают адаптер."""

    status: str = "receiving"


def chat_with_progress(provider: Provider, messages: list[dict], *, stream: bool,
                       observer: Callable[[TransportProgress], None] | None = None) -> ChatResult:
    """Наблюдение не меняет режим транспорта, не разрешает отправку и не публикует текст."""
    if type(stream) is not bool:
        raise ValueError("Режим потока должен быть логическим значением")
    if not stream:
        # Оставляем прежний контракт в том числе для сторонних адаптеров.
        result = provider.chat(messages)
    else:
        notified = False

        def on_token(_fragment: str) -> None:
            nonlocal notified
            if notified or observer is None:
                return
            notified = True
            try:
                observer(TransportProgress())
            except Exception:
                # Подписчик не владеет исполнением. Не журналируем его данные.
                return

        result = provider.chat(messages, on_token=on_token)
    if result.finish_reason == "content_filter":
        # Блокировка могла прийти после текста, например в последнем событии.
        return replace(result, content="", reasoning="")
    return result
