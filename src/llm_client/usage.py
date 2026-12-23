"""Сопоставление оценки входа и счётчиков провайдера для одного запроса."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .providers.base import Usage


def estimated_input(sections: object) -> int | None:
    """У старой записи без всех четырёх оценок итог неизвестен."""
    if not isinstance(sections, dict):
        return None
    values = [sections.get(key) for key in ("system", "history", "materials", "task")]
    if any(type(value) is not int or value < 0 for value in values):
        return None
    return sum(values)


@dataclass(frozen=True)
class UsageComparison:
    estimated_prompt_tokens: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None

    @classmethod
    def from_usage(cls, estimate: int | None, usage: Usage) -> UsageComparison:
        return cls(estimate, usage.prompt, usage.completion, usage.total, usage.reasoning)

    @property
    def status(self) -> Literal["complete", "partial", "missing"]:
        counts = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if all(value is not None for value in counts):
            return "complete"
        if self.reasoning_tokens is not None or any(value is not None for value in counts):
            return "partial"
        return "missing"

    @property
    def delta_tokens(self) -> int | None:
        """Положительное значение означает завышенную оценку входа."""
        if self.estimated_prompt_tokens is None or self.prompt_tokens is None:
            return None
        return self.estimated_prompt_tokens - self.prompt_tokens

    @property
    def delta_percent(self) -> float | None:
        delta = self.delta_tokens
        if delta is None or self.prompt_tokens is None or self.prompt_tokens <= 0:
            return None
        return 100 * delta / self.prompt_tokens

    def summary(self) -> str:
        """Краткая сводка для CLI и Markdown без текстов запроса и ответа."""
        def count(value: int | None) -> str:
            return "—" if value is None else str(value)

        label = {"complete": "полная", "partial": "частичная", "missing": "нет данных"}[self.status]
        delta, percent = self.delta_tokens, self.delta_percent
        diff = "—" if delta is None else f"{delta:+d}" if delta else "0"
        if percent is not None:
            diff += f" ({percent:+.2f}%)" if percent else " (0.00%)"
        return (f"статистика: {label} | вход: оценка {count(self.estimated_prompt_tokens)}, "
                f"факт {count(self.prompt_tokens)}, отклонение {diff} | "
                f"ответ {count(self.completion_tokens)} | рассуждения {count(self.reasoning_tokens)} | "
                f"всего {count(self.total_tokens)}")
