"""Сопоставление оценки входа и счётчиков провайдера для одного запроса."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .providers.base import Usage


@dataclass(frozen=True)
class UsageAccounting:
    total: int | None
    total_source: Literal["api", "calculated", "conservative", "unknown"]
    minimum: int
    unattributed: int | None
    output: int | None
    inconsistent: bool


def account_usage(usage: Usage) -> UsageAccounting:
    """Непересекающиеся категории: кеш и включённые рассуждения не суммируются повторно."""
    names = ("prompt", "completion", "total", "reasoning", "cached", "tool_tokens")
    invalid = bool(usage.invalid_fields or usage.raw_conflicts)
    counts = {}
    for name in names:
        value = getattr(usage, name)
        if value is not None and (type(value) is not int or not 0 <= value < 2**63):
            invalid = True
            value = None
        counts[name] = value
    prompt, completion, reported, reasoning, cached, tool = (counts[n] for n in names)
    if cached is not None and prompt is not None and cached > prompt:
        invalid = True
    if usage.reasoning_in_completion and reasoning is not None and completion is not None and reasoning > completion:
        invalid = True
    # При отсутствии или противоречии основной категории вложенный счётчик остаётся нижней границей.
    input_min = max(prompt or 0, cached or 0)
    reasoning_peak = max(reasoning or 0, usage.raw_conflicts.get("reasoning", [0])[0])
    output_min = max(completion or 0, reasoning_peak) if usage.reasoning_in_completion else (completion or 0) + (reasoning or 0)
    allocated = input_min + output_min + (tool or 0)
    minimum = max(allocated, usage.observed_minimum or 0)
    complete = not usage.requires_reported_total and prompt is not None and completion is not None and (
        usage.reasoning_in_completion or (reasoning is not None and tool is not None))
    if minimum >= 2**63:
        return UsageAccounting(None, "unknown", minimum, None, None, True)
    unattributed = None
    if reported is not None:
        if reported < minimum:
            invalid = True
            total, source = minimum, "conservative"
        else:
            total, source = reported, "api"
            if prompt is not None and completion is not None:
                unattributed = reported - allocated
    elif complete and not invalid and allocated == minimum:
        total, source, unattributed = minimum, "calculated", 0
    else:
        total, source = None, "unknown"
    output = completion if usage.reasoning_in_completion else (
        completion + reasoning if completion is not None and reasoning is not None else None)
    if output is None and unattributed == 0 and completion is not None:
        output = completion
    if invalid:
        unattributed = None
        if usage.raw_conflicts and total is not None:
            source = "conservative"
    return UsageAccounting(total, source, minimum, unattributed, output, invalid)


ACCOUNTING_VERSION = 1


def usage_record(usage: Usage, cost_reason: str | None = None) -> dict:
    accounting = account_usage(usage)
    names = ("prompt", "completion", "total", "reasoning", "cached", "tool_tokens")
    return {"version": ACCOUNTING_VERSION, "adapter": usage.adapter,
            "sources": {name: ("conservative" if name in usage.raw_conflicts else "api" if getattr(usage, name) is not None and usage.adapter != "legacy" else "provided" if getattr(usage, name) is not None else "unknown") for name in names},
            "counts": {name: getattr(usage, name) if type(getattr(usage, name)) is int
                       and 0 <= getattr(usage, name) < 2**63 else None for name in names},
            "raw": dict(usage.raw), "invalid_fields": list(dict.fromkeys([*usage.invalid_fields, *(name for name in names
                if getattr(usage, name) is not None and (type(getattr(usage, name)) is not int
                or not 0 <= getattr(usage, name) < 2**63))])),
            "raw_conflicts": dict(usage.raw_conflicts),
            "reasoning_in_completion": usage.reasoning_in_completion,
            "requires_reported_total": usage.requires_reported_total,
            "observed_minimum": usage.observed_minimum,
            "accounted_total": accounting.total, "total_source": accounting.total_source,
            "minimum": accounting.minimum, "unattributed_tokens": accounting.unattributed,
            "unattributed_source": "calculated" if accounting.unattributed is not None else "unknown",
            "output_tokens": accounting.output, "inconsistent": accounting.inconsistent,
            "cost_reason": cost_reason}


def usage_from_record(record: dict) -> Usage:
    return Usage(**record["counts"], adapter=record["adapter"], raw=record.get("raw", {}),
                 invalid_fields=tuple(record.get("invalid_fields", ())), raw_conflicts=record.get("raw_conflicts", {}),
                 requires_reported_total=record.get("requires_reported_total", False),
                 observed_minimum=record.get("observed_minimum"))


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
    accounted_tokens: int | None = None
    total_source: str = "unknown"
    tool_tokens: int | None = None
    unattributed_tokens: int | None = None
    cached_tokens: int | None = None
    inconsistent: bool = False
    adapter: str = "legacy"
    observed_minimum: int | None = None

    @classmethod
    def from_usage(cls, estimate: int | None, usage: Usage) -> UsageComparison:
        accounting = account_usage(usage)
        return cls(estimate, usage.prompt, usage.completion, usage.total, usage.reasoning,
                   accounting.total, accounting.total_source, usage.tool_tokens, accounting.unattributed,
                   usage.cached, accounting.inconsistent, usage.adapter,
                   accounting.minimum if usage.observed_minimum is not None else None)

    @property
    def status(self) -> Literal["complete", "partial", "missing"]:
        counts = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        if all(value is not None for value in counts):
            return "partial" if self.inconsistent or self.unattributed_tokens else "complete"
        if any(value is not None for value in (*counts, self.reasoning_tokens, self.cached_tokens,
                                               self.tool_tokens, self.observed_minimum)):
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
        summary = (f"статистика: {label} | вход: оценка {count(self.estimated_prompt_tokens)}, "
                f"факт {count(self.prompt_tokens)}, отклонение {diff} | "
                f"ответ {count(self.completion_tokens)} | рассуждения {count(self.reasoning_tokens)} | "
                f"всего {count(self.total_tokens)}")

        if self.adapter != "legacy":
            summary += (f" | Учтено {count(self.accounted_tokens)} ({self.total_source}), "
                        f"кеш {count(self.cached_tokens)}, инструменты {count(self.tool_tokens)}, "
                        f"без категории {count(self.unattributed_tokens)}")
            if self.accounted_tokens is None and self.observed_minimum is not None:
                summary += f" | нижняя граница {self.observed_minimum}"
            if self.inconsistent:
                summary += " | противоречивые счётчики"
        return summary
