"""Статистика по сохранённым запросам без зависимости от ORM."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from .pricing import format_cost


GROUPS = {"project": "Проект", "session": "Диалог", "provider": "Поставщик",
          "model": "Модель", "profile": "Профиль"}


@dataclass(frozen=True)
class StatsFilter:
    project_id: UUID | None = None
    session_id: UUID | None = None
    provider: str | None = None
    model: str | None = None
    profile: str | None = None
    group_by: str | None = None
    since: datetime | None = None
    until: datetime | None = None

    def __post_init__(self):
        for instant in (self.since, self.until):
            if instant is not None and (not isinstance(instant, datetime) or instant.utcoffset() is None):
                raise ValueError("Для периода требуется дата с часовым поясом")
        if self.since is not None and self.until is not None and self.since >= self.until:
            raise ValueError("Начало периода должно предшествовать концу")
        if self.group_by is not None and self.group_by not in GROUPS:
            raise ValueError("Для group_by выберите " + ", ".join(GROUPS))
        for name in ("provider", "model", "profile"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Фильтр {name} должен быть непустой строкой")


@dataclass(frozen=True)
class OtherUsage:
    """Отдельные показания по неуспешным запросам с отметкой передачи."""

    requests: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    elapsed_ms: int | None = None
    cost_usd_nano: int | None = None
    prompt_known: int = 0
    completion_known: int = 0
    total_known: int = 0
    elapsed_known: int = 0
    cost_known: int = 0


@dataclass(frozen=True)
class StatsRow:
    """Суммы относятся к завершённым запросам. None означает отсутствие значений."""

    key: str | None = None
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    interrupted: int = 0
    pending: int = 0
    running: int = 0
    complete: int = 0
    partial: int = 0
    missing: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    prompt_known: int = 0
    completion_known: int = 0
    reasoning_known: int = 0
    total_known: int = 0
    cost_usd_nano: int | None = None
    cost_known: int = 0
    accounted_tokens: int | None = None
    accounted_known: int = 0
    tool_tokens: int | None = None
    tool_known: int = 0
    unattributed_tokens: int | None = None
    unattributed_known: int = 0
    elapsed_ms: int | None = None
    elapsed_known: int = 0
    finish_reasons: dict[str, int] = field(default_factory=dict, hash=False)
    other_usage: OtherUsage = field(default_factory=OtherUsage)

    @property
    def requests(self) -> int:
        return self.completed + self.failed + self.cancelled + self.interrupted + self.pending + self.running

    @property
    def missing_percent(self) -> float | None:
        return 100 * self.missing / self.completed if self.completed else None

    @property
    def cost_unknown(self) -> int:
        return self.completed - self.cost_known

    @property
    def cost_coverage_percent(self) -> float | None:
        return 100 * self.cost_known / self.completed if self.completed else None


@dataclass(frozen=True)
class StatsReport:
    group_by: str | None
    total: StatsRow
    groups: tuple[StatsRow, ...] = ()


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}%"


def _summary(title: str, row: StatsRow) -> str:
    def tokens(value: int | None, known: int) -> str:
        if value is None:
            return "—"
        return str(value) if known == row.completed else f"{value} ({known}/{row.completed})"

    return (
        f"{title}  ·  запросов {row.requests}, завершено {row.completed}\n"
        f"  Статистика: полная {row.complete}, частичная {row.partial}, "
        f"отсутствует {row.missing} ({_percent(row.missing_percent)})\n"
        f"  Токены: вход {tokens(row.prompt_tokens, row.prompt_known)}, "
        f"ответ {tokens(row.completion_tokens, row.completion_known)}, "
        f"рассуждения {tokens(row.reasoning_tokens, row.reasoning_known)}, "
        f"всего по API {tokens(row.total_tokens, row.total_known)}\n"
        f"  Учтено {tokens(row.accounted_tokens, row.accounted_known)}, "
        f"инструменты {tokens(row.tool_tokens, row.tool_known)}, "
        f"без категории {tokens(row.unattributed_tokens, row.unattributed_known)}\n"
        f"  Известная стоимость: {format_cost(row.cost_usd_nano)} | "
        f"с расчётом {row.cost_known} ({_percent(row.cost_coverage_percent)}), без расчёта {row.cost_unknown}\n"
        f"  Ошибки {row.failed}, отменено {row.cancelled}, прервано {row.interrupted}, "
        f"в очереди {row.pending}, выполняется {row.running}"
    )


def format_report(report: StatsReport) -> str:
    parts = [_summary("Итого", report.total)]
    if not report.total.requests:
        parts.append("Запросов по выбранным условиям нет.")
    if report.group_by:
        label = GROUPS[report.group_by]
        for row in report.groups:
            parts.append(_summary(f"{label}: {row.key or 'неизвестен'}", row))
    parts.append("Доли, токены и стоимость приведены для завершённых запросов. "
                 "В скобках после токенов указано, для скольких запросов известен счётчик.")
    other = report.total.other_usage
    if other.requests:
        tokens = "нет данных" if other.total_tokens is None else str(other.total_tokens)
        parts.append(f"Отдельно, без успешного завершения, с отметкой передачи: {other.requests}. "
                     f"Известные токены: {tokens} ({other.total_known}/{other.requests}), "
                     f"стоимость: {format_cost(other.cost_usd_nano)} ({other.cost_known}/{other.requests}).")
    return "\n\n".join(parts)
