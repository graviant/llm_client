"""Правила показа и подтверждения плана, без транспорта, SQL и состояния браузера.

Применять к новому намерению после проверки прав и поиска повтора UUID.
Результат не заменяет атомарный приём, проверку источников и допуск перед передачей.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID, uuid4

from .catalog import InputError, check_counter
from .operations import PreparedPlan


Mode = Literal["full", "simple", "adaptive"]


def _mode(value: Mode) -> Mode:
    if value not in ("full", "simple", "adaptive"):
        raise InputError("Неизвестный режим подтверждения")
    return value


@dataclass(frozen=True)
class ModePreference:
    """Предпочтение для конкретной конфигурации. Не подтверждение и не право доступа."""

    profile_fingerprint: str
    mode: Mode

    def __post_init__(self):
        if not isinstance(self.profile_fingerprint, str) or not self.profile_fingerprint.strip():
            raise InputError("Не задан отпечаток профиля")
        _mode(self.mode)


def confirmation_mode(prepared: PreparedPlan, *, current: Mode | None = None,
                      saved: ModePreference | None = None) -> Mode:
    """Текущий явный выбор приоритетнее сохранённого. Не сохраняет выбор автоматически."""
    if current is not None:
        return _mode(current)
    if saved is not None and saved.profile_fingerprint == prepared.plan.profile_fingerprint:
        return saved.mode
    return "simple" if prepared.external is False else "full"


@dataclass(frozen=True)
class PreviewTarget:
    """Область и значения из доверенного состояния ядра, не из формы клиента."""

    owner_id: UUID
    project_id: UUID
    session_id: UUID
    operation_id: UUID
    kind: Literal["request", "workflow", "review"]
    draft_id: UUID
    draft_revision: int
    session_revision: int
    plan_fingerprint: str
    upper_cost_usd_nano: int | None
    adaptive_fingerprint: str | None = None
    # Только для объяснения отличий. Допуск по-прежнему определяется полными
    # отпечатками, не списком надписей или данными браузера.
    comparison: tuple[tuple[str, str], ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self):
        if not all(isinstance(item, UUID) for item in (
                self.owner_id, self.project_id, self.session_id, self.operation_id, self.draft_id)):
            raise InputError("Для привязки просмотра требуются UUID")
        if (self.kind not in ("request", "workflow", "review")
                or not isinstance(self.plan_fingerprint, str) or not self.plan_fingerprint.strip()
                or self.adaptive_fingerprint is not None and not isinstance(self.adaptive_fingerprint, str)):
            raise InputError("Неизвестный вид операции или отсутствует отпечаток плана")
        check_counter(self.draft_revision, "draft_revision")
        check_counter(self.session_revision, "session_revision")
        if self.upper_cost_usd_nano is not None:
            check_counter(self.upper_cost_usd_nano, "upper_cost_usd_nano")

    @classmethod
    def request(cls, prepared: PreparedPlan, *, owner_id: UUID, operation_id: UUID,
                draft_id: UUID, draft_revision: int) -> PreviewTarget:
        return cls(owner_id, prepared.plan.project_id, prepared.plan.session_id, operation_id,
                   "request", draft_id, draft_revision, prepared.session_revision,
                   prepared.plan_fingerprint, prepared.upper_cost_usd_nano, prepared.adaptive_fingerprint)


def _utc(now: datetime) -> datetime:
    if now.utcoffset() is None:
        raise InputError("Укажите часовой пояс для срока просмотра")
    return now.astimezone(timezone.utc)


@dataclass(frozen=True)
class Preview:
    id: UUID
    target: PreviewTarget
    issued_at: datetime

    @classmethod
    def issue(cls, target: PreviewTarget, *, now: datetime) -> Preview:
        return cls(uuid4(), target, _utc(now))

    @property
    def expires_at(self) -> datetime:
        return self.issued_at + timedelta(minutes=15)


@dataclass(frozen=True)
class Decision:
    action: Literal["deny", "preview", "confirm", "satisfied"]
    reason: str


def confirmation_decision(
    target: PreviewTarget, *, now: datetime, mode: Mode,
    preview: Preview | None = None, confirmed_preview_id: UUID | None = None,
    review_required: bool = False, previous_confirmation: PreviewTarget | None = None,
    history_continues: bool = False, threshold_nano: int | None = None,
    remaining_nano: int | None | Literal["unlimited"] = "unlimited",
) -> Decision:
    """Сравнивать только последнюю привязку сервера и подтверждённую им область.

    review_required сохраняет конфликт даже после удаления устаревшего просмотра.
    При установленном лимите None означает недоказуемый остаток, не бесконечность.
    """
    _mode(mode)
    if type(history_continues) is not bool or type(review_required) is not bool:
        raise InputError("Признаки подтверждения должны быть логическими")
    now = _utc(now)
    upper = target.upper_cost_usd_nano
    if threshold_nano is not None:
        check_counter(threshold_nano, "threshold_nano")
    if remaining_nano is None:
        return Decision("deny", "budget_unknown")
    if remaining_nano != "unlimited":
        check_counter(remaining_nano, "remaining_nano")
        if upper is None or upper > remaining_nano:
            return Decision("deny", "cost_limit")

    if preview is not None:
        if preview.target != target:
            return Decision("preview", "plan_changed")
        if not preview.issued_at <= now < preview.expires_at:
            return Decision("preview", "preview_expired")
        if confirmed_preview_id == preview.id:
            return Decision("satisfied", "confirmed")
    if confirmed_preview_id is not None:
        return Decision("preview", "preview_changed")

    required = "confirm" if preview is not None else "preview"
    if review_required or target.kind != "request" or mode == "full":
        return Decision(required, "confirmation_required")
    if mode == "adaptive":
        old = previous_confirmation
        if (not history_continues or not target.adaptive_fingerprint or old is None
                or old.kind != target.kind or old.owner_id != target.owner_id
                or old.project_id != target.project_id or old.session_id != target.session_id
                or old.session_revision > target.session_revision
                or old.adaptive_fingerprint != target.adaptive_fingerprint):
            return Decision(required, "scope_changed")
        if threshold_nano is not None:
            if upper is None:
                return Decision(required, "upper_cost_unknown")
            if upper > threshold_nano:
                return Decision(required, "threshold_exceeded")
    return Decision("satisfied", "no_confirmation_required")
