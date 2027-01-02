"""Данные хранилища без привязки к ORM, SDK и формату файлов."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from ..pricing import Tariff
from ..providers.base import RateLimitEvent, Usage
from ..usage import UsageComparison, usage_from_record


class RequestStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


@dataclass(frozen=True)
class Project:
    id: UUID
    name: str
    root_path: str
    root_key: str
    created_at: datetime
    snapshot_enabled: bool = False


@dataclass(frozen=True)
class ProjectSource:
    """Публичный file_id привязан к конкретной версии, не к изменяемому имени."""

    file_id: UUID
    path: str
    sha256: str


@dataclass(frozen=True)
class SelectedFile:
    relative_path: str
    sha256: str | None = None
    # Для внешнего файла нужен явно разрешённый корень.
    root_path: str | None = None
    # Для фрагмента одного пути недостаточно: привязываем строки к версии.
    ranges: tuple[tuple[int, int], ...] = ()
    file_id: UUID | None = None


@dataclass(frozen=True)
class SessionInfo:
    id: UUID
    project_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    revision: int = 0
    import_hash: str | None = None


@dataclass(frozen=True)
class Message:
    id: UUID
    sequence_number: int
    role: Literal["user", "assistant"]
    content: str = field(repr=False)
    created_at: datetime
    request_id: UUID | None = None


@dataclass(frozen=True)
class SessionState:
    """Состояние открытого диалога, включая полную упорядоченную историю."""

    info: SessionInfo
    selected_files: tuple[SelectedFile, ...] = ()
    messages: tuple[Message, ...] = ()


@dataclass(frozen=True)
class ContextFragment:
    """Метаданные отправленного фрагмента. Для пустого файла координаты отсутствуют."""

    position: int
    relative_path: str
    sha256: str
    encoding: str
    start_line: int | None
    end_line: int | None
    start_column: int | None
    char_count: int
    estimated_tokens: int
    blob_id: UUID | None = None


@dataclass(frozen=True)
class SearchDecision:
    """Решение по одному кандидату; не содержит исходного текста."""

    chunk_id: UUID
    included: bool
    reason: str
    pinned: bool = False
    estimated_tokens: int = 0
    source_kind: str | None = None
    path: str | None = None
    file_version_id: UUID | None = None
    session_id: UUID | None = None
    message_id: UUID | None = None
    question_id: UUID | None = None
    sequence_number: int | None = None
    start_char: int | None = None
    end_char: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    start_column: int | None = None
    source_sha256: str | None = None
    text_sha256: str | None = None
    question_sha256: str | None = None
    answer_sha256: str | None = None
    split_version: str | None = None
    historical: bool = False
    created_at: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    reasons: tuple[str, ...] = ()
    order: int | None = None

    @property
    def explanation(self) -> str:
        return {
            "selected": "включён по рангу и бюджету",
            "pinned": "включён как закреплённый",
            "excluded": "исключён пользователем",
            "duplicate_manual": "уже покрыт ручным набором",
            "outside_manual": "выходит за выбранные вручную строки",
            "duplicate_history": "уже покрыт полной парой истории",
            "duplicate_text": "повтор текста другого материала",
            "budget": "не помещается в оставшийся бюджет",
            "unavailable": "источник изменился или недоступен",
            "pending_verification": "проверка доступа не завершена",
        }[self.reason]


@dataclass(frozen=True)
class SearchPlan:
    """Явный выбор каналов поиска и итоговые решения без текста."""

    status: str
    fts_available: bool | None
    all_sessions: bool
    include_files: bool
    include_history: bool
    limit: int
    decisions: tuple[SearchDecision, ...] = ()
    message: str | None = None
    version: str = "selection-2"

    @property
    def detailed_ids(self) -> frozenset[UUID]:
        return frozenset(d.chunk_id for d in self.decisions if d.source_kind is not None)

    def redact(self, ids, *, reason="unavailable") -> SearchPlan:
        """Сохраняет только уже известный UUID и безопасную причину."""
        ids = frozenset(ids)
        return replace(self, decisions=tuple(
            SearchDecision(d.chunk_id, False, reason, d.pinned) if d.chunk_id in ids else d
            for d in self.decisions))


@dataclass(frozen=True)
class PlanMetadata:
    builder_version: str
    instruction_sha256: str
    message_ids: tuple[UUID, ...]
    prompt_budget: int
    tokenizer: str
    tokenizer_safety: float
    tokens_by_section: dict[str, int]
    merge_user_messages: bool
    context: str = "default"
    preset: str | None = None
    usable_context: int | None = None
    max_output: int | None = None
    history_pairs_included: int = 0
    history_pairs_skipped: int = 0
    tariff: Tariff | None = None
    prompt_name: str | None = None
    search: SearchPlan | None = None
    history_summary: dict | None = None


@dataclass(frozen=True)
class PreparedRequest:
    """Для регистрации передаются только очищенные параметры и метаданные плана."""

    id: UUID
    project_id: UUID
    session_id: UUID
    revision: int
    profile_name: str
    provider: str
    model_name: str
    parameters: dict[str, object] = field(repr=False)
    plan_metadata: PlanMetadata
    fragments: tuple[ContextFragment, ...] = ()


@dataclass(frozen=True)
class RequestStats:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    elapsed_ms: int | None = None
    cost_usd_nano: int | None = None
    usage_details: dict | None = field(default=None, repr=False, compare=False)

    cached_tokens: int | None = field(default=None, repr=False, compare=False)

    def usage(self) -> Usage:
        if self.usage_details and self.usage_details.get("version") == 1:
            return usage_from_record(self.usage_details)
        return Usage(self.prompt_tokens, self.completion_tokens, self.total_tokens, self.reasoning_tokens,
                     cached=self.cached_tokens)


@dataclass(frozen=True)
class StoredAnswer:
    """Данные одного ответа для экспорта без загрузки всей истории."""

    profile_name: str
    model_name: str
    content: str = field(repr=False)
    finish_reason: str | None
    stats: RequestStats
    file_count: int
    estimated_prompt_tokens: int | None = None
    tariff: Tariff | None = None
    cached_tokens: int | None = None


@dataclass(frozen=True)
class RequestState:
    id: UUID
    session_id: UUID
    status: RequestStatus
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    stats: RequestStats = field(default_factory=RequestStats)
    rate_limits: tuple[RateLimitEvent, ...] = ()
    estimated_prompt_tokens: int | None = None
    tariff: Tariff | None = None
    cached_tokens: int | None = None

    @property
    def cost_usd_nano(self) -> int | None:
        return self.stats.cost_usd_nano

    @property
    def usage_comparison(self) -> UsageComparison:
        return UsageComparison.from_usage(self.estimated_prompt_tokens, self.stats.usage())
