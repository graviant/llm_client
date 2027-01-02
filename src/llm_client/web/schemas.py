"""Открытый список полей HTTP. Схемы не сериализуют сущности ядра целиком."""
from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Generic, Literal, TypeVar
from uuid import UUID

from fastapi.responses import JSONResponse
from pydantic import (
    AliasChoices, AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt,
    field_validator, model_validator,
)

from llm_client.storage.entities import RequestStatus


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PageParams(NoParams):
    after: int = Field(default=0, ge=0, le=2**63 - 1)
    limit: int = Field(default=50, ge=1, le=100)


class FilePageParams(PageParams):
    after_id: UUID | None = None


class MessageParams(PageParams):
    project_id: UUID


class StatusParams(NoParams):
    project_id: UUID
    session_id: UUID


class ProjectParams(NoParams):
    project_id: UUID


class NameInput(NoParams):
    title: str = Field(min_length=1, max_length=512)


class RenameInput(NameInput, ProjectParams):
    expected_revision: StrictInt = Field(ge=0, le=2**63 - 1)
    expected_title: str


class PreferenceParams(ProjectParams):
    model: str = Field(min_length=1, max_length=256)


class PreferenceInput(PreferenceParams):
    profile_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    mode: Literal["full", "simple", "adaptive"]
    threshold_nano: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    show_recipient: StrictBool = True
    show_estimate: StrictBool = True
    warn_new_files: StrictBool = True


class StatsParams(ProjectParams):
    session_id: UUID | None = None
    model: str | None = None
    profile: str | None = None
    provider: str | None = None
    group_by: Literal["project", "session", "model", "profile", "provider"] | None = None
    since: AwareDatetime | None = Field(default=None, validation_alias=AliasChoices("from", "since"))
    until: AwareDatetime | None = Field(default=None, validation_alias=AliasChoices("to", "until"))


class QueryInput(ProjectParams):
    session_id: UUID | None = None
    query: str = Field(min_length=1, max_length=500_000)
    all_sessions: StrictBool = False
    include_files: StrictBool = True
    include_history: StrictBool = True


class SearchInput(QueryInput):
    limit: StrictInt = Field(default=20, ge=1, le=1000)
    semantic_id: UUID | None = None
    embedding_profile: str | None = None
    search_mode: Literal["lexical", "semantic", "hybrid"] | None = None
    search_rerank: StrictBool | None = None


class SemanticInput(QueryInput):
    embedding_profile: str = Field(min_length=1, max_length=256)
    search_mode: Literal["semantic", "hybrid"] = "hybrid"
    search_rerank: StrictBool = False
    confirmed: StrictBool = False


Counter = Annotated[StrictInt, Field(ge=0, le=2**63 - 1)]
Label = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\\/:]+$")]
Kind = Literal["request", "workflow", "review"]


class DraftScope(StatusParams):
    kind: Kind = "request"


class DraftVersion(DraftScope):
    draft_revision: Counter


class CancelPreparation(DraftVersion):
    operation_id: UUID = Field(validation_alias=AliasChoices("operation_id", "request_id", "run_id", "review_id"))


class TaskInput(NoParams):
    task: str = Field(default="", max_length=1_000_000)
    model: Label | None = None
    file_ids: list[UUID] = Field(default_factory=list, max_length=1000)
    context: Label = "default"
    preset: Label | None = None


class FileRange(NoParams):
    file_id: UUID
    start_line: StrictInt = Field(ge=1, le=2**31 - 1)
    end_line: StrictInt = Field(ge=1, le=2**31 - 1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def ordered(self):
        if self.end_line < self.start_line:
            raise ValueError("Начало фрагмента позже конца")
        return self


class FileEstimate(ProjectParams):
    model: Label
    file_ids: list[UUID] = Field(default_factory=list, max_length=1000)
    file_ranges: list[FileRange] = Field(default_factory=list, max_length=1000)


class RequestInput(TaskInput):
    profile_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    file_ranges: list[FileRange] = Field(default_factory=list, max_length=1000)
    no_files: StrictBool = False
    prompt: Label | None = None
    include_history: StrictBool = True
    history_summary: StrictBool = False
    history_summary_level: Literal["light", "medium", "strong"] | None = None
    search: StrictBool = False
    search_all_sessions: StrictBool = False
    search_limit: StrictInt = Field(default=20, ge=1, le=1000)
    search_pin: list[UUID] = Field(default_factory=list, max_length=1000)
    search_exclude: list[UUID] = Field(default_factory=list, max_length=1000)
    semantic_id: UUID | None = None
    stream: StrictBool = False
    embedding_profile: Label | None = None
    search_mode: Literal["lexical", "semantic", "hybrid"] | None = None
    search_rerank: StrictBool | None = None
    temperature: StrictFloat | None = Field(default=None, allow_inf_nan=False)
    max_output: StrictInt | None = Field(default=None, gt=0, le=2**63 - 1)

    @model_validator(mode="after")
    def prepared_vector(self):
        if self.file_ranges and (self.no_files or set(self.file_ids).intersection(
                part.file_id for part in self.file_ranges)):
            raise ValueError("Фрагменты нельзя совмещать с целым файлом или режимом без файлов")
        if not self.semantic_id and (self.embedding_profile or self.search_mode not in (None, "lexical")
                                     or self.search_rerank):
            raise ValueError("Сначала подготовьте вектор запроса")
        if self.semantic_id and (not self.search or self.search_mode == "lexical"):
            raise ValueError("Недопустимые параметры векторного поиска")
        return self


class Limits(NoParams):
    max_requests: Counter | None = 128
    max_tokens: Counter | None = None
    max_seconds: Counter | None = 3600
    max_cost_usd_nano: Counter | None = None


class ChainInput(TaskInput):
    role_profiles: dict[Label, Label] = Field(default_factory=dict)
    step_profiles: dict[Label, Label] = Field(default_factory=dict)
    allow_external_profiles: list[Label] = Field(default_factory=list)
    limits: Limits = Field(default_factory=Limits)


class WorkflowInput(ChainInput):
    spec: Label | None = None


class ReviewInput(ChainInput):
    candidate: str = Field(default="", max_length=1_000_000)
    criteria: list[str] = Field(default_factory=list, max_length=100)
    max_corrections: Counter = 1


class DraftInput(StatusParams):
    payload: dict = Field(default_factory=dict)
    mode: Literal["simple", "full", "adaptive"] | None = None
    threshold_nano: Counter | None = None
    limit_nano: Counter | None = None

    def settings(self):
        return {"mode": self.mode, "threshold_nano": self.threshold_nano, "limit_nano": self.limit_nano}

    def checked(self, kind: Kind, *, launch=False):
        schema = {"request": RequestInput, "workflow": WorkflowInput, "review": ReviewInput}[kind]
        payload = schema.model_validate(self.payload)
        if launch and (not payload.task.strip() or isinstance(payload, WorkflowInput) and not payload.spec
                       or isinstance(payload, ReviewInput) and (not payload.candidate.strip() or not payload.criteria)):
            raise ValueError("Не заданы обязательные поля запуска")
        return payload


class NewDraft(DraftInput):
    kind: Kind = "request"


class EditDraft(NewDraft):
    draft_revision: Counter


class PreviewInput(DraftInput):
    operation_id: UUID = Field(validation_alias=AliasChoices("operation_id", "request_id", "run_id", "review_id"))
    draft_id: UUID
    draft_revision: Counter


class SubmitInput(PreviewInput):
    session_revision: Counter
    preview_id: UUID | None = None
    confirmed: StrictBool = False
    retry_of: UUID | None = None
    unknown_attempt_id: UUID | None = None


class ResumeInput(StatusParams):
    command_id: UUID
    revision: Counter = Field(validation_alias=AliasChoices("revision", "review_revision"))
    candidate_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    retry_unknown: StrictBool = False
    attempt_id: UUID | None = Field(default=None, validation_alias=AliasChoices("attempt_id", "unknown_attempt_id"))

    @model_validator(mode="after")
    def explicit_retry(self):
        if self.retry_unknown != (self.attempt_id is not None):
            raise ValueError("Для повтора требуются явное разрешение и UUID попытки")
        return self


class EventParams(StatusParams):
    cursor: str | None = None


class SymbolParams(PageParams):
    file_id: UUID


class SourceParams(NoParams):
    file_id: UUID
    start_line: int = Field(default=1, ge=1, le=2**63 - 1)
    end_line: int | None = Field(default=None, ge=1, le=2**63 - 1)


class View(BaseModel):
    model_config = ConfigDict(from_attributes=True)


Item = TypeVar("Item")


class Page(View, Generic[Item]):
    items: list[Item]
    next_after: int | None


class ProjectView(View):
    id: UUID
    name: str
    created_at: AwareDatetime

    @field_validator("name")
    @classmethod
    def hide_root(cls, value: str) -> str:
        # В старом каталоге корень диска сам мог служить названием.
        if PureWindowsPath(value).anchor or PurePosixPath(value).anchor:
            return "Проект"
        return value


class Projects(View):
    items: list[ProjectView]


class SessionView(View):
    id: UUID
    project_id: UUID
    title: str
    created_at: AwareDatetime
    updated_at: AwareDatetime
    revision: int


class MessageView(View):
    id: UUID
    sequence_number: int
    role: Literal["user", "assistant"]
    content: str
    created_at: AwareDatetime
    request_id: UUID | None


class FileView(View):
    file_id: UUID
    path: str
    sha256: str

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PureWindowsPath(value)
        if path.anchor or ".." in path.parts:
            raise ValueError("Ожидается относительный путь проекта")
        return value


class SourceView(FileView):
    start_line: int
    end_line: int
    text: str


class SymbolView(View):
    name: str
    kind: str
    signature: str
    decorators: tuple[str, ...]
    start_line: int
    end_line: int


class SearchHitView(View):
    id: UUID
    source_kind: str
    path: str | None
    file_version_id: UUID | None
    start_line: int | None
    end_line: int | None
    text: str
    session_id: UUID | None
    message_id: UUID | None
    sequence_number: int | None
    role: str | None
    reasons: tuple[str, ...]
    estimated_tokens: int
    historical: bool
    warning: str | None
    is_current: bool


class SearchView(View):
    items: list[SearchHitView]
    fts_available: bool
    status: str


class StatsView(View):
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    elapsed_ms: int | None
    cost_usd_nano: int | None


class RequestView(View):
    id: UUID
    session_id: UUID
    status: RequestStatus
    created_at: AwareDatetime
    started_at: AwareDatetime | None
    finished_at: AwareDatetime | None
    error_code: str | None
    stats: StatsView
    finish_reason: str | None = None

    @field_validator("finish_reason")
    @classmethod
    def known_finish(cls, value: str | None) -> str | None:
        return value if value in (None, "stop", "length", "tool_calls", "function_call",
                                  "content_filter") else "unknown"

    @field_validator("error_code")
    @classmethod
    def known_error(cls, value: str | None) -> str | None:
        if value in {None, "context_changed", "context_error", "blocked_response", "empty_response",
                     "outcome_unknown", "before_send", "queue_timeout", "execution_timeout",
                     "completion_error", "provider_error", "http_429_request_rate", "http_429_token_rate",
                     "http_429_overloaded", "http_429_unknown"}:
            return value
        return "request_failed"


class Snapshot(View):
    state: RequestView
    answer: str | None


_ERRORS = {
    403: ("forbidden", "Доступ запрещён.", "check_access"),
    404: ("not_found", "Объект не найден.", "reload"),
    405: ("method_not_allowed", "Метод не поддерживается.", "check_request"),
    409: ("revision_conflict", "Диалог изменён.", "reload"),
    422: ("invalid_input", "Проверьте параметры запроса.", "check_request"),
    500: ("internal_error", "Не удалось выполнить запрос.", "retry"),
    503: ("database_required", "База данных не выбрана.", "select_database"),
}


def error_response(status: int) -> JSONResponse:
    """Ни входные данные, ни диагностические подробности не попадают в ошибку."""
    if status not in _ERRORS:
        status = 500
    code, message, action = _ERRORS[status]
    return JSONResponse({"code": code, "message": message, "next_action": action}, status_code=status)


_COMMAND_ERRORS = {
    "profile_changed": ("Профиль изменился. Сохраните текст и заново выберите проект и получателя.", "reload_profile"),
    "migration_required": ("Для отправки требуется обновление схемы SQLite.", "check_database"),
    "draft_changed": ("Версия черновика изменилась или закрыта.", "reload_draft"),
    "preparation_cancelled": ("Подготовка отменена. Для нового запуска создайте новый черновик.", "new_draft"),
    "confirmation_required": ("Проверьте и подтвердите план отправки.", "preview"),
    "preview_expired": ("Срок действия просмотра истёк. Запросите новый план.", "preview"),
    "plan_changed": ("Изменились условия отправки. Проверьте новый план.", "preview"),
    "inputs_changed": ("Материалы изменились. Проверьте новый план.", "preview"),
    "uuid_conflict": ("Этот UUID уже связан с другим намерением.", "check_status"),
    "session_busy": ("В диалоге ещё выполняется операция.", "check_status"),
    "queue_full": ("Нет свободных мест в очереди. Повторите позже.", "retry"),
    "budget_unknown": ("Не удалось установить остаток бюджета.", "check_budget"),
    "cost_limit": ("Верхняя граница стоимости неизвестна или выходит за лимит.", "check_budget"),
    "external_not_allowed": ("Не разрешена передача внешнему профилю.", "check_access"),
    "outcome_unknown": ("Результат передачи неизвестен. Новая попытка может быть оплачена повторно.",
                        "check_attempt"),
    "unknown_attempt_confirmation_required": ("Требуется отдельное согласие на повторную оплату.",
                                              "check_attempt"),
    "resume_not_allowed": ("Эту операцию нельзя продолжить.", "check_status"),
    "retry_not_allowed": ("Для этого запроса повтор недоступен.", "check_status"),
    "semantic_expired": ("Подготовленный вектор недоступен или изменились условия поиска.", "prepare_semantic"),
    "candidate_changed": ("Версия кандидата изменилась.", "check_status"),
    "registration_conflict": ("Не удалось закрепить версию. Сверьте состояние.", "check_status"),
    "service_session": ("Служебный диалог принадлежит цепочке.", "select_session"),
}


def command_error(status: int, code: str) -> JSONResponse:
    if status == 404 or code not in _COMMAND_ERRORS:
        return error_response(status)
    message, action = _COMMAND_ERRORS[code]
    headers = {"Retry-After": "1"} if status == 503 else {}
    return JSONResponse({"code": code, "message": message, "next_action": action},
                        status_code=status, headers=headers)
