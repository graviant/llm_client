"""Открытый список полей HTTP. Схемы не сериализуют сущности ядра целиком."""
from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath
from typing import Generic, Literal, TypeVar
from uuid import UUID

from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from llm_client.storage.entities import RequestStatus


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PageParams(NoParams):
    after: int = Field(default=0, ge=0, le=2**63 - 1)
    limit: int = Field(default=50, ge=1, le=100)


class MessageParams(PageParams):
    project_id: UUID


class StatusParams(NoParams):
    project_id: UUID
    session_id: UUID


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

    @field_validator("error_code")
    @classmethod
    def known_error(cls, value: str | None) -> str | None:
        if value in {None, "context_changed", "context_error", "blocked_response", "empty_response",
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
