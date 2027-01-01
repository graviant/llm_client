"""Контракты одной короткой транзакции. Все даты передаются в UTC."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from types import TracebackType
from typing import Protocol
from uuid import UUID

from ..reports import StatsFilter, StatsReport
from .entities import (
    ContextFragment, Message, PreparedRequest, Project, ProjectSource, RequestState,
    RequestStatus, SearchPlan, SelectedFile, SessionInfo, SessionState, StoredAnswer,
)


class ProjectRepository(Protocol):
    def get(self, project_id: UUID) -> Project | None: ...

    def find_by_root(self, root_key: str) -> Project | None: ...

    def list_projects(self) -> list[Project]: ...

    def current_sources(self, project_id: UUID, *, file_id: UUID | None = None,
                        after_path: str = "", limit: int = 100) -> list[ProjectSource]: ...

    def save(self, project: Project) -> None: ...

    def set_snapshots(self, project_id: UUID, enabled: bool) -> bool: ...


class SessionRepository(Protocol):
    def get_info(self, session_id: UUID) -> SessionInfo | None: ...

    def list_sessions(self, project_id: UUID, *, after: int = 0,
                      limit: int | None = None) -> list[SessionInfo]: ...

    def list_messages(self, project_id: UUID, session_id: UUID, *,
                      after: int, limit: int) -> list[Message]: ...

    def rename(self, project_id: UUID, session_id: UUID, title: str, *,
               expected_revision: int, expected_title: str, now: datetime) -> SessionInfo | None: ...

    def get(self, project_id: UUID, session_id: UUID) -> SessionState | None: ...

    def find_import(self, project_id: UUID, import_hash: str) -> SessionInfo | None: ...

    def check_import_schema(self) -> None: ...

    def related_import(self, info: SessionInfo, source_key: str, created: str) -> bool: ...

    def import_once(self, session: SessionState, metadata: dict) -> SessionInfo: ...

    def create(self, session: SessionState) -> None: ...

    def append_turn(self, session_id: UUID, expected_revision: int,
                    question: Message, answer: Message,
                    selected_files: tuple[SelectedFile, ...] | None) -> None:
        """Добавить пару и повысить ревизию. None сохраняет набор при --no-files."""
        ...


class RequestRepository(Protocol):
    def stats(self, filters: StatsFilter) -> StatsReport: ...

    def get(self, request_id: UUID) -> RequestState | None: ...

    def get_answer(self, request_id: UUID) -> StoredAnswer | None: ...

    def reserve(self, request: PreparedRequest, created_at: datetime) -> tuple[RequestState, bool]:
        """Проверить ревизию и занятость. При повторе UUID вернуть запись и False."""
        ...

    def update_search(self, request_id: UUID, session_id: UUID, expected: RequestStatus,
                      search_plan: SearchPlan) -> bool:
        """Обновить поисковые решения текущей попытки при совпадении статуса."""
        ...
    def transition(self, expected: RequestStatus, state: RequestState, *,
                   search_plan: SearchPlan | None = None, history_summary: dict | None = None) -> bool:
        """Изменить статус только при совпадении текущего с expected."""
        ...


class ContextRepository(Protocol):
    def add(self, request_id: UUID, fragments: tuple[ContextFragment, ...]) -> None:
        """Проверить проект и хеш каждого связанного снимка."""
        ...

    def list_fragments(self, request_id: UUID) -> list[ContextFragment]: ...

    def verified_fragments(self, request_id: UUID, *, revision: int) -> list[ContextFragment] | None:
        """None означает, что полнота исторического набора не подтверждена."""
        ...

    def get_or_create_blob(self, project_id: UUID, sha256: str, content: bytes) -> UUID: ...

    def read_blob(self, project_id: UUID, blob_id: UUID) -> bytes | None: ...


class Repositories(Protocol):
    @property
    def projects(self) -> ProjectRepository: ...

    @property
    def sessions(self) -> SessionRepository: ...

    @property
    def requests(self) -> RequestRepository: ...

    @property
    def contexts(self) -> ContextRepository: ...


class Transaction(Repositories, Protocol):
    """Адаптер открытой транзакции. Все репозитории используют один ресурс."""

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


class UnitOfWork(Repositories, Protocol):
    """Один блок with. Только явный commit сохраняет изменения."""

    def __enter__(self) -> UnitOfWork: ...

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


UnitOfWorkFactory = Callable[[], UnitOfWork]
