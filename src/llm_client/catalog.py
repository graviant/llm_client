"""Выбор и создание проектов и диалогов без вызова модели."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from .execution import StoredSession
from .file_policy import FilePolicy
from .storage import UnitOfWorkFactory
from .storage.entities import Project, SessionInfo, SessionState


class InputError(ValueError):
    """Ошибки входных данных, для которых CLI показывает справку."""


def parse_id(value: UUID | str, label: str) -> UUID:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            pass
    raise InputError(f"{label} должен быть UUID")


def _title(text: str) -> str:
    text = text.strip()
    if not text or not text.isprintable():
        raise InputError("Название должно содержать печатный текст")
    FilePolicy().check_text(text, "название")
    return text


def empty_session(project_id: UUID, title: str = "Новый диалог") -> SessionState:
    now = datetime.now(timezone.utc)
    return SessionState(SessionInfo(uuid4(), project_id, _title(title), now, now))


class Catalog:
    def __init__(self, factory: UnitOfWorkFactory):
        self.factory = factory

    def register_project(self, root: Path, name: str | None) -> Project:
        path = FilePolicy().require(root, directory=True)
        if not path.is_dir():
            raise InputError(f"Папка не найдена: {path}")
        with self.factory() as work:
            existing = work.projects.find_by_root(str(path))
            if existing is not None:
                return existing
            title = _title(name if name is not None else path.name or str(path))
            project = Project(uuid4(), title, str(path), str(path), datetime.now(timezone.utc))
            work.projects.save(project)
            saved = work.projects.get(project.id)
            work.commit()
            return saved

    def list_projects(self) -> list[Project]:
        with self.factory() as work:
            return work.projects.list_projects()

    def create_session(self, project_id: UUID, title: str) -> SessionInfo:
        state = empty_session(project_id, title)
        with self.factory() as work:
            if work.projects.get(project_id) is None:
                raise InputError("Проект не найден")
            work.sessions.create(state)
            work.commit()
        return state.info

    def list_sessions(self, project_id: UUID) -> list[SessionInfo]:
        with self.factory() as work:
            if work.projects.get(project_id) is None:
                raise InputError("Проект не найден")
            return work.sessions.list_sessions(project_id)

    def resolve(self, project_id: UUID | None, session_id: UUID | None) -> StoredSession:
        if session_id is not None:
            with self.factory() as work:
                info = work.sessions.get_info(session_id)
            if info is None or (project_id is not None and info.project_id != project_id):
                raise InputError("Диалог не найден в выбранном проекте")
            return StoredSession(info.project_id, info.id)
        if project_id is None:
            raise InputError("Укажите --project-id или --session-id")
        sessions = self.list_sessions(project_id)
        if not sessions:
            raise InputError("В проекте нет диалогов. Используйте --new-session")
        if len(sessions) != 1:
            raise InputError("В проекте несколько диалогов. Укажите --session-id")
        return StoredSession(project_id, sessions[0].id)


def selection_path(base: Path, database: Path) -> Path:
    key = hashlib.sha256(str(database).casefold().encode()).hexdigest()
    return base / "data" / f"session_active_{key}.json"


def open_database(path: Path):
    """Подключиться к готовой БД. Опечатка в пути не должна создавать пустой файл."""
    from sqlalchemy.exc import SQLAlchemyError
    from .storage.database import (SUPPORTED_REVISIONS, SEMANTIC_REVISIONS,
                                   create_session_factory, create_sqlite_engine)
    from .storage.sqlalchemy_uow import create_uow_factory

    if not path.is_file():
        raise InputError(f"Файл БД не найден: {path}. Проверьте путь и выполните миграции Alembic")
    engine = create_sqlite_engine(path)
    try:
        with engine.connect() as conn:
            revision = conn.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one()
        if revision not in (SUPPORTED_REVISIONS | SEMANTIC_REVISIONS):
            raise InputError("Версия схемы не поддерживается. Проверьте миграции Alembic")
        return create_uow_factory(create_session_factory(engine)), engine.dispose
    except SQLAlchemyError:
        engine.dispose()
        raise InputError("Не удалось открыть схему SQLite. Проверьте файл и миграции Alembic") from None
    except BaseException:
        engine.dispose()
        raise


def save_selection(path: Path, binding: StoredSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4()}.tmp")
    try:
        tmp.write_text(json.dumps({"project_id": str(binding.project_id),
                                   "session_id": str(binding.session_id)}), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_selection(path: Path) -> StoredSession:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return StoredSession(parse_id(data["project_id"], "project_id"),
                             parse_id(data["session_id"], "session_id"))
    except FileNotFoundError:
        raise InputError("Нет активного диалога. Укажите --session-id или выполните llmc sessions use") from None
    except (ValueError, KeyError, TypeError):
        raise InputError("Повреждён выбор диалога. Выполните llmc sessions use") from None
