"""Локальное управление проектами без смены выбранного диалога CLI."""
from __future__ import annotations

from pathlib import Path, PureWindowsPath
from threading import Lock
from uuid import UUID

from .catalog import InputError, NotFound, _title
from .code_index import CodeIndex
from .file_policy import FilePolicy
from . import search_index
from .web_support import check_scope

_registration = Lock()


def project_name(value: str) -> str:
    name = _title(value)
    if len(name) > 120 or PureWindowsPath(name).anchor or "/" in name or "\\" in name:
        raise InputError("Укажите название проекта без пути")
    return name


def folder_name(path: Path) -> str:
    name = PureWindowsPath(path).name or "Проект"
    FilePolicy().check_text(name, "название папки")
    return name


def details(client, project_id: UUID) -> dict:
    check_scope(client, project_id)
    with client.unit_of_work() as work:
        project = work.projects.get(project_id)
        if project is None:
            raise NotFound("Проект не найден")
        sessions, files, latest = work.projects.summary(project_id)
    return dict(id=project.id, name=project.name, created_at=project.created_at,
                folder=folder_name(Path(project.root_path)), file_count=files,
                session_count=sessions, indexed_at=latest)


def register(client, root: Path, name: str) -> dict:
    if client._execution is not None:
        raise InputError("Клиент привязан к диалогу")
    if FilePolicy().require(root, directory=True) != root or not root.is_dir():
        raise InputError("Выбранная папка недоступна")
    with _registration:
        with client.unit_of_work() as work:
            existing = work.projects.find_by_root(str(root))
        project = client.register_project(root, project_name(name))
    return dict(details(client, project.id), created=existing is None)


def rename(client, project_id: UUID, name: str) -> dict:
    check_scope(client, project_id)
    with client.unit_of_work() as work:
        if not work.projects.rename(project_id, project_name(name)):
            raise NotFound("Проект не найден")
        work.commit()
    return details(client, project_id)


def refresh(client, project_id: UUID, *, search: bool) -> dict:
    check_scope(client, project_id)
    if not client._use_database:
        raise InputError("Для индексации требуется явная база данных")
    search_ready = False
    if search:
        # Поисковый индекс самостоятельно обновляет и файловый. Историю не читаем.
        with search_index.SearchIndex(client._database, base_dir=client.base_dir) as index:
            index.refresh(project_id, use_active=False)
        search_ready, _ = search_index._fts((), set())
    else:
        with CodeIndex(client._database, base_dir=client.base_dir) as index:
            index.refresh(project_id)
    with client.unit_of_work() as work:
        _, files, latest = work.projects.summary(project_id)
    return dict(file_count=files, indexed_at=latest, search_ready=search_ready)
