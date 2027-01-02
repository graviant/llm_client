"""Выбор и создание проектов и диалогов без вызова модели."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from .execution import StoredSession
from .file_policy import FilePolicy
from .project_loader import Source, TEXT_EXTS, _LINE
from .settings.profiles import IndexKeyPolicy
from .storage import UnitOfWork, UnitOfWorkFactory
from .storage.entities import Message, Project, ProjectSource, SessionInfo, SessionState

if TYPE_CHECKING:
    from .code_index import Symbol


class InputError(ValueError):
    """Ошибки входных данных, для которых CLI показывает справку."""


class NotFound(InputError):
    """Объект отсутствует или не принадлежит указанной области."""


def check_counter(value: int, label: str) -> None:
    if type(value) is not int or not 0 <= value < 2**63:
        raise InputError(f"{label} должен быть неотрицательным целым числом SQLite")


def check_page(after: int, limit: int) -> None:
    check_counter(after, "after")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise InputError("limit должен быть целым числом от 1 до 100")


def require_session(work: UnitOfWork, binding: StoredSession) -> SessionInfo:
    info = work.sessions.get_info(binding.session_id)
    if info is None or info.project_id != binding.project_id:
        raise NotFound("Диалог не найден в выбранном проекте")
    return info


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
    if not isinstance(text, str):
        raise InputError("Название должно быть строкой")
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
                raise NotFound("Проект не найден")
            work.sessions.create(state)
            work.commit()
        return state.info

    def list_sessions(self, project_id: UUID, *, after: int = 0,
                      limit: int | None = None) -> list[SessionInfo]:
        check_page(after, 100 if limit is None else limit)
        with self.factory() as work:
            if work.projects.get(project_id) is None:
                raise NotFound("Проект не найден")
            if not after and limit is None:
                return work.sessions.list_sessions(project_id)
            return work.sessions.list_sessions(project_id, after=after, limit=limit)

    def list_messages(self, binding: StoredSession, *, after: int, limit: int) -> list[Message]:
        check_page(after, limit)
        with self.factory() as work:
            require_session(work, binding)
            return work.sessions.list_messages(binding.project_id, binding.session_id,
                                               after=after, limit=limit)

    def rename_session(self, binding: StoredSession, title: str, *,
                       expected_revision: int, expected_title: str) -> SessionInfo:
        check_counter(expected_revision, "expected_revision")
        if not isinstance(expected_title, str):
            raise InputError("Ожидаемое название должно быть строкой")
        title = _title(title)
        with self.factory() as work:
            info = work.sessions.rename(binding.project_id, binding.session_id, title,
                                        expected_revision=expected_revision, expected_title=expected_title,
                                        now=datetime.now(timezone.utc))
            if info is None:
                raise NotFound("Диалог не найден в выбранном проекте")
            work.commit()
            return info

    def resolve(self, project_id: UUID | None, session_id: UUID | None) -> StoredSession:
        if session_id is not None:
            with self.factory() as work:
                info = work.sessions.get_info(session_id)
            if info is None or (project_id is not None and info.project_id != project_id):
                raise NotFound("Диалог не найден в выбранном проекте")
            return StoredSession(info.project_id, info.id)
        if project_id is None:
            raise InputError("Укажите --project-id или --session-id")
        sessions = self.list_sessions(project_id)
        if not sessions:
            raise InputError("В проекте нет диалогов. Используйте --new-session")
        if len(sessions) != 1:
            raise InputError("В проекте несколько диалогов. Укажите --session-id")
        return StoredSession(project_id, sessions[0].id)


@dataclass(frozen=True)
class SourceExcerpt(ProjectSource):
    start_line: int
    end_line: int
    text: str = field(repr=False)


class ProjectFiles:
    """Чтение текущего индекса без перестройки, подстановки путей и выдачи старых байтов."""

    def __init__(self, factory: UnitOfWorkFactory, project_id: UUID, base_dir: Path):
        self.factory = factory
        self.project_id = project_id
        with factory() as work:
            project = work.projects.get(project_id)
        if project is None:
            raise NotFound("Проект не найден")
        self.root = Path(project.root_path)
        self.guard = IndexKeyPolicy(base_dir)
        self.names, self.stamp = self.guard.snapshot()

    def _read(self, item: ProjectSource) -> Source | None:
        from .code_index import CodeIndex

        relative = Path(item.path)
        if (not self.root.is_absolute() or PureWindowsPath(item.path).anchor
                or ".." in relative.parts or relative.as_posix() != item.path
                or relative.suffix.lower() not in TEXT_EXTS or not item.path.isprintable()):
            return None
        path = self.root / relative
        try:
            # Лимит чтения всего файла нужен и для запроса одной строки:
            # иначе невозможно проверить весь текст и его контрольную сумму.
            if (FilePolicy(self.names).require(path) != path or not path.is_file()
                    or path.stat().st_size > 4 * 1024 * 1024):
                return None
            source = CodeIndex._read(self.root, path, api_key_env=self.names)
        except (ValueError, OSError):
            return None
        if source is None or source.path != path or source.sha256 != item.sha256:
            return None
        return source

    def _current(self, *, file_id: UUID | None = None, after_path: str = "") -> list[ProjectSource]:
        with self.factory() as work:
            project = work.projects.get(self.project_id)
            if project is None or Path(project.root_path) != self.root:
                raise NotFound("Проект не найден")
            return work.projects.current_sources(self.project_id, file_id=file_id, after_path=after_path)

    def _get(self, file_id: UUID) -> tuple[ProjectSource, Source]:
        rows = self._current(file_id=file_id)
        source = self._read(rows[0]) if rows else None
        if source is None:
            raise NotFound("Источник недоступен")
        return rows[0], source

    def _verify(self, item: ProjectSource) -> None:
        if self._current(file_id=item.file_id) != [item] or self._read(item) is None:
            raise NotFound("Источник недоступен")
        self.guard.ensure_current(self.names, self.stamp)

    def list_files(self, *, after: int, limit: int, after_id: UUID | None = None) -> list[ProjectSource]:
        check_page(after, limit)
        page = []
        if after_id is not None and after:
            raise InputError("Нужен один способ продолжения списка")
        # При последовательной загрузке дерева не перечитывать все предыдущие
        # страницы. Путь продолжения не приходит от браузера.
        cursor = self._get(after_id)[0].path if after_id is not None else ""
        while len(page) < limit and (rows := self._current(after_path=cursor)):
            cursor = rows[-1].path
            for item in rows:
                if self._read(item) is None:
                    continue
                if after:
                    after -= 1
                    continue
                page.append(item)
                if len(page) == limit:
                    break
        # Пока проверялись последние элементы, доступ к первым мог исчезнуть.
        for item in page:
            self._verify(item)
        return page

    def read_source(self, file_id: UUID, *, start_line: int, end_line: int | None) -> SourceExcerpt:
        check_counter(start_line, "start_line")
        if end_line is None:
            end_line = start_line + 49
        check_counter(end_line, "end_line")
        if start_line < 1 or not 0 <= end_line - start_line < 200:
            raise InputError("Укажите от 1 до 200 строк начиная с единицы")
        item, source = self._get(file_id)
        lines = [m.group() for m in islice(_LINE.finditer(source.text), start_line - 1, end_line)]
        if not lines and (source.text or start_line != 1):
            raise InputError("Начало диапазона за пределами файла")
        text = "".join(lines)
        if len(text.encode("utf-8")) > 64 * 1024:
            raise InputError("Фрагмент превышает 64 КиБ. Уменьшите диапазон")
        self._verify(item)
        return SourceExcerpt(item.file_id, item.path, item.sha256, start_line,
                             start_line + len(lines) - 1, text)

    def list_symbols(self, file_id: UUID, *, after: int, limit: int) -> list[Symbol]:
        from .code_index import CodeIndex, parse_source

        check_page(after, limit)
        item, source = self._get(file_id)
        # Не доверяем сохранённым сигнатурам. AST только разбирается, без исполнения.
        entry = parse_source(source, item.path)
        if not CodeIndex._allowed_entry(entry, self.names):
            raise NotFound("Источник недоступен")
        page = list(entry.symbols[after:after + limit])
        size = len(json.dumps([asdict(s) for s in page], ensure_ascii=False).encode("utf-8"))
        if size > 64 * 1024:
            raise InputError("Список символов превышает 64 КиБ. Уменьшите страницу")
        self._verify(item)
        return page


def selection_path(base: Path, database: Path) -> Path:
    key = hashlib.sha256(str(database).casefold().encode()).hexdigest()
    return base / "data" / f"session_active_{key}.json"


def open_database(path: Path):
    """Подключиться к готовой БД. Опечатка в пути не должна создавать пустой файл."""
    from sqlalchemy.exc import SQLAlchemyError
    from .storage.database import (READABLE_REVISIONS, create_session_factory, create_sqlite_engine,
                                   schema_revision)
    from .storage.sqlalchemy_uow import create_uow_factory

    if not path.is_file():
        raise InputError(f"Файл БД не найден: {path}. Проверьте путь и выполните миграции Alembic")
    engine = create_sqlite_engine(path)
    try:
        with engine.connect() as conn:
            revision = schema_revision(conn)
        if revision not in READABLE_REVISIONS:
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
