"""Репозитории для SQLite. Границами транзакции управляет единица работы."""
from __future__ import annotations

import hashlib
import json
import ntpath
from dataclasses import asdict, fields
from datetime import datetime
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from ..file_policy import FilePolicy
from ..pricing import Tariff
from ..project_loader import normalize_ranges
from ..reports import StatsFilter, StatsReport
from ..usage import estimated_input
from . import entities as e
from . import models as m
from .database import is_coordinated, reservation_connection
from .entities import RequestStatus as Status
from .reporting import query_stats


class StorageConflict(RuntimeError):
    """Состояние хранилища изменилось или операция нарушает границы диалога."""


class RevisionConflict(StorageConflict):
    """План построен для другой ревизии сессии."""


class SessionBusy(StorageConflict):
    """У диалога уже есть активный запрос."""


def normalize_root_key(path: str) -> str:
    """Сравнение путей Windows без обращения к рабочему дереву."""
    return ntpath.normcase(ntpath.normpath(path))


def _entity(cls, row):
    return cls(**{f.name: getattr(row, f.name) for f in fields(cls)})


def _selected_json(item: e.SelectedFile) -> dict:
    # Для целого файла оставляем прежний JSON без дополнительных полей.
    data = asdict(item)
    if item.file_id is None and not item.ranges:
        del data["ranges"], data["file_id"]
    elif not item.ranges or not item.file_id or not item.sha256 or item.root_path is not None:
        raise ValueError("Неполные данные выбранного фрагмента")
    else:
        data.update(file_id=str(item.file_id), ranges=normalize_ranges(item.ranges))
    return data


def _selected_file(data: dict) -> e.SelectedFile:
    if "ranges" in data or "file_id" in data:
        if (not data.get("ranges") or not isinstance(data.get("file_id"), str)
                or not data.get("sha256") or data.get("root_path") is not None):
            raise ValueError("Неполные данные выбранного фрагмента")
        data = dict(data, file_id=UUID(data["file_id"]), ranges=normalize_ranges(data["ranges"]))
    return e.SelectedFile(**data)


class _Repository:
    def __init__(self, session: Session):
        self._session = session

    @property
    def db(self) -> Session:
        # Session.close() сама по себе допускает повторное открытие ресурса.
        if not self._session.in_transaction():
            raise RuntimeError("Репозиторий вне активной транзакции")
        return self._session


class SQLProjectRepository(_Repository):
    def get(self, project_id: UUID) -> e.Project | None:
        row = self.db.get(m.Project, project_id)
        return _entity(e.Project, row) if row else None

    def find_by_root(self, root_key: str) -> e.Project | None:
        key = normalize_root_key(root_key)
        row = self.db.scalar(sa.select(m.Project).where(m.Project.root_key == key))
        return _entity(e.Project, row) if row else None

    def list_projects(self) -> list[e.Project]:
        rows = self.db.scalars(sa.select(m.Project).order_by(m.Project.name, m.Project.id))
        return [_entity(e.Project, row) for row in rows]

    def current_sources(self, project_id: UUID, *, file_id: UUID | None = None,
                        after_path: str = "", limit: int = 100) -> list[e.ProjectSource]:
        file, version = m.ProjectFile, m.FileVersion
        stmt = sa.select(version.id, file.relative_path, version.sha256).join_from(
            file, version, version.file_id == file.id).where(
            file.project_id == project_id, version.is_current, file.relative_path > after_path)
        if file_id is not None:
            stmt = stmt.where(version.id == file_id)
        return [e.ProjectSource(*row) for row in self.db.execute(stmt.order_by(file.relative_path).limit(limit))]

    def set_snapshots(self, project_id: UUID, enabled: bool) -> bool:
        stmt = sa.update(m.Project).where(m.Project.id == project_id).values(snapshot_enabled=enabled)
        return self.db.execute(stmt).rowcount == 1

    def rename(self, project_id: UUID, name: str) -> bool:
        stmt = sa.update(m.Project).where(m.Project.id == project_id).values(name=name)
        return self.db.execute(stmt).rowcount == 1

    def summary(self, project_id: UUID) -> tuple[int, int, datetime | None]:
        """Число диалогов, текущих версий и дата последней такой версии."""
        file, version = m.ProjectFile, m.FileVersion
        sessions = sa.select(sa.func.count()).select_from(m.ChatSession).where(
            m.ChatSession.project_id == project_id).scalar_subquery()
        stmt = sa.select(sessions, sa.func.count(version.id), sa.func.max(version.created_at)).join_from(
            file, version, version.file_id == file.id).where(file.project_id == project_id, version.is_current)
        count, files, latest = self.db.execute(stmt).one()
        return count, files, latest

    def save(self, project: e.Project) -> None:
        data = asdict(project)
        data["root_key"] = normalize_root_key(project.root_path)
        stmt = insert(m.Project).values(**data)
        changes = {key: data[key] for key in ("name", "root_path", "root_key", "snapshot_enabled")}
        self.db.execute(stmt.on_conflict_do_update(index_elements=["id"], set_=changes))


def _validate_pair(question: e.Message, answer: e.Message, number: int) -> None:
    if (question.role != "user" or answer.role != "assistant"
            or question.request_id != answer.request_id
            or (question.sequence_number, answer.sequence_number) != (number, number + 1)
            or not question.content.strip() or not answer.content.strip()):
        raise ValueError("Нарушена пара сообщений")
    for item in (question, answer):
        FilePolicy().check_text(item.content, "сообщение")


class SQLSessionRepository(_Repository):
    _info = sa.select(*(getattr(m.ChatSession, f.name) for f in fields(e.SessionInfo)))

    def get_info(self, session_id: UUID) -> e.SessionInfo | None:
        row = self.db.execute(self._info.where(m.ChatSession.id == session_id)).first()
        return _entity(e.SessionInfo, row) if row else None

    def list_sessions(self, project_id: UUID, *, after: int = 0,
                      limit: int | None = None) -> list[e.SessionInfo]:
        stmt = self._info.where(m.ChatSession.project_id == project_id).order_by(
            m.ChatSession.updated_at.desc(), m.ChatSession.id)
        if after:
            stmt = stmt.offset(after)
        if limit is not None:
            stmt = stmt.limit(limit)
        return [_entity(e.SessionInfo, row) for row in self.db.execute(stmt)]

    def list_messages(self, project_id: UUID, session_id: UUID, *,
                      after: int, limit: int) -> list[e.Message]:
        msg, chat = m.Message, m.ChatSession
        stmt = sa.select(msg).join(chat, chat.id == msg.session_id).where(
            chat.project_id == project_id, chat.id == session_id,
            msg.sequence_number > after).order_by(msg.sequence_number).limit(limit)
        return [_entity(e.Message, row) for row in self.db.scalars(stmt)]

    def rename(self, project_id: UUID, session_id: UUID, title: str, *,
               expected_revision: int, expected_title: str, now: datetime) -> e.SessionInfo | None:
        # Ревизия общей истории меняется только при добавлении хода. Поэтому
        # конкурирующие переименования различаем по ожидаемому заголовку.
        chat = m.ChatSession
        stmt = sa.update(chat).where(
            chat.project_id == project_id, chat.id == session_id,
            chat.revision == expected_revision, chat.title == expected_title
        ).values(title=title, updated_at=now).execution_options(synchronize_session=False)
        changed = self.db.execute(stmt).rowcount
        info = self.get_info(session_id)
        if info is None or info.project_id != project_id:
            return None
        if changed != 1:
            raise RevisionConflict("Изменились заголовок или история диалога")
        return info

    def find_import(self, project_id: UUID, import_hash: str) -> e.SessionInfo | None:
        row = self.db.execute(self._info.where(
            m.ChatSession.project_id == project_id, m.ChatSession.import_hash == import_hash)).first()
        return _entity(e.SessionInfo, row) if row else None

    def get(self, project_id: UUID, session_id: UUID) -> e.SessionState | None:
        row = self.db.scalar(sa.select(m.ChatSession).where(
            m.ChatSession.project_id == project_id, m.ChatSession.id == session_id))
        if row is None:
            return None
        history = self.db.scalars(sa.select(m.Message).where(
            m.Message.session_id == session_id).order_by(m.Message.sequence_number))
        return e.SessionState(_entity(e.SessionInfo, row),
                              tuple(_selected_file(item) for item in row.selected_files),
                              tuple(_entity(e.Message, item) for item in history))

    def check_import_schema(self) -> None:
        columns = sa.inspect(self.db.connection()).get_columns("sessions")
        if not any(c["name"] == "import_metadata" for c in columns):
            raise ValueError("Для импорта нужна миграция Alembic 0002. Сделайте резервную копию БД.")

    def related_import(self, info: e.SessionInfo, source_key: str, created: str) -> bool:
        table = m.ChatSession
        meta = table.import_metadata
        return bool(self.db.scalar(sa.select(sa.exists().where(
            table.project_id == info.project_id, table.import_hash != info.import_hash,
            sa.or_(meta["source_key"].as_string() == source_key,
                   meta["created"].as_string() == created)))))

    @staticmethod
    def _new_values(session: e.SessionState) -> dict:
        messages = session.messages
        if len(messages) % 2 or any(item.request_id is not None for item in messages):
            raise ValueError("Для новой сессии допустимы только полные импортированные пары")
        for i in range(0, len(messages), 2):
            _validate_pair(messages[i], messages[i + 1], i + 1)
        return dict(**asdict(session.info), selected_files=[_selected_json(item) for item in session.selected_files])

    def create(self, session: e.SessionState) -> None:
        self.db.add(m.ChatSession(**self._new_values(session)))
        self.db.flush()
        self._add_messages(session.info.id, session.messages)

    def import_once(self, session: e.SessionState, metadata: dict) -> e.SessionInfo:
        info = session.info
        if not info.import_hash:
            raise ValueError("Требуется хеш импорта")
        stmt = insert(m.ChatSession.__table__).values(**self._new_values(session), import_metadata=metadata)
        if self.db.execute(stmt.on_conflict_do_nothing(index_elements=["project_id", "import_hash"])).rowcount:
            self._add_messages(info.id, session.messages)
            return info
        existing = self.find_import(info.project_id, info.import_hash)
        if existing is None:
            raise StorageConflict("Не удалось определить результат импорта")
        return existing

    def _add_messages(self, session_id, messages):
        self.db.add_all(m.Message(session_id=session_id, **asdict(item)) for item in messages)
        self.db.flush()

    def append_turn(self, session_id: UUID, expected_revision: int,
                    question: e.Message, answer: e.Message,
                    selected_files: tuple[e.SelectedFile, ...] | None) -> None:
        _validate_pair(question, answer, question.sequence_number)
        if question.request_id is None:
            raise ValueError("Для нового хода требуется UUID запроса")
        # Допустимы оба порядка записи внутри одной транзакции.
        completed_here = question.request_id in self.db.info["completed"]
        status = Status.COMPLETED if completed_here else Status.RUNNING
        matching_request = sa.select(m.LLMRequest.id).where(
            m.LLMRequest.session_id == session_id, m.LLMRequest.id == question.request_id,
            m.LLMRequest.status == status.value).exists()
        changes = dict(updated_at=answer.created_at, revision=expected_revision + 1)
        if selected_files is not None:
            changes["selected_files"] = [_selected_json(item) for item in selected_files]
        last = sa.select(sa.func.coalesce(sa.func.max(m.Message.sequence_number), 0)).where(
            m.Message.session_id == session_id).scalar_subquery()
        stmt = sa.update(m.ChatSession).where(
            m.ChatSession.id == session_id, m.ChatSession.revision == expected_revision,
            matching_request, last == question.sequence_number - 1
        ).values(**changes).execution_options(synchronize_session=False)
        if self.db.execute(stmt).rowcount != 1:
            if not self.db.scalar(sa.select(matching_request)):
                raise StorageConflict("Запрос не выполняется в этой сессии")
            raise RevisionConflict("Изменилась ревизия или порядок сообщений")
        self._add_messages(session_id, (question, answer))
        self.db.info["turns"].add(question.request_id)


def _check_parameters(value):
    """Защита границы хранения. Адаптер передаёт только параметры генерации."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower().replace("-", "_") in {
                "api_key", "apikey", "authorization", "password", "token", "access_token",
                "headers", "extra_headers", "messages", "base_url", "connection_string", "client_secret",
            }:
                raise ValueError("Недопустимое поле параметров запроса")
            _check_parameters(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _check_parameters(item)
    elif isinstance(value, str):
        FilePolicy().check_text(value, "параметры запроса")


def _insert_if(db, table, values, condition):
    """Проверка условия и вставка одним оператором без гонки между SELECT и INSERT."""
    columns = table.__table__.c
    source = sa.select(*(sa.literal(v, type_=columns[k].type) for k, v in values.items())).where(condition)
    stmt = insert(table.__table__).from_select(list(values), source).on_conflict_do_nothing()
    return db.execute(stmt).rowcount == 1


_STATS_COLUMNS = tuple(f.name for f in fields(e.RequestStats) if f.name not in {"usage_details", "cached_tokens"})


def _request_stats(row, details, cached):
    return e.RequestStats(**{name: getattr(row, name) for name in _STATS_COLUMNS},
                          usage_details=details, cached_tokens=cached)


class SQLRequestRepository(_Repository):
    def stats(self, filters: StatsFilter) -> StatsReport:
        return query_stats(self.db, filters)

    def get_answer(self, request_id: UUID) -> e.StoredAnswer | None:
        req, msg, ctx = m.LLMRequest, m.Message, m.RequestContext
        files = sa.select(sa.func.count(sa.distinct(ctx.relative_path))).where(
            ctx.request_id == request_id).scalar_subquery()
        stmt = sa.select(req.profile_name, req.model_name, msg.content, req.finish_reason,
                         req.plan_metadata["tokens_by_section"].label("sections"),
                         req.plan_metadata["tariff"].label("tariff"),
                         req.plan_metadata["cached_tokens"].label("cached_tokens"),
                         req.plan_metadata["usage_details"].label("usage_details"),
                         *(getattr(req, name) for name in _STATS_COLUMNS),
                         files.label("file_count")).join_from(req, msg, msg.request_id == req.id).where(
            req.id == request_id, req.status == Status.COMPLETED.value,
            msg.session_id == req.session_id, msg.role == "assistant")
        row = self.db.execute(stmt).one_or_none()
        if row is None:
            return None
        return e.StoredAnswer(row.profile_name, row.model_name, row.content, row.finish_reason,
                              _request_stats(row, row.usage_details, row.cached_tokens), row.file_count, estimated_input(row.sections),
                              Tariff(**row.tariff) if row.tariff else None, row.cached_tokens)

    def get(self, request_id: UUID) -> e.RequestState | None:
        row = self.db.get(m.LLMRequest, request_id)
        if row is None:
            return None
        return e.RequestState(row.id, row.session_id, Status(row.status), row.created_at,
                              row.started_at, row.finished_at, row.finish_reason, row.error_code,
                              _request_stats(row, row.plan_metadata.get("usage_details"), row.plan_metadata.get("cached_tokens")),
                              tuple(e.RateLimitEvent(**item) for item in row.plan_metadata.get("http_429", ())),
                              estimated_input(row.plan_metadata.get("tokens_by_section")),
                              Tariff(**row.plan_metadata["tariff"]) if row.plan_metadata.get("tariff") else None,
                              row.plan_metadata.get("cached_tokens"))

    @staticmethod
    def _search_record(plan: e.SearchPlan) -> dict:
        metadata = asdict(plan)
        for decision in metadata["decisions"]:
            for key in ("chunk_id", "file_version_id", "session_id", "message_id", "question_id"):
                if decision[key] is not None:
                    decision[key] = str(decision[key])
        return metadata

    def reserve(self, request: e.PreparedRequest, created_at: datetime) -> tuple[e.RequestState, bool]:
        if is_coordinated(reservation_connection(self.db)):
            from ..coordination import check_reservation
            check_reservation(self.db, request)
        _check_parameters(request.parameters)
        metadata = asdict(request.plan_metadata)
        # Подробности исторических источников публикуются только вместе с ответом.
        metadata.pop("history_summary")
        if metadata["search"] is None:
            # Прежние планы не требуют новых полей или миграции.
            metadata.pop("search")
        else:
            metadata["search"] = self._search_record(request.plan_metadata.search)
        metadata.update(message_ids=[str(mid) for mid in request.plan_metadata.message_ids],
                        revision=request.revision)
        owner = sa.select(m.ChatSession.id).where(
            m.ChatSession.id == request.session_id, m.ChatSession.project_id == request.project_id)
        values = dict(id=request.id, session_id=request.session_id, created_at=created_at,
                      status=Status.PENDING.value, profile_name=request.profile_name,
                      provider=request.provider, model_name=request.model_name,
                      parameters=request.parameters, plan_metadata=metadata)
        created = _insert_if(self.db, m.LLMRequest, values,
                             owner.where(m.ChatSession.revision == request.revision).exists())
        if not created and self.db.scalar(owner) is None:
            raise StorageConflict("Сессия не принадлежит проекту")
        state = self.get(request.id)
        if state is not None:
            if state.session_id != request.session_id:
                raise StorageConflict("UUID запроса занят другим диалогом")
            return state, created
        if self.db.scalar(owner.where(m.ChatSession.revision == request.revision)) is None:
            raise RevisionConflict("План построен для другой ревизии")
        raise SessionBusy("Запрос уже выполняется")

    def update_search(self, request_id: UUID, session_id: UUID, expected: Status,
                      search_plan: e.SearchPlan) -> bool:
        """Обновляет только решения текущей попытки, не затрагивая учёт и историю."""
        if expected not in (Status.PENDING, Status.RUNNING):
            return False
        value = sa.func.json(json.dumps(self._search_record(search_plan), ensure_ascii=False))
        stmt = sa.update(m.LLMRequest).where(
            m.LLMRequest.id == request_id, m.LLMRequest.session_id == session_id,
            m.LLMRequest.status == expected.value).values(
                plan_metadata=sa.func.json_set(m.LLMRequest.plan_metadata, "$.search", value))
        return self.db.execute(stmt).rowcount == 1

    def transition(self, expected: Status, state: e.RequestState, *,
                   search_plan: e.SearchPlan | None = None, history_summary: dict | None = None) -> bool:
        failures = {Status.FAILED, Status.CANCELLED, Status.INTERRUPTED}
        allowed = {Status.PENDING: failures | {Status.RUNNING},
                   Status.RUNNING: failures | {Status.COMPLETED}}
        if state.status not in allowed.get(expected, set()):
            return False
        changes = dict(status=state.status.value)
        metadata_parts = []
        if state.status == Status.COMPLETED and history_summary is not None:
            metadata_parts.extend(("$.history_summary", sa.func.json(json.dumps(history_summary, ensure_ascii=False))))
        if search_plan is not None:
            metadata_parts.extend(("$.search", sa.func.json(json.dumps(self._search_record(search_plan),
                                                                        ensure_ascii=False))))
        if state.status == Status.RUNNING:
            changes["started_at"] = state.started_at or m.utc_now()
        else:
            changes.update(finished_at=state.finished_at or m.utc_now(),
                           finish_reason=state.finish_reason, error_code=state.error_code,
                           **{name: getattr(state.stats, name) for name in _STATS_COLUMNS})
            # Атомарное обновление JSON: чтение перед записью конфликтует у независимых транзакций.
            if state.rate_limits:
                metadata_parts.extend(("$.http_429", sa.func.json(json.dumps([asdict(item) for item in state.rate_limits]))))
            if state.cached_tokens is not None:
                metadata_parts.extend(("$.cached_tokens", state.cached_tokens))
            if state.stats.usage_details is not None:
                metadata_parts.extend(("$.usage_details", sa.func.json(json.dumps(state.stats.usage_details, allow_nan=False))))
        if metadata_parts:
            changes["plan_metadata"] = sa.func.json_set(m.LLMRequest.plan_metadata, *metadata_parts)
        stmt = sa.update(m.LLMRequest).where(
            m.LLMRequest.id == state.id, m.LLMRequest.session_id == state.session_id,
            m.LLMRequest.status == expected.value).values(**changes)
        updated = self.db.execute(stmt).rowcount == 1
        if updated and state.status == Status.COMPLETED:
            self.db.info["completed"].add(state.id)
        return updated


def _fragment_digest(fragments):
    """Фиксируем и пустой набор. Удаление строк не должно выглядеть как запрос без файлов."""
    rows = [(f.position, f.relative_path, f.sha256, f.encoding, f.start_line, f.end_line,
             f.start_column, f.char_count) for f in sorted(fragments, key=lambda f: f.position)]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class SQLContextRepository(_Repository):
    def add(self, request_id: UUID, fragments: tuple[e.ContextFragment, ...]) -> None:
        project = self.db.execute(sa.select(m.Project.id, m.Project.snapshot_enabled)
            .join(m.ChatSession, m.ChatSession.project_id == m.Project.id)
            .join(m.LLMRequest, m.LLMRequest.session_id == m.ChatSession.id)
            .where(m.LLMRequest.id == request_id, m.LLMRequest.status == Status.RUNNING.value)).first()
        if project is None:
            raise StorageConflict("Контекст можно записать только для выполняемого запроса")
        ids = {item.blob_id for item in fragments if item.blob_id is not None}
        if ids:
            hashes = dict(self.db.execute(sa.select(m.ContextBlob.id, m.ContextBlob.sha256).where(
                m.ContextBlob.id.in_(ids), m.ContextBlob.project_id == project.id)).all())
            if not project.snapshot_enabled or any(
                    f.blob_id is not None and hashes.get(f.blob_id) != f.sha256 for f in fragments):
                raise StorageConflict("Недопустимый снимок для проекта или версии файла")
        self.db.add_all(m.RequestContext(request_id=request_id, **asdict(f)) for f in fragments)
        self.db.flush()
        self.db.execute(sa.update(m.LLMRequest).where(m.LLMRequest.id == request_id).values(
            plan_metadata=sa.func.json_set(m.LLMRequest.plan_metadata, "$.fragment_digest",
                                           _fragment_digest(fragments))))

    def verified_fragments(self, request_id: UUID, *, revision: int) -> list[e.ContextFragment] | None:
        # Ревизия до записи ответа соответствует числу предшествующих пар.
        # Перестановка ссылок между парами сохраняет внешние ключи и отпечатки.
        request = m.LLMRequest
        metadata = self.db.scalar(sa.select(request.plan_metadata).where(
            request.id == request_id, request.status == Status.COMPLETED.value))
        # CAST в SQLite превращает нечисловой текст в ноль. Проверяем тип JSON
        # до сравнения, в том числе для первой пары с ревизией 0.
        if not isinstance(metadata, dict) or type(metadata.get("revision")) is not int:
            return None
        if metadata["revision"] != revision:
            return None
        digest = metadata.get("fragment_digest")
        fragments = self.list_fragments(request_id)
        return fragments if digest == _fragment_digest(fragments) else None

    def list_fragments(self, request_id: UUID) -> list[e.ContextFragment]:
        rows = self.db.scalars(sa.select(m.RequestContext).where(
            m.RequestContext.request_id == request_id).order_by(m.RequestContext.position))
        return [_entity(e.ContextFragment, row) for row in rows]

    def get_or_create_blob(self, project_id: UUID, sha256: str, content: bytes) -> UUID:
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ValueError("Хеш не соответствует содержимому снимка")
        enabled = sa.select(m.Project.id).where(
            m.Project.id == project_id, m.Project.snapshot_enabled.is_(True)).exists()
        blob_id = uuid4()
        values = dict(id=blob_id, project_id=project_id, sha256=sha256,
                      size_bytes=len(content), content=content)
        if _insert_if(self.db, m.ContextBlob, values, enabled):
            return blob_id
        existing = self.db.scalar(sa.select(m.ContextBlob.id).where(
            m.ContextBlob.project_id == project_id, m.ContextBlob.sha256 == sha256, enabled))
        if existing is None:
            raise StorageConflict("Для проекта не включены снимки")
        return existing

    def read_blob(self, project_id: UUID, blob_id: UUID) -> bytes | None:
        return self.db.scalar(sa.select(m.ContextBlob.content).where(
            m.ContextBlob.project_id == project_id, m.ContextBlob.id == blob_id))
