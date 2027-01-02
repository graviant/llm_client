"""Выполнение задач без зависимости от командной строки."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from .catalog import (
    Catalog, InputError, NotFound, ProjectFiles, SourceExcerpt, check_page, empty_session, load_selection, open_database,
    parse_id, require_session, save_selection, selection_path,
)
from .context.history import Session
from .context.summary import DEFAULT_LEVEL, LEVELS, HistorySummary
from .context.summary_sources import prepare_summary, verify_summary
from .embeddings import EmbeddingProfile
from .execution import SessionExecution, StoredSession
from .file_policy import ContextChanged, FilePolicy
from .json_import import ImportResult, import_json
from .markdown import write_answer
from .operations import PreparedPlan, intent_fingerprint, matches_preview, prepared_plan, range_specs
from .preparation import RequestData, prepare_request, request_stats
from .retrieval import SearchRequest, current_source
from .pricing import Tariff, calculate_cost, calculate_cost_details, load_tariff, usage_for_tariff
from .prompt_catalog import PromptCatalog
from .project_loader import common_root, file_label, scan_project
from .providers.base import ChatResult, Provider, RateLimitEvent, TransportProgress, Usage, chat_with_progress
from .providers.registry import create_provider
from .providers.retry import describe, guard_dispatch, observe_rate_limits, limit_dispatch_timeout
from .reports import StatsFilter, StatsReport
from .settings.profiles import ROOT, ModelProfile, load_profile, config_dir, IndexKeyPolicy
from .storage import UnitOfWork, UnitOfWorkFactory
from .storage.entities import Message, Project, ProjectSource, RequestState, RequestStatus, SessionInfo, SessionState
from .storage.entities import SearchPlan, SelectedFile, StoredAnswer
from .usage import UsageComparison, usage_record

from .semantic import SemanticQuery

if TYPE_CHECKING:
    from .code_index import Symbol


def _file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TaskRequest:
    """Если задача не указана, читается task.md из каталога клиента."""

    task: str | None = None
    task_file: str | Path | None = None
    model: str | None = None
    project: str | Path | None = None
    files: Sequence[str | Path] = ()
    add: Sequence[str | Path] = ()
    no_files: bool = False
    new_session: bool = False
    dry_run: bool = False
    request_id: UUID | None = None
    project_id: UUID | str | None = None
    session_id: UUID | str | None = None
    context: str = "default"
    preset: str | None = None
    prompt: str | None = None
    include_history: bool = True
    search: bool = False
    search_all_sessions: bool = False
    search_limit: int = 20
    search_pin: Sequence[UUID | str] = ()
    search_exclude: Sequence[UUID | str] = ()
    history_summary: bool | str = False
    history_summary_level: str | None = None  # strong, medium или light. None означает medium
    semantic: SemanticQuery | None = field(default=None, repr=False)
    embedding_profile: str | None = None
    search_mode: str = "hybrid"
    search_rerank: bool = False
    workflow_step: bool = False
    stream: bool = False
    temperature: float | None = None
    max_output: int | None = None
    # Только версии из каталога проекта: file_id, sha256, start_line, end_line.
    file_ranges: Sequence[dict] = ()
    # Явный пустой выбор заменяет набор сессии, но не отключает поиск файлов.
    explicit_selection: bool = False


def _configured(profile: ModelProfile, request: TaskRequest) -> ModelProfile:
    """Применить явные настройки до подсчёта контекста, без молчаливого обрезания."""
    if request.temperature is None and request.max_output is None:
        return profile
    sampling = dict(profile.sampling)
    if request.temperature is not None:
        if (type(request.temperature) not in (float, int) or not 0 <= request.temperature <= 2
                or "temperature" in profile.extra or (profile.supported_parameters is not None
                and "temperature" not in profile.supported_parameters)):
            raise InputError("Профиль не допускает указанную температуру")
        sampling["temperature"] = request.temperature
    limit = request.max_output if request.max_output is not None else profile.max_output
    if type(limit) is not int or not 0 < limit <= (profile.max_output_limit or profile.max_output):
        raise InputError("Резерв ответа выходит за границы профиля")
    result = replace(profile, sampling=sampling, max_output=limit)
    result.validate()
    return result


@dataclass(frozen=True)
class RequestSnapshot:
    """Доступные на старых схемах состояние одиночного запроса и сохранённый ответ."""

    state: RequestState
    answer: str | None = field(repr=False)


@dataclass
class ContextPlan:
    profile: str
    model: str
    base_url: str
    messages: list[dict[str, str]]
    files: list[Path]
    estimated_tokens: int
    prompt_budget: int
    tokens_by_section: dict[str, int] = field(default_factory=dict)
    project_id: UUID | None = None
    session_id: UUID | None = None
    context: str = "default"
    preset: str | None = None
    usable_context: int | None = None
    max_output: int | None = None
    parameters: dict = field(default_factory=dict, repr=False)
    history_pairs_included: int = 0
    history_pairs_skipped: int = 0
    history_message_ids: tuple[UUID, ...] = ()
    tariff: Tariff | None = None
    prompt_name: str = "analyst"
    instruction_sha256: str = ""
    instruction_tokens: int = 0
    context_window: int | None = None
    source_hashes: tuple[str, ...] = ()
    provider: str = "openai_compat"
    search: SearchPlan | None = None
    prepared_file_count: int | None = None
    summary_pairs: int = 0
    summary_sha256: str | None = None
    summary_level: str | None = None
    profile_fingerprint: str = field(default="", repr=False)
    stream: bool = False
    file_ranges: tuple[tuple[str, int, int], ...] = ()

    @property
    def material_file_count(self) -> int:
        """Количество подготовленных файлов сохраняется при позднем обезличивании."""
        if self.prepared_file_count is not None:
            return self.prepared_file_count
        extra = {d.path for d in self.search.decisions if d.included and d.path is not None} if self.search else set()
        return len(self.files) + len(extra)

    @property
    def remaining_tokens(self) -> int:
        """Оценка свободного места на входе после резервирования ответа."""
        return self.prompt_budget - self.estimated_tokens

    @property
    def history_pairs_total(self) -> int:
        return self.history_pairs_included + self.history_pairs_skipped


@dataclass
class TaskResult:
    plan: ContextPlan
    answer: str
    finish_reason: str | None
    usage: Usage
    elapsed: float
    output_path: Path | None
    session_path: Path | None
    backup_path: Path | None
    request_id: UUID | None = None
    project_id: UUID | None = None
    session_id: UUID | None = None
    cost_usd_nano: int | None = None

    @property
    def usage_comparison(self) -> UsageComparison:
        return UsageComparison.from_usage(self.plan.estimated_tokens, self.usage)


class LLMClient:
    """Клиент для Python и CLI. Сессия перечитывается при каждом вызове."""

    def __init__(
        self,
        base_dir: str | Path = ROOT,
        *,
        provider_factory: Callable[[ModelProfile], Provider] = create_provider,
        log: Callable[[str], None] | None = None,
        uow_factory: UnitOfWorkFactory | None = None,
        stored_session: StoredSession | None = None,
        database: str | Path | None = None,
    ):
        self.base_dir = Path(base_dir).resolve()
        self._provider_factory = provider_factory
        self._uow_factory = uow_factory
        self._external_uow = uow_factory is not None
        if database is not None and uow_factory is not None:
            raise InputError("Передайте database или uow_factory")
        self._use_database = database is not None
        self._database = (Path(database).resolve() if database is not None
                          else self.base_dir / "data" / "llm_client.sqlite3")
        self._dispose = None
        self._database_lock = Lock()
        self._execution = None
        if stored_session is not None:
            if uow_factory is None and database is None:
                raise InputError("Для диалога в БД требуется фабрика единиц работы")
            self._execution = SessionExecution(self.unit_of_work, stored_session)
        self._log = log if log is not None else lambda message: None

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._dispose is not None:
            self._dispose()
            self._dispose = self._uow_factory = None

    def _catalog(self) -> Catalog:
        with self._database_lock:
            if self._uow_factory is None:
                self._uow_factory, self._dispose = open_database(self._database)
            return Catalog(self._uow_factory)

    def list_prompts(self) -> list[str]:
        """Доступные имена инструкций без текста."""
        return PromptCatalog(self.base_dir, FilePolicy()).names()

    def register_project(self, root: str | Path, name: str | None = None) -> Project:
        return self._catalog().register_project(Path(root), name)

    def list_projects(self) -> list[Project]:
        if self._execution is not None:
            with self._catalog().factory() as work:
                require_session(work, self._execution.binding)
                project = work.projects.get(self._execution.binding.project_id)
                return [project] if project is not None else []
        return self._catalog().list_projects()

    def _project_files(self, project_id: UUID | str) -> ProjectFiles:
        pid = parse_id(project_id, "project_id")
        if self._execution is not None:
            binding = self._scope(pid, self._execution.binding.session_id)
            with self._catalog().factory() as work:
                require_session(work, binding)
        return ProjectFiles(self._catalog().factory, pid, self.base_dir)

    def list_files(self, project_id: UUID | str, *, after: int = 0, limit: int = 50) -> list[ProjectSource]:
        """Относительные пути разрешённых и актуальных версий индекса без его обновления."""
        return self._project_files(project_id).list_files(after=after, limit=limit)

    def read_source(self, project_id: UUID | str, file_id: UUID | str, *,
                    start_line: int = 1, end_line: int | None = None) -> SourceExcerpt:
        """Диапазон включительно, без изменения исходных переводов строк."""
        fid = parse_id(file_id, "file_id")
        return self._project_files(project_id).read_source(fid, start_line=start_line, end_line=end_line)

    def list_symbols(self, project_id: UUID | str, file_id: UUID | str, *,
                     after: int = 0, limit: int = 50) -> list[Symbol]:
        fid = parse_id(file_id, "file_id")
        return self._project_files(project_id).list_symbols(fid, after=after, limit=limit)

    def set_snapshots(self, project_id: UUID | str, enabled: bool) -> Project:
        """Изменить только режим записи новых снимков в указанном проекте."""
        pid = parse_id(project_id, "project_id")
        if type(enabled) is not bool:
            raise InputError("Для enabled укажите True или False")
        if self._execution and self._execution.binding.project_id != pid:
            raise InputError("Клиент привязан к другому проекту")
        with self._catalog().factory() as work:
            if not work.projects.set_snapshots(pid, enabled):
                raise InputError("Проект не найден")
            project = work.projects.get(pid)
            work.commit()
        return project

    def _check_request_owner(self, work: UnitOfWork, rid: UUID, project_id: UUID | str | None) -> None:
        pid = parse_id(project_id, "project_id") if project_id is not None else None
        state = work.requests.get(rid)
        info = work.sessions.get_info(state.session_id) if state else None
        if (info is None or (pid is not None and info.project_id != pid)
                or (self._execution and self._execution.binding != StoredSession(info.project_id, info.id))):
            raise InputError("Запрос не найден в выбранном проекте или диалоге")

    def read_snapshot(self, request_id: UUID | str, position: int, *,
                      project_id: UUID | str) -> bytes | None:
        """Вернуть исходные байты всего файла для фрагмента с позицией от нуля."""
        rid = parse_id(request_id, "request_id")
        pid = parse_id(project_id, "project_id")
        if type(position) is not int or position < 0:
            raise InputError("Позиция должна быть целым числом от нуля")
        with self._catalog().factory() as work:
            self._check_request_owner(work, rid, pid)
            fragment = next((f for f in work.contexts.list_fragments(rid) if f.position == position), None)
            if fragment is None:
                raise InputError("Фрагмент не найден")
            if fragment.blob_id is None:
                return None
            raw = work.contexts.read_blob(pid, fragment.blob_id)
        if raw is None or sha256(raw).hexdigest() != fragment.sha256:
            raise InputError("Снимок отсутствует или повреждён")
        return raw

    def export_answer(self, request_id: UUID | str, *, project_id: UUID | str | None = None,
                      overwrite: bool = False) -> Path:
        """Повторно создать Markdown по завершённому запросу из БД."""
        rid = parse_id(request_id, "request_id")
        if type(overwrite) is not bool:
            raise InputError("Для overwrite укажите True или False")
        with self._catalog().factory() as work:
            self._check_request_owner(work, rid, project_id)
            answer = work.requests.get_answer(rid)
        if answer is None:
            raise InputError("Нет сохранённого ответа для завершённого запроса")
        return write_answer(self.base_dir / "outputs" / f"answer_{rid}.md", answer, overwrite=overwrite)

    def stats(self, *, project_id: UUID | str | None = None, session_id: UUID | str | None = None,
              provider: str | None = None, model: str | None = None, profile: str | None = None,
              group_by: str | None = None) -> StatsReport:
        """Сводка по журналу БД. Фиксированная привязка ограничивает отчёт одним диалогом."""
        pid = parse_id(project_id, "project_id") if project_id is not None else None
        sid = parse_id(session_id, "session_id") if session_id is not None else None
        if self._execution is not None:
            binding = self._execution.binding
            if pid not in (None, binding.project_id) or sid not in (None, binding.session_id):
                raise InputError("Клиент привязан к другому проекту или диалогу")
            pid, sid = binding.project_id, binding.session_id
        filters = StatsFilter(pid, sid, provider, model, profile, group_by)
        with self._catalog().factory() as work:
            if sid is not None:
                info = work.sessions.get_info(sid)
                if info is None or (pid is not None and info.project_id != pid):
                    raise InputError("Диалог не найден в выбранном проекте")
            elif pid is not None and work.projects.get(pid) is None:
                raise InputError("Проект не найден")
            return work.requests.stats(filters)

    def create_session(self, project_id: UUID | str, title: str = "Новый диалог") -> SessionInfo:
        if self._execution is not None:
            raise InputError("Клиент привязан к существующему диалогу")
        return self._catalog().create_session(parse_id(project_id, "project_id"), title)

    def _scope(self, project_id: UUID | str, session_id: UUID | str) -> StoredSession:
        binding = StoredSession(parse_id(project_id, "project_id"), parse_id(session_id, "session_id"))
        if self._execution is not None and self._execution.binding != binding:
            raise NotFound("Диалог не найден в выбранном проекте")
        return binding

    def list_sessions(self, project_id: UUID | str, *, after: int = 0,
                      limit: int | None = None) -> list[SessionInfo]:
        """Смещение в каталоге. Без параметров страницы сохранить прежнюю полную выдачу."""
        pid = parse_id(project_id, "project_id")
        if self._execution is not None:
            check_page(after, 100 if limit is None else limit)
            binding = self._scope(pid, self._execution.binding.session_id)
            with self._catalog().factory() as work:
                info = require_session(work, binding)
                return [] if after else [info]
        return self._catalog().list_sessions(pid, after=after, limit=limit)

    def list_messages(self, project_id: UUID | str, session_id: UUID | str, *,
                      after: int = 0, limit: int = 50) -> list[Message]:
        """Возвращает сообщения строго после указанного sequence_number."""
        binding = self._scope(project_id, session_id)
        return self._catalog().list_messages(binding, after=after, limit=limit)

    def rename_session(self, project_id: UUID | str, session_id: UUID | str, title: str, *,
                       expected_revision: int, expected_title: str) -> SessionInfo:
        binding = self._scope(project_id, session_id)
        return self._catalog().rename_session(binding, title, expected_revision=expected_revision,
                                              expected_title=expected_title)

    def get_status(self, project_id: UUID | str, session_id: UUID | str, request_id: UUID | str,
                   *, kind: str = "request") -> RequestSnapshot:
        """Только чтение БД: без активного выбора CLI, подготовки и обращения к проектным файлам."""
        if kind != "request":
            raise InputError("Ожидается одиночный запрос")
        binding = self._scope(project_id, session_id)
        rid = parse_id(request_id, "request_id")
        with self._catalog().factory() as work:
            require_session(work, binding)
            state = work.requests.get(rid)
            if state is None or state.session_id != binding.session_id:
                raise NotFound("Запрос не найден в выбранном диалоге")
            answer = work.requests.get_answer(rid) if state.status == RequestStatus.COMPLETED else None
            return RequestSnapshot(state, answer.content if answer is not None else None)

    def import_session(self, source: str | Path, *, project_id: UUID | str,
                       timezone: str | None = None, title: str | None = None,
                       as_new: bool = False, dry_run: bool = False) -> ImportResult:
        """Перенести JSON формата 2 без смены активного диалога."""
        return import_json(self._catalog().factory, Path(source), parse_id(project_id, "project_id"),
                           timezone, title, as_new, dry_run)

    def select_session(self, project_id: UUID | str, session_id: UUID | str) -> StoredSession:
        """Явно запомнить активную пару для запусков с database."""
        if not self._use_database or self._execution is not None:
            raise InputError("Для сохранения выбора нужен клиент с database без фиксированной привязки")
        binding = self._catalog().resolve(parse_id(project_id, "project_id"),
                                          parse_id(session_id, "session_id"))
        save_selection(selection_path(self.base_dir, self._database), binding)
        return binding

    def _resolve_execution(self, request: TaskRequest) -> SessionExecution | None:
        pid = parse_id(request.project_id, "project_id") if request.project_id is not None else None
        sid = parse_id(request.session_id, "session_id") if request.session_id is not None else None
        if self._execution is not None:
            if pid is not None or sid is not None or request.new_session:
                raise InputError("Клиент привязан к существующему диалогу")
            return self._execution
        if not self._use_database and pid is None and sid is None:
            return None
        if request.new_session and sid is not None:
            raise InputError("--new-session нельзя совмещать с --session-id")
        catalog = self._catalog()
        if pid is None and sid is None:
            active = load_selection(selection_path(self.base_dir, self._database))
            binding = catalog.resolve(active.project_id, active.session_id)
            if not request.new_session:
                return SessionExecution(catalog.factory, binding)
            pid = binding.project_id
        if request.new_session:
            if pid is None:
                raise InputError("Для нового диалога укажите --project-id")
            state = empty_session(pid)
            return SessionExecution(catalog.factory, StoredSession(pid, state.info.id), state)
        return SessionExecution(catalog.factory, catalog.resolve(pid, sid))

    def unit_of_work(self) -> UnitOfWork:
        """Создать отдельную единицу работы."""
        if self._uow_factory is None:
            if self._use_database:
                return self._catalog().factory()
            raise RuntimeError("Фабрика единиц работы не настроена")
        return self._uow_factory()

    def confirm_stopped(self, request_id: UUID, status: RequestStatus, *,
                        project_id: UUID | str | None = None,
                        session_id: UUID | str | None = None) -> RequestState:
        """Зафиксировать уже подтверждённую остановку. Провайдера этот вызов не прерывает."""
        execution = self._resolve_execution(TaskRequest(project_id=project_id, session_id=session_id))
        if execution is None:
            raise InputError("Нет привязанного диалога в БД")
        return execution.confirm_stopped(parse_id(request_id, "request_id"), status)

    def ask(self, task: str | None = None, **options) -> TaskResult | ContextPlan | RequestState:
        """Краткая форма run(TaskRequest(...)). При dry_run=True возвращает план."""
        return self.run(TaskRequest(task=task, **options))

    def intent_fingerprint(self, request: TaskRequest, *, session_revision: int) -> str:
        """Идентичность ввода для известной ревизии без чтения источников и БД."""
        self._scope(request.project_id, request.session_id)
        return intent_fingerprint(request, session_revision)

    def prepare(self, request: TaskRequest) -> PreparedPlan:
        """Проверить и собрать план для явно указанного диалога, не регистрируя запрос."""
        if not isinstance(request, TaskRequest):
            raise InputError("Ожидается TaskRequest")
        # Даже у frozen-запроса списки путей и закреплений могут меняться извне.
        request = deepcopy(request)
        self._scope(request.project_id, request.session_id)
        if (request.new_session or request.task_file is not None or not isinstance(request.task, str)
                or not request.task.strip()):
            raise InputError("Укажите текст задачи и существующий диалог")
        return self._run(replace(request, dry_run=True), prepare_only=True)

    def verify_plan(self, request: TaskRequest, prepared: PreparedPlan) -> PreparedPlan:
        """После паузы собрать заново из исходного ввода. Старую проекцию не исполнять."""
        if not isinstance(prepared, PreparedPlan):
            raise InputError("Ожидается PreparedPlan")
        try:
            current = self.prepare(request)
            if matches_preview(prepared, current):
                return current
        except (ValueError, TypeError, OSError, KeyError):
            # Не возвращать путь, прежнее содержимое или подробности отозванного источника.
            pass
        raise ContextChanged("План изменён или недоступен. Постройте план заново.")

    def run(self, request: TaskRequest, *, before_send: Callable[[ContextPlan], float | None] | None = None,
            send_guard: Callable[[], float | None] | None = None,
            observer: Callable[[TransportProgress], None] | None = None) -> TaskResult | ContextPlan | RequestState:
        return self._run(request, before_send=before_send, send_guard=send_guard, observer=observer)

    def _run(self, request: TaskRequest, *, before_send: Callable[[ContextPlan], float | None] | None = None,
             send_guard: Callable[[], float | None] | None = None,
             observer: Callable[[TransportProgress], None] | None = None,
             prepare_only: bool = False, capture=None,
             accepted: PreparedPlan | None = None) -> TaskResult | ContextPlan | RequestState | PreparedPlan:
        from .operation_journal import current_lease
        lease = current_lease()
        if accepted is not None and (not lease or lease.root_id != request.request_id or lease.kind != "request"):
            raise InputError("Нет права исполнения зарезервированного запроса")
        strict = prepare_only or accepted is not None
        specs = range_specs(request)
        if type(request.stream) is not bool:
            raise InputError("stream должен быть логическим значением")
        if any(type(value) is not bool for value in (request.include_history, request.search, request.search_all_sessions)):
            raise InputError("Флаги истории и поиска должны быть логическими значениями")
        if type(request.history_summary) not in (bool, str):
            raise InputError("history_summary должен быть флагом или текстом")
        if request.history_summary_level is not None:
            if request.history_summary_level not in LEVELS:
                raise InputError("history_summary_level должен быть одним из: " + ", ".join(LEVELS))
            if request.history_summary is not True:
                raise InputError("history_summary_level требует history_summary=True")
        if type(request.search_limit) is not int or not 1 <= request.search_limit <= 1000:
            raise InputError("search_limit должен быть целым числом от 1 до 1000")
        def ids(values):
            if not isinstance(values, (tuple, list)):
                raise InputError("Закрепления и исключения должны быть списками UUID")
            return tuple(dict.fromkeys(parse_id(uid, "UUID фрагмента") for uid in values))
        pinned, excluded = ids(request.search_pin), ids(request.search_exclude)
        if set(pinned) & set(excluded):
            raise InputError("Нельзя одновременно закрепить и исключить фрагмент")
        vector_search = request.semantic is not None or request.embedding_profile is not None
        if request.semantic is not None:
            if not isinstance(request.semantic, SemanticQuery) or not isinstance(
                    request.semantic.profile, EmbeddingProfile):
                raise InputError("Ожидается подготовленный SemanticQuery.")
            request.semantic.profile.validate()
        if not request.search and (request.search_all_sessions or pinned or excluded
                                   or request.search_limit != 20 or vector_search):
            raise InputError("Настройки поиска требуют --search")
        if request.embedding_profile is not None:
            if request.dry_run:
                raise InputError("Для dry-run передайте подготовленный SemanticQuery без обращения к API.")
            if request.semantic is not None:
                raise InputError("Укажите только semantic или embedding_profile.")
            if not isinstance(request.embedding_profile, str) or not request.embedding_profile.strip():
                raise InputError("Нужно имя профиля эмбеддингов.")
        elif request.search_mode != "hybrid" or request.search_rerank is not False:
            raise InputError("Настройки режима требуют embedding_profile; для semantic задайте их в SemanticQuery.")
        if request.search_all_sessions and not request.include_history:
            raise InputError("Поиск по диалогам требует include_history=True")
        if request.no_files and (request.project is not None or request.files or request.add):
            raise InputError('--no-files нельзя совмещать с --project, --files и --add')
        if request.task is not None and request.task_file is not None:
            raise InputError('Укажите только task или task_file')
        if request.request_id is not None and not isinstance(request.request_id, UUID):
            raise InputError("request_id должен быть UUID")
        execution = self._execution if prepare_only and self._execution else self._resolve_execution(request)
        if execution is None and request.request_id is not None:
            raise InputError("Для UUID запроса требуется привязанный диалог в БД")
        request_id = None
        snapshots = False
        if execution is not None:
            project, session, previous = execution.load(None if request.dry_run or accepted else request.request_id)
            if previous is not None:
                return previous
            root = Path(project.root_path)
            label = "новый" if request.new_session else str(session.info.id)
            self._log(f"[session] проект {project.id} | диалог {label}")
            if not root.is_absolute():
                raise InputError("Для проекта требуется абсолютный путь")
            old_files = {} if request.no_files else self._stored_files(session, root)
            if not request.dry_run or capture is not None:
                request_id = request.request_id or uuid4()
                snapshots = project.snapshot_enabled
        else:
            path = self.base_dir / 'sessions' / 'session.json'
            session = Session.new(path) if request.new_session else Session.load(path, log=self._log)
            root = session.project_root
            old_files = {p: session.hashes.get(str(p)) for p in session.files}

        inherited = not (request.no_files or request.explicit_selection or request.files
                         or specs or request.project is not None)
        catalog, selected_ranges = self._resolve_ranges(specs, session, root, inherited)

        profile = load_profile(request.model, config_dir(self.base_dir) / 'models.yaml',
                               env_file=self.base_dir / '.env', context=request.context,
                               preset=request.preset)
        profile = _configured(profile, request)
        if request.workflow_step or strict or (execution is not None and execution.coordinated):
            from .workflow_routing import profile_fingerprint
            fingerprint = profile_fingerprint(profile)
        if request.workflow_step or strict:
            from .context_manager import require_local_tokenizer
            require_local_tokenizer(profile.tokenizer)
        key_guard = None
        keys = profile.api_key_env
        if request.semantic is not None and request.semantic.profile.api_key_env:
            keys = tuple(name for name in (keys, request.semantic.profile.api_key_env) if name)
        if (strict or selected_ranges or request.workflow_step or vector_search
                or getattr(profile, "_has_embedding_profiles", False)):
            key_guard = IndexKeyPolicy(self.base_dir, keys)
            keys, key_stamp = key_guard.snapshot()
        policy = FilePolicy(keys)
        if profile.preset is not None:
            policy.check_text(profile.preset, 'имя пресета')
        self._log(f'[profile] {profile.name}, model={profile.model}, context={profile.context}, '
                  f'preset={profile.preset or "—"}')
        prompt_name, prompt = PromptCatalog(self.base_dir, policy).load(request.prompt)
        if request.task is None:
            path = Path(request.task_file) if request.task_file is not None else self.base_dir / 'task.md'
            task = self._read_required(path, policy)
        else:
            task = request.task.strip()
            if not task:
                raise InputError('Текст задачи пуст')

        if request.no_files:
            files = None
            self._log('[files] Файлы не читаются и не отправляются')
        else:
            if strict:
                # В обычном Python/CLI разрешён явный внешний выбор. Новый контракт
                # подготовки ограничен проектом, включая унаследованный набор.
                if any(not isinstance(items, (tuple, list)) for items in (request.files, request.add)):
                    raise InputError("Передайте списки файлов")
                paths = list(old_files) if inherited else list(request.files)
                if request.project is not None:
                    paths.append(request.project)
                for item in (*paths, *request.add):
                    if not isinstance(item, (str, Path)):
                        raise InputError("Недопустимый путь")
                    path = root / item
                    if ".." in path.parts or not path.is_relative_to(root):
                        raise InputError("Нельзя выбирать материалы вне проекта")
            files, root = self._select_files(request, list(old_files) if inherited else [],
                                             root, policy, execution is not None)
            if specs:
                if selected_ranges.keys() & set(files):
                    raise InputError("Нельзя выбрать вместе файл целиком и его строки")
                files.extend(selected_ranges)
            elif selected_ranges and any(policy.require(root / name) in selected_ranges for name in request.add):
                raise InputError("Нельзя добавить целиком файл с сохранённым диапазоном")
            if strict and any(not path.is_relative_to(root) for path in files):
                raise InputError("Нельзя выбирать материалы вне проекта")
        search_request = None
        if request.search:
            stored = isinstance(session, SessionState)
            database = self._database if stored and not self._external_uow else None
            pid = session.info.project_id if stored else None
            sid = session.info.id if stored and not request.new_session else None

            def load_query():
                from .search_index import SearchIndex
                if database is None:
                    raise InputError("Для семантического поиска требуется диалог SQLite 0006.")
                try:
                    with SearchIndex(database, base_dir=self.base_dir, api_key_env=keys) as index:
                        return index.prepare_semantic(
                            pid, task, request.embedding_profile, session_id=sid,
                            mode=request.search_mode, rerank=request.search_rerank,
                            task_path=path if request.task is None else None,
                            explicit_request_id=request.request_id is not None)
                except (OSError, ValueError) as exc:
                    if isinstance(exc, InputError):
                        raise
                    raise InputError("Не удалось подготовить семантический запрос.") from None

            search_request = SearchRequest(
                database, self.base_dir, pid, sid, task,
                include_files=not request.no_files, include_history=request.include_history,
                all_sessions=request.search_all_sessions, limit=request.search_limit,
                pinned=pinned, excluded=excluded, api_key_env=keys,
                semantic=request.semantic,
                query_loader=load_query if request.embedding_profile is not None else None,
            )
        summary = None
        if request.include_history and request.history_summary:
            if request.history_summary is True:
                summary = prepare_summary(session, execution, root, request.no_files, profile.api_key_env,
                                          request.history_summary_level or DEFAULT_LEVEL)
            else:
                # Текст пользователя не доказывает покрытие ни одной пары.
                summary = HistorySummary(request.history_summary)
        plan, data = self._build_plan(profile, prompt, task, session, files, policy, root,
                                      old_files, request_id, snapshots, prompt_name, request.include_history,
                                      search_request, summary, stream=request.stream, selected_ranges=selected_ranges)
        if request.workflow_step or strict:
            plan.profile_fingerprint = fingerprint
        if isinstance(session, SessionState):
            plan.project_id = session.info.project_id
            if not (request.new_session and request.dry_run):
                plan.session_id = session.info.id
        # Публичный план не является изменяемым хранилищем транспорта, бюджета
        # или тарифа. Сохраняем отдельный канонический снимок до обработчиков.
        wire = [dict(message) for message in data.messages]
        expected_plan = deepcopy(plan)
        canonical_search = data.metadata.search

        def sanitize_search():
            nonlocal canonical_search
            if search_request is None or canonical_search is None:
                return True
            # Порядок семантической выдачи сверяется с исходным набором,
            # а не с уже обезличенным планом. Подробности не восстанавливаем.
            detailed = data.decision_hits if vector_search else tuple(
                hit for hit in data.decision_hits if hit.id in canonical_search.detailed_ids)
            validation = search_request.validate(data.verification_hits, detailed)
            canonical_search = canonical_search.redact(validation.invalid)
            # Обезличивание монотонно: вернувшийся доступ не возвращает
            # подробности отозванного кандидата в текущей попытке.
            plan.search = expected_plan.search = canonical_search
            return validation.selected_ok

        def final_search():
            nonlocal canonical_search
            # Ответ уже может быть получен. Не отменяем его из-за поздней
            # правки, но проверяем разрешённость записываемых подробностей.
            try:
                sanitize_search()
            except Exception:
                # При неожиданной невозможности проверки не раскрываем
                # сведения; успешный ответ всё равно должен сохраниться.
                if canonical_search is not None:
                    canonical_search = canonical_search.redact(canonical_search.detailed_ids)
                    plan.search = expected_plan.search = canonical_search
            return canonical_search

        # Доступ проверяется независимо от того, удалось ли сжать историю.
        prompt_path = self.base_dir / "prompts" / f"{prompt_name}.md"
        task_path = None
        if request.task is None:
            task_path = Path(request.task_file) if request.task_file is not None else self.base_dir / "task.md"
        inputs = [prompt_path] if task_path is None else [prompt_path, task_path]
        revisions = list(data.manual_hashes)
        if plan.summary_pairs:
            revisions.extend((root / name, digest) for name, digest in summary.source_hashes)
        revisions.extend((root / hit.path, hit.source_sha256) for hit in data.verification_hits if hit.path)
        expected_sources = tuple(dict.fromkeys(revisions))
        check_content = strict or bool(selected_ranges) or search_request is not None or request.history_summary is True

        def verify_inputs():
            latest = FilePolicy(profile.api_key_env)
            _, current_prompt = PromptCatalog(self.base_dir, latest).load(prompt_name)
            if sha256(current_prompt.encode("utf-8")).hexdigest() != data.metadata.instruction_sha256:
                raise ContextChanged("Инструкция изменена")
            if task_path is not None:
                text = latest.require(task_path).read_text("utf-8-sig").strip()
                latest.check_text(text, "задача")
                if text != task:
                    raise ContextChanged("Задача изменена")

        def verify_context(*, delayed=False):
            try:
                if plan != expected_plan:
                    raise ContextChanged("План изменён")
                stamps = {}
                if check_content or delayed:
                    initial = FilePolicy(profile.api_key_env)
                    for path, _ in expected_sources:
                        stamps[path] = initial.require(path).stat()
                if plan.summary_pairs:
                    verify_summary(summary, session, execution, root, request.no_files, profile.api_key_env)
                if strict or selected_ranges or delayed or search_request is not None or plan.summary_pairs:
                    if execution is not None and not plan.summary_pairs:
                        current_project, current_state, _ = execution.load(None)
                        if Path(current_project.root_path) != root or current_state.info.revision != session.info.revision:
                            raise ContextChanged("Проект или диалог изменился")
                        expected = {msg.id: msg for msg in session.messages if msg.id in data.metadata.message_ids}
                        actual = {msg.id: msg for msg in current_state.messages if msg.id in expected}
                        if actual != expected:
                            raise ContextChanged("История изменилась")
                    if search_request is not None or plan.summary_pairs:
                        for path, digest in data.manual_hashes:
                            if current_source(path, profile.api_key_env).sha256 != digest:
                                raise ContextChanged("Файл изменён")
                    if not sanitize_search():
                        raise ContextChanged("Поисковые материалы изменились")
                if key_guard is not None:
                    key_guard.ensure_current(keys, key_stamp)
                for message in wire:
                    FilePolicy(keys).check_text(message["content"], "контекст запроса")
                if plan.summary_pairs:
                    verify_summary(summary, session, execution, root, request.no_files, profile.api_key_env)
                if check_content or delayed:
                    for selection in selected_ranges.values():
                        expected = ProjectSource(selection.file_id, selection.relative_path, selection.sha256)
                        if catalog._current(file_id=selection.file_id) != [expected]:
                            raise ContextChanged("Изменилась версия выбранного фрагмента")
                    # После чтения истории сверяем байты, даже если длина и время
                    # записи совпали. Повторно декодировать исходники не требуется.
                    for path, digest in expected_sources:
                        checked = FilePolicy(profile.api_key_env).require(path)
                        if checked != path or _file_digest(checked) != digest:
                            raise ContextChanged("Источник изменён во время проверки")
                    if data.manual_hashes and not sanitize_search():
                        raise ContextChanged("Поисковые материалы изменились")
                verify_inputs()
                # Новая политика после всех чтений, в том числе при обычном
                # отборе пар, отказе генератора и повторной попытке транспорта.
                final_policy = FilePolicy(keys)
                for path in inputs:
                    final_policy.require(path)
                for path, _ in expected_sources:
                    if final_policy.require(path) != path or not path.is_file():
                        raise ContextChanged("Изменился путь источника")
                    if path in stamps:
                        before, after = stamps[path], path.stat()
                        if (before.st_ino != after.st_ino or before.st_dev != after.st_dev
                                or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns):
                            raise ContextChanged("Источник изменён во время проверки")
                if key_guard is not None:
                    key_guard.ensure_current(keys, key_stamp)
            except (ValueError, OSError, UnicodeError, TypeError, KeyError):
                final_search()
                raise ContextChanged("Контекст изменился или недоступен. Постройте план заново.") from None
            return canonical_search

        # Финальная проверка всего плана также необходима перед выдачей preview.
        # В обычном ручном режиме сохраняется прежнее одно чтение исходников.
        verify_context()
        for index, (path, selected) in enumerate(zip(plan.files, data.selected_files or (), strict=True), 1):
            label = file_label(path, root, index)
            FilePolicy(profile.api_key_env).check_text(label, "метка файла")
            old = old_files.get(path)
            status = "новый" if old is None else ("изменён" if old != selected.sha256 else "")
            self._log(f'[file] {label}' + (f'  ({status})' if status else ''))
        self._log_plan(plan)
        if request.dry_run:
            self._log('[dry-run] Запрос в API не отправлялся. Сессия не изменена.')
            if prepare_only:
                fresh = load_profile(request.model, config_dir(self.base_dir) / "models.yaml",
                                     env_file=self.base_dir / ".env", context=request.context,
                                     preset=request.preset)
                fresh = _configured(fresh, request)
                if (profile_fingerprint(fresh) != fingerprint
                        or load_tariff(config_dir(self.base_dir) / "pricing.yaml", fresh, policy) != plan.tariff):
                    raise ContextChanged("Изменились модель или тариф. Постройте план заново.")
            verify_context()
            if prepare_only:
                if capture is not None:
                    capture(data)
                return prepared_plan(request, session.info.revision, plan, data, root, FilePolicy(keys))
            return plan

        if accepted is not None:
            actual = prepared_plan(request, session.info.revision, plan, data, root, FilePolicy(keys))
            if not matches_preview(accepted, actual):
                raise ContextChanged("После приёма изменился точный план")

        if before_send is not None:
            timeout = before_send(plan)
            if timeout is not None:
                profile = replace(profile, timeout=min(profile.timeout, max(1, int(timeout))))

        rate_limits: list[RateLimitEvent] = []

        def on_limit(event: RateLimitEvent, attempts: int) -> None:
            active = current_lease()
            if active is not None:
                active.rate_limited()
            rate_limits.append(event)
            host = urlsplit(profile.base_url).hostname
            self._log(f"[retry] {describe(event, attempts)} | сервер={host} | адаптер={profile.provider} | "
                      f"профиль={plan.profile} | модель={plan.model} | режим={plan.context} | "
                      f"окно={plan.usable_context} | резерв={plan.max_output} | вход≈{plan.estimated_tokens}")

        def send(publish_search=None) -> ChatResult:
            active = current_lease()
            def guarded():
                delayed = bool(rate_limits or (active is not None and active.waited))
                verified = verify_context(delayed=delayed)
                if active is not None:
                    active.check()
                    if accepted is not None or request.workflow_step or delayed:
                        fresh = _configured(load_profile(request.model, config_dir(self.base_dir) / "models.yaml",
                            env_file=self.base_dir / ".env", context=request.context, preset=request.preset), request)
                        if (profile_fingerprint(fresh) != fingerprint or
                                load_tariff(config_dir(self.base_dir) / "pricing.yaml", fresh, policy) != plan.tariff):
                            raise ContextChanged("Изменились модель или тариф")
                if publish_search is not None:
                    publish_search(verified)
            guarded()
            actual_profile = profile
            # В одиночном вызове пользовательский callback может изменить
            # источники. Сохраняем прежний порядок: callback, фабрика, сверка.
            if send_guard is not None and not request.workflow_step:
                remaining = send_guard()
                if remaining is not None:
                    actual_profile = replace(profile, timeout=min(profile.timeout, max(1, int(remaining))))
            with observe_rate_limits(on_limit):
                provider = self._provider_factory(actual_profile)
                guarded()
                messages = [dict(message) for message in wire]
                with guard_dispatch(guarded):
                    if active is not None and active.kind == "request":
                        def mark():
                            return active.dispatch(actual_profile, guarded)
                        if getattr(type(provider), "dispatch_at_transport", False) is True:
                            with limit_dispatch_timeout(mark):
                                result = chat_with_progress(provider, messages, stream=request.stream, observer=observer)
                        else:
                            mark()
                            result = chat_with_progress(provider, messages, stream=request.stream, observer=observer)
                    elif request.workflow_step and send_guard is not None:
                        if active is not None:
                            active.acquire(actual_profile)
                            guarded()
                        if getattr(type(provider), "dispatch_at_transport", False) is True:
                            # Адаптер проверит срок, отмену и маршрут после
                            # сборки запроса, непосредственно перед транспортом.
                            with limit_dispatch_timeout(send_guard):
                                result = chat_with_progress(provider, messages, stream=request.stream,
                                                            observer=observer)
                        else:
                            # Для подставного или стороннего провайдера без
                            # транспортного хука границей остаётся вход в chat.
                            send_guard()
                            result = chat_with_progress(provider, messages, stream=request.stream,
                                                        observer=observer)
                    else:
                        result = chat_with_progress(provider, messages, stream=request.stream, observer=observer)
                result.usage = result.usage.for_endpoint(profile.provider, profile.model, profile.base_url)
                result.usage = usage_for_tariff(result.usage, data.metadata.tariff)
                return result

        if isinstance(session, SessionState):
            assert execution is not None
            self._log(f'[request] UUID {request_id} | диалог {session.info.id}')
            def perform(_lease=None):
                try:
                    return execution.execute(data, session, task, policy, send, rate_limits,
                                             context_guard=verify_context,
                                             final_search=final_search if search_request is not None
                                             and search_request.database is not None else None)
                finally:
                    if lease and lease.kind != "request":
                        lease.release()

            if lease is None and execution.coordinated:
                from .coordination import Coordinator
                response = Coordinator(self).run_request(data, session, execution.new_session, plan, perform)
            else:
                response = perform()
            if isinstance(response, RequestState):
                return response
        else:
            response = send()
        # Даже если вызывающий продолжил менять переданный callback план,
        # результат и экспорт используют снимок подготовленного запроса.
        plan = expected_plan
        if not response.content.strip():
            raise RuntimeError(f'Пустой ответ модели: {response.finish_reason}. Сессия не изменена. '
                               'Если reason=length, увеличьте max_output в профиле.')
        if response.finish_reason == 'length':
            self._log('[warn] Ответ оборван по max_output. Увеличьте max_output в профиле.')

        if isinstance(session, SessionState):
            if accepted is not None or (lease and lease.channel == "web"):
                return TaskResult(plan, response.content, response.finish_reason, response.usage,
                                  response.elapsed, None, None, None, request_id, plan.project_id, plan.session_id,
                                  calculate_cost(response.usage, plan.tariff))
            try:
                output = self._export(plan, response, str(request_id))
            except OSError:
                output = None
                self._log(f'[warn] Ответ {request_id} сохранён в БД. Экспорт Markdown не выполнен.')
            return TaskResult(plan, response.content, response.finish_reason, response.usage,
                              response.elapsed, output, None, None, request_id, plan.project_id, plan.session_id,
                              calculate_cost(response.usage, plan.tariff))

        session.project_root = root
        if files is not None:
            session.files = files
        for sent, selected in zip(plan.files, data.selected_files or (), strict=True):
            session.hashes[str(sent)] = selected.sha256
        return self._save(session, plan, task, response)

    def _display(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.base_dir))
        except ValueError:
            return str(path)

    def _read_required(self, path: Path, policy: FilePolicy) -> str:
        path = policy.require(path)
        if not path.is_file():
            raise InputError(f'Файл не найден: {path}')
        text = path.read_text('utf-8-sig').strip()
        if not text:
            raise InputError(f'Файл пуст или содержит только пробелы: {path}. Введите текст и сохраните файл.')
        self._log(f'[input] {self._display(path)}: {len(text)} символов')
        return text

    def _resolve_ranges(self, specs, session, root, inherited) -> tuple[ProjectFiles | None, dict[Path, SelectedFile]]:
        """Новый ручной выбор заменяет старый. При наследовании проверяем и прежнее имя."""
        previous = {}
        if inherited and isinstance(session, SessionState):
            specs = {}
            for selection in session.selected_files:
                if selection.ranges:
                    if (not selection.file_id or selection.root_path is not None
                            or selection.file_id in previous):
                        raise InputError("Недопустимый сохранённый фрагмент")
                    previous[selection.file_id] = selection.relative_path
                    specs[selection.file_id] = selection.sha256, selection.ranges
        if not specs:
            return None, {}
        if not isinstance(session, SessionState):
            raise InputError("Для диапазонов требуется проект SQLite")
        catalog = self._project_files(session.info.project_id)
        if catalog.root != root:
            raise ContextChanged("Корень проекта изменился")
        selected = {}
        for uid, (digest, ranges) in specs.items():
            item, _ = catalog._get(uid)
            path = root / item.path
            if digest != item.sha256 or path in selected or previous.get(uid, item.path) != item.path:
                raise InputError("Версия исходника изменилась или выбор неоднозначен")
            selected[path] = SelectedFile(item.path, digest, ranges=ranges, file_id=uid)
        return catalog, selected

    @staticmethod
    def _stored_files(state: SessionState, root: Path) -> dict[Path, str | None]:
        files = {}
        for item in state.selected_files:
            base = Path(item.root_path) if item.root_path else root
            relative = Path(item.relative_path)
            if (not base.is_absolute() or relative.anchor or ".." in relative.parts
                    or item.relative_path.startswith("[внешний файл ")):
                raise InputError("Недопустимый путь в наборе диалога")
            files[base / relative] = item.sha256
        return files

    def _select_files(self, request: TaskRequest, previous: list[Path], root: Path | None,
                      policy: FilePolicy, stored: bool) -> tuple[list[Path], Path | None]:
        if isinstance(request.files, (str, Path)) or isinstance(request.add, (str, Path)):
            raise InputError('Для files и add передайте список путей')
        def absolute(value: str | Path) -> Path:
            return root / value if stored and root is not None else Path(value)

        project = (policy.require(absolute(request.project), directory=True)
                   if request.project is not None else None)
        if project is not None or request.files:
            if project is not None and not project.is_dir():
                raise InputError(f'Папка не найдена: {project}')
            if stored and project and not project.is_relative_to(root):
                raise InputError("Папка --project находится вне выбранного проекта")
            file_set = (scan_project(project, policy=policy, log=self._log) if project else [])
            file_set.extend(absolute(p) for p in request.files)
            if not stored:
                root = project
            source = 'новый набор'
        else:
            file_set = list(previous)
            source = 'набор из сессии' if file_set else 'набор пуст'
        file_set.extend(absolute(p) for p in request.add)
        file_set = list(dict.fromkeys(policy.require(Path(p)) for p in file_set))

        for path in file_set:
            if not path.is_file():
                raise InputError(f'Файл из набора не найден: {path}. Задайте набор заново через --project или --files.')

        # Пустой выбор не задаёт корень проекта для диалога JSON.
        if root is None and file_set:
            root = self.base_dir if all(p.is_relative_to(self.base_dir) for p in file_set) else common_root(file_set)

        self._log(f'[files] {source}: {len(file_set)}')
        return file_set, root

    def _build_plan(self, profile: ModelProfile, system_prompt: str, task: str,
                    session: Session | SessionState, send: list[Path] | None, policy: FilePolicy,
                    root: Path | None, old_files: dict[Path, str | None], request_id: UUID | None,
                    snapshots: bool, prompt_name: str, include_history: bool,
                    search_request: SearchRequest | None = None,
                    history_summary: HistorySummary | None = None, *,
                    stream: bool = False,
                    selected_ranges: dict[Path, SelectedFile] | None = None) -> tuple[ContextPlan, RequestData]:
        history = session.transport_history() if isinstance(session, Session) else session
        tariff = load_tariff(config_dir(self.base_dir) / 'pricing.yaml', profile, policy)
        data = prepare_request(profile=profile, instruction=system_prompt, task=task, tariff=tariff,
                               history=history, files=send, root=root,
                               request_id=request_id, snapshot_enabled=snapshots,
                               policy=policy, log=self._log, prompt_name=prompt_name, include_history=include_history,
                               search_request=search_request, history_summary=history_summary, stream=stream,
                               selected_ranges=selected_ranges)
        send = list(send or ())
        meta = data.metadata
        costs = meta.tokens_by_section
        url = urlsplit(profile.base_url)
        endpoint = url._replace(netloc=url.netloc.rsplit('@', 1)[-1], query='', fragment='').geturl()
        plan = ContextPlan(
            profile.name, profile.model, endpoint, [dict(message) for message in data.messages], send, sum(costs.values()),
            meta.prompt_budget, dict(costs), context=meta.context, preset=meta.preset,
            usable_context=meta.usable_context, max_output=meta.max_output, parameters=deepcopy(data.parameters),
            history_pairs_included=meta.history_pairs_included, history_pairs_skipped=meta.history_pairs_skipped,
            history_message_ids=meta.message_ids, tariff=meta.tariff,
            prompt_name=prompt_name, instruction_sha256=meta.instruction_sha256,
            instruction_tokens=costs["system"], context_window=profile.context_window,
            source_hashes=tuple(item.sha256 for item in data.selected_files or ()), provider=profile.provider,
            file_ranges=tuple((item.relative_path, first, last) for item in data.selected_files or ()
                              for first, last in item.ranges),
            search=meta.search,
            summary_pairs=meta.history_summary["covered_messages"] // 2 if meta.history_summary else 0,
            summary_sha256=meta.history_summary["sha256"] if meta.history_summary else None,
            summary_level=(meta.history_summary["level"]
                           if meta.history_summary and meta.history_summary["covered_messages"] else None),
            prepared_file_count=len({fragment.relative_path for fragment in data.fragments}), stream=stream,
        )
        return plan, data

    def _log_plan(self, plan: ContextPlan) -> None:
        self._log(f'[request] {plan.base_url} | {plan.model} | сообщений: {len(plan.messages)} | '
                  f'файлов: {plan.material_file_count}')
        # В журнале не показываем содержимое стоп-последовательностей.
        params = dict(plan.parameters)
        params.update(params.pop("extra_body", {}))
        if "stop" in params:
            params["stop"] = "задано"
        if "response_format" in params:
            params["response_format"] = params["response_format"]["type"]
        self._log('[generation] ' + ', '.join(f'{key}={value}' for key, value in sorted(params.items())))
        self._log(f'[context] рабочий лимит {plan.usable_context:,}, резерв ответа {plan.max_output:,}, '
                  f'бюджет входа {plan.prompt_budget:,}')
        if plan.summary_sha256:
            self._log(f'[history] резюме охватывает пар: {plan.summary_pairs}'
                      + (f', уровень: {plan.summary_level}' if plan.summary_level else ''))
        self._log(f'[history] пар в диалоге: {plan.history_pairs_total}, '
                  f'включено: {plan.history_pairs_included}, пропущено: {plan.history_pairs_skipped - plan.summary_pairs}')
        self._log(f'[prompt] {plan.prompt_name} | SHA-256={plan.instruction_sha256} | '
                  f'оценка ≈{plan.instruction_tokens:,} токенов')
        if plan.search is not None:
            search = plan.search
            channel = "FTS5 + имена/связи" if search.fts_available else (
                "имена/связи" if search.status == "ready" else search.message)
            if search.version.startswith("selection-3:"):
                mode = search.version.split(":")[1]
                channel = mode if mode.startswith("semantic") else f"{mode} + {channel}"
            self._log(f"[search] {channel} | включено {sum(d.included for d in search.decisions)}, "
                      f"исключено {sum(not d.included for d in search.decisions)}")
            if search.status == "ready" and search.message:
                self._log(f"[search] {search.message}")
            for decision in search.decisions:
                origin = decision.path or (f"диалог {decision.session_id}, сообщение {decision.sequence_number}"
                                           if decision.session_id else "")
                coords = (f"строки {decision.start_line}-{decision.end_line}:{decision.start_column}"
                          if decision.start_line is not None else
                          f"символы {decision.start_char}-{decision.end_char}" if decision.start_char is not None else "")
                self._log(f"[search] {decision.chunk_id} {origin} {coords} | {decision.explanation} "
                          f"| ≈{decision.estimated_tokens} токенов | {', '.join(decision.reasons)}"
                          + (f" | SHA-256={decision.source_sha256}" if decision.source_sha256 else ""))
        costs = plan.tokens_by_section
        self._log(f'[budget] инструкция ≈{costs["system"]:,}, история ≈{costs["history"]:,}, '
                  f'материалы ≈{costs["materials"]:,}, задача ≈{costs["task"]:,}, '
                  f'итого ≈{plan.estimated_tokens:,}, остаток ≈{plan.remaining_tokens:,} токенов')

    def _save(self, session: Session, plan: ContextPlan, task: str, res: ChatResult) -> TaskResult:
        answer, reason = res.content, res.finish_reason
        stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S_%f') + '_' + uuid4().hex
        labels = [file_label(p, session.project_root, i) for i, p in enumerate(plan.files, 1)]
        cost = calculate_cost(res.usage, plan.tariff)
        billing = dict(usage_details=usage_record(res.usage, calculate_cost_details(res.usage, plan.tariff).reason))
        if plan.tariff is not None:
            billing.update(tariff=asdict(plan.tariff), cached_tokens=res.usage.cached, cost_usd_nano=cost)
        session.add_turn(task, labels, answer,
                         source_hashes=list(plan.source_hashes),
                         project_root_sha256=sha256(str(session.project_root).encode()).hexdigest(),
                         profile=plan.profile, model=plan.model,
                         finish_reason=reason, usage=res.usage.legacy_json(), **billing)
        backup = session.save(stamp)
        if backup:
            self._log(f'[backup] {backup}')

        try:
            out = self._export(plan, res, stamp)
        except OSError:
            self._log('[warn] Ответ сохранён в JSON. Экспорт Markdown не выполнен.')
            out = None
        return TaskResult(plan, answer, reason, res.usage, res.elapsed, out, session.path, backup, cost_usd_nano=cost)

    def _export(self, plan: ContextPlan, res: ChatResult, stamp: str) -> Path:
        out = self.base_dir / 'outputs' / f'answer_{stamp}.md'
        answer = StoredAnswer(plan.profile, plan.model, res.content, res.finish_reason,
                              request_stats(res, plan.tariff), plan.material_file_count, plan.estimated_tokens,
                              plan.tariff, res.usage.cached)
        return write_answer(out, answer, elapsed_seconds=res.elapsed if plan.session_id is None else None)
