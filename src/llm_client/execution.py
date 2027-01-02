"""Выполнение одного запроса в заранее привязанном диалоге без зависимости от ORM."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from uuid import UUID, uuid4

from .file_policy import ContextChanged, FileBlocked, FilePolicy
from .preparation import RequestData, request_stats
from .providers.base import ChatResult, RateLimitEvent, Usage
from .providers.retry import RateLimitExceeded
from .operation_journal import CoordinationError, current_lease
from .storage import UnitOfWorkFactory
from .storage.entities import Message, Project, RequestState, RequestStatus as Status, SearchPlan, SessionState


@dataclass(frozen=True)
class StoredSession:
    project_id: UUID
    session_id: UUID


def _now() -> datetime:
    return datetime.now(timezone.utc)


def pending_request(request):
    """Не раскрывать поисковые координаты до повторной проверки прав."""
    metadata = request.plan_metadata
    search = metadata.search
    if search is not None:
        search = search.redact(search.detailed_ids, reason="pending_verification")
    return replace(request, plan_metadata=replace(metadata, history_summary=None, search=search))


def _guard(work):
    from .storage.database import reservation_connection
    from .storage.repositories import SQLRequestRepository
    if isinstance(work.requests, SQLRequestRepository):
        # Проверка схемы сама читает SQLite. В транзакции записи надо получить
        # право писателя до этого чтения, иначе второй финал теряет снимок WAL.
        reservation_connection(work.requests.db)
    lease = current_lease()
    if lease is not None:
        db = work.requests.db
        lease.owned(db)
    return lease


def _with_blocked_metrics(state: RequestState, response: ChatResult) -> RequestState:
    """Для учёта отказа не переносим текст, finish_reason или сырые поля SDK."""
    usage = response.usage
    counts = {}
    invalid = bool(usage.invalid_fields or usage.raw_conflicts)
    for name in ("prompt", "completion", "total", "reasoning", "cached", "tool_tokens", "observed_minimum"):
        value = getattr(usage, name)
        if value is not None and (type(value) is not int or not 0 <= value < 2**63):
            value, invalid = None, True
        counts[name] = value
    adapter = usage.adapter if usage.adapter in ("openai_compat", "gemini_native") else "legacy"
    safe = Usage(**counts, adapter=adapter, requires_reported_total=bool(usage.requires_reported_total),
                 invalid_fields=("invalid_usage",) if invalid else ())
    elapsed = response.elapsed
    valid_time = type(elapsed) in (int, float) and 0 <= elapsed < 2**63 / 1000
    stats = request_stats(ChatResult("", None, safe, elapsed=elapsed if valid_time else 0), state.tariff)
    if not valid_time:
        stats = replace(stats, elapsed_ms=None)
    return replace(state, stats=stats, cached_tokens=safe.cached, finish_reason=None)


class SessionExecution:
    """Все данные конкретного запуска локальны. Каждый блок открывает свою транзакцию."""

    def __init__(self, factory: UnitOfWorkFactory, binding: StoredSession,
                 new_session: SessionState | None = None):
        self.factory = factory
        self.binding = binding
        self.new_session = new_session
        self.coordinated = False

    def _existing(self, work, request_id: UUID | None) -> RequestState | None:
        existing = work.requests.get(request_id) if request_id is not None else None
        if existing is not None and existing.session_id != self.binding.session_id:
            owner = work.sessions.get_info(existing.session_id)
            if self.new_session is None or owner is None or owner.project_id != self.binding.project_id:
                raise ValueError("UUID запроса принадлежит другому диалогу")
        return existing

    def load(self, request_id: UUID | None) -> tuple[Project, SessionState, RequestState | None]:
        with self.factory() as work:
            from .storage.database import is_coordinated
            from .storage.repositories import SQLRequestRepository
            if isinstance(work.requests, SQLRequestRepository):
                self.coordinated = is_coordinated(work.requests.db)
            project = work.projects.get(self.binding.project_id)
            session = self.new_session or work.sessions.get(self.binding.project_id, self.binding.session_id)
            if project is None or session is None:
                raise ValueError("Диалог не найден в привязанном проекте")
            return project, session, self._existing(work, request_id)

    def confirm_stopped(self, request_id: UUID, status: Status) -> RequestState:
        """Только после подтверждения отмены или проверки потери исполнителя."""
        if not isinstance(status, Status) or status not in (Status.CANCELLED, Status.INTERRUPTED):
            raise ValueError("Ожидается CANCELLED или INTERRUPTED")
        _, _, state = self.load(request_id)
        if self.coordinated:
            raise ValueError("Используйте отмену или проверку владельца операции")
        if state is None:
            raise ValueError("Запрос не найден")
        current = self._finish(state, status)
        # Между чтением и условной записью исполнитель мог перейти в RUNNING.
        if state.status == Status.PENDING and current.status == Status.RUNNING:
            return self._finish(current, status)
        return current

    def _finish(self, state: RequestState, status: Status, code: str | None = None,
                response: ChatResult | None = None, search_plan: SearchPlan | None = None) -> RequestState:
        final = replace(state, status=status, finished_at=_now(), error_code=code)
        if response is not None:
            final = replace(final, stats=request_stats(response, state.tariff),
                            cached_tokens=response.usage.cached, finish_reason=response.finish_reason)
        with self.factory() as work:
            lease = _guard(work)
            if self._transition(work, state.status, final, search_plan):
                if lease:
                    lease.finish(work.requests.db, final)
                work.commit()
                return final
            return self._current(work, state.id)

    @staticmethod
    def _transition(work, expected, state, search_plan=None, history_summary=None):
        if history_summary is not None:
            return work.requests.transition(expected, state, search_plan=search_plan,
                                            history_summary=history_summary)
        # Старые пользовательские реализации хранилища в ручном режиме
        # продолжают вызываться по прежнему контракту.
        if search_plan is None:
            return work.requests.transition(expected, state)
        return work.requests.transition(expected, state, search_plan=search_plan)

    @staticmethod
    def _current(work, request_id: UUID) -> RequestState:
        current = work.requests.get(request_id)
        if current is None:
            raise RuntimeError("Зарегистрированный запрос не найден")
        return current

    def execute(self, data: RequestData, history: SessionState, task: str, policy: FilePolicy,
                send: Callable[..., ChatResult], rate_limits: list[RateLimitEvent],
                context_guard: Callable[[], SearchPlan | None] | None = None,
                final_search: Callable[[], SearchPlan | None] | None = None) -> ChatResult | RequestState:
        request = data.request
        if request is None:
            raise ValueError("Нет подготовленного запроса")
        summary_info = request.plan_metadata.history_summary
        if summary_info is not None:
            request = replace(request, plan_metadata=replace(request.plan_metadata, history_summary=None))
        stored_search = request.plan_metadata.search
        if final_search is not None and stored_search is not None:
            # Резервируем UUID до проверки, но не сохраняем координаты и
            # имена источников, чья доступность могла измениться после preview.
            stored_search = stored_search.redact(stored_search.detailed_ids, reason="pending_verification")
            request = replace(request, plan_metadata=replace(request.plan_metadata, search=stored_search))
        with self.factory() as work:
            lease = _guard(work)
            if self.new_session is not None and not lease:
                # Сессия появляется только вместе с PENDING. При гонке откат удалит лишнюю запись.
                work.sessions.create(self.new_session)
                previous = self._existing(work, request.id)
                if previous is not None:
                    return previous
            if lease is not None and lease.kind == "request":
                if lease.root_id != request.id:
                    raise CoordinationError("ownership_lost")
                pending = self._current(work, request.id)
                if pending.status != Status.PENDING or pending.session_id != request.session_id:
                    raise CoordinationError("ownership_lost")
            else:
                pending, created = work.requests.reserve(request, _now())
                if not created:
                    return pending
                if lease:
                    lease.bind_request(work.requests.db, request.id)
                work.commit()

        running = replace(pending, status=Status.RUNNING, started_at=_now())
        try:
            # При поиске не записываем снимки или координаты уже отозванного
            # материала даже на стадии PENDING. UUID при этом остаётся занятым.
            verified = context_guard() if context_guard is not None else None
            if final_search is None:
                verified = None
            with self.factory() as work:
                if _guard(work):
                    lease.check(work.requests.db)
                if not self._transition(work, Status.PENDING, running, verified):
                    return self._current(work, request.id)
                blobs = {digest: work.contexts.get_or_create_blob(request.project_id, digest, raw)
                         for digest, raw in data.snapshots.items()}
                fragments = tuple(replace(f, blob_id=blobs.get(f.sha256)) for f in data.fragments)
                work.contexts.add(request.id, fragments)
                if lease:
                    lease.started(work.requests.db)
                work.commit()
            if verified is not None:
                stored_search = verified
        except CoordinationError as error:
            self._finish(pending, Status.CANCELLED if error.code == "cancelled" else Status.FAILED, error.code)
            raise
        except ContextChanged:
            self._finish(pending, Status.FAILED, "context_changed",
                         search_plan=final_search() if final_search else None)
            raise
        except Exception:
            self._finish(pending, Status.FAILED, "context_error",
                         search_plan=final_search() if final_search else None)
            raise

        def publish_search(plan):
            nonlocal stored_search
            if plan is None or plan == stored_search:
                return
            with self.factory() as work:
                _guard(work)
                if not work.requests.update_search(request.id, request.session_id, Status.RUNNING, plan):
                    raise ContextChanged("Запрос больше не выполняется.")
                work.commit()
            stored_search = plan

        # Включая создание провайдера и получение полного ответа, соединение не занято.
        try:
            try:
                response = send(publish_search) if final_search is not None else send()
            finally:
                if rate_limits:
                    running = replace(running, rate_limits=tuple(rate_limits))
            if not isinstance(response.content, str):
                raise ValueError("Провайдер не вернул текст ответа")
        except CoordinationError as error:
            self._finish(running, Status.CANCELLED if error.code == "cancelled" else Status.FAILED, error.code)
            raise
        except ContextChanged:
            self._finish(running, Status.FAILED, "context_changed", search_plan=final_search() if final_search else None)
            raise
        except RateLimitExceeded as exc:
            self._finish(running, Status.FAILED, f"http_429_{exc.event.reason}", search_plan=final_search() if final_search else None)
            raise
        except KeyboardInterrupt:
            self._finish(running, Status.INTERRUPTED, search_plan=final_search() if final_search else None)
            raise
        except Exception:
            self._finish(running, Status.FAILED, "provider_error", search_plan=final_search() if final_search else None)
            raise

        try:
            if response.finish_reason == "content_filter":
                raise FileBlocked("Поставщик заблокировал ответ. История не изменена.")
            policy.check_text(response.finish_reason or "", "причина завершения")
            policy.check_text(response.content, "ответ модели")
            if context_guard is not None and any(item.ranges for item in data.selected_files or ()):
                # Ответ может дословно цитировать фрагмент, доступ к которому
                # отозвали во время транспорта. Сохраняем расход, но не текст.
                try:
                    context_guard()
                except Exception:
                    raise FileBlocked("Нельзя подтвердить доступ к выбранным фрагментам.") from None
        except ValueError:
            self._finish(_with_blocked_metrics(running, response), Status.FAILED, "blocked_response",
                         search_plan=final_search() if final_search else None)
            raise
        if not response.content.strip():
            self._finish(running, Status.FAILED, "empty_response", response, search_plan=final_search() if final_search else None)
            raise RuntimeError("Пустой ответ модели. История не изменена.")

        try:
            final = replace(running, status=Status.COMPLETED, finished_at=_now(),
                            stats=request_stats(response, running.tariff), cached_tokens=response.usage.cached,
                            finish_reason=response.finish_reason)
            number = history.messages[-1].sequence_number + 1 if history.messages else 1
            question = Message(uuid4(), number, "user", task, pending.created_at, request.id)
            answer = Message(uuid4(), number + 1, "assistant", response.content, final.finished_at, request.id)
            if summary_info is not None and context_guard is not None:
                # После ответа сохраняем историю, но не публикуем отозванные сведения.
                try:
                    context_guard()
                except Exception:
                    summary_info = None
            final_metadata = final_search() if final_search else None
            with self.factory() as work:
                _guard(work)
                if not self._transition(work, Status.RUNNING, final, final_metadata, summary_info):
                    return self._current(work, request.id)
                work.sessions.append_turn(request.session_id, request.revision,
                                          question, answer, data.selected_files)
                if lease:
                    lease.finish(work.requests.db, final)
                work.commit()
        except Exception:
            # Прежняя транзакция уже откатилась. Поздняя ошибка не меняет конечный статус.
            self._finish(running, Status.FAILED, "completion_error", search_plan=final_search() if final_search else None)
            raise
        return response
