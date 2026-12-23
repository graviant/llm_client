"""Выполнение одного запроса в заранее привязанном диалоге без зависимости от ORM."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from uuid import UUID, uuid4

from .file_policy import FilePolicy
from .preparation import RequestData, request_stats
from .providers.base import ChatResult, RateLimitEvent
from .providers.retry import RateLimitExceeded
from .storage import UnitOfWorkFactory
from .storage.entities import Message, Project, RequestState, RequestStatus as Status, SessionState


@dataclass(frozen=True)
class StoredSession:
    project_id: UUID
    session_id: UUID


def _now() -> datetime:
    return datetime.now(timezone.utc)


class SessionExecution:
    """Все данные конкретного запуска локальны. Каждый блок открывает свою транзакцию."""

    def __init__(self, factory: UnitOfWorkFactory, binding: StoredSession,
                 new_session: SessionState | None = None):
        self.factory = factory
        self.binding = binding
        self.new_session = new_session

    def _existing(self, work, request_id: UUID | None) -> RequestState | None:
        existing = work.requests.get(request_id) if request_id is not None else None
        if existing is not None and existing.session_id != self.binding.session_id:
            owner = work.sessions.get_info(existing.session_id)
            if self.new_session is None or owner is None or owner.project_id != self.binding.project_id:
                raise ValueError("UUID запроса принадлежит другому диалогу")
        return existing

    def load(self, request_id: UUID | None) -> tuple[Project, SessionState, RequestState | None]:
        with self.factory() as work:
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
        if state is None:
            raise ValueError("Запрос не найден")
        current = self._finish(state, status)
        # Между чтением и условной записью исполнитель мог перейти в RUNNING.
        if state.status == Status.PENDING and current.status == Status.RUNNING:
            return self._finish(current, status)
        return current

    def _finish(self, state: RequestState, status: Status, code: str | None = None,
                response: ChatResult | None = None) -> RequestState:
        final = replace(state, status=status, finished_at=_now(), error_code=code)
        if response is not None:
            final = replace(final, stats=request_stats(response, state.tariff),
                            cached_tokens=response.usage.cached, finish_reason=response.finish_reason)
        with self.factory() as work:
            if work.requests.transition(state.status, final):
                work.commit()
                return final
            return self._current(work, state.id)

    @staticmethod
    def _current(work, request_id: UUID) -> RequestState:
        current = work.requests.get(request_id)
        if current is None:
            raise RuntimeError("Зарегистрированный запрос не найден")
        return current

    def execute(self, data: RequestData, history: SessionState, task: str, policy: FilePolicy,
                send: Callable[[], ChatResult], rate_limits: list[RateLimitEvent]) -> ChatResult | RequestState:
        request = data.request
        if request is None:
            raise ValueError("Нет подготовленного запроса")
        with self.factory() as work:
            if self.new_session is not None:
                # Сессия появляется только вместе с PENDING. При гонке откат удалит лишнюю запись.
                work.sessions.create(self.new_session)
                previous = self._existing(work, request.id)
                if previous is not None:
                    return previous
            pending, created = work.requests.reserve(request, _now())
            if not created:
                return pending
            work.commit()

        running = replace(pending, status=Status.RUNNING, started_at=_now())
        try:
            with self.factory() as work:
                if not work.requests.transition(Status.PENDING, running):
                    return self._current(work, request.id)
                blobs = {digest: work.contexts.get_or_create_blob(request.project_id, digest, raw)
                         for digest, raw in data.snapshots.items()}
                fragments = tuple(replace(f, blob_id=blobs.get(f.sha256)) for f in data.fragments)
                work.contexts.add(request.id, fragments)
                work.commit()
        except Exception:
            self._finish(pending, Status.FAILED, "context_error")
            raise

        # Включая создание провайдера и получение полного ответа, соединение не занято.
        try:
            try:
                response = send()
            finally:
                if rate_limits:
                    running = replace(running, rate_limits=tuple(rate_limits))
            if not isinstance(response.content, str):
                raise ValueError("Провайдер не вернул текст ответа")
        except RateLimitExceeded as exc:
            self._finish(running, Status.FAILED, f"http_429_{exc.event.reason}")
            raise
        except KeyboardInterrupt:
            self._finish(running, Status.INTERRUPTED)
            raise
        except Exception:
            self._finish(running, Status.FAILED, "provider_error")
            raise

        try:
            policy.check_text(response.finish_reason or "", "причина завершения")
            policy.check_text(response.content, "ответ модели")
        except ValueError:
            self._finish(running, Status.FAILED, "blocked_response")
            raise
        if not response.content.strip():
            self._finish(running, Status.FAILED, "empty_response", response)
            raise RuntimeError("Пустой ответ модели. История не изменена.")

        try:
            final = replace(running, status=Status.COMPLETED, finished_at=_now(),
                            stats=request_stats(response, running.tariff), cached_tokens=response.usage.cached,
                            finish_reason=response.finish_reason)
            number = history.messages[-1].sequence_number + 1 if history.messages else 1
            question = Message(uuid4(), number, "user", task, pending.created_at, request.id)
            answer = Message(uuid4(), number + 1, "assistant", response.content, final.finished_at, request.id)
            with self.factory() as work:
                if not work.requests.transition(Status.RUNNING, final):
                    return self._current(work, request.id)
                work.sessions.append_turn(request.session_id, request.revision,
                                          question, answer, data.selected_files)
                work.commit()
        except Exception:
            # Прежняя транзакция уже откатилась. Поздняя ошибка не меняет конечный статус.
            self._finish(running, Status.FAILED, "completion_error")
            raise
        return response
