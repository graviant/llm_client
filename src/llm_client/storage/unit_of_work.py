"""Управление одной транзакцией независимо от реализации хранилища."""
from __future__ import annotations

from collections.abc import Callable
from types import TracebackType

from .contracts import (
    ContextRepository, ProjectRepository, RequestRepository, SessionRepository, Transaction,
)


class ManagedUnitOfWork:
    """Фабрика открывает транзакцию при входе и отвечает за сбои открытия."""

    def __init__(self, begin: Callable[[], Transaction]):
        self._begin = begin
        self._transaction: Transaction | None = None
        self._used = False

    def __enter__(self) -> ManagedUnitOfWork:
        if self._used:
            raise RuntimeError("Для новой транзакции создайте новую единицу работы")
        self._used = True
        self._transaction = self._begin()
        return self

    def _active(self) -> Transaction:
        if self._transaction is None:
            raise RuntimeError("Нет активной транзакции")
        return self._transaction

    @property
    def projects(self) -> ProjectRepository:
        return self._active().projects

    @property
    def sessions(self) -> SessionRepository:
        return self._active().sessions

    @property
    def requests(self) -> RequestRepository:
        return self._active().requests

    @property
    def contexts(self) -> ContextRepository:
        return self._active().contexts

    def commit(self) -> None:
        transaction = self._active()
        try:
            transaction.commit()
        except BaseException:
            self.rollback()
            raise
        self._transaction = None
        transaction.close()

    def rollback(self) -> None:
        transaction = self._active()
        self._transaction = None
        try:
            transaction.rollback()
        finally:
            transaction.close()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        if self._transaction is not None:
            self.rollback()
