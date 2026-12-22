"""Адаптер SQLAlchemy для ManagedUnitOfWork."""
from collections.abc import Callable

from sqlalchemy.orm import Session

from .contracts import UnitOfWorkFactory
from .repositories import (
    SQLContextRepository, SQLProjectRepository, SQLRequestRepository, SQLSessionRepository,
    StorageConflict,
)
from .unit_of_work import ManagedUnitOfWork


class SQLAlchemyTransaction:
    """Одна новая Session на блок with, без совместного использования между потоками."""

    def __init__(self, session_factory: Callable[[], Session]):
        self._session = session_factory()
        try:
            self._session.begin()
            self._session.info.update(turns=set(), completed=set())
            self.projects = SQLProjectRepository(self._session)
            self.sessions = SQLSessionRepository(self._session)
            self.requests = SQLRequestRepository(self._session)
            self.contexts = SQLContextRepository(self._session)
        except BaseException:
            self._session.close()
            raise

    def commit(self) -> None:
        # Даже при проигранной гонке с отменой пара не может попасть в историю.
        if self._session.info["turns"] != self._session.info["completed"]:
            raise StorageConflict("Пара сообщений и COMPLETED должны фиксироваться вместе")
        self._session.commit()

    def rollback(self) -> None:
        self._session.rollback()

    def close(self) -> None:
        self._session.close()


def create_uow_factory(session_factory: Callable[[], Session]) -> UnitOfWorkFactory:
    """Создание фабрики не открывает соединение и не запускает миграции."""
    return lambda: ManagedUnitOfWork(lambda: SQLAlchemyTransaction(session_factory))
