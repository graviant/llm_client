"""Подключение SQLite без автоматической миграции и открытия рабочей БД при импорте."""
from pathlib import Path

from sqlalchemy import URL, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DATABASE = Path(__file__).resolve().parents[3] / "data" / "llm_client.sqlite3"


def create_sqlite_engine(path: str | Path = DEFAULT_DATABASE, *, immediate: bool = False) -> Engine:
    database = Path(path).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(database)), hide_parameters=True)

    @event.listens_for(engine, "connect")
    def configure(connection, _record):
        # Явный BEGIN распространяет транзакцию и на DDL в sqlite3 Python 3.10+.
        connection.isolation_level = None
        connection.execute("PRAGMA foreign_keys=ON").close()
        if connection.execute("PRAGMA foreign_keys").fetchone() != (1,):
            raise RuntimeError("SQLite не включил проверку внешних ключей")

    @event.listens_for(engine, "begin")
    def begin(connection):
        connection.exec_driver_sql("BEGIN IMMEDIATE" if immediate else "BEGIN")

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
