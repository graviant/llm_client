"""Запуск миграций на выбранном файле SQLite."""
from alembic import context

from llm_client.storage.database import DEFAULT_DATABASE, create_sqlite_engine
from llm_client.storage.models import Base


def run_migrations():
    options = context.get_x_argument(as_dictionary=True)
    if options.keys() - {"database"}:
        raise ValueError("Поддерживается только -x database=путь")
    if context.is_offline_mode():
        context.configure(url="sqlite://", target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    path = options.get("database", context.config.attributes.get("database_path", DEFAULT_DATABASE))
    engine = create_sqlite_engine(path)
    try:
        with engine.begin() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata,
                              render_as_batch=True, transactional_ddl=True)
            context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
