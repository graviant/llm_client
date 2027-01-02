"""Запуск миграций на выбранном файле SQLite."""
from alembic import context

from llm_client.storage.database import DEFAULT_DATABASE, create_sqlite_engine
from llm_client.storage.models import Base


def run_migrations():
    section = context.config.config_ini_section
    if section in ("coord", "coord_semantic"):
        from llm_client.storage.coord_schema import BASE, VECTOR, metadata_for
        from llm_client.storage.maintenance import migrate

        vector = section == "coord_semantic"
        return migrate(context, metadata_for(vector), VECTOR if vector else BASE)
    if section not in ("alembic", "semantic"):
        raise ValueError("Неизвестная секция Alembic")
    metadata = Base.metadata
    if context.config.config_ini_section == "semantic":
        from llm_client.storage.vector_schema import metadata
    options = context.get_x_argument(as_dictionary=True)
    if options.keys() - {"database"}:
        raise ValueError("Поддерживается только -x database=путь")
    if context.is_offline_mode():
        context.configure(url="sqlite://", target_metadata=metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    path = options.get("database", context.config.attributes.get("database_path", DEFAULT_DATABASE))
    engine = create_sqlite_engine(path, migration=True)
    try:
        with engine.begin() as connection:
            context.configure(connection=connection, target_metadata=metadata,
                              render_as_batch=True, transactional_ddl=True)
            context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
