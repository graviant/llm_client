"""Подключение SQLite без автоматической миграции и открытия рабочей БД при импорте."""
import sqlite3
import sys
from contextvars import ContextVar
from pathlib import Path
from threading import Lock

from sqlalchemy import URL, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from .coord_schema import PARENTS, VECTOR
from .schema_guard import label, validate_operations, validate_shape

DEFAULT_DATABASE = Path(__file__).resolve().parents[3] / "data" / "llm_client.sqlite3"


SUPPORTED_REVISIONS = frozenset({"0001", "0002", "0003", "0004", "0005"})
SEMANTIC_REVISIONS = frozenset({"0006", VECTOR})
READABLE_REVISIONS = SUPPORTED_REVISIONS | SEMANTIC_REVISIONS | frozenset(PARENTS)
SEARCH_REVISIONS = frozenset(("0005", "0006", *PARENTS))
_reserving = ContextVar("reserving_request", default=False)


def is_coordinated(db) -> bool:
    """Признак единого протокола записи для текущей транзакции."""
    return schema_revision(db) in PARENTS


def reservation_connection(session: Session):
    """До первого чтения версии захватить писателя, если это новая транзакция.

    В общей транзакции цепочки соединение уже есть. Передавать в этом случае
    execution_options нельзя: SQLAlchemy игнорирует их с предупреждением.
    """
    marker = _reserving.set(True)
    try:
        return session.connection()
    finally:
        _reserving.reset(marker)


def schema_revision(db) -> str | None:
    connection = db.connection() if isinstance(db, Session) else db
    if not connection.in_transaction():
        connection.begin()
    _require_valid(connection)
    if "validated_revision" in connection.info:
        return connection.info["validated_revision"]
    raw = connection.connection.driver_connection
    revision = label(raw)
    if revision in SEARCH_REVISIONS:
        validate_shape(raw, revision, strict=False)
    return revision


def _require_valid(connection):
    if connection.info.get("invalid_schema"):
        from ..catalog import InputError
        raise InputError("Изменилась или неполна схема SQLite. Проверьте миграции Alembic и откройте БД заново")


# Столбцы ревизии 0001. Следующие миграции их только дополняют.
_CORE_COLUMNS = {
    "alembic_version": {"version_num"},
    "projects": {"id", "created_at", "name", "root_path", "root_key", "snapshot_enabled"},
    "sessions": {"id", "created_at", "project_id", "title", "updated_at", "revision", "selected_files",
                 "import_hash"},
    "llm_requests": {"id", "created_at", "session_id", "status", "profile_name", "provider", "model_name",
                     "parameters", "plan_metadata", "started_at", "finished_at", "finish_reason", "error_code",
                     "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens", "elapsed_ms",
                     "cost_usd_nano"},
}


def _known_schema(connection: sqlite3.Connection) -> bool:
    # journal_mode=WAL записывает заголовок даже в пустой файл. Не меняем чужую БД.
    tables = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name IN ('alembic_version', 'projects', 'sessions', 'llm_requests')"
    ).fetchall()
    if len(tables) != len(_CORE_COLUMNS):
        return False
    # Совпадения имён таблиц мало: сверяем и обязательные столбцы.
    for table, columns in _CORE_COLUMNS.items():
        if not columns <= {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}:
            return False
    revision = label(connection)
    if revision in SEARCH_REVISIONS:
        try:
            validate_shape(connection, revision, strict=False)
        except ValueError:
            return False
    return revision in READABLE_REVISIONS


def _still_empty(connection: sqlite3.Connection) -> bool:
    # После создания движка файл могла заполнить другая программа. Ноль страниц
    # означает, что в нём нет ни таблиц, ни заголовка с чужими настройками.
    return connection.execute("PRAGMA page_count").fetchone() == (0,)


class DatabaseBusy(ValueError):
    """Конфликт доступа без параметров запроса и пути к БД."""


def _local_wal(path: Path) -> bool:
    """Разрешаем автоматическое включение WAL только на известных локальных томах."""
    if sys.platform == "win32":
        import ctypes

        if path.drive.startswith("\\\\"):
            return False
        api = ctypes.windll.kernel32
        volume = ctypes.create_unicode_buffer(32768)
        fs = ctypes.create_unicode_buffer(256)
        if not api.GetVolumePathNameW(str(path.parent), volume, len(volume)):
            return False
        return (api.GetDriveTypeW(volume.value) == 3  # DRIVE_FIXED
                and bool(api.GetVolumeInformationW(volume.value, None, 0, None, None, None, fs, len(fs)))
                and fs.value.upper() in {"NTFS", "REFS"})
    if sys.platform == "linux":
        # Учитываем вложенные сетевые монтирования, в том числе пути с пробелами.
        import re

        try:
            mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="surrogateescape")
        except OSError:
            return False
        depth, filesystem = -1, ""
        for line in mounts.splitlines():
            fields, _, options = line.partition(" - ")
            mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields.split()[4]))
            if path.is_relative_to(mount) and len(mount.parts) >= depth:
                depth, filesystem = len(mount.parts), options.split()[0]
        return filesystem in {"ext2", "ext3", "ext4", "xfs", "btrfs", "tmpfs", "overlay"}
    return False


def create_sqlite_engine(path: str | Path = DEFAULT_DATABASE, *, immediate: bool = False,
                         migration: bool = False) -> Engine:
    database = Path(path).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    wal = _local_wal(database)
    new_file = not database.exists()
    lock = Lock()
    initial = None
    engine = create_engine(URL.create("sqlite", database=str(database)), hide_parameters=True,
                           connect_args={"timeout": 30.0})

    @event.listens_for(engine, "handle_error")
    def report_busy(context):
        error = context.original_exception
        if isinstance(error, sqlite3.OperationalError) and (
            getattr(error, "sqlite_errorcode", 0) & 255 in (5, 6)  # SQLITE_BUSY, SQLITE_LOCKED
            or str(error) in {"database is locked", "database table is locked"}
        ):
            raise DatabaseBusy("База SQLite заблокирована. Повторите операцию после освобождения блокировки.") from None

    @event.listens_for(engine, "connect")
    def configure(connection, _record):
        # Явный BEGIN распространяет транзакцию и на DDL в sqlite3 Python 3.10+.
        connection.isolation_level = None
        if (wal and connection.execute("PRAGMA journal_mode").fetchone() != ("wal",)
                and not (migration and label(connection) in PARENTS)
                and (new_file and _still_empty(connection) or _known_schema(connection))):
            if connection.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                raise RuntimeError("SQLite не включил журнал WAL")
        connection.execute("PRAGMA foreign_keys=ON").close()
        if connection.execute("PRAGMA foreign_keys").fetchone() != (1,):
            raise RuntimeError("SQLite не включил проверку внешних ключей")

    @event.listens_for(engine, "begin")
    def begin(connection):
        nonlocal initial
        write = immediate or _reserving.get() or connection.get_execution_options().get("coord_write")
        connection.exec_driver_sql("BEGIN IMMEDIATE" if write else "BEGIN")
        raw = connection.connection.driver_connection
        # Внутри того же снимка SQLite. Изменение одной метки не меняет
        # schema_version, поэтому её независимо читаем в каждой транзакции.
        revision = label(raw)
        version = raw.execute("PRAGMA schema_version").fetchone()[0]
        info = connection.info
        if info.get("schema_token") != (version, revision):
            info["schema_token"] = version, revision
            info["validated_revision"] = revision
            if revision in SEARCH_REVISIONS:
                try:
                    validate_shape(raw, revision, strict=False)
                    valid = True
                except ValueError:
                    valid = False
            elif revision in SUPPORTED_REVISIONS:
                valid = _known_schema(raw) and not raw.execute(
                    "SELECT 1 FROM sqlite_master WHERE name GLOB 'op_*' OR name='chunk_embeddings'").fetchone()
            else:
                # Движок нужен также для чистой БД до первой миграции и для
                # небольших автономных тестов без таблицы версий.
                valid = revision is None and not raw.execute(
                    "SELECT 1 FROM sqlite_master WHERE name IN ('projects','llm_requests','workflow_runs',"
                    "'file_versions','search_chunks','chunk_embeddings') OR name GLOB 'op_*'").fetchone()
            info["invalid_schema"] = not valid or migration and revision in PARENTS
        if not info["invalid_schema"] and revision:
            with lock:
                if initial is None:
                    try:
                        if revision in PARENTS:
                            validate_operations(raw)
                    except ValueError:
                        info["invalid_schema"] = True
                    else:
                        initial = revision
                elif revision != initial and (initial in PARENTS or revision in PARENTS):
                    info["invalid_schema"] = True

    @event.listens_for(engine, "before_cursor_execute")
    def guard(connection, cursor, statement, parameters, context, executemany):
        # Диагностика режима журнала не должна изменять даже чужую БД.
        if statement not in ("BEGIN", "BEGIN IMMEDIATE", "PRAGMA journal_mode"):
            _require_valid(connection)

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
