"""Замечание № 3 аудита 0.7.2: журнал чужой SQLite не переключается. Только временные базы."""
from contextlib import closing
import sqlite3

from alembic import command
from alembic.config import Config
import pytest

from llm_client import InputError, LLMClient
from llm_client.settings.profiles import ROOT
from llm_client.storage import database as db

CORE = ("alembic_version", "projects", "sessions", "llm_requests")


@pytest.fixture(autouse=True)
def local_volume(monkeypatch):
    monkeypatch.setattr(db, "_local_wal", lambda path: True)


def migrate(path, revision="head"):
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["database_path"] = path
    command.upgrade(config, revision)


def execute(path, script):
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(script)


def mode(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]


def connect_mode(engine):
    try:
        with engine.connect() as conn:
            return conn.exec_driver_sql("PRAGMA journal_mode").scalar()
    finally:
        engine.dispose()


def assert_untouched(path, engine):
    before = path.read_bytes()
    assert connect_mode(engine) == "delete"
    assert path.read_bytes() == before
    assert not path.with_name(path.name + "-wal").exists()
    assert not path.with_name(path.name + "-shm").exists()


def legacy(path, revision="head"):
    """Наша база с журналом delete, как до включения WAL."""
    migrate(path, revision)
    execute(path, "PRAGMA journal_mode=DELETE")
    assert mode(path) == "delete"


@pytest.mark.parametrize("script", [
    "CREATE TABLE unrelated(n INTEGER); INSERT INTO unrelated VALUES (1)",
    "CREATE VIEW unrelated AS SELECT 1 AS n",
    "PRAGMA user_version=7",
    "PRAGMA application_id=7",
])
def test_foreign_file_created_after_engine(tmp_path, script):
    path = tmp_path / "late.sqlite3"
    engine = db.create_sqlite_engine(path)
    execute(path, script)
    assert_untouched(path, engine)


@pytest.mark.parametrize("version", ["'0001'", "'0005'", "'9999'"])
def test_same_table_names_with_other_columns(tmp_path, version):
    path = tmp_path / "lookalike.sqlite3"
    execute(path, f"CREATE TABLE alembic_version(version_num TEXT); INSERT INTO alembic_version VALUES ({version});"
                  "CREATE TABLE projects(n); CREATE TABLE sessions(n); CREATE TABLE llm_requests(n);")
    assert_untouched(path, db.create_sqlite_engine(path))


def test_version_table_without_version_column(tmp_path):
    path = tmp_path / "no_version.sqlite3"
    execute(path, ";".join(f"CREATE TABLE {name}(n)" for name in CORE))
    assert_untouched(path, db.create_sqlite_engine(path))


@pytest.mark.parametrize("table,column", [
    ("projects", "root_key"), ("sessions", "revision"), ("llm_requests", "plan_metadata"),
])
def test_one_missing_column_is_enough(tmp_path, table, column):
    path = tmp_path / "partial.sqlite3"
    legacy(path)
    execute(path, f"PRAGMA legacy_alter_table=ON; ALTER TABLE {table} RENAME COLUMN {column} TO other_name")
    assert_untouched(path, db.create_sqlite_engine(path))


def test_client_refuses_lookalike_without_change(tmp_path):
    path = tmp_path / "foreign.sqlite3"
    execute(path, "CREATE TABLE alembic_version(version_num TEXT); INSERT INTO alembic_version VALUES ('9999');"
                  "CREATE TABLE projects(n); CREATE TABLE sessions(n); CREATE TABLE llm_requests(n);")
    before = path.read_bytes()
    with LLMClient(tmp_path, database=path) as client, pytest.raises(InputError):
        client.list_projects()
    assert path.read_bytes() == before


def test_existing_empty_file_keeps_journal(tmp_path):
    path = tmp_path / "empty.sqlite3"
    path.touch()
    assert_untouched(path, db.create_sqlite_engine(path))


def test_new_file_gets_wal_on_every_connection(tmp_path):
    path = tmp_path / "new.sqlite3"
    engine, second = db.create_sqlite_engine(path), db.create_sqlite_engine(path, immediate=True)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE sample(n)")
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert connect_mode(second) == "wal"
    finally:
        engine.dispose()
    assert mode(path) == "wal"


@pytest.mark.parametrize("revision", sorted(db.SUPPORTED_REVISIONS))
def test_own_database_of_every_revision_gets_wal(tmp_path, revision):
    path = tmp_path / "own.sqlite3"
    legacy(path, revision)
    assert connect_mode(db.create_sqlite_engine(path)) == "wal"


def test_own_database_with_extra_column_gets_wal(tmp_path):
    path = tmp_path / "extra.sqlite3"
    legacy(path)
    execute(path, "ALTER TABLE projects ADD COLUMN note TEXT")
    assert connect_mode(db.create_sqlite_engine(path)) == "wal"


def test_own_database_created_after_engine_gets_wal(tmp_path):
    path = tmp_path / "late_own.sqlite3"
    engine = db.create_sqlite_engine(path)
    legacy(path)
    assert connect_mode(engine) == "wal"
