"""T01–T04. Только временные базы, независимые процессы и синтетические данные."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa

from llm_client.context.builder import RequiredBudgetExceeded, SearchMaterial, build_messages
from llm_client.storage import database as db


def _hold_write(path, ready, release):
    engine = db.create_sqlite_engine(path, immediate=True)
    try:
        with engine.begin() as writer:
            writer.exec_driver_sql("INSERT INTO sample VALUES (1)")
            ready.set()
            assert release.wait(30)
    finally:
        engine.dispose()


def test_writer_process_timeout_and_recovery(tmp_path):
    path = tmp_path / "private-marker.sqlite3"
    engine = db.create_sqlite_engine(path)
    other = db.create_sqlite_engine(path, immediate=True)
    ctx = get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    child = ctx.Process(target=_hold_write, args=(path, ready, release))
    started = Event()

    @sa.event.listens_for(other, "before_cursor_execute")
    def signal(conn, cursor, statement, params, context, many):
        if statement == "BEGIN IMMEDIATE":
            started.set()

    def insert():
        with other.begin() as writer:
            writer.exec_driver_sql("INSERT INTO sample VALUES (2)")

    try:
        with engine.begin() as conn:
            assert conn.exec_driver_sql("PRAGMA busy_timeout").scalar() == 30000
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
            if db._local_wal(path):
                assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
            conn.exec_driver_sql("CREATE TABLE sample (n INTEGER)")
        child.start()
        try:
            assert ready.wait(20)
            with engine.connect() as reader:
                assert reader.exec_driver_sql("SELECT count(*) FROM sample").scalar() == 0
            with engine.connect() as blocked:
                blocked.exec_driver_sql("PRAGMA busy_timeout=50")
                with pytest.raises(db.DatabaseBusy, match="заблокирована") as error:
                    blocked.exec_driver_sql("INSERT INTO sample VALUES (999)")
                assert "private-marker" not in str(error.value) and "999" not in str(error.value)
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(insert)
                try:
                    assert started.wait(5)
                    assert not future.done()
                finally:
                    release.set()
                future.result(timeout=10)
        finally:
            release.set()
            child.join(10)
        assert child.exitcode == 0
        with engine.begin() as conn:
            conn.exec_driver_sql("INSERT INTO sample VALUES (3)")
            assert conn.exec_driver_sql("SELECT n FROM sample ORDER BY n").scalars().all() == [1, 2, 3]
            assert conn.exec_driver_sql("PRAGMA integrity_check").scalar() == "ok"
    finally:
        engine.dispose()
        other.dispose()


def test_foreign_database_is_not_modified(tmp_path):
    import sqlite3
    from contextlib import closing
    from llm_client import InputError, LLMClient

    path = tmp_path / "foreign.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE unrelated(n INTEGER)")
    before = path.read_bytes()
    with LLMClient(tmp_path, database=path) as client, pytest.raises(InputError, match="Alembic"):
        client.list_projects()
    assert path.read_bytes() == before


def test_existing_project_enables_wal_after_schema_check(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from test_decomposition_materials_071 import migrate

    path = tmp_path / "legacy.sqlite3"
    monkeypatch.setattr(db, "_local_wal", lambda path: False)
    migrate(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    monkeypatch.setattr(db, "_local_wal", lambda path: True)
    engine = db.create_sqlite_engine(path)
    try:
        with engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
    finally:
        engine.dispose()


def test_unknown_volume_keeps_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_local_wal", lambda path: False)
    engine = db.create_sqlite_engine(tmp_path / "unknown.db")
    try:
        with engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "delete"
            with pytest.raises(sa.exc.OperationalError):
                conn.exec_driver_sql("SELECT * FROM missing_table")
    finally:
        engine.dispose()


def test_cache_keys_and_eviction(context, monkeypatch):
    count = Mock(side_effect=len)
    monkeypatch.setattr(context, "_count", count)
    monkeypatch.setattr(context, "_CACHE_LIMIT", 2)
    estimate = context.estimate_tokens
    assert estimate("abc", 1) == 3 and estimate("abc", 1.5) == 4
    assert count.call_count == 1
    estimate("abd", 1)
    estimate("abc", 1)
    estimate("abe", 1)
    estimate("abd", 1)
    assert count.call_count == 4
    monkeypatch.setattr(context, "TOKENIZER_VERSION", "next")
    estimate("abd", 1)
    monkeypatch.setattr(context, "TOKENIZER", "other")
    estimate("abd", 1)
    assert count.call_count == 6 and len(context._token_cache) == 2
    assert all(isinstance(k[2], bytes) and len(k[2]) == 32 for k in context._token_cache)


@pytest.mark.parametrize("merge", [True, False])
def test_exact_rendered_budget(context, merge, monkeypatch):
    count = Mock(side_effect=lambda text: len(text.encode()) // 3)
    monkeypatch.setattr(context, "_count", count)
    pin = SearchMaterial(uuid4(), "первый", ("1",), pinned=True)
    auto = SearchMaterial(uuid4(), "второй", ("2",))
    options = dict(instruction="роль", task="задача", materials="файл", history=[],
                   search_materials=(pin, auto), merge_user_messages=merge, safety=1.2)
    preview = build_messages(**options, budget=10000)
    total = sum(preview.tokens.values())
    assert total == sum(int((len(m["content"].encode()) // 3) * 1.2) for m in preview.messages)
    count.reset_mock()
    assert build_messages(**options, budget=total) == preview
    count.assert_not_called()
    reduced = build_messages(**options, budget=total - 1)
    assert reduced.search_ids == (pin.id,) and reduced.search_reasons[auto.id] == "budget"
    with pytest.raises(RequiredBudgetExceeded):
        build_messages(**options, budget=sum(reduced.tokens.values()) - 1)
