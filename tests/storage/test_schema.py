"""Проверки реальной миграции на отдельных файлах SQLite."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError, StatementError

from llm_client.storage import models as m
from llm_client.storage.database import create_session_factory, create_sqlite_engine


@pytest.fixture
def config(tmp_path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = tmp_path / "временная база.sqlite3"
    return cfg


@pytest.fixture
def engine(config):
    command.upgrade(config, "head")
    db = create_sqlite_engine(config.attributes["database_path"])
    try:
        yield db
    finally:
        db.dispose()


def test_upgrade_check_downgrade(engine, config):
    command.upgrade(config, "head")
    command.check(config)
    expected = {"projects", "sessions", "llm_requests", "messages", "context_blobs", "request_contexts",
                "project_files", "file_versions", "code_symbols", "dependencies", "workflow_runs", "workflow_steps", "workflow_attempts", "search_chunks"}
    assert set(sa.inspect(engine).get_table_names()) == expected | {"alembic_version"}
    command.downgrade(config, "base")
    assert sa.inspect(engine).get_table_names() == ["alembic_version"]
    command.upgrade(config, "head")
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []
        assert conn.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0005"


def test_foreign_keys_every_connection(engine):
    with engine.connect() as a, engine.connect() as b:
        for connection in (a, b):
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            with pytest.raises(IntegrityError, match="FOREIGN KEY"):
                connection.execute(sa.insert(m.ChatSession).values(project_id=uuid4(), title="Нет проекта"))
            connection.rollback()


def test_ddl_rollback(engine):
    with engine.connect() as conn:
        conn.exec_driver_sql("CREATE TABLE rollback_probe (id INTEGER PRIMARY KEY)")
        conn.rollback()
        assert not sa.inspect(conn).has_table("rollback_probe")


def test_types(engine):
    factory = create_session_factory(engine)
    local = datetime(2026, 1, 1, 1, 5, tzinfo=timezone(timedelta(hours=3)))
    with factory.begin() as session:
        project = m.Project(name="Тест", root_path="Demo", root_key="demo", created_at=local)
        session.add(project)
        session.flush()
        chat = m.ChatSession(project_id=project.id, title="Диалог")
        session.add(chat)
        session.flush()
        req = request(chat.id, "COMPLETED")
        req.plan_metadata = {"разделы": [1, 2]}
        req.total_tokens = 0
        req.cost_usd_nano = 2**35
        session.add(req)
    with factory() as session:
        p = session.get(m.Project, project.id)
        assert not p.snapshot_enabled and isinstance(p.id, UUID)
        assert session.scalar(sa.select(sa.func.length(m.Project.id))) == 32
        assert p.created_at == local and p.created_at.tzinfo is timezone.utc
        restored = session.get(m.ChatSession, chat.id)
        assert restored.selected_files == [] and restored.revision == 0
        row = session.get(m.LLMRequest, req.id)
        assert row.plan_metadata == req.plan_metadata
        assert row.total_tokens == 0 and row.reasoning_tokens is None
        assert row.cost_usd_nano == 2**35 and row.finished_at is None
    with pytest.raises(StatementError, match="часовой пояс"), factory.begin() as session:
        session.add(m.Project(name="X", root_path="X", root_key="x", created_at=datetime(2026, 1, 1)))


def test_postgresql_types_compile():
    dialect = postgresql.dialect()
    for col in (m.ChatSession.selected_files, m.LLMRequest.parameters, m.LLMRequest.plan_metadata):
        assert col.type.compile(dialect=dialect) == "JSONB"
    assert m.Project.id.type.compile(dialect=dialect) == "UUID"


def request(session_id, status="PENDING"):
    return m.LLMRequest(session_id=session_id, status=status, profile_name="demo",
                        provider="test", model_name="example", parameters={}, plan_metadata={})


@pytest.fixture
def db(engine):
    with create_session_factory(engine)() as session:
        for name in ("a", "b"):
            project = m.Project(name=name, root_path=name, root_key=name, snapshot_enabled=True)
            session.add(project)
            session.flush()
            session.add(m.ChatSession(project_id=project.id, title=name, import_hash="a" * 64))
        session.commit()
        yield session


def chats(db):
    return db.scalars(sa.select(m.ChatSession).order_by(m.ChatSession.title)).all()


def reject(db, row):
    with pytest.raises(IntegrityError), db.begin_nested():
        db.add(row)
        db.flush()


def test_unique_keys_and_active_requests(db):
    a, b = chats(db)
    reject(db, m.Project(name="other", root_path="A", root_key="a"))
    reject(db, m.ChatSession(project_id=a.project_id, title="копия", import_hash=a.import_hash))
    first = request(a.id)
    db.add_all([first, request(b.id), request(a.id, "COMPLETED"), request(a.id, "FAILED")])
    db.flush()
    reject(db, request(a.id, "RUNNING"))
    reject(db, request(a.id, "UNKNOWN"))
    first.status = "RUNNING"
    db.flush()
    reject(db, request(a.id))
    first.status = "INTERRUPTED"
    db.flush()
    db.add(request(a.id))
    db.commit()


def test_messages(db):
    a, b = chats(db)
    req = request(a.id, "COMPLETED")
    db.add(req)
    db.flush()

    def message(number, role="user", chat=a, source=req.id):
        return m.Message(session_id=chat.id, request_id=source, role=role,
                         sequence_number=number, content="Текст")

    reject(db, message(1, chat=b))
    reject(db, message(0))
    reject(db, message(1, "system"))
    db.add(message(1))
    db.flush()
    reject(db, message(2))
    reject(db, message(1, "assistant"))
    db.add_all([message(2, "assistant"), message(3, source=None), message(4, "assistant", source=None)])
    db.commit()


def test_snapshot_links(db):
    a, b = chats(db)
    digest = sha256(b"x").hexdigest()

    def blob(chat):
        return m.ContextBlob(project_id=chat.project_id, sha256=digest, size_bytes=1, content=b"x")

    req, own, other = request(a.id), blob(a), blob(b)
    db.add_all([req, own, other])
    db.flush()
    reject(db, blob(a))

    def fragment(position, **overrides):
        values = dict(request_id=req.id, position=position, relative_path="src/x.py",
                      encoding="utf-8", sha256=digest, char_count=1, estimated_tokens=1,
                      start_line=1, end_line=1, start_column=1)
        return m.RequestContext(**{**values, **overrides})

    reject(db, fragment(1, blob_id=other.id))
    reject(db, fragment(1, blob_id=own.id, sha256="0" * 64))
    reject(db, fragment(1, start_line=None))
    reject(db, fragment(1, start_line=0))
    reject(db, fragment(1, char_count=0))
    link = fragment(1, blob_id=own.id)
    db.add_all([link, fragment(2), fragment(3, char_count=0, start_line=None,
                                          end_line=None, start_column=None, sha256=sha256(b"").hexdigest())])
    db.commit()
    reject(db, fragment(1))
    with pytest.raises(IntegrityError), db.begin_nested():
        link.blob_id = other.id
    with pytest.raises(IntegrityError, match="immutable provenance"), db.begin_nested():
        a.project_id = b.project_id
    with pytest.raises(IntegrityError), db.begin_nested():
        own.content = b"y"
