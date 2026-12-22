"""Интеграционные проверки репозиториев и Unit of Work на файловой SQLite."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from llm_client import LLMClient
from llm_client.storage import entities as e
from llm_client.storage import models as m
from llm_client.storage.database import create_session_factory, create_sqlite_engine
from llm_client.storage.entities import RequestStatus as S
from llm_client.storage.repositories import RevisionConflict, SessionBusy, StorageConflict
from llm_client.storage.sqlalchemy_uow import create_uow_factory

NOW = datetime.now(timezone.utc)
RAW = b"x = 1"
HASH = sha256(RAW).hexdigest()
FILES = (e.SelectedFile("src/x.py", HASH),)


@pytest.fixture
def engine(tmp_path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    path = tmp_path / "репозитории.sqlite3"
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    engine = create_sqlite_engine(path)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def factory(engine):
    return create_uow_factory(create_session_factory(engine))


def register(factory, name="demo", snapshots=False, history=()):
    project = e.Project(uuid4(), name, "J:/Work/" + name, "j:\\work\\" + name, NOW, snapshots)
    info = e.SessionInfo(uuid4(), project.id, "Диалог", NOW, NOW, import_hash=HASH)
    with factory() as u:
        u.projects.save(project)
        u.sessions.create(e.SessionState(info, FILES, history))
        u.commit()
    plan = e.PlanMetadata("1", HASH, tuple(m.id for m in history), 100, "test", 1.1, {"task": 3}, False)
    return e.PreparedRequest(uuid4(), project.id, info.id, 0, "demo", "test", "example", {}, plan)


def pair(request_id, number=1, text="Ответ"):
    return (e.Message(uuid4(), number, "user", "Задача", NOW, request_id),
            e.Message(uuid4(), number + 1, "assistant", text, NOW, request_id))


def running(factory, req):
    with factory() as u:
        pending, created = u.requests.reserve(req, NOW)
        assert created and pending.status == S.PENDING
        u.commit()
    with factory() as u:
        state = replace(pending, status=S.RUNNING, started_at=NOW)
        assert u.requests.transition(S.PENDING, state)
        u.commit()
    return state


def test_project_reload_and_isolation(engine, factory):
    first = register(factory, history=pair(None, text="Первый"))
    second = register(factory, "second", history=pair(None, text="Второй"))
    engine.dispose()
    client = LLMClient(uow_factory=create_uow_factory(create_session_factory(engine)))
    with client.unit_of_work() as u:
        project = u.projects.find_by_root("J:/WORK/./Demo/")
        assert project.id == first.project_id
        assert [p.name for p in u.projects.list_projects()] == ["demo", "second"]
        assert u.sessions.get(second.project_id, first.session_id) is None
        for req, answer in ((first, "Первый"), (second, "Второй")):
            state = u.sessions.get(req.project_id, req.session_id)
            assert state.messages[1].content == answer and state.selected_files == FILES
            assert u.sessions.find_import(req.project_id, HASH) == state.info
            assert u.sessions.list_sessions(req.project_id) == [state.info]
        u.projects.save(replace(project, root_path="D:/Renamed"))
        u.commit()
    with factory() as u:
        assert u.projects.find_by_root("d:/renamed").id == first.project_id
        assert u.projects.find_by_root("j:/work/demo") is None


def test_metadata_only(engine, factory):
    req = register(factory)
    statements = []

    @sa.event.listens_for(engine, "before_cursor_execute")
    def capture(conn, cursor, statement, params, context, many):
        statements.append(statement.lower())

    with factory() as u:
        u.projects.list_projects()
        u.sessions.list_sessions(req.project_id)
    sql = " ".join(statements)
    assert "sessions.title" in sql
    assert all(name not in sql for name in ("selected_files", "messages", "context_blobs"))


def test_rollback_and_lifetime(factory, engine):
    with factory() as u:
        repo = u.projects
        repo.save(e.Project(uuid4(), "X", "X", "x", NOW))
    with pytest.raises(RuntimeError):
        repo.list_projects()
    with factory() as u:
        assert u.projects.list_projects() == []
    assert engine.pool.checkedout() == 0


@pytest.mark.parametrize("selection", [None, (), (e.SelectedFile("new.py"),)])
def test_complete_and_replay(factory, engine, selection):
    req = register(factory, history=pair(None))
    active = running(factory, req)
    stats = e.RequestStats(total_tokens=0, elapsed_ms=12)
    final = replace(active, status=S.COMPLETED, finished_at=NOW, finish_reason="length", stats=stats)
    messages = pair(req.id, 3)
    with factory() as u:
        u.sessions.append_turn(req.session_id, 0, *messages, selection)
        assert u.requests.transition(S.RUNNING, final)
        u.commit()
    with factory() as u:
        assert u.requests.reserve(req, NOW) == (final, False)
        state = u.sessions.get(req.project_id, req.session_id)
        assert state.info.revision == 1 and state.messages[-2:] == messages
        assert state.selected_files == (FILES if selection is None else selection)
        with pytest.raises(RevisionConflict):
            u.requests.reserve(replace(req, id=uuid4()), NOW)
    with engine.connect() as conn:
        meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata))
        assert meta["revision"] == 0
        assert meta["message_ids"] == [str(mid) for mid in req.plan_metadata.message_ids]


@pytest.mark.parametrize("failure", ["answer", "missing_pair", "missing_status", "revision", "sequence"])
def test_failed_completion_is_atomic(factory, failure):
    req = register(factory)
    active = running(factory, req)
    q, a = pair(req.id, 3 if failure == "sequence" else 1)
    if failure == "answer":
        a = replace(a, id=q.id)
    error = sa.exc.IntegrityError if failure == "answer" else StorageConflict
    with pytest.raises(error), factory() as u:
        if failure != "missing_status":
            assert u.requests.transition(S.RUNNING, replace(active, status=S.COMPLETED))
        if failure != "missing_pair":
            u.sessions.append_turn(req.session_id, int(failure == "revision"), q, a, ())
        u.commit()
    with factory() as u:
        state = u.sessions.get(req.project_id, req.session_id)
        assert state.info.revision == 0 and not state.messages and state.selected_files == FILES
        assert u.requests.get(req.id) == active


@pytest.mark.parametrize("status", [S.FAILED, S.CANCELLED, S.INTERRUPTED])
def test_late_answer(factory, status):
    req = register(factory)
    active = running(factory, req)
    with factory() as u:
        assert u.requests.transition(S.RUNNING, replace(active, status=status))
        u.commit()
    with factory() as u:
        assert not u.requests.transition(S.RUNNING, replace(active, status=S.COMPLETED))
        assert not u.requests.transition(status, active)
        assert u.requests.get(req.id).status == status
        assert u.requests.reserve(replace(req, id=uuid4()), NOW)[1]
        u.commit()


def test_reservation_scope_and_parameters(factory):
    first = register(factory)
    other = register(factory, "other")
    running(factory, first)
    with factory() as u:
        with pytest.raises(StorageConflict):
            u.requests.reserve(replace(other, id=first.id), NOW)
        with pytest.raises(StorageConflict):
            u.requests.reserve(replace(first, project_id=other.project_id), NOW)
        with pytest.raises(ValueError):
            u.requests.reserve(replace(other, parameters={"extra": {"headers": {}}}), NOW)
        assert u.requests.get(other.id) is None


@pytest.mark.parametrize("same_uuid", [True, False])
def test_concurrent_reservations(factory, same_uuid):
    first = register(factory)
    second = first if same_uuid else replace(first, id=uuid4())
    barrier = Barrier(2, timeout=10)

    def reserve(req):
        with factory() as u:
            barrier.wait()
            try:
                state, created = u.requests.reserve(req, NOW)
            except SessionBusy:
                return "busy"
            u.commit()
            return "created" if created else "existing"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, (first, second)))
    assert set(results) == {"created", "existing" if same_uuid else "busy"}


def test_contexts(factory):
    a = register(factory, snapshots=True)
    b = register(factory, "second", snapshots=True)
    running(factory, a)
    with factory() as u:
        own = u.contexts.get_or_create_blob(a.project_id, HASH, RAW)
        other = u.contexts.get_or_create_blob(b.project_id, HASH, RAW)
        assert own != other
        assert u.contexts.get_or_create_blob(a.project_id, HASH, RAW) == own
        fragment = e.ContextFragment(1, "src/x.py", HASH, "utf-8", 1, 1, 1, 5, 3, own)
        with pytest.raises(StorageConflict):
            u.contexts.add(a.id, (replace(fragment, blob_id=other),))
        with pytest.raises(StorageConflict):
            u.contexts.add(a.id, (replace(fragment, sha256="0" * 64),))
        with pytest.raises(ValueError):
            u.contexts.get_or_create_blob(a.project_id, HASH, b"different")
        second = replace(fragment, position=2)
        u.contexts.add(a.id, (second, fragment))
        u.commit()
    with factory() as u:
        assert u.contexts.list_fragments(a.id) == [fragment, second]
        assert u.contexts.read_blob(a.project_id, own) == RAW
        assert u.contexts.read_blob(b.project_id, own) is None


def test_snapshots_off(factory, engine):
    req = register(factory)
    running(factory, req)
    with factory() as u:
        with pytest.raises(StorageConflict):
            u.contexts.get_or_create_blob(req.project_id, HASH, RAW)
        fragment = e.ContextFragment(1, "src/x.py", HASH, "utf-8", 1, 1, 1, 5, 3)
        u.contexts.add(req.id, (fragment,))
        u.commit()
    with factory() as u:
        assert u.contexts.list_fragments(req.id) == [fragment]
    with engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob)) == 0


def test_context_failure_rolls_back_whole_transaction(factory, engine):
    req = register(factory, snapshots=True)
    with factory() as u:
        pending, _ = u.requests.reserve(req, NOW)
        u.commit()
    with pytest.raises(sa.exc.IntegrityError), factory() as u:
        assert u.requests.transition(S.PENDING, replace(pending, status=S.RUNNING))
        blob = u.contexts.get_or_create_blob(req.project_id, HASH, RAW)
        fragment = e.ContextFragment(1, "src/x.py", HASH, "utf-8", 1, 1, 1, 5, 3, blob)
        u.contexts.add(req.id, (fragment, fragment))
    with factory() as u:
        assert u.requests.get(req.id) == pending
        assert u.contexts.list_fragments(req.id) == []
        assert u.contexts.read_blob(req.project_id, blob) is None
    assert engine.pool.checkedout() == 0


def test_reject_turn_for_other_session(factory):
    a = register(factory)
    b = register(factory, "second")
    running(factory, a)
    with factory() as u:
        with pytest.raises(StorageConflict):
            u.sessions.append_turn(b.session_id, 0, *pair(a.id), ())
        assert u.sessions.get(b.project_id, b.session_id).info.revision == 0
        u.commit()


def test_concurrent_blob_creation(factory):
    req = register(factory, snapshots=True)
    barrier = Barrier(2, timeout=10)

    def store():
        with factory() as u:
            barrier.wait()
            blob = u.contexts.get_or_create_blob(req.project_id, HASH, RAW)
            u.commit()
            return blob

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(store) for _ in range(2)]
        assert futures[0].result() == futures[1].result()
