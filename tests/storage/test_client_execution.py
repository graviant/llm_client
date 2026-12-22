"""Сквозной запуск LLMClient с миграцией SQLite и подставной моделью."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from typer.testing import CliRunner

from llm_client import cli, preparation
from llm_client import (
    ContextPlan, InputError, LLMClient, RequestState, RequestStatus as S, StoredSession, TaskResult,
)
from llm_client.file_policy import FileBlocked
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.storage.database import create_session_factory, create_sqlite_engine
from llm_client.storage.entities import Project, SessionInfo, SessionState
from llm_client.storage.repositories import SessionBusy
from llm_client.storage.sqlalchemy_uow import create_uow_factory


@pytest.fixture
def env(tmp_path, run_client):
    path = tmp_path / "test.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    engine = create_sqlite_engine(path)
    factory = create_uow_factory(create_session_factory(engine))
    root = tmp_path / "project"
    root.mkdir()
    source = root / "example.py"
    source.write_bytes(b"value = 42\r\n")
    now = datetime.now(timezone.utc)
    project = Project(uuid4(), "demo", str(root), str(root), now)
    info = SessionInfo(uuid4(), project.id, "Диалог", now, now)
    with factory() as u:
        u.projects.save(project)
        u.sessions.create(SessionState(info))
        u.commit()
    binding = StoredSession(project.id, info.id)
    log = Mock()
    client = LLMClient(tmp_path, provider_factory=run_client.factory, log=log,
                       uow_factory=factory, stored_session=binding)
    try:
        yield SimpleNamespace(client=client, engine=engine, factory=factory, project=project,
                              source=source, info=info, chat=run_client.chat, binding=binding,
                              provider=run_client.factory, log=log, base=tmp_path)
    finally:
        engine.dispose()


def read(env, rid):
    with env.factory() as u:
        return (u.sessions.get(env.project.id, env.info.id), u.requests.get(rid),
                u.contexts.list_fragments(rid))


def test_preview_validation_and_no_json_fallback(env):
    rid = uuid4()
    plan = env.client.ask(files=[env.source], request_id=rid, dry_run=True)
    assert isinstance(plan, ContextPlan)
    with pytest.raises(ValueError, match="бюджета"):
        env.client.ask("x" * 1500, request_id=rid)
    with pytest.raises(InputError):
        env.client.ask(new_session=True)
    with pytest.raises(InputError):
        LLMClient(env.base, stored_session=env.binding)
    with pytest.raises(InputError):
        LLMClient(env.base).ask(request_id=rid)
    with pytest.raises(ValueError, match="Диалог"):
        LLMClient(env.base, uow_factory=env.factory,
                  stored_session=StoredSession(uuid4(), env.info.id)).ask()
    env.provider.assert_not_called()
    assert read(env, rid) == (SessionState(env.info), None, [])
    assert not (env.base / "sessions").exists() and not (env.base / "outputs").exists()
    assert env.client.ask(files=[env.source], request_id=rid).plan == plan


def test_lifecycle_replay_and_unlocked_database(env):
    rid = uuid4()

    def send(messages):
        assert env.engine.pool.checkedout() == 0
        session, state, fragments = read(env, rid)
        assert not session.messages and state.status == S.RUNNING and state.started_at
        assert len(fragments) == 1 and fragments[0].blob_id is None
        assert fragments[0].sha256 == sha256(env.source.read_bytes()).hexdigest()
        assert "value = 42" in messages[-2]["content"]
        with env.engine.begin() as conn:
            conn.execute(sa.update(m.Project).values(name="updated"))
        assert env.client.ask(request_id=rid) == state
        with pytest.raises(SessionBusy):
            env.client.ask("Конкурирующий запрос")
        return ChatResult("Часть", "length", Usage(0, 10, None, 2), elapsed=0.125)

    env.chat.side_effect = send
    result = env.client.ask("Вопрос", project=env.source.parent, request_id=rid)
    assert isinstance(result, TaskResult) and result.request_id == rid
    assert result.session_path is result.backup_path is None
    assert "Часть" in result.output_path.read_text(encoding="utf-8")
    assert not (env.base / "sessions").exists()
    session, state, _ = read(env, rid)
    assert session.info.revision == 1
    assert [(msg.sequence_number, msg.role, msg.content, msg.request_id) for msg in session.messages] == [
        (1, "user", "Вопрос", rid), (2, "assistant", "Часть", rid)]
    assert state.status == S.COMPLETED and state.finish_reason == "length" and state.finished_at
    assert state.stats.prompt_tokens == 0 and state.stats.total_tokens is None
    assert state.stats.reasoning_tokens == 2 and state.stats.elapsed_ms == 125
    env.source.unlink()
    assert env.client.ask(request_id=rid) == state
    env.chat.assert_called_once()
    assert env.engine.pool.checkedout() == 0


def test_restart_history_selection_and_metadata(env):
    first = env.client.ask("Первый", files=[env.source])
    session, _, _ = read(env, first.request_id)
    env.engine.dispose()
    client = LLMClient(env.base, provider_factory=env.provider,
                       uow_factory=env.factory, stored_session=env.binding)
    (env.source.parent / ".llmignore").write_text("example.py", encoding="utf-8")
    with pytest.raises(FileBlocked):
        client.ask("Запрещено")
    result = client.ask("Второй", model="local", no_files=True)
    assert result.plan.messages[1:-1] == [
        {"role": msg.role, "content": msg.content} for msg in session.messages]
    current, _, fragments = read(env, result.request_id)
    assert not fragments and current.selected_files == session.selected_files
    assert current.info.revision == 2
    with env.engine.connect() as conn:
        row = conn.execute(sa.select(m.LLMRequest.__table__).where(
            m.LLMRequest.id == result.request_id)).one()
        assert row.plan_metadata["message_ids"] == [str(msg.id) for msg in session.messages]
        assert row.plan_metadata["revision"] == 1
        assert row.parameters == {"max_tokens": 100}
        assert row.profile_name == "local" and row.model_name == "test-local"
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob)) == 0
    assert env.chat.call_count == 2


@pytest.mark.parametrize("failure,code", [
    ("empty", "empty_response"), ("error", "provider_error"), ("blocked", "blocked_response"),
])
def test_failure_no_partial_pair_or_retry(env, failure, code, monkeypatch):
    first = env.client.ask("Первый")
    before = read(env, first.request_id)[0]
    rid = uuid4()
    marker = "test-marker-without-prefix"
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    if failure == "error":
        env.chat.side_effect = RuntimeError(marker)
    elif failure == "empty":
        env.chat.return_value = ChatResult(" ", "length", Usage(7, 0, 7))
    else:
        env.chat.return_value = ChatResult(marker, "stop")
    with pytest.raises(FileBlocked if failure == "blocked" else RuntimeError):
        env.client.ask("Второй", files=[env.source], request_id=rid)
    session, state, fragments = read(env, rid)
    assert session == before and len(fragments) == 1
    assert state.status == S.FAILED and state.error_code == code
    assert marker not in str(state) and marker not in str(env.log.call_args_list)
    if failure == "empty":
        assert state.finish_reason == "length" and state.stats.total_tokens == 7
    assert env.client.ask(request_id=rid) == state
    assert env.chat.call_count == 2


@pytest.mark.parametrize("status", [S.CANCELLED, S.INTERRUPTED])
def test_late_answer_after_confirmed_stop(env, status):
    rid = uuid4()

    def respond(messages):
        assert env.client.confirm_stopped(rid, status).status == status
        return ChatResult("Поздний ответ", "stop")

    env.chat.side_effect = respond
    result = env.client.ask(request_id=rid)
    assert isinstance(result, RequestState) and result.status == status
    session, state, _ = read(env, rid)
    assert not session.messages and state == result
    assert not (env.base / "outputs").exists()
    assert env.client.ask(request_id=rid) == state
    env.chat.assert_called_once()


def test_export_error_after_commit(env, monkeypatch):
    rid = uuid4()

    def fail_export(*args):
        assert env.engine.pool.checkedout() == 0
        assert read(env, rid)[1].status == S.COMPLETED
        raise OSError("read only")

    monkeypatch.setattr(env.client, "_export", fail_export)
    result = env.client.ask(request_id=rid)
    assert result.output_path is None and result.answer == "Ответ"
    assert env.client.ask(request_id=rid).status == S.COMPLETED
    recovered = env.client.export_answer(rid)
    assert recovered.read_text(encoding="utf-8").endswith("Ответ")
    env.chat.assert_called_once()


def blob_count(env):
    with env.engine.connect() as conn:
        return conn.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob))


def test_metadata_only_and_missing_usage(env):
    env.chat.return_value = ChatResult("Без статистики", None)
    first = env.client.ask(files=[env.source])
    second = env.client.ask()
    assert first.request_id != second.request_id
    for result in (first, second):
        fragments = read(env, result.request_id)[2]
        assert len(fragments) == 1 and fragments[0].blob_id is None
        assert fragments[0].sha256 == sha256(env.source.read_bytes()).hexdigest()
    assert blob_count(env) == 0
    first.output_path.unlink()
    text = env.client.export_answer(first.request_id).read_text(encoding="utf-8")
    assert "prompt=None" in text and "total=None" in text
    assert env.chat.call_count == 2


def test_snapshot_modes_and_versions(env):
    pid = env.project.id
    raw = env.source.read_bytes()
    initial = env.client.ask(files=[env.source])
    assert env.client.read_snapshot(initial.request_id, 0, project_id=pid) is None
    assert env.client.set_snapshots(str(pid), True).snapshot_enabled
    env.client.ask(dry_run=True)
    assert blob_count(env) == 0
    first = env.client.ask()
    second = env.client.ask()
    assert blob_count(env) == 1
    a = read(env, first.request_id)[2][0]
    b = read(env, second.request_id)[2][0]
    assert a.blob_id == b.blob_id and a.blob_id is not None
    assert a.sha256 == sha256(raw).hexdigest()
    env.source.write_bytes(b"value = 43\n")
    changed = env.client.ask()
    assert blob_count(env) == 2
    assert env.client.read_snapshot(changed.request_id, 0, project_id=pid) == env.source.read_bytes()
    assert not env.client.set_snapshots(pid, False).snapshot_enabled
    last = env.client.ask()
    assert env.client.read_snapshot(last.request_id, 0, project_id=pid) is None
    assert read(env, last.request_id)[2][0].sha256 == sha256(env.source.read_bytes()).hexdigest()
    assert blob_count(env) == 2
    env.source.unlink()
    assert env.client.read_snapshot(first.request_id, 0, project_id=pid) == raw
    with pytest.raises(InputError):
        env.client.read_snapshot(first.request_id, 0, project_id=uuid4())
    with pytest.raises(InputError):
        env.client.read_snapshot(first.request_id, 1, project_id=pid)


def test_fragments_and_export_after_restart(env, monkeypatch):
    split = preparation.split_source
    monkeypatch.setattr(preparation, "split_source", lambda s, n, log: split(s, n, limit=4, log=log))
    pid = env.project.id
    env.client.set_snapshots(pid, True)
    env.chat.return_value = ChatResult("Часть", "length", Usage(0, 7, None, 2), elapsed=0.1498)
    result = env.client.ask(files=[env.source])
    rid = result.request_id
    before = read(env, rid)
    assert len(before[2]) == 3 and blob_count(env) == 1
    for pos in range(3):
        assert env.client.read_snapshot(rid, pos, project_id=pid) == env.source.read_bytes()
    original = result.output_path.read_bytes()
    result.output_path.unlink()
    env.source.unlink()
    (env.base / "config/models.yaml").unlink()
    with LLMClient(env.base, database=env.engine.url.database, provider_factory=env.provider) as reopened:
        path = reopened.export_answer(str(rid), project_id=str(pid))
        assert path == result.output_path and path.read_bytes() == original
        text = path.read_text(encoding="utf-8")
        assert "файлы: 1" in text and "finish_reason: length" in text
        assert "prompt=0" in text and "total=None" in text and "reasoning=2" in text
        assert reopened.export_answer(rid) == path
        path.write_text("Правки", encoding="utf-8")
        with pytest.raises(FileExistsError):
            reopened.export_answer(rid)
        assert path.read_text(encoding="utf-8") == "Правки"
        assert reopened.export_answer(rid, overwrite=True).read_bytes() == original
    assert read(env, rid) == before
    env.chat.assert_called_once()


def test_snapshots_project_isolation_and_no_files(env):
    pid = env.project.id
    env.client.set_snapshots(pid, True)
    a = env.client.ask(files=[env.source])
    no_files = env.client.ask(no_files=True)
    assert not read(env, no_files.request_id)[2]
    root = env.base / "other"
    root.mkdir()
    copy = root / env.source.name
    copy.write_bytes(env.source.read_bytes())
    other = LLMClient(env.base, uow_factory=env.factory, provider_factory=env.provider)
    pid2 = other.register_project(root).id
    other.set_snapshots(pid2, True)
    b = other.ask(project_id=pid2, new_session=True, files=[copy])
    assert blob_count(env) == 2
    assert read(env, a.request_id)[2][0].blob_id != read(env, b.request_id)[2][0].blob_id
    with pytest.raises(InputError):
        env.client.export_answer(b.request_id)
    with pytest.raises(InputError):
        other.export_answer(b.request_id, project_id=pid)
    with pytest.raises(InputError):
        other.read_snapshot(b.request_id, 0, project_id=pid)
    with pytest.raises(InputError):
        other.set_snapshots(uuid4(), True)
    with pytest.raises(InputError):
        other.set_snapshots(pid, "false")


def test_snapshot_guard_and_rollback(env):
    env.client.set_snapshots(env.project.id, True)
    (env.source.parent / ".llmignore").write_text(env.source.name)
    with pytest.raises(FileBlocked):
        env.client.ask(files=[env.source])
    (env.source.parent / ".llmignore").unlink()
    with env.engine.begin() as conn:
        conn.exec_driver_sql("""CREATE TRIGGER reject_fragment BEFORE INSERT ON request_contexts
                                BEGIN SELECT RAISE(ABORT, 'test'); END""")
    rid = uuid4()
    with pytest.raises(sa.exc.IntegrityError):
        env.client.ask(files=[env.source], request_id=rid)
    assert blob_count(env) == 0 and read(env, rid)[2] == []
    assert read(env, rid)[1].status == S.FAILED
    for invalid in (rid, uuid4()):
        with pytest.raises(InputError):
            env.client.export_answer(invalid)
    env.chat.assert_not_called()
    assert not (env.base / "outputs").exists()


def test_snapshot_and_export_cli(env, monkeypatch):
    # Направить каталог outputs CLI во временную папку теста.
    monkeypatch.setattr(cli, "LLMClient", lambda **kw: LLMClient(env.base, provider_factory=env.provider, **kw))
    runner = CliRunner()
    args = ["--project-id", str(env.project.id), "--database", env.engine.url.database]
    cmd = ["projects", "snapshots", *args]
    assert "выключены" in runner.invoke(cli.app, cmd).output
    assert "включены" in runner.invoke(cli.app, cmd + ["--enable"]).output
    assert "включены" in runner.invoke(cli.app, cmd).output
    result = env.client.ask(files=[env.source])
    assert blob_count(env) == 1
    assert "выключены" in runner.invoke(cli.app, cmd + ["--disable"]).output
    result.output_path.unlink()
    export = ["export", "--request-id", str(result.request_id), *args]
    assert runner.invoke(cli.app, export).exit_code == 0
    assert result.output_path.read_text(encoding="utf-8").endswith("Ответ")
    result.output_path.write_text("manual")
    assert runner.invoke(cli.app, export).exit_code != 0
    assert runner.invoke(cli.app, export + ["--overwrite"]).exit_code == 0
    env.chat.assert_called_once()


@pytest.mark.parametrize("table,code", [("messages", "completion_error"), ("request_contexts", "context_error")])
def test_sql_failure_rolls_back_and_releases_session(env, table, code):
    rid = uuid4()
    condition = "WHEN NEW.role = 'assistant'" if table == "messages" else ""
    with env.engine.begin() as conn:
        conn.exec_driver_sql(f"""CREATE TRIGGER fail_write BEFORE INSERT ON {table}
            {condition} BEGIN SELECT RAISE(ABORT, 'test'); END""")
    with pytest.raises(sa.exc.IntegrityError):
        env.client.ask(files=[env.source], request_id=rid)
    session, state, fragments = read(env, rid)
    assert state.status == S.FAILED and state.error_code == code
    assert (len(fragments), env.chat.call_count) == ((1, 1) if table == "messages" else (0, 0))
    assert session == SessionState(env.info)
    assert env.client.ask(request_id=rid) == state
    assert env.engine.pool.checkedout() == 0


def test_pending_recovery_without_resend(env, monkeypatch):
    rid = uuid4()
    original = env.client._execution.factory
    calls = 0

    def stop_after_reserve():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise SystemExit
        return original()

    monkeypatch.setattr(env.client._execution, "factory", stop_after_reserve)
    with pytest.raises(SystemExit):
        env.client.ask(request_id=rid)
    assert env.client.ask(request_id=rid).status == S.PENDING
    assert env.client.confirm_stopped(rid, S.INTERRUPTED).status == S.INTERRUPTED
    assert env.client.ask(request_id=rid).status == S.INTERRUPTED
    env.provider.assert_not_called()


def test_source_versions_when_snapshots_enabled(env):
    with env.engine.begin() as conn:
        conn.execute(sa.update(m.Project).values(snapshot_enabled=True))
    raw = env.source.read_bytes()
    first = env.client.ask(files=[env.source])
    second = env.client.ask()
    a = read(env, first.request_id)[2][0]
    b = read(env, second.request_id)[2][0]
    assert a.blob_id is not None and a.blob_id == b.blob_id
    with env.factory() as work:
        assert work.contexts.read_blob(env.project.id, a.blob_id) == raw


def test_same_uuid_race_after_build(env, monkeypatch):
    rid = uuid4()
    barrier = Barrier(2, timeout=10)
    build = env.client._build_plan

    def synchronized(*args, **kwargs):
        result = build(*args, **kwargs)
        barrier.wait()
        return result

    monkeypatch.setattr(env.client, "_build_plan", synchronized)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(env.client.ask, "Вопрос", request_id=rid) for _ in range(2)]
        results = [f.result() for f in futures]
    assert {type(result) for result in results} == {RequestState, TaskResult}
    env.chat.assert_called_once()
    session, final, _ = read(env, rid)
    assert session.info.revision == 1 and len(session.messages) == 2 and final.status == S.COMPLETED


def test_interrupted_provider(env):
    rid = uuid4()
    env.chat.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        env.client.ask(request_id=rid)
    assert env.client.ask(request_id=rid).status == S.INTERRUPTED
    assert not read(env, rid)[0].messages
    env.chat.assert_called_once()
