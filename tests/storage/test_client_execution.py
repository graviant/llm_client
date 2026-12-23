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


@pytest.mark.parametrize("success", [True, False])
def test_http_429_history(env, monkeypatch, success):
    from openai import APIStatusError
    from llm_client.providers import retry

    monkeypatch.setattr(retry.time, "sleep", Mock())
    rid = uuid4()
    response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                               headers={"retry-after": "4"}, history=[], next_request=None)
    error = APIStatusError("private-marker", response=response,
                           body={"message": "Token rate limit exceeded, private-marker"})
    send = Mock(side_effect=[error, ChatResult("ok", "stop")] if success else error)
    env.chat.side_effect = lambda messages: retry.with_retry(send)
    if success:
        env.client.ask(request_id=rid)
    else:
        with pytest.raises(retry.RateLimitExceeded):
            env.client.ask(request_id=rid)
    session, state, _ = read(env, rid)
    assert state.status == (S.COMPLETED if success else S.FAILED)
    assert state.error_code == (None if success else "http_429_token_rate")
    assert len(session.messages) == (2 if success else 0)
    assert len(state.rate_limits) == (1 if success else 3)
    assert state.rate_limits[0].delay == 4 and state.rate_limits[0].reason == "token_rate"
    assert env.client.ask(request_id=rid) == state
    assert send.call_count == (2 if success else 3)
    with env.engine.connect() as conn:
        meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id == rid))
    assert meta["prompt_budget"] == 1000 and meta["http_429"][0]["retry_after"] == 4
    logs = str(env.log.call_args_list)
    assert "HTTP 429" in logs and "режим=default" in logs and "вход≈" in logs
    assert "сервер=example.invalid" in logs and "резерв=200" in logs
    assert "private-marker" not in str(meta) + logs + str(state)


def test_unsupported_generation_does_not_register_request(env, config):
    config.write_text(config.read_text("utf-8").replace("preset: code", "preset: code\n    supported_parameters: []"),
                      encoding="utf-8")
    rid = uuid4()
    with pytest.raises(ValueError, match="temperature"):
        env.client.ask(request_id=rid)
    env.provider.assert_not_called()
    assert read(env, rid) == (SessionState(env.info), None, [])


def test_context_switch_preserves_dialog(env, config):
    config.write_text(config.read_text("utf-8").replace("context_window: 1500", "context_window: 32768"),
                      encoding="utf-8")
    first = env.client.ask("x" * 9000, context="32k", files=[env.source])
    before, _, _ = read(env, first.request_id)
    large, small, again = [
        env.client.ask("Дальше", context=mode, preset="code", dry_run=True)
        for mode in ("32k", "16k", "32k")
    ]
    assert large == again and large.prompt_budget == 24576
    assert large.history_message_ids == tuple(m.id for m in before.messages)
    assert small.history_message_ids == ()
    assert (large.history_pairs_included, large.history_pairs_skipped) == (1, 0)
    assert (small.history_pairs_included, small.history_pairs_skipped) == (0, 1)
    assert large.estimated_tokens - small.estimated_tokens == large.tokens_by_section["history"]
    with env.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.LLMRequest)) == 1
    assert large.files == small.files == [env.source]
    assert large.session_id == small.session_id == env.info.id
    assert large.messages[1:3] == [{"role": m.role, "content": m.content} for m in before.messages]
    assert small.messages == large.messages[:1] + large.messages[3:]
    assert read(env, first.request_id)[0] == before
    env.chat.assert_called_once()
    second = env.client.ask("Дальше", context="16k", preset="code")
    assert second.plan == small
    assert len(read(env, second.request_id)[0].messages) == 4
    with env.engine.connect() as conn:
        meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id == second.request_id))
        assert (meta["context"], meta["preset"], meta["usable_context"], meta["max_output"]) == (
            "16k", "code", 16384, 8192)
        assert meta["message_ids"] == []
        assert meta["history_pairs_included"] == 0 and meta["history_pairs_skipped"] == 1
    third = env.client.ask("Продолжить", context="32k", preset="code")
    assert third.plan.history_pairs_included == 2
    assert third.plan.history_message_ids[:2] == large.history_message_ids
    assert env.chat.call_count == 3
    env.engine.dispose()
    with LLMClient(env.base, provider_factory=env.provider, uow_factory=env.factory,
                   stored_session=env.binding) as reopened:
        current = reopened.ask("Проверка", context="32k", dry_run=True)
        assert current.history_pairs_included == current.history_pairs_total == 3
        assert current.history_message_ids[:4] == third.plan.history_message_ids
        assert current.files == large.files and current.session_id == large.session_id
    assert read(env, third.request_id)[0].messages[:2] == before.messages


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


@pytest.mark.parametrize("usage", [Usage(8, 4, 12, 3), Usage(prompt=0), Usage(total=10), Usage()])
def test_comparison_replay_and_export(env, usage, capsys):
    from llm_client.run_cli import main

    env.chat.return_value = ChatResult("Ответ", "stop", usage)
    result = env.client.ask()
    report = result.usage_comparison
    original = result.output_path.read_bytes()
    result.output_path.unlink()
    env.engine.dispose()
    with LLMClient(env.base, database=env.engine.url.database, provider_factory=env.provider,
                   stored_session=env.binding) as reopened:
        state = main(["--request-id", str(result.request_id)], client=reopened)
        assert state.usage_comparison == report
        assert report.summary() in capsys.readouterr().out
        assert reopened.export_answer(result.request_id).read_bytes() == original
    env.chat.assert_called_once()


@pytest.mark.parametrize("configured, usage, expected", [
    (False, Usage(10, 4, cached=0), None),
    (True, Usage(10, 4, cached=0), 0),
    (True, Usage(10, 4), None),
    (True, Usage(10, 4, cached=5), 100),
    (True, Usage(), None),
])
def test_sqlite_zero_or_unknown_cost(env, config, configured, usage, expected):
    if configured:
        config.with_name("pricing.yaml").write_text("""rates:
  - provider: example
    model: test-cloud
    base_url: https://example.invalid/v1
    effective_from: 2025-01-01
    source: local
    input: 0
    cached_input: 0.02
    output: 0
""", encoding="utf-8")
    env.chat.return_value = ChatResult("Ответ", "stop", usage)
    result = env.client.ask()
    replay = env.client.ask(request_id=result.request_id)
    assert replay.cost_usd_nano == result.cost_usd_nano == expected
    assert replay.cached_tokens == usage.cached
    assert (replay.tariff is not None) == configured
    with env.engine.connect() as conn:
        assert conn.scalar(sa.select(m.LLMRequest.cost_usd_nano)) == expected
    env.chat.assert_called_once()


def test_tariff_snapshot_and_replay(env, config, capsys):
    from llm_client.run_cli import main

    path = config.with_name("pricing.yaml")
    rates = """rates:
  - provider: example
    model: test-cloud
    base_url: https://example.invalid/v1
    effective_from: 2025-01-01
    source: https://example.invalid/rates
    input: "0.15"
    cached_input: "0.03"
    output: "0.50"
"""
    path.write_text(rates, encoding="utf-8")
    rid = uuid4()

    def send(messages):
        assert read(env, rid)[1].tariff.input == "0.15"
        path.write_text(rates.replace("0.15", "0.25"), encoding="utf-8")
        return ChatResult("Ответ", "stop", Usage(100, 10, 110, 9, 40))

    env.chat.side_effect = send
    result = env.client.ask(request_id=rid)
    assert result.cost_usd_nano == 15200
    original = result.output_path.read_bytes()
    assert "0.000015200 USD" in original.decode("utf-8")
    assert "https://example.invalid/rates" in original.decode("utf-8")
    result.output_path.unlink()
    assert env.client.ask().cost_usd_nano == 21200
    path.unlink()
    env.engine.dispose()
    with LLMClient(env.base, database=env.engine.url.database, provider_factory=env.provider,
                   stored_session=env.binding) as reopened:
        state = main(["--request-id", str(rid)], client=reopened)
        assert state.tariff == result.plan.tariff and state.cached_tokens == 40
        assert state.stats.cost_usd_nano == state.cost_usd_nano == 15200
        assert "[cost] 0.000015200 USD" in capsys.readouterr().out
        report = reopened.stats(group_by="provider")
        assert len(report.groups) == 1 and report.groups[0].key == "example"
        assert report.total.completed == 2 and report.total.cost_usd_nano == 36400
        assert report.total.total_tokens == 220 and report.total.reasoning_tokens == 18
        assert reopened.export_answer(rid).read_bytes() == original
    assert env.chat.call_count == 2


def test_old_request_missing_sections(env):
    result = env.client.ask()
    with env.engine.begin() as conn:
        conn.execute(sa.update(m.LLMRequest).where(m.LLMRequest.id == result.request_id)
                     .values(plan_metadata={"revision": 0}))
    report = env.client.ask(request_id=result.request_id).usage_comparison
    assert report.status == "complete" and report.delta_tokens is None
    result.output_path.unlink()
    text = env.client.export_answer(result.request_id).read_text("utf-8")
    assert "оценка —, факт 10, отклонение —" in text
    env.chat.assert_called_once()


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


def test_acceptance_context_and_recipient(env, config):
    """На одной ревизии сравниваем планы, затем проверяем каждый записанный ход."""
    data = config.read_text("utf-8").replace("context_window: 1500", "context_window: 32768")
    data = data.replace("context_window: 600", "context_window: 32768")
    data = data.replace("presets:", "presets:\n  analysis: {temperature: 0.4, top_p: 0.95}")
    config.write_text(data, "utf-8")
    ask = env.client.ask
    for letter in "abc":
        seed = ask(letter * 3300, context="32k", files=[env.source])
    before = read(env, seed.request_id)[0]
    ids = tuple(m.id for m in before.messages)
    modes = ("32k", "16k", "32k")
    large, small, again = [
        ask("Дальше", model="cloud", context=mode, preset="code", dry_run=True)
        for mode in modes
    ]
    assert large == again and large.history_message_ids == ids
    assert small.history_message_ids == ids[-4:]
    assert (small.history_pairs_included, small.history_pairs_skipped) == (2, 1)
    analysis, local = [
        ask("Дальше", model=model, context="32k", preset="analysis", dry_run=True)
        for model in ("cloud", "local")
    ]
    assert analysis.parameters == {**large.parameters, "top_p": 0.95}
    assert local.parameters == {**analysis.parameters, "temperature": 0.4}
    assert large.model == analysis.model == "test-cloud" and local.model == "test-local"
    assert large.messages == analysis.messages == local.messages
    for plan in (large, small, again, analysis, local):
        assert plan.session_id == env.info.id and plan.files == [env.source]
    assert read(env, seed.request_id)[0] == before
    assert env.client.stats().total.requests == env.chat.call_count == 3

    for mode, preset, model in [
        ("32k", "code", "cloud"),
        ("16k", "code", "cloud"),
        ("32k", "code", "cloud"),
        ("32k", "analysis", "cloud"),
        ("32k", "analysis", "local"),
    ]:
        options = dict(model=model, context=mode, preset=preset)
        preview = ask("Дальше", dry_run=True, **options)
        result = ask("Дальше", **options)
        assert result.plan == preview
        assert env.provider.call_args.args[0].model == preview.model
        env.chat.assert_called_with(preview.messages)
        assert preview.session_id == env.info.id and preview.files == [env.source]
        assert preview.history_message_ids == (ids[2:] if mode == "16k" else ids)
        saved = read(env, result.request_id)[0]
        assert saved.messages[:-2] == before.messages
        assert [m.content for m in saved.messages[-2:]] == ["Дальше", "Ответ"]
        before = saved
        ids = tuple(m.id for m in saved.messages)

    env.engine.dispose()
    with LLMClient(env.base, database=env.engine.url.database, provider_factory=env.provider,
                   stored_session=env.binding) as reopened:
        current = reopened.ask("Итог", context="32k", dry_run=True)
        assert current.history_message_ids == ids and len(ids) == 16
        assert current.files == [env.source] and current.session_id == env.info.id
        report = reopened.stats(group_by="model")
        assert {row.key: row.completed for row in report.groups} == {"test-cloud": 7, "test-local": 1}
    assert env.chat.call_count == 8


def test_acceptance_incompatible_mode(env):
    initial = env.client.ask(files=[env.source])
    before = read(env, initial.request_id)[0]
    env.provider.reset_mock()
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="context_window"):
            env.client.ask("Дальше", model="local", context="32k", dry_run=dry_run)
    env.provider.assert_not_called()
    assert env.client.stats().total.requests == 1
    assert read(env, initial.request_id)[0] == before


def test_acceptance_mixed_costs(env, config):
    path = config.with_name("pricing.yaml")
    rates = """rates:
  - provider: example
    model: test-cloud
    base_url: https://example.invalid/v1
    effective_from: 2025-01-01
    source: local
    input: 0
    output: 0
"""
    path.write_text(rates, "utf-8")
    full = Usage(10, 4, 14, 2)
    env.chat.side_effect = [
        ChatResult("Ответ", "stop", usage) for usage in (full, Usage(prompt=7), Usage(), full)
    ]
    results = [env.client.ask("Тест", model=name) for name in ("cloud", "cloud", "cloud", "local")]
    assert [r.cost_usd_nano for r in results] == [0, None, None, None]
    path.write_text(rates.replace("input: 0", "input: 1"), "utf-8")
    env.engine.dispose()
    with LLMClient(env.base, database=env.engine.url.database, provider_factory=env.provider,
                   stored_session=env.binding) as reopened:
        report = reopened.stats(group_by="model")
        total = report.total
        assert (total.complete, total.partial, total.missing, total.missing_percent) == (2, 1, 1, 25)
        assert (total.total_tokens, total.reasoning_tokens) == (28, 4)
        assert (total.cost_known, total.cost_unknown, total.cost_coverage_percent) == (1, 3, 25)
        assert {r.key: r.cost_usd_nano for r in report.groups} == {"test-cloud": 0, "test-local": None}
        assert reopened.ask(request_id=results[0].request_id).cost_usd_nano == 0
    assert env.chat.call_count == 4

def test_switch_prompt_persists_metadata_history_and_files(env, config):
    config.write_text(config.read_text("utf-8").replace("context_window: 1500", "context_window: 32768"),
                      encoding="utf-8")
    review = env.base / "prompts/reviewer.md"
    review.write_text("review", encoding="utf-8")
    first = env.client.ask("first", files=[env.source])
    before, _, _ = read(env, first.request_id)
    defaults = env.client.ask("next", dry_run=True)
    preview = env.client.ask("next", prompt="reviewer", dry_run=True)
    assert defaults == env.client.ask("next", dry_run=True)
    assert preview.files == defaults.files == [env.source]
    assert preview.instruction_sha256 != defaults.instruction_sha256
    assert read(env, first.request_id)[0] == before
    for changes in ({"context": "16k"}, {"context": "32k"}, {"model": "local"}, {"preset": "code"}):
        plan = env.client.ask("next", prompt="reviewer", dry_run=True, **changes)
        assert plan.instruction_sha256 == preview.instruction_sha256
        assert plan.files == preview.files
    second = env.client.ask("next", prompt="reviewer")
    assert second.plan == preview
    review.write_text("changed", encoding="utf-8")
    changed = env.client.ask("next", prompt="reviewer", dry_run=True)
    assert changed.instruction_sha256 != second.plan.instruction_sha256
    review.unlink()
    with LLMClient(env.base, provider_factory=env.provider, uow_factory=env.factory,
                   stored_session=env.binding) as reopened:
        _, previous, _ = read(env, second.request_id)
        calls = env.chat.call_count
        assert reopened.ask(request_id=second.request_id, prompt="reviewer") == previous
        assert env.chat.call_count == calls
        assert reopened.export_answer(second.request_id).is_file()
        third = reopened.ask("third")
    session, _, _ = read(env, third.request_id)
    assert len(session.messages) == 6 and third.session_id == first.session_id
    assert third.project_id == first.project_id
    assert third.plan.files == first.plan.files
    assert [call.args[0][0]["content"] for call in env.chat.call_args_list] == [
        first.plan.messages[0]["content"], "review", first.plan.messages[0]["content"]]
    with env.engine.connect() as conn:
        for result, name in [(first, "analyst"), (second, "reviewer"), (third, "analyst")]:
            meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id == result.request_id))
            assert meta["prompt_name"] == name
            assert meta["instruction_sha256"] == result.plan.instruction_sha256
            assert meta["tokens_by_section"]["system"] == result.plan.instruction_tokens
    # Эмуляция старой записи без поля имени, без миграции схемы.
    with env.engine.begin() as conn:
        meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id == first.request_id))
        del meta["prompt_name"]
        conn.execute(sa.update(m.LLMRequest).where(m.LLMRequest.id == first.request_id).values(plan_metadata=meta))
    assert env.client.ask(request_id=first.request_id).status == S.COMPLETED
    assert env.client.export_answer(first.request_id).is_file()


def test_bad_prompt_does_not_register_sqlite(env):
    rid = uuid4()
    for name in ("missing", "../outside"):
        for preview in (True, False):
            with pytest.raises(ValueError):
                env.client.ask(prompt=name, request_id=rid, dry_run=preview)
    assert read(env, rid) == (SessionState(env.info), None, [])
    env.provider.assert_not_called()
