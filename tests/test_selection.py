"""Выбор диалога в Python, PyCharm и llmc. Сетевых вызовов нет."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from typer.testing import CliRunner

import main
from llm_client import ContextPlan, InputError, LLMClient, RequestState, TaskRequest, TaskResult
from llm_client import cli, run_cli
from llm_client.file_policy import FileBlocked


def migrate(path):
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    return path


@pytest.fixture
def database(tmp_path):
    return migrate(tmp_path / "data" / "llm_client.sqlite3")


@pytest.fixture
def client(database, run_client, tmp_path):
    with LLMClient(tmp_path, database=database, provider_factory=run_client.factory) as client:
        yield client


def project(client, base, name):
    root = base / name
    root.mkdir()
    (root / "same.py").write_text(f"value = '{name}'", encoding="utf-8")
    return client.register_project(root, name)


def test_register_and_metadata(client, tmp_path):
    a = project(client, tmp_path, "первый")
    assert client.register_project(tmp_path / "первый" / ".") == a
    assert client.list_projects() == [a]
    assert client.list_sessions(a.id) == []
    dialog = client.create_session(str(a.id), "Анализ")
    assert client.list_sessions(a.id) == [dialog]
    with pytest.raises(InputError):
        client.create_session(uuid4())
    with pytest.raises(InputError):
        client.register_project(tmp_path / "absent")
    with pytest.raises(InputError):
        client.create_session(a.id, "   ")
    assert not (tmp_path / "sessions").exists()


def test_explicit_ids_and_restart(client, run_client, tmp_path, monkeypatch):
    a = project(client, tmp_path, "alpha")
    b = project(client, tmp_path, "beta")
    one = client.create_session(a.id)
    two = client.create_session(b.id)
    first = client.ask("Первый", project_id=a.id, files=["same.py"])
    assert first.project_id == a.id and first.session_id == one.id
    assert first.output_path.exists()
    second = client.run(TaskRequest("Второй", session_id=str(two.id), project="."))
    assert second.session_id == two.id and "beta" in str(second.plan.messages)
    assert "Первый" not in str(second.plan.messages)
    monkeypatch.chdir(tmp_path / "beta")
    with LLMClient(tmp_path, provider_factory=run_client.factory) as reopened:
        result = reopened.ask("Снова", project_id=str(a.id), session_id=one.id, model="local")
        assert result.plan.messages[1]["content"] == "Первый"
        assert "alpha" in str(result.plan.messages) and "beta" not in str(result.plan.messages)
        assert result.plan.files == [tmp_path / "alpha" / "same.py"]
        assert result.plan.profile == "local"
        assert reopened.ask(session_id=one.id, no_files=True, dry_run=True).files == []
    assert run_client.chat.call_count == 3


def test_reject_ambiguous_mismatch_and_invalid_ids(client, run_client, tmp_path):
    a = project(client, tmp_path, "a")
    b = project(client, tmp_path, "b")
    first = client.create_session(a.id)
    client.create_session(a.id)
    for options in (dict(project_id=a.id), dict(project_id=b.id),
                    dict(session_id=first.id, project_id=b.id), dict(session_id=uuid4()),
                    dict(session_id="invalid"), dict(project_id=""), dict(session_id=first.id, new_session=True),
                    dict(session_id=first.id, project=tmp_path / "b"), {}):
        with pytest.raises(InputError):
            client.ask(**options)
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()


def test_explicit_selection_is_per_database(client, run_client, tmp_path, database):
    a = project(client, tmp_path, "a")
    one, two = client.create_session(a.id), client.create_session(a.id)
    client.select_session(a.id, one.id)
    assert client.ask(session_id=two.id, dry_run=True).session_id == two.id
    with pytest.raises(InputError):
        client.select_session(uuid4(), two.id)
    with LLMClient(tmp_path, database=database) as reopened:
        assert reopened.ask(dry_run=True).session_id == one.id
    with LLMClient(tmp_path, database=migrate(tmp_path / "other.sqlite3")) as other:
        with pytest.raises(InputError, match="активного"):
            other.ask(dry_run=True)
    assert run_client.client.ask(dry_run=True).session_id is None
    run_client.factory.assert_not_called()


def test_new_session_preview_and_replay(client, tmp_path, run_client):
    p = project(client, tmp_path, "demo")
    rid = uuid4()
    options = dict(project_id=p.id, new_session=True, files=["same.py"], request_id=rid)
    plan = client.ask(dry_run=True, **options)
    assert plan.project_id == p.id and plan.session_id is None
    with pytest.raises(ValueError, match="бюджета"):
        client.ask("x" * 2000, **options)
    assert not client.list_sessions(p.id)
    run_client.factory.assert_not_called()
    result = client.ask(**options)
    assert result.session_id and result.plan.messages == plan.messages
    replay = client.ask(**options)
    assert replay.session_id == result.session_id
    assert len(client.list_sessions(p.id)) == 1
    run_client.chat.assert_called_once()


def test_concurrent_new_session(client, tmp_path, run_client, monkeypatch):
    p = project(client, tmp_path, "demo")
    rid = uuid4()
    barrier = Barrier(2, timeout=10)
    build = client._build_plan

    def sync(*args, **kwargs):
        result = build(*args, **kwargs)
        barrier.wait()
        return result

    monkeypatch.setattr(client, "_build_plan", sync)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(client.ask, project_id=p.id, new_session=True, request_id=rid)
                   for _ in range(2)]
        results = [f.result() for f in futures]
    assert {type(item) for item in results} == {RequestState, TaskResult}
    assert results[0].session_id == results[1].session_id
    assert len(client.list_sessions(p.id)) == 1
    run_client.chat.assert_called_once()


def test_no_files_add_and_ignore(client, tmp_path):
    p = project(client, tmp_path, "a")
    (tmp_path / "a/next.py").write_text("next", encoding="utf-8")
    sid = client.create_session(p.id).id
    client.ask(session_id=sid, files=["same.py"])
    client.ask(session_id=sid, add=["same.py", "next.py"])
    client.ask(session_id=sid, no_files=True)
    assert [p.name for p in client.ask(session_id=sid, dry_run=True).files] == ["same.py", "next.py"]
    (tmp_path / "a/.llmignore").write_text("next.py", encoding="utf-8")
    with pytest.raises(FileBlocked):
        client.ask(session_id=sid, dry_run=True)
    assert not client.ask(session_id=sid, no_files=True, dry_run=True).files


def test_missing_database_no_creation(tmp_path):
    path = tmp_path / "absent" / "x.sqlite3"
    with LLMClient(tmp_path, database=path) as client, pytest.raises(InputError, match="Alembic"):
        client.ask(session_id=uuid4(), dry_run=True)
    assert not path.parent.exists()


@pytest.mark.parametrize("damaged", [False, True])
def test_stale_selection_never_falls_back(client, database, tmp_path, run_client, damaged):
    p = project(client, tmp_path, "p")
    dialog = client.create_session(p.id)
    client.select_session(p.id, dialog.id)
    path, = database.parent.glob("session_active_*.json")
    path.write_text("{" if damaged else path.read_text().replace(str(dialog.id), str(uuid4())),
                    encoding="utf-8")
    for new_session in (True, False):
        with pytest.raises(InputError):
            client.ask(new_session=new_session)
    assert len(client.list_sessions(p.id)) == 1
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()


def test_json_and_sql_histories_are_independent(client, tmp_path, run_client):
    result = run_client.client.ask("Вопрос JSON")
    before = result.session_path.read_bytes()
    p = project(client, tmp_path, "repo")
    sql = client.ask("Вопрос SQLite", project_id=p.id, new_session=True)
    assert "Вопрос JSON" not in str(sql.plan.messages)
    assert result.session_path.read_bytes() == before
    client.select_session(p.id, sql.session_id)
    assert "Вопрос SQLite" not in str(run_client.client.ask(dry_run=True).messages)


def test_invalid_schema(tmp_path):
    path = tmp_path / "old.sqlite3"
    path.touch()
    with LLMClient(tmp_path, database=path) as client, pytest.raises(InputError, match="Alembic"):
        client.list_projects()
    assert path.read_bytes() == b""


def test_cli_and_pycharm(client, database, run_client, tmp_path, monkeypatch):
    runner = CliRunner()

    def make_client(**kwargs):
        return LLMClient(tmp_path, provider_factory=run_client.factory, **kwargs)

    monkeypatch.setattr(cli, "LLMClient", make_client)
    monkeypatch.setattr(run_cli, "LLMClient", make_client)

    def invoke(*args):
        result = runner.invoke(cli.app, [*args, "--database", str(database)])
        assert result.exit_code == 0, (result.output, result.exception)
        return result.output

    root = tmp_path / "My project"
    root.mkdir()
    (root / "first.py").write_bytes(b"first")
    (root / "second.py").write_bytes(b"second")
    pid = str(UUID(invoke("projects", "add", str(root), "--name", "Тест").split()[0]))
    assert pid in invoke("projects", "list")
    sid = str(UUID(invoke("sessions", "create", "--project-id", pid, "--title", "Диалог").split()[0]))
    assert sid in invoke("sessions", "list", "--project-id", pid)
    assert sid in invoke("sessions", "use", "--project-id", pid, "--session-id", sid)
    assert sid in invoke("run", "--dry-run")
    flags = ["--project-id", pid, "--session-id", sid, "--files", "first.py", "second.py"]
    expected = client.ask(session_id=sid, files=["first.py", "second.py"], dry_run=True)
    pycharm = main.main([*flags, "--dry-run", "--database", str(database)])
    assert isinstance(pycharm, ContextPlan) and pycharm == expected
    assert "dry-run" in invoke("run", *flags, "--dry-run")
    run_client.factory.assert_not_called()
    rid = str(uuid4())
    assert "Ответ" in invoke("run", *flags, "--request-id", rid)
    run_client.chat.assert_called_once_with(expected.messages)
    assert "COMPLETED" in invoke("run", *flags, "--request-id", rid)
    run_client.chat.assert_called_once()
    assert "--session-id" in runner.invoke(cli.app, ["run", "--help"]).output
    assert runner.invoke(cli.app, ["run", "--session-id", "bad"]).exit_code != 0
    assert not (tmp_path / "sessions").exists()
