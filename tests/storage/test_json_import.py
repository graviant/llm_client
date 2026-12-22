"""Импорт формата 2 в изолированную SQLite."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from llm_client import LLMClient, cli
from llm_client.context.history import Session


@pytest.fixture
def migration_config(tmp_path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = tmp_path / "test.sqlite3"
    return cfg


@pytest.fixture
def database(migration_config):
    command.upgrade(migration_config, "head")
    return migration_config.attributes["database_path"]


@pytest.fixture
def client(tmp_path, database, run_client):
    with LLMClient(tmp_path, database=database, provider_factory=run_client.factory) as client:
        yield client


@pytest.fixture
def pid(client, tmp_path):
    root = tmp_path / "проект"
    root.mkdir()
    (root / "main.py").write_text("print(2)")
    (root / ".llmignore").write_text("ignore.py")
    for name in (".env", "ignore.py"):
        (root / name).write_text("hidden")
    return client.register_project(root).id


@pytest.fixture
def source(tmp_path):
    session = Session(tmp_path / "диалог.json", created="2026-03-02T03:04:05")
    session.files = [Path("main.py"), Path(".env"), Path("ignore.py"), Path("missing"),
                     Path("../outside"), tmp_path / "outside", tmp_path / "проект" / "main.py"]
    (tmp_path / "outside").write_text("outside")
    session.hashes = {"main.py": "a" * 64}
    session.add_turn("Вопрос", ["main.py"], "Ответ", model="demo", profile="local", finish_reason="stop",
                     usage=dict(prompt=0, completion=2, total=2))
    session.messages[0]["time"] = "2026-03-02T03:04:06"
    session.messages[1]["time"] = "2026-03-02T01:04:07Z"
    session.save("stamp")
    return session.path


def test_import_and_continue(client, pid, source, database):
    raw = source.read_bytes()
    preview = client.import_session(source, project_id=pid, timezone="+02:00", dry_run=True)
    assert preview.session is None and not preview.created
    assert (preview.messages, preview.files, preview.skipped) == (2, 1, 6)
    assert not client.list_sessions(pid)
    result = client.import_session(source, project_id=str(pid), timezone="+02:00")
    info = result.session
    assert result.created and info.import_hash == sha256(raw).hexdigest()
    assert info.created_at == datetime(2026, 3, 2, 1, 4, 5, tzinfo=timezone.utc)
    assert info.updated_at == info.created_at.replace(second=7)
    with client.unit_of_work() as u:
        state = u.sessions.get(pid, info.id)
    assert [(m.sequence_number, m.role, m.request_id) for m in state.messages] == [
        (1, "user", None), (2, "assistant", None)]
    assert state.messages[0].created_at == info.created_at.replace(second=6)
    assert [(f.relative_path, f.sha256) for f in state.selected_files] == [("main.py", "a" * 64)]
    with closing(sqlite3.connect(database)) as conn:
        for table in ("llm_requests", "context_blobs", "request_contexts"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        meta = json.loads(conn.execute("SELECT import_metadata FROM sessions").fetchone()[0])
        assert meta["usage_source"] == "json_v2"
        assert meta["messages"]["2"]["usage"] == dict(prompt=0, completion=2, total=2)
        assert meta["messages"]["1"]["files"] == ["main.py"]
    answer = client.ask("Далее", session_id=info.id, model="local")
    assert [m["content"] for m in answer.plan.messages[1:3]] == ["Вопрос", "Ответ"]
    assert answer.plan.files == [source.parent / "проект" / "main.py"]
    again = client.import_session(source, project_id=pid)
    assert again.session.id == info.id and not again.created
    assert source.read_bytes() == raw
    with client.unit_of_work() as u:
        assert len(u.sessions.get(pid, info.id).messages) == 4


def test_copy(client, pid, source, tmp_path):
    copy = tmp_path / "копия.json"
    copy.write_bytes(source.read_bytes())
    original = client.import_session(source, project_id=pid, timezone="UTC").session
    assert client.import_session(copy, project_id=pid, as_new=True).session == original
    other = client.register_project(tmp_path)
    assert client.import_session(copy, project_id=other.id, timezone="UTC").created
    copy.write_bytes(b"\xef\xbb\xbf" + source.read_bytes())
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="--as-new"):
            client.import_session(copy, project_id=pid, timezone="UTC", dry_run=dry_run)
    assert client.list_sessions(pid) == [original]
    new = client.import_session(copy, project_id=pid, timezone="UTC", as_new=True, title="Другая")
    assert new.created and new.session.title == "Другая"
    assert len(client.list_sessions(pid)) == 2


@pytest.mark.parametrize("change", [
    lambda d: [], lambda d: dict(d, version=1), lambda d: dict(d, created="2026-02-31T12:00:00"),
    lambda d: dict(d, messages=d["messages"][:1]), lambda d: dict(d, messages=d["messages"][::-1]),
    lambda d: dict(d, files=[dict(path="main.py", sha256="bad")]),
    lambda d: dict(d, messages=[dict(d["messages"][0], content=" "), d["messages"][1]]),
    lambda d: dict(d, messages=[dict(d["messages"][0], content="sk-" + "x" * 30), d["messages"][1]]),
    lambda d: dict(d, messages=[d["messages"][0], dict(d["messages"][1], usage={"total": True})]),
])
def test_invalid(client, pid, source, change):
    source.write_text(json.dumps(change(json.loads(source.read_bytes()))))
    raw = source.read_bytes()
    with pytest.raises(ValueError):
        client.import_session(source, project_id=pid, timezone="UTC")
    assert source.read_bytes() == raw and not client.list_sessions(pid)


def test_required_arguments(client, pid, source):
    with pytest.raises(ValueError, match="Проект"):
        client.import_session(source, project_id=uuid4())
    for zone in (None, "+01:60", "local"):
        with pytest.raises(ValueError, match="timezone"):
            client.import_session(source, project_id=pid, timezone=zone)
    source.write_bytes(b"{")
    with pytest.raises(ValueError, match="JSON"):
        client.import_session(source, project_id=pid)
    assert not client.list_sessions(pid)


def test_aware_dates_and_missing_usage(client, pid, source):
    data = json.loads(source.read_bytes())
    data["created"] += "+02:00"
    data["messages"][0]["time"] += "+02:00"
    del data["messages"][1]["usage"]
    source.write_text(json.dumps(data))
    result = client.import_session(source, project_id=pid)
    assert result.session.created_at.hour == 1
    assert result.session.updated_at.second == 7


def test_duplicate_fields(client, pid, source):
    source.write_bytes(b'{"version":1,' + source.read_bytes()[1:])
    with pytest.raises(ValueError, match="Повторяющиеся"):
        client.import_session(source, project_id=pid, timezone="UTC")
    assert not client.list_sessions(pid)


def test_rollback(client, database, pid, source):
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("""CREATE TRIGGER fail BEFORE INSERT ON messages WHEN NEW.sequence_number=2
                        BEGIN SELECT RAISE(ABORT, 'second'); END""")
        with pytest.raises(IntegrityError):
            client.import_session(source, project_id=pid, timezone="UTC")
        assert conn.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        assert not client.list_sessions(pid)


def test_concurrent(client, pid, source):
    barrier = Barrier(2)

    def start(_):
        barrier.wait(timeout=5)
        return client.import_session(source, project_id=pid, timezone="UTC")

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(start, range(2))
    assert a.session == b.session and a.created != b.created
    assert len(client.list_sessions(pid)) == 1


def test_cli(database, pid, source, client):
    args = ["sessions", "import", str(source), "--database", str(database), "--timezone", "+03:00"]
    runner = CliRunner()
    assert runner.invoke(cli.app, args).exit_code != 0
    args += ["--project-id", str(pid)]
    assert runner.invoke(cli.app, args + ["--dry-run"]).exit_code == 0
    assert not client.list_sessions(pid)
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0 and "пропущено 6" in result.output and "Вопрос" not in result.output
    assert str(client.list_sessions(pid)[0].id) in runner.invoke(cli.app, args).output


def test_upgrade_existing(migration_config, tmp_path, source):
    config = migration_config
    command.upgrade(config, "0001")
    path = config.attributes["database_path"]
    with LLMClient(tmp_path, database=path) as client:
        pid = client.register_project(tmp_path).id
        info = client.create_session(pid)
        with client.unit_of_work() as u:
            assert u.sessions.get(pid, info.id).info == info
        with pytest.raises(ValueError, match="0002"):
            client.import_session(source, project_id=pid, timezone="UTC")
    command.upgrade(config, "head")
    with LLMClient(tmp_path, database=path) as client:
        assert client.list_sessions(pid) == [info]
        assert client.import_session(source, project_id=pid, timezone="UTC").created
