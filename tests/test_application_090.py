"""Первая волна 0.9.0: публичные операции ядра без веб-сервера и сети."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest

from llm_client import CodeIndex, InputError, LLMClient, RequestStatus, TaskRequest
from llm_client.catalog import NotFound, selection_path
from llm_client.file_policy import ContextChanged, FileBlocked
from llm_client.providers.base import ChatResult, TransportProgress, Usage
from llm_client.storage.repositories import RevisionConflict


ROOT = Path(__file__).resolve().parents[1]


def test_web02_web40_no_optional_imports(tmp_path):
    # Проверяем чистый процесс: локальные импорты из conftest не должны скрыть
    # преждевременную загрузку Web. Сам пакет при этом может быть установлен.
    check = """
import sys
sys.path.insert(0, sys.argv[1])

class NoWeb:
    attempts = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'fastapi', 'starlette', 'uvicorn', 'jinja2'}:
            self.attempts.append(fullname)
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, NoWeb())
from llm_client import LLMClient
from llm_client.cli import app
from typer.testing import CliRunner

with LLMClient('.') as client:
    assert callable(client.prepare)
runner = CliRunner()
assert runner.invoke(app, ['--help']).exit_code == 0
assert not NoWeb.attempts and 'llm_client.web' not in sys.modules
result = runner.invoke(app, ['web'])
assert result.exit_code != 0 and '[web]' in result.output
"""
    subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-c", check, str(ROOT / "src")],
                   cwd=tmp_path, check=True, timeout=30)


def rows(path, statement, args=()):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(statement, args).fetchall()


def history(path):
    # Включая не только число пар, но и содержимое, ревизии и текущий выбор.
    return [rows(path, f"SELECT * FROM {table} ORDER BY id")
            for table in ("sessions", "messages", "llm_requests", "workflow_runs")]


@pytest.fixture
def workspace(tmp_path, run_client, config, request):
    """Две независимые области с одинаковыми именами файлов и чужим выбором CLI."""
    revision = getattr(request, "param", "0005")
    parent = revision.removeprefix("coord_")
    section = "semantic" if parent == "0006" else "alembic"
    db = tmp_path / "fresh.sqlite3"
    assert not db.exists()
    cfg = Config(str(ROOT / "alembic.ini"), ini_section=section)
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, parent)
    if revision != parent:
        section = "coord_semantic" if parent == "0006" else "coord"
        cfg = Config(str(ROOT / "alembic.ini"), ini_section=section)
        cfg.attributes.update(database_path=db, maintenance=True)
        command.upgrade(cfg, revision)
    root = tmp_path / "private-folder"
    other = tmp_path / "other-folder"
    root.mkdir()
    other.mkdir()
    source = root / "sample.py"
    source.write_bytes(b"def sample():\n    return 10\n")
    (other / source.name).write_bytes(b"foreign_marker = 1\n")
    with LLMClient(tmp_path, database=db, provider_factory=run_client.factory) as client:
        pid = client.register_project(root, "Проект").id
        foreign = client.register_project(other, "Сосед").id
        sid = client.create_session(pid, "Первый").id
        second = client.create_session(pid, "Второй").id
        outside = client.create_session(foreign, "Чужой").id
        client.select_session(foreign, outside)
        selected = selection_path(tmp_path, db)
        before = selected.read_bytes()
        task = TaskRequest("Разбор", project_id=pid, session_id=sid, files=(source.name,), model="local")
        yield SimpleNamespace(client=client, db=db, config=config, source=source, task=task,
                              pid=pid, sid=sid, second=second, foreign=foreign, outside=outside,
                              factory=run_client.factory, chat=run_client.chat)
        assert selected.read_bytes() == before
    assert rows(db, "SELECT version_num FROM alembic_version") == [(revision,)]
    assert not rows(db, "PRAGMA foreign_key_check")


@pytest.mark.parametrize("workspace", ["0005", "0006"], indirect=True)
def test_web03_web31_web49_explicit_scope_and_pages(workspace):
    w, c = workspace, workspace.client
    for task in ("Первый вопрос", "Второй вопрос", "Третий вопрос"):
        c.run(replace(w.task, task=task))
    c.run(replace(w.task, task="Соседний вопрос", session_id=w.second))
    w.factory.reset_mock()
    expected = rows(w.db, "SELECT id FROM sessions WHERE project_id=? ORDER BY updated_at DESC, id",
                    (w.pid.hex,))
    pages = [c.list_sessions(w.pid, after=i, limit=1) for i in range(3)]
    assert [len(page) for page in pages] == [1, 1, 0]
    assert [(s.id.hex,) for page in pages for s in page] == expected
    messages = c.list_messages(w.pid, w.sid, limit=3)
    messages += c.list_messages(str(w.pid), str(w.sid), after=messages[-1].sequence_number, limit=3)
    assert not c.list_messages(w.pid, w.sid, after=6)
    assert len(messages) == 6
    assert [(m.id.hex, m.sequence_number, m.role, m.content, m.request_id.hex) for m in messages] == rows(
        w.db, "SELECT id, sequence_number, role, content, request_id FROM messages "
              "WHERE session_id=? ORDER BY sequence_number", (w.sid.hex,))
    with pytest.raises(NotFound):
        c.list_messages(w.foreign, w.sid)
    with pytest.raises(NotFound):
        c.list_sessions(uuid4())
    for options in ({"after": -1}, {"limit": 0}, {"limit": 101}):
        with pytest.raises(InputError):
            c.list_messages(w.pid, w.sid, **options)
    w.factory.assert_not_called()


def test_web04_rename_checks_both_title_and_history_revision(workspace):
    w, c = workspace, workspace.client
    expected = dict(expected_revision=0, expected_title="Первый")
    with pytest.raises(NotFound):
        c.rename_session(w.foreign, w.sid, "Ошибка", **expected)
    with pytest.raises(InputError):
        c.rename_session(w.pid, w.sid, "  ", **expected)
    changed = c.rename_session(w.pid, w.sid, "Обзор", **expected)
    assert (changed.id, changed.title, changed.revision) == (w.sid, "Обзор", 0)
    with pytest.raises(RevisionConflict):
        c.rename_session(w.pid, w.sid, "Старый заголовок", **expected)
    w.factory.assert_not_called()
    c.run(w.task)
    with pytest.raises(RevisionConflict):
        c.rename_session(w.pid, w.sid, "Старая история", expected_revision=0, expected_title="Обзор")
    assert {s.id: s.title for s in c.list_sessions(w.pid)} == {w.sid: "Обзор", w.second: "Второй"}


def test_web46_status_after_removal_never_prepares_or_resends(workspace):
    w, c = workspace, workspace.client
    result = c.run(w.task)
    w.factory.reset_mock()
    w.source.unlink()
    w.config.unlink()
    before = history(w.db)
    with LLMClient(w.db.parent, database=w.db, provider_factory=w.factory) as reopened:
        snapshot = reopened.get_status(w.pid, w.sid, result.request_id)
        assert snapshot.state.status == RequestStatus.COMPLETED
        assert snapshot.answer == result.answer == "Ответ"
        assert snapshot.state == reopened.ask(project_id=w.pid, session_id=w.sid, request_id=result.request_id)
        for pid, sid, rid in ((w.pid, w.second, result.request_id), (w.foreign, w.outside, result.request_id),
                              (w.foreign, w.sid, result.request_id), (w.pid, w.sid, uuid4())):
            with pytest.raises(NotFound):
                reopened.get_status(pid, sid, rid)
    w.factory.assert_not_called()
    assert history(w.db) == before


def test_web06_web09_web10_prepare_matches_transport_without_side_effects(workspace):
    w, c = workspace, workspace.client
    c.run(replace(w.task, task="Предыдущая реплика"))
    w.factory.reset_mock()
    before = history(w.db)
    preview = c.prepare(w.task)
    plan = preview.plan
    assert preview.session_revision == 1
    assert plan.history_pairs_included == 1
    assert plan.files == [Path(w.source.name)] and plan.base_url == "localhost:11434"
    assert plan.source_hashes == (sha256(w.source.read_bytes()).hexdigest(),)
    assert "return 10" in str(plan.messages) and "foreign_marker" not in str(plan.messages)
    assert (plan.context_window, plan.max_output) == (600, 100)
    assert (preview.upper_tokens, preview.upper_cost_usd_nano) == (700, None)
    assert plan.remaining_tokens == plan.prompt_budget - plan.estimated_tokens >= 0
    no_files = c.prepare(replace(w.task, files=(), no_files=True)).plan
    assert no_files.history_pairs_included == 1 and not no_files.files
    assert "return 10" not in str(no_files.messages)
    no_history = c.prepare(replace(w.task, include_history=False, history_summary=True)).plan
    assert not no_history.history_message_ids and not no_history.summary_pairs
    assert "Предыдущая реплика" not in str(no_history.messages)
    assert c.verify_plan(w.task, preview).plan_fingerprint == preview.plan_fingerprint
    assert history(w.db) == before
    w.factory.assert_not_called()
    result = c.run(w.task)
    assert result.plan.parameters == plan.parameters
    w.chat.assert_called_once()
    assert w.chat.call_args.args[0] == plan.messages


def test_web10_modified_projection_is_not_a_command(workspace):
    w, c = workspace, workspace.client
    first = c.prepare(w.task)
    first.plan.messages[-1]["content"] = "Подмена"
    first.plan.parameters["max_tokens"] = 1
    with pytest.raises(ContextChanged):
        c.verify_plan(w.task, first)
    w.factory.assert_not_called()
    fresh = c.prepare(w.task)
    assert fresh.plan_fingerprint == first.plan_fingerprint
    assert fresh.plan.messages[-1]["content"] == w.task.task
    assert fresh.plan.parameters["max_tokens"] == 100


def test_web10_web49_explicit_input_only(workspace):
    w, c = workspace, workspace.client
    before = history(w.db)
    for changes in ({"project_id": None}, {"session_id": None}, {"project_id": w.foreign},
                    {"task": None}, {"task": None, "task_file": "task.md"}, {"new_session": True},
                    {"search": True, "embedding_profile": "external"}):
        with pytest.raises(InputError):
            c.prepare(replace(w.task, **changes))
    w.factory.assert_not_called()
    assert history(w.db) == before


def test_web12_scope_input_and_revision_bound_separately(workspace):
    w, c = workspace, workspace.client
    first = c.prepare(w.task)
    alternate = replace(w.task, project_id=str(w.pid), session_id=str(w.sid), files=[w.source.name])
    assert c.intent_fingerprint(alternate, session_revision=0) == first.intent_fingerprint
    assert c.prepare(alternate).plan_fingerprint == first.plan_fingerprint
    repeated = replace(w.task, dry_run=True, request_id=uuid4())
    assert c.intent_fingerprint(repeated, session_revision=0) == first.intent_fingerprint
    for changes in ({"task": "Другой вопрос"}, {"session_id": w.second}, {"model": "cloud"}):
        other = c.prepare(replace(w.task, **changes))
        assert first.intent_fingerprint != other.intent_fingerprint
        assert first.plan_fingerprint != other.plan_fingerprint
        assert (first.adaptive_fingerprint == other.adaptive_fingerprint) == ("task" in changes)
    w.factory.assert_not_called()
    c.run(replace(w.task, task="Изменение истории"))
    w.factory.reset_mock()
    second = c.prepare(w.task)
    assert first.session_revision < second.session_revision
    assert first.plan_fingerprint != second.plan_fingerprint
    assert first.intent_fingerprint != second.intent_fingerprint
    assert first.adaptive_fingerprint == second.adaptive_fingerprint
    assert c.intent_fingerprint(w.task, session_revision=0) == first.intent_fingerprint
    with pytest.raises(ContextChanged):
        c.verify_plan(w.task, first)
    w.factory.assert_not_called()


@pytest.mark.parametrize("change", ["bytes", "instruction", "endpoint", "path", "model", "reserve", "tariff"])
def test_web11_web12_web45_changed_plan_same_intent(workspace, change):
    w, c = workspace, workspace.client
    before = history(w.db)
    first = c.prepare(w.task)
    if change == "bytes":
        previous = w.source.stat()
        w.source.write_bytes(w.source.read_bytes().replace(b"10", b"11"))
        os.utime(w.source, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        assert w.source.stat().st_size == previous.st_size
        assert w.source.stat().st_mtime_ns == previous.st_mtime_ns
    elif change == "instruction":
        (w.db.parent / "prompts/analyst.md").write_text("Новая роль", encoding="utf-8")
    elif change == "tariff":
        w.config.with_name("pricing.yaml").write_text("""rates:
  - provider: test
    model: test-local
    base_url: http://localhost:11434/v1
    effective_from: 2025-01-01
    source: local
    input: 0.001
    output: 0.002
""", encoding="utf-8")
    else:
        old, new = {"endpoint": ("11434", "11435"), "path": ("11434/v1", "11434/other/v1"),
                    "model": ("test-local", "test-replaced"),
                    "reserve": ("max_output: 100", "max_output: 110")}[change]
        w.config.write_text(w.config.read_text("utf-8").replace(old, new), encoding="utf-8")
    current = c.prepare(w.task)
    if change == "tariff":
        assert (current.upper_tokens, current.upper_cost_usd_nano) == (700, 800)
    if change == "path":
        assert current.plan.base_url == first.plan.base_url == "localhost:11434"
    assert current.intent_fingerprint == first.intent_fingerprint
    assert current.plan_fingerprint != first.plan_fingerprint
    assert current.adaptive_fingerprint != first.adaptive_fingerprint
    with pytest.raises(ContextChanged):
        c.verify_plan(w.task, first)
    w.factory.assert_not_called()
    assert history(w.db) == before


def test_web11_revoked_file_not_reused(workspace):
    w, c = workspace, workspace.client
    first = c.prepare(w.task)
    (w.source.parent / ".llmignore").write_text(w.source.name, encoding="utf-8")
    with pytest.raises(ContextChanged) as exc:
        c.verify_plan(w.task, first)
    assert w.source.name not in str(exc.value)
    assert c.intent_fingerprint(w.task, session_revision=0) == first.intent_fingerprint
    assert not c.list_messages(w.pid, w.sid)
    w.factory.assert_not_called()


def index_sources(w):
    with CodeIndex(w.db, base_dir=w.db.parent) as index:
        index.refresh(w.pid)
        index.refresh(w.foreign)


@pytest.mark.parametrize("revoked", ["content", "policy"])
def test_web06_only_current_permitted_sources(workspace, revoked):
    w, c = workspace, workspace.client
    assert c.list_files(w.pid) == []
    index_sources(w)
    [item] = c.list_files(w.pid)
    assert item.path == w.source.name
    assert item.sha256 == sha256(w.source.read_bytes()).hexdigest()
    assert c.list_files(w.pid, after=1) == []
    [symbol] = c.list_symbols(w.pid, item.file_id)
    assert (symbol.name, symbol.start_line, symbol.end_line) == ("sample", 1, 2)
    excerpt = c.read_source(w.pid, item.file_id, start_line=2, end_line=2)
    assert excerpt.text == "    return 10\n"
    assert (excerpt.start_line, excerpt.end_line, excerpt.sha256) == (2, 2, item.sha256)
    assert not c.prepare(replace(w.task, files=())).plan.files
    for start, end in ((0, 2), (2, 1), (1, 201)):
        with pytest.raises(InputError):
            c.read_source(w.pid, item.file_id, start_line=start, end_line=end)
    if revoked == "policy":
        (w.source.parent / ".llmignore").write_text(w.source.name, encoding="utf-8")
    else:
        w.source.write_bytes(b"def sample():\n    return 11\n")
    assert c.list_files(w.pid) == []
    for read in (c.read_source, c.list_symbols):
        with pytest.raises(NotFound):
            read(w.pid, item.file_id)
        with pytest.raises(NotFound):
            read(w.foreign, item.file_id)
    w.factory.assert_not_called()


@pytest.mark.parametrize("stream,blocked", [(False, False), (True, False), (True, True)])
def test_web16_web44_progress_not_unchecked_text(workspace, stream, blocked):
    w, c = workspace, workspace.client
    events = []
    marker = "непроверенный фрагмент"

    def chat(messages, *, on_token=None):
        assert (on_token is not None) == stream
        if on_token:
            on_token(marker)
        return ChatResult(marker if blocked else "Готово", "content_filter" if blocked else "stop",
                          Usage(10, 4, 14))

    w.chat.side_effect = chat
    request = replace(w.task, request_id=uuid4(), stream=stream)
    preview = c.prepare(request)
    assert preview.plan.stream is stream
    if blocked:
        with pytest.raises(FileBlocked):
            c.run(request, observer=events.append)
    else:
        result = c.run(request, observer=events.append)
        assert result.answer == "Готово"
    w.chat.assert_called_once()
    assert events == ([TransportProgress()] if stream else [])
    assert marker not in repr(events)
    snapshot = c.get_status(w.pid, w.sid, request.request_id)
    assert snapshot.state.stats.total_tokens == 14
    if blocked:
        assert snapshot.answer is None and snapshot.state.error_code == "blocked_response"
        assert snapshot.state.status == RequestStatus.FAILED
        assert not c.list_messages(w.pid, w.sid)
    else:
        assert snapshot.answer == "Готово" and snapshot.state.status == RequestStatus.COMPLETED
        assert [m.content for m in c.list_messages(w.pid, w.sid)] == [w.task.task, snapshot.answer]


def test_web16_incompatible_stream_not_silently_enabled(workspace):
    w = workspace
    config = w.config.read_text("utf-8")
    w.config.write_text(config.replace("  local:\n", "  local:\n    capabilities: {stream: false}\n"),
                        encoding="utf-8")
    before = history(w.db)
    for action in (w.client.prepare, w.client.run):
        with pytest.raises(ValueError, match="stream"):
            action(replace(w.task, stream=True))
    assert history(w.db) == before
    w.factory.assert_not_called()
