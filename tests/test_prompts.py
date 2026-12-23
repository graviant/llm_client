"""Regression tests for independent system prompt selection."""
from datetime import datetime
from hashlib import sha256
from pathlib import PureWindowsPath
from unittest.mock import Mock

import pytest

from llm_client import TaskRequest


def test_legacy_prompt_baseline(run_client, tmp_path):
    system = (tmp_path / "prompts/analyst.md").read_text(encoding="utf-8")
    task = (tmp_path / "task.md").read_text(encoding="utf-8")
    plan = run_client.client.ask(dry_run=True)
    assert plan.messages == [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]
    assert plan.estimated_tokens == len(system) + len(task)
    assert plan.prompt_budget == 1000
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()


def test_legacy_prompt_none(run_client):
    assert run_client.client.ask(dry_run=True) == run_client.client.ask(prompt=None, dry_run=True)
    assert TaskRequest().prompt is None
    assert TaskRequest(prompt="reviewer").prompt == "reviewer"

@pytest.fixture
def prompt_files(tmp_path):
    d = tmp_path / "prompts"
    (d / "reviewer.md").write_text("Review the code carefully.", encoding="utf-8-sig")
    return d


def test_catalog_dynamic_and_same_request(run_client, prompt_files):
    from llm_client.prompt_catalog import PromptCatalog
    from llm_client.file_policy import FilePolicy
    cat = PromptCatalog(prompt_files.parent, FilePolicy())
    first = run_client.client.ask(dry_run=True)
    review = run_client.client.ask(prompt="reviewer", dry_run=True)
    assert review.messages[0] == {"role": "system", "content": "Review the code carefully."}
    assert first == run_client.client.ask(prompt="analyst", dry_run=True)
    assert first == run_client.client.ask(dry_run=True)
    (prompt_files / "new-role.md").write_text("new role", encoding="utf-8")
    assert cat.names() == ["analyst", "new-role", "reviewer"]
    assert run_client.client.ask(prompt="new-role", dry_run=True).messages[0]["content"] == "new role"
    (prompt_files / "new-role.md").write_text("updated role", encoding="utf-8")
    assert run_client.client.ask(prompt="new-role", dry_run=True).messages[0]["content"] == "updated role"
    run_client.factory.assert_not_called()


@pytest.mark.parametrize("name", ["", " ", "missing", "../outside", "sub/role", "sub\\role", "C:/role", "reviewer.md", "NUL"])
@pytest.mark.parametrize("preview", [True, False])
def test_bad_prompt_name(run_client, name, preview, tmp_path):
    with pytest.raises(ValueError):
        run_client.client.ask(prompt=name, dry_run=preview)
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()


@pytest.mark.parametrize("content", [b"", b"  ", b"\xff", b"api_key = synthetic_secret_123456"])
@pytest.mark.parametrize("preview", [True, False])
def test_bad_prompt_content(run_client, prompt_files, content, preview, capsys):
    (prompt_files / "reviewer.md").write_bytes(content)
    with pytest.raises(ValueError):
        run_client.client.ask(prompt="reviewer", dry_run=preview)
    run_client.factory.assert_not_called()
    assert "synthetic_secret_123456" not in capsys.readouterr().out


def test_ignore_prompt(run_client, prompt_files):
    (prompt_files.parent / ".llmignore").write_text("prompts/reviewer.md", encoding="utf-8")
    with pytest.raises(ValueError):
        run_client.client.ask(prompt="reviewer")
    run_client.factory.assert_not_called()


def test_link_prompt(run_client, prompt_files):
    outside = prompt_files.parent / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    target = prompt_files / "reviewer.md"
    target.unlink()
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError):
        run_client.client.ask(prompt="reviewer")
    run_client.factory.assert_not_called()

def test_both_cli_and_list(run_client, prompt_files, monkeypatch):
    from typer.testing import CliRunner
    from llm_client import cli
    from llm_client.run_cli import main
    monkeypatch.setattr(cli, "LLMClient", lambda: run_client.client)
    monkeypatch.setattr(cli, "run_task", lambda argv, prog: main(argv, client=run_client.client, prog=prog))
    runner = CliRunner()
    names = runner.invoke(cli.app, ["prompts"])
    assert names.exit_code == 0
    assert "* analyst" in names.output and "  reviewer" in names.output
    assert "Review the code carefully." not in names.output
    run_client("--prompt", "reviewer", "--new-session")
    pycharm_messages = run_client.chat.call_args.args[0]
    assert runner.invoke(cli.app, ["run", "--prompt", "reviewer", "--new-session"]).exit_code == 0
    assert run_client.chat.call_args.args[0] == pycharm_messages
    assert run_client.client.ask(prompt="reviewer", new_session=True).plan.messages == pycharm_messages
    run_client()
    sent = run_client.chat.call_args.args[0]
    assert sent[0]["content"] != pycharm_messages[0]["content"]
    assert sum(m["role"] == "system" for m in sent) == 1
    assert runner.invoke(cli.app, ["run", "--prompt", "unknown"]).exit_code != 0

def test_prompt_metadata_and_budget(run_client, prompt_files, capsys):
    text = "Review the code carefully."
    a = run_client.client.ask(dry_run=True)
    b = run_client.client.ask(prompt="reviewer", dry_run=True)
    assert a == run_client.client.ask(dry_run=True)
    assert b.prompt_name == "reviewer"
    assert b.instruction_sha256 == sha256(text.encode()).hexdigest()
    assert b.instruction_tokens == len(text)
    assert b.estimated_tokens - a.estimated_tokens == b.instruction_tokens - a.instruction_tokens
    out = capsys.readouterr().out
    assert b.instruction_sha256 in out and "reviewer" in out
    assert text not in out
    run_client.factory.assert_not_called()


def test_exact_budget_and_overflow(run_client, prompt_files):
    (prompt_files / "reviewer.md").write_text("x" * 999, encoding="utf-8")
    plan = run_client.client.ask("y", prompt="reviewer", dry_run=True)
    assert plan.estimated_tokens == plan.prompt_budget == 1000
    assert sum(m["role"] == "system" for m in plan.messages) == 1
    run_client.factory.assert_not_called()
    (prompt_files / "reviewer.md").write_text("x" * 1000, encoding="utf-8")
    for preview in (True, False):
        with pytest.raises(ValueError):
            run_client.client.ask("y", prompt="reviewer", dry_run=preview)
    run_client.factory.assert_not_called()
    assert not (prompt_files.parent / "sessions").exists()


def test_long_prompt_drops_only_whole_history_pairs(run_client, prompt_files):
    from llm_client.context.history import Session
    for _ in range(3):
        run_client.client.ask("u" * 200)
    stored = prompt_files.parent / "sessions/session.json"
    before = stored.read_bytes()
    (prompt_files / "reviewer.md").write_text("x" * 600, encoding="utf-8")
    plan = run_client.client.ask("y", prompt="reviewer", dry_run=True)
    assert plan.history_pairs_included == 1
    assert plan.history_pairs_skipped == 2
    assert [m["role"] for m in plan.messages] == ["system", "user", "assistant", "user"]
    assert stored.read_bytes() == before
    assert len(Session.load(stored).messages) == 6

def test_json_switch_and_restart(run_client, prompt_files):
    from llm_client import LLMClient
    from llm_client.context.history import Session
    path = prompt_files.parent / "example.py"
    path.write_text("value = 42", encoding="utf-8")
    a = run_client.client.ask("first", files=[path])
    b = run_client.client.ask("second", prompt="reviewer")
    with LLMClient(prompt_files.parent, provider_factory=run_client.factory) as client:
        c = client.ask("third")
    state = Session.load(prompt_files.parent / "sessions/session.json")
    assert len(state.messages) == 6 and state.files == [path]
    assert a.plan.files == b.plan.files == c.plan.files
    assert a.plan.prompt_name == c.plan.prompt_name == "analyst"
    assert b.plan.prompt_name == "reviewer"
    assert [call.args[0][0]["content"] for call in run_client.chat.call_args_list] == [
        a.plan.messages[0]["content"], b.plan.messages[0]["content"], a.plan.messages[0]["content"]]
    import json
    assert json.loads((prompt_files.parent / "sessions/session.json").read_text(encoding="utf-8"))["version"] == 2


@pytest.mark.parametrize("name", [
    "con", "PrN", "AUX", "NuL",
    *(prefix + digit for prefix in ("cOm", "LpT") for digit in "123456789¹²³"),
])
def test_reserved_prompt_rejected_before_io(tmp_path, name):
    from llm_client import InputError
    from llm_client.prompt_catalog import PromptCatalog

    policy = Mock()
    with pytest.raises(InputError, match="Имя инструкции"):
        PromptCatalog(tmp_path, policy).load(name)
    policy.require.assert_not_called()


def test_catalog_without_deprecated_path_method(run_client, prompt_files, monkeypatch):
    # Имитируем отсутствие метода в Python 3.15 на старых версиях Python.
    monkeypatch.setattr(PureWindowsPath, "is_reserved", None, raising=False)
    for name in ("com10", "lpt0", "CON-test", "аналитик_2"):
        (prompt_files / f"{name}.md").write_text("ok", encoding="utf-8")
        assert run_client.client.ask(prompt=name, dry_run=True).prompt_name == name
    assert "reviewer" in run_client.client.list_prompts()
    run_client.factory.assert_not_called()


def test_json_same_timestamp_keeps_answers_and_backups(run_client, prompt_files, monkeypatch):
    from llm_client.context.history import Session
    from llm_client.providers.base import ChatResult

    clock = Mock()
    clock.now.return_value = datetime(2026, 1, 1)
    monkeypatch.setattr("llm_client.application.datetime", clock)
    results = []
    for i in range(10):
        run_client.chat.return_value = ChatResult(f"Ответ {i}", "stop")
        results.append(run_client.client.ask(f"Задача {i}", new_session=i >= 2,
                                            prompt="reviewer" if i % 2 else None))
    assert len({r.output_path for r in results}) == 10
    assert len({r.backup_path for r in results[2:]}) == 8
    for i, result in enumerate(results):
        assert f"Ответ {i}" in result.output_path.read_text(encoding="utf-8")
        if i >= 2:
            messages = Session.load(result.backup_path).messages
            assert messages[-1]["content"] == f"Ответ {i - 1}"
    assert len(Session.load(results[2].backup_path).messages) == 4


def test_json_export_failure_preserves_completed_turn(run_client, monkeypatch, capsys):
    from llm_client.context.history import Session

    monkeypatch.setattr("llm_client.application.write_answer", Mock(side_effect=OSError("offline")))
    result = run_client.client.ask("Вопрос")
    assert result.output_path is None
    assert Session.load(result.session_path).messages[-1]["content"] == result.answer
    assert "[warn]" in capsys.readouterr().out
    run_client.chat.assert_called_once()
