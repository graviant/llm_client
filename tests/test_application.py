"""Публичный Python API и его соответствие аргументам main.py."""
import pytest

from llm_client import ContextPlan, InputError, LLMClient, TaskRequest, TaskResult


def test_cli_and_python_send_same_request(run_client, tmp_path):
    project = tmp_path / "example"
    project.mkdir()
    source = project / "example.py"
    source.write_text("value = 42", encoding="utf-8")
    task = tmp_path / "question.md"
    task.write_text("Что делает код?", encoding="utf-8")

    run_client("--project", project, "--task", task, "--model", "local", "--new-session")
    cli_call = run_client.chat.call_args
    cli_profile = run_client.factory.call_args

    result = run_client.client.ask("Что делает код?", project=project,
                                   model="local", new_session=True)
    assert isinstance(result, TaskResult)
    assert run_client.chat.call_count == 2
    assert run_client.chat.call_args == cli_call
    assert run_client.factory.call_args == cli_profile
    assert result.plan.files == [source]
    assert result.plan.model == "test-local"
    assert result.answer == "Ответ" and result.usage.total == 14
    assert result.output_path.is_file() and result.session_path.is_file()
    assert result.backup_path.is_file()


def test_preview_does_not_send_or_persist(run_client, tmp_path):
    client = run_client.client
    preview = client.run(TaskRequest(dry_run=True))
    assert isinstance(preview, ContextPlan)
    assert preview.estimated_tokens == len("РольЗадача")
    assert preview.prompt_budget == 1000
    run_client.factory.assert_not_called()
    assert not (tmp_path / "sessions").exists()
    assert not (tmp_path / "outputs").exists()
    result = client.ask()
    assert result.plan == preview
    run_client.chat.assert_called_once_with(preview.messages)


def test_preview_reloads_changed_file(run_client, tmp_path):
    source = tmp_path / "code.py"
    source.write_text("before", encoding="utf-8")
    plan = run_client.client.ask("Review", files=[str(source)], dry_run=True)
    source.write_text("after", encoding="utf-8")
    result = run_client.client.ask("Review", files=[source])
    assert "before" in str(plan.messages)
    assert "after" in str(result.plan.messages)


@pytest.mark.parametrize("options", [
    {"task": " "}, {"task": "a", "task_file": "task.md"},
    {"files": "code.py"}, {"task_file": "missing.md"}, {"project": "absent"},
    {"no_files": True, "files": ["code.py"]},
])
def test_bad_input_raises_without_exiting(run_client, options):
    with pytest.raises(InputError):
        run_client.client.ask(**options)
    run_client.factory.assert_not_called()


def test_client_independent_of_working_directory(run_client, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path / "prompts")
    client = LLMClient(base_dir=tmp_path, provider_factory=run_client.factory)
    result = client.ask()
    assert result.session_path == tmp_path / "sessions/session.json"
    assert result.plan.messages[-1]["content"] == "Задача"
    assert capsys.readouterr().out == ""


def test_relative_paths_survive_session_reload(run_client, tmp_path):
    root = tmp_path / "project"
    path = root / "pkg" / "utils.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x = 1\r\ny = 2\r\n")
    first = run_client.client.ask(project=root)
    second = run_client.client.ask(dry_run=True)
    for plan in (first.plan, second):
        content = plan.messages[-2]["content"]
        assert "pkg/utils.py [строки 1-2]" in content
        assert "1 | x = 1\n2 | y = 2" in content
        assert tmp_path.as_posix() not in content


def test_budget_includes_numbering_and_reports_excess(run_client, tmp_path):
    path = tmp_path / "sample.py"
    path.write_bytes(b"x\n" * 180)
    with pytest.raises(ValueError, match="Превышение ≈[0-9,]+ токенов"):
        run_client.client.ask(files=[path])
    run_client.factory.assert_not_called()
