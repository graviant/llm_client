"""Ошибки ввода и изоляция локальных счётчиков контекста в 0.8.1."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from llm_client import cli
from llm_client.settings.profiles import load_profile


@pytest.mark.parametrize("flag,values", [
    ("--role-profile", ("analyst",)), ("--role-profile", ("=A",)),
    ("--step-profile", ("fix=",)), ("--step-profile", ("fix=A=B",)),
    ("--step-profile", ("fix= B",)), ("--step-profile", ("fix=A", "fix=B")),
    ("--role-profile", ("analyst=A", "analyst=A")),
    ("--allow-external-profile", ("C", "C")), ("--allow-external-profile", ("",)),
])
def test_invalid_routes_do_not_reach_engine(flag, values, tmp_path, monkeypatch):
    from llm_client import workflow
    runner = Mock()
    runner.base_dir = tmp_path
    manager = Mock()
    manager.return_value.__enter__ = Mock(return_value=runner)
    manager.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(workflow, "WorkflowRunner", manager)
    (tmp_path / "task.md").write_text("task", encoding="utf-8")
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/chain.yaml").write_text(
        "name: chain\nsteps: [{name: fix, prompt: analyst, task: test}]", encoding="utf-8")
    args = ["workflow", "run", "chain", "--project-id", str(uuid4())]
    for value in values:
        args.extend([flag, value])
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2 and flag in result.output, result.output
    runner.start.assert_not_called()
    runner.preview.assert_not_called()


@pytest.mark.parametrize("command", ["status", "cancel", "resume"])
def test_route_cannot_be_replaced_by_command(command):
    result = CliRunner().invoke(cli.app, ["workflow", command, str(uuid4()), "--step-profile", "fix=B"])
    assert result.exit_code == 2


def test_cli_does_not_echo_revoked_input(tmp_path):
    hidden = tmp_path / "private_candidate_081.txt"
    hidden.write_text("candidate", encoding="utf-8")
    (tmp_path / ".llmignore").write_text(hidden.name, encoding="utf-8")
    task = tmp_path / "task.txt"
    task.write_text("task", encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["review", "--project-id", str(uuid4()), "--criterion", "ok",
                                         "--candidate", str(hidden), "--task", str(task), "--dry-run"])
    assert result.exit_code == 2 and hidden.name not in result.output


def test_estimates_use_different_cache_keys_and_scopes(context):
    phrase = "Язык"
    barrier = Barrier(2)

    def count(name):
        with context.use_tokenizer(name):
            barrier.wait(timeout=5)
            return context.estimate_tokens(phrase, 1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(count, ["utf8_bytes", "cl100k_base"])) == [8, 4]
    with pytest.raises(RuntimeError):
        with context.use_tokenizer("utf8_bytes"):
            assert context.estimate_tokens(phrase, 1.5) == 12
            raise RuntimeError("сбой шага")
    assert context.estimate_tokens(phrase, 1.5) == 6


def test_tokenizer_cold_cache_fails_before_download(tmp_path, context, monkeypatch):
    monkeypatch.setattr(context, "_enc", None)
    get = Mock(side_effect=AssertionError("Недопустимая загрузка словаря"))
    monkeypatch.setattr(context.tiktoken, "get_encoding", get)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    context.require_local_tokenizer("utf8_bytes")
    with pytest.raises(ValueError, match="cl100k_base"):
        context.require_local_tokenizer(None)
    get.assert_not_called()


def test_unrecognized_tokenizer_not_silently_replaced(config):
    config.write_text(config.read_text(encoding="utf-8").replace(
        "model: test-local", "model: test-local\n    tokenizer: online"), encoding="utf-8")
    with pytest.raises(ValueError, match="токенизатор"):
        load_profile("local", path=config)
