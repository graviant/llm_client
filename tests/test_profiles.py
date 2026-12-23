from dataclasses import replace

import pytest

from llm_client.settings.profiles import list_profiles, load_profile


def test_default_and_preset_override(config):
    assert list_profiles(config) == ("cloud", ["cloud", "local"])
    profile = load_profile(path=config)
    assert profile.model == "test-cloud"
    assert profile.sampling == {"temperature": 0.1, "top_p": 0.9}
    assert profile.prompt_budget == 1000


def test_local_defaults(config):
    profile = load_profile("local", config)
    assert profile.api_key() is None
    assert profile.usable_context == profile.context_window == 600
    assert profile.prompt_budget == 500


def test_key_read_only_when_requested(config, monkeypatch):
    monkeypatch.delenv("LLMC_TEST_KEY", raising=False)
    profile = load_profile(path=config)
    with pytest.raises(ValueError, match="LLMC_TEST_KEY"):
        profile.api_key()
    monkeypatch.setenv("LLMC_TEST_KEY", "dummy")
    assert profile.api_key() == "dummy"


@pytest.mark.parametrize("changes", [
    {"usable_context": 1501}, {"max_output": 1200},
    {"max_output": 0}, {"tokenizer_safety": 0.9},
])
def test_invalid_limits(config, changes):
    with pytest.raises(ValueError):
        replace(load_profile(path=config), **changes).validate()


@pytest.mark.parametrize("options, error", [
    ({"context": "64k"}, "режим контекста"),
    ({"context": "16k"}, "context_window"),
    ({"preset": "missing"}, "preset"),
])
def test_invalid_selection(run_client, options, error):
    for preview in (True, False):
        with pytest.raises(ValueError, match=error):
            run_client.client.ask(dry_run=preview, **options)
    run_client.factory.assert_not_called()


def test_independent_choices(config, run_client, monkeypatch):
    from typer.testing import CliRunner
    from llm_client import cli, run_cli

    original = config.read_text("utf-8").replace("context_window: 1500", "context_window: 65536")
    original = original.replace("context_window: 600", "context_window: 32768")
    original = original.replace("presets:", "presets:\n  analysis: {temperature: 0.4, top_p: 0.95}")
    config.write_text(original, "utf-8")
    ask = run_client.client.ask
    baseline = ask(dry_run=True)
    assert baseline == ask(context="default", dry_run=True)
    assert (baseline.context, baseline.preset, baseline.prompt_budget) == ("default", "code", 1000)
    assert ask(preset="analysis", dry_run=True).prompt_budget == 1000
    assert ask(context="16k", dry_run=True).preset == "code"

    options = dict(model="cloud", context="16k", preset="analysis")
    plan = ask(dry_run=True, **options)
    assert (plan.usable_context, plan.max_output, plan.prompt_budget) == (16384, 8192, 8192)
    assert plan.parameters == {"temperature": 0.1, "top_p": 0.95, "max_tokens": 8192}
    local = ask(model="local", context="16k", preset="analysis", dry_run=True)
    assert local.parameters["temperature"] == 0.4
    assert local.prompt_budget == plan.prompt_budget
    assert ask(dry_run=True) == baseline
    run_client.factory.assert_not_called()

    args = ["--model", "cloud", "--context", "16k", "--preset", "analysis", "--new-session"]
    run_client(*args)
    profile = run_client.factory.call_args.args[0]
    assert profile.sampling == {"temperature": 0.1, "top_p": 0.95}
    assert profile.max_output == 8192
    run_client.chat.assert_called_once_with(plan.messages)
    monkeypatch.setattr(run_cli, "LLMClient", lambda **kw: run_client.client)
    result = CliRunner().invoke(cli.app, ["run", *args])
    assert result.exit_code == 0, result.output
    assert run_client.factory.call_count == 2
    assert run_client.factory.call_args.args[0] == profile
    assert config.read_text("utf-8") == original


def test_unknown_profile(config):
    with pytest.raises(ValueError, match="missing"):
        load_profile("missing", config)
