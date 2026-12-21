"""Проверки используемых конфигураций и сценариев запуска без сети."""
from dataclasses import replace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from llm_client import cli
from llm_client.context.history import Session
from llm_client.providers.base import ChatResult
from llm_client.providers.registry import PROVIDERS
from llm_client.settings import profiles


def test_project_profiles(monkeypatch):
    monkeypatch.setattr(profiles, "load_dotenv", Mock())
    default, names = profiles.list_profiles()
    assert default in names
    for name in names:
        profile = profiles.load_profile(name)
        assert profile.provider in PROVIDERS
        assert profile.prompt_budget > 0
    assert profiles.load_profile().name == default


@pytest.mark.parametrize("changes", [
    {"sampling": {"messages": []}}, {"extra": {"max_tokens": 5000}},
    {"extra": {"stream": True}}, {"tokenizer_safety": float("nan")},
    {"timeout": -1}, {"context_window": "1500"}, {"base_url": "localhost"},
    {"api_key_env": False}, {"base_url": None}, {"provider": ""},
])
def test_bad_configuration(config, changes):
    with pytest.raises(ValueError):
        replace(profiles.load_profile(path=config), **changes).validate()


def test_ping_falls_back_to_non_streaming(config, monkeypatch):
    profile = replace(profiles.load_profile("local", config),
                      capabilities=profiles.Capabilities(stream=False))
    factory = Mock()
    factory.return_value.chat.return_value = ChatResult("offline-test-ok", "stop")
    monkeypatch.setattr(cli, "load_profile", lambda name: profile)
    monkeypatch.setattr(cli, "create_provider", factory)
    result = CliRunner().invoke(cli.app, ["ping", "-m", "local"])
    assert result.exit_code == 0
    assert result.output.count("offline-test-ok") == 1
    assert factory.return_value.chat.call_args.kwargs == {"on_token": None, "max_tokens": 100}


@pytest.mark.parametrize("payload", [
    b'{"version":2,"files":[{}]}', b'{"version":2,"messages":null}', b'\xff\xfe',
])
def test_invalid_session_data(tmp_path, payload):
    path = tmp_path / "session.json"
    path.write_bytes(payload)
    warnings = []
    session = Session.load(path, log=warnings.append)
    assert session.replace_existing and warnings
    assert path.read_bytes() == payload


def test_token_markers_in_source_are_plain_text(context):
    marker = "<|endoftext|>"
    assert context.estimate_tokens(marker, 1) == len(marker)
    context._enc.encode.assert_not_called()
