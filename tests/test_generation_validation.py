"""Проверки итогового запроса без обращения к серверу."""
from dataclasses import replace
from unittest.mock import Mock

import pytest
import yaml

from llm_client.providers import openai_compat
from llm_client.providers.registry import generation_parameters
from llm_client.settings.profiles import Capabilities, load_profile


@pytest.fixture
def profile(config):
    return load_profile("local", config)


@pytest.mark.parametrize("changes, error", [
    ({"max_output_limit": 99}, "max_output_limit"),
    ({"max_output_limit": True}, "max_output_limit"),
    ({"capabilities": Capabilities(stream=False, stream_usage=True)}, "stream_usage"),
    ({"capabilities": Capabilities(reasoning=1)}, "capabilities"),
    ({"supported_parameters": "top_k"}, "supported_parameters"),
    ({"extra": {"max_completion_tokens": 40}}, "служебные"),
    ({"sampling": {"max_tokens": 2}}, "служебные"),
])
def test_bad_profile(profile, changes, error):
    with pytest.raises(ValueError, match=error):
        generation_parameters(replace(profile, **changes), False, {})


@pytest.mark.parametrize("key, value", [
    ("temperature", True), ("temperature", float("nan")), ("temperature", 2.01),
    ("top_p", float("inf")), ("top_p", -0.01), ("top_k", 1.5),
    ("min_p", 2), ("repeat_penalty", 0), ("presence_penalty", -3),
    ("frequency_penalty", "0"), ("stop", ["ok", 3]), ("seed", False), ("n", 2),
    ("max_tokens", 101), ("max_tokens", False), ("max_completion_tokens", 10),
    ("logprobs", 1), ("top_logprobs", 5),
    ("stream_options", {}), ("response_format", {"type": "other"}),
])
def test_invalid_override_before_sdk_call(profile, monkeypatch, key, value):
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    provider = openai_compat.OpenAICompatProvider(profile)
    with pytest.raises(ValueError, match=key):
        provider.chat([], **{key: value})
    sdk.return_value.chat.completions.create.assert_not_called()


def test_server_limit_survives_context_choice(config):
    data = yaml.safe_load(config.read_text("utf-8"))
    data["profiles"]["cloud"].update(context_window=32768, max_output_limit=4096)
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_profile(path=config).max_output == 200
    with pytest.raises(ValueError, match="max_output_limit"):
        load_profile(path=config, context="16k")


@pytest.mark.parametrize("setting, value, error", [
    ("supported_parameters", ["temperature"], "top_p"),
    ("sampling", {"temperature": -1}, "temperature"),
    ("extra", {"response_format": {"type": "json_schema"}}, "json_schema"),
    ("extra", {"reasoning_effort": "high"}, "reasoning"),
    ("capabilities", {"stream": False, "stream_usage": True}, "stream_usage"),
])
def test_same_rejection_for_preview_and_run(config, run_client, setting, value, error):
    data = yaml.safe_load(config.read_text("utf-8"))
    data["profiles"]["cloud"][setting] = value
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    for preview in (True, False):
        with pytest.raises(ValueError, match=error):
            run_client.client.ask(dry_run=preview)
    run_client.factory.assert_not_called()


def test_validate_only_effective_parameters(profile):
    profile = replace(profile, supported_parameters=("temperature", "top_p", "top_k"),
                      extra={"temperature": -5, "top_k": 42}, sampling={"top_p": 0.9})
    params = generation_parameters(profile, False, {"temperature": 0, "max_tokens": 40})
    assert params == {"temperature": 0, "top_p": 0.9, "max_tokens": 40, "extra_body": {"top_k": 42}}
    with pytest.raises(ValueError, match="seed"):
        generation_parameters(profile, False, {"temperature": 1, "seed": 1})


def test_stream_options(profile):
    with pytest.raises(ValueError, match="stream"):
        generation_parameters(replace(profile, capabilities=Capabilities(stream=False)), True, {})
    assert generation_parameters(profile, True, {}) == {"max_tokens": 100, "stream": True}
    profile = replace(profile, capabilities=Capabilities(stream_usage=True))
    assert generation_parameters(profile, False, {}) == {"max_tokens": 100}
    assert generation_parameters(profile, True, {})["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("overrides, error", [
    ({"reasoning_effort": "invalid"}, "reasoning_effort"),
    ({"enable_thinking": "true"}, "enable_thinking"),
    ({"enable_thinking": False, "thinking_budget": 10}, "reasoning"),
    ({"reasoning_effort": "none", "enable_thinking": True}, "reasoning"),
    ({"thinking_budget": 50, "max_tokens": 50}, "thinking_budget"),
    ({"response_format": {"type": "json_schema"}}, "json_schema"),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "a"}}}, "json_schema"),
])
def test_invalid_reasoning_or_schema(profile, overrides, error):
    profile = replace(profile, capabilities=Capabilities(reasoning=True, json_schema=True))
    with pytest.raises(ValueError, match=error):
        generation_parameters(profile, False, overrides)


def test_extra_must_be_json_without_disclosing_values(profile):
    with pytest.raises(ValueError, match="JSON") as error:
        generation_parameters(profile, False, {"custom": {"private-marker": float("nan")}})
    assert "private-marker" not in str(error.value)


def test_supported_reasoning_and_schema(profile):
    profile = replace(profile, capabilities=Capabilities(reasoning=True, json_schema=True))
    fmt = {"type": "json_schema", "json_schema": {"name": "test", "schema": {"type": "object"}}}
    params = generation_parameters(profile, False, {"response_format": fmt, "thinking_budget": 99})
    assert params == {"response_format": fmt, "max_tokens": 100, "extra_body": {"thinking_budget": 99}}
