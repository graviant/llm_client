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


def test_unknown_profile(config):
    with pytest.raises(ValueError, match="missing"):
        load_profile("missing", config)
