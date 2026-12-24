from llm_client.providers.base import Usage
from llm_client.usage import account_usage


def test_g01_independent_api_examples_and_provenance():
    compat = Usage.from_api(dict(prompt_tokens=49, completion_tokens=3, total_tokens=128))
    native = Usage.from_native(dict(promptTokenCount=49, candidatesTokenCount=3,
                                    thoughtsTokenCount=45, totalTokenCount=97))
    assert (compat.prompt, compat.completion, compat.reasoning, compat.total) == (49, 3, None, 128)
    assert (native.prompt, native.completion, native.reasoning, native.total) == (49, 3, 45, 97)
    a, b = map(account_usage, (compat, native))
    assert (a.total, a.unattributed, a.total_source) == (128, 76, "api")
    assert (b.total, b.unattributed, b.total_source) == (97, 0, "api")
    assert compat.raw == {"prompt_tokens": 49, "completion_tokens": 3, "total_tokens": 128}
    assert native.raw["thoughtsTokenCount"] == 45 and "toolUsePromptTokenCount" not in native.raw
    assert native.tool_tokens is None and Usage.from_native({"toolUsePromptTokenCount": 0}).tool_tokens == 0


def test_g02_overlapping_and_disjoint_categories():
    compat = Usage.from_api(dict(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                                completion_tokens_details={"reasoning_tokens": 3},
                                prompt_tokens_details={"cached_tokens": 4}))
    native = Usage.from_native(dict(promptTokenCount=10, candidatesTokenCount=2, thoughtsTokenCount=3,
                                    toolUsePromptTokenCount=7, cachedContentTokenCount=4, totalTokenCount=22))
    assert account_usage(compat).minimum == 15 and account_usage(compat).output == 5
    assert account_usage(native).minimum == 22 and account_usage(native).output == 5
    assert native.tool_tokens == 7 and native.cached == 4


def test_g03_missing_invalid_overflow_and_contradiction():
    calculated = account_usage(Usage.from_api({"prompt_tokens": 10, "completion_tokens": 5}))
    assert (calculated.total, calculated.total_source) == (15, "calculated")
    assert account_usage(Usage.from_native({"promptTokenCount": 10, "candidatesTokenCount": 5})).total is None
    invalid = Usage.from_api({"prompt_tokens": -1, "completion_tokens": 1.5, "total_tokens": 2**63})
    assert invalid.prompt is invalid.completion is invalid.total is None
    assert account_usage(invalid).inconsistent
    overflow = account_usage(Usage.from_api({"prompt_tokens": 2**63-1, "completion_tokens": 1}))
    assert overflow.total is None and overflow.inconsistent
    inconsistent = Usage.from_native({"promptTokenCount": 10, "candidatesTokenCount": 5,
                                      "thoughtsTokenCount": 2, "toolUsePromptTokenCount": 0, "totalTokenCount": 12})
    a = account_usage(inconsistent)
    assert a.inconsistent and a.total == 17 and a.total_source == "conservative" and a.unattributed is None
    assert inconsistent.total == 12 and inconsistent.raw["totalTokenCount"] == 12


def test_g05_g13_decreasing_cumulative_usage_fails_closed():
    usage=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    usage.update_from_native({"promptTokenCount":40,"totalTokenCount":90})
    usage.update_from_native({"totalTokenCount":97})
    accounting=account_usage(usage)
    assert usage.total==97 and usage.prompt==49 and accounting.total==97 and accounting.inconsistent
    assert usage.raw_conflicts["prompt"]==[49,40] and usage.raw_conflicts["total"]==[97,90]


def test_g03_compatible_helium_requires_reported_total(config, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import Mock
    from llm_client.providers import openai_compat
    from llm_client.settings.profiles import load_profile
    from llm_client.pricing import Tariff, calculate_cost_details

    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    provider = openai_compat.OpenAICompatProvider(replace(
        load_profile("local", config), model="gemini-helium",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"))
    raw = {"prompt_tokens": 49, "completion_tokens": 3,
           "prompt_tokens_details": {"cached_tokens": 0}}
    choice = SimpleNamespace(message=SimpleNamespace(content="answer"), finish_reason="stop")
    sdk.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[choice], usage=raw)
    messages = [{"role": "user", "content": "task"}]
    rate = Tariff("gemini", "gemini-helium", "2026-12-24", "local", "1.50", "7.50")
    usage = provider.chat(messages).usage
    accounting = account_usage(usage)
    assert (accounting.total, accounting.minimum, accounting.total_source) == (None, 52, "unknown")
    assert calculate_cost_details(usage, rate).reason == "incomplete_usage"
    assert account_usage(Usage.from_api(raw)).total == 52


def test_g03_reasoning_alias_conflict():
    raw = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20,
           "reasoning_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 2}}
    usage = Usage.from_api(raw)
    assert usage.raw["reasoning_tokens"] == 12
    assert usage.raw["completion_tokens_details.reasoning_tokens"] == 2
    accounting = account_usage(usage)
    assert accounting.inconsistent and accounting.minimum == accounting.total == 22
    assert accounting.total_source == "conservative"
    usage.update_from_api({"reasoning_tokens": 2})
    assert account_usage(usage).inconsistent and account_usage(usage).minimum == 22


def test_g12_cache_only_and_tools_only():
    from llm_client.usage import UsageComparison
    for field in ("cachedContentTokenCount", "toolUsePromptTokenCount"):
        for value in (0, 7):
            assert UsageComparison.from_usage(None, Usage.from_native({field: value})).status == "partial"
    assert UsageComparison.from_usage(None, Usage.from_native({})).status == "missing"


def test_g03_aliases_agree_and_stream_conflict_roundtrip():
    from llm_client.usage import usage_record, usage_from_record
    usage = Usage.from_api({"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20,
                            "reasoning_tokens": 2, "completion_tokens_details": {"reasoning_tokens": 2}})
    assert usage.raw["reasoning_tokens"] == usage.raw["completion_tokens_details.reasoning_tokens"] == 2
    assert not account_usage(usage).inconsistent
    usage.update_from_api({"reasoning_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 2}})
    usage.update_from_api({"reasoning_tokens": 0})
    record = usage_record(usage)
    restored = usage_from_record(record)
    assert record["raw_conflicts"]["reasoning"][0] == 12
    assert account_usage(restored).total == 22 and account_usage(restored).inconsistent
    assert record["sources"]["reasoning"] == "conservative"
    compatible = Usage.from_api({"prompt_tokens": 1, "completion_tokens": 2})
    compatible = compatible.for_endpoint("openai_compat", "gemini-helium", "https://example.invalid")
    record = usage_record(compatible)
    assert record["minimum"] == 3 and record["accounted_total"] is None
    assert usage_from_record(record).requires_reported_total
    del record["requires_reported_total"]
    assert account_usage(usage_from_record(record)).total == 3
