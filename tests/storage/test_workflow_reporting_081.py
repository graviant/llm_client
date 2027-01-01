"""R09: реальные записи синтетических вызовов, повтор, лимиты и обрыв."""
import pytest
import yaml

from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.workflow import WorkflowLimits, WorkflowRunner
from test_workflow import env, spec


@pytest.mark.parametrize("priced", [True, False])
def test_report_saved_grouping_without_repricing(env, priced):
    runner, pid, _, provider, clock = env
    config = runner.base_dir / "config/models.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["profiles"]["second"] = dict(data["profiles"]["local"], model="second-model")
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    pricing = runner.base_dir / "config/pricing.yaml"
    rate = dict(provider="local", base_url="http://localhost:11434/v1", model="test-local",
                effective_from="2020-01-01", source="local", input="0.001", output="0.002", cached_input="0")
    rates = [rate]
    if priced:
        rates.append(dict(rate, model="second-model", input="0.002"))
    pricing.write_text(yaml.safe_dump({"rates": rates}), encoding="utf-8")

    def last(messages):
        clock.advance(2)
        return ChatResult("ok", "stop", Usage(20, 20, 40, cached=0), elapsed=0.300)

    provider.extend([ChatResult("first", "stop", Usage(80, 20, 100, cached=0), elapsed=0.100),
                     ChatResult("second", "stop", Usage(60, 0, 60, cached=60), elapsed=0.200), last])
    result = runner.start(spec(3), pid, "task", model="local", step_profiles={"s2": "second"})
    assert len(provider.calls) == result.sent_requests == 3 and result.status == "COMPLETED"
    assert [a.cost_usd_nano for a in result.attempts] == [120, 0, 80 if priced else None]
    assert [a.request_id for a in result.attempts] == [s.request_id for s in result.steps]
    assert [s.prompt for s in result.steps] == ["analyst", "reviewer", "analyst"]
    assert [(g.profile, g.provider, g.model, g.sent_requests, g.total_tokens, g.elapsed_ms)
            for g in result.models] == [("local", "openai_compat", "test-local", 2, 160, 300),
                                        ("second", "openai_compat", "second-model", 1, 40, 300)]
    assert result.models[0].cost_usd_nano == 120
    assert result.models[1].cost_usd_nano == (80 if priced else None)
    assert result.elapsed_ms == 2000
    assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (160, 40, 200)
    assert result.cost_usd_nano == (200 if priced else None)
    assert result.known_cost_usd_nano == (200 if priced else 120)
    clock.advance(60)
    pricing.write_text("rates: []", encoding="utf-8")
    config.write_text("profiles: {}", encoding="utf-8")
    with WorkflowRunner(runner.database, base_dir=runner.base_dir, clock=clock,
                        provider_factory=lambda _: provider) as other:
        assert other.status(result.id) == result
    assert len(provider.calls) == 3


def test_report_unknown_explicit_retry_and_incomplete_response(env):
    runner, pid, _, provider, _ = env
    provider.extend([TimeoutError("hidden"), ChatResult("partial", "length", Usage(5, 2, 7))])
    result = runner.start(spec(1), pid, "task", model="local")
    assert result.status == "UNKNOWN" and result.total_tokens is None
    assert runner.resume(result.id).status == "UNKNOWN" and len(provider.calls) == 1
    retried = runner.resume(result.id, retry_unknown=True)
    assert len(provider.calls) == retried.sent_requests == retried.steps[0].sent_requests == 2
    assert retried.status == retried.steps[0].status == "FAILED"
    assert retried.error_code == "incomplete_response"
    assert [a.number for a in retried.attempts] == [1, 2]
    assert len({a.request_id for a in retried.attempts}) == 2
    assert [a.status for a in retried.attempts] == ["UNKNOWN", "FAILED"]
    assert retried.attempts[-1].finish_reason == "length"
    assert retried.attempts[-1].total_tokens == 7
    for level in (retried, retried.steps[0], retried.models[0]):
        assert level.total_tokens is None and level.known_total_tokens == 7
        assert level.sent_requests == 2
    assert "hidden" not in repr(retried)


def test_report_unsent_is_not_usage(env):
    runner, pid, _, provider, _ = env
    provider.extend([ChatResult("ok", "stop", Usage(3, 1, 4))])
    result = runner.start(spec(2), pid, "task", model="local", limits=WorkflowLimits(max_requests=1))
    assert result.status == "LIMIT" and result.error_code == "request_limit"
    assert [a.sent for a in result.attempts] == [True, False]
    assert result.attempts[1].status == "NOT_SENT" and result.attempts[1].total_tokens is None
    assert len(provider.calls) == result.sent_requests == result.models[0].sent_requests == 1
    assert result.total_tokens == result.models[0].total_tokens == 4
    assert result.steps[1].sent_requests == 0 and result.steps[1].cost_usd_nano == 0


@pytest.mark.parametrize("delay", [0, 0.125])
def test_elapsed_failure_zero_and_unknown(env, delay):
    runner, pid, _, provider, clock = env

    def interrupted(messages):
        clock.advance(delay)
        raise TimeoutError("private")

    provider.extend([interrupted])
    result = runner.start(spec(1), pid, "task", model="local")
    assert result.status == "UNKNOWN" and len(provider.calls) == 1
    for level in (result, result.models[0], result.steps[0], result.attempts[0]):
        assert level.elapsed_ms == round(delay * 1000)
    # В старой записи измерения длительности вызова могло не быть.
    with runner.write_factory.begin() as db:
        db.get(m.LLMRequest, result.attempts[0].request_id).elapsed_ms = None
    saved = runner.status(result.id)
    assert saved.elapsed_ms == round(delay * 1000)
    assert all(row.elapsed_ms is None for row in (saved.steps[0], saved.attempts[0], saved.models[0]))
    assert len(provider.calls) == 1


@pytest.mark.parametrize("reason, expected", [("tool_calls", "tool_calls"),
                                              ("private detail\nfrom server", "other")])
def test_report_uses_safe_finish_codes(env, reason, expected):
    runner, pid, _, provider, _ = env
    provider.extend([ChatResult("unfinished", reason, Usage(4, 2, 6))])
    result = runner.start(spec(1), pid, "task", model="local")
    assert len(provider.calls) == 1 and result.status == "FAILED"
    assert result.attempts[0].finish_reason == expected and "private detail" not in repr(result)
    assert result.error_code == "incomplete_response" and result.total_tokens == 6
