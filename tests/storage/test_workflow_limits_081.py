"""Границы общих лимитов при смене получателя и повторных попытках."""
import pytest
import yaml

from llm_client.workflow import WorkflowLimits, WorkflowRunner
from test_workflow import env
from test_workflow_081 import reply, routed


@pytest.mark.parametrize("short", [0, 1])
@pytest.mark.parametrize("limit", ["max_requests", "max_seconds", "max_tokens", "max_cost_usd_nano"])
def test_exact_global_boundary(routed, limit, short):
    lab = routed
    rates = [dict(provider="local", model=f"engine-{name}", base_url="http://localhost:11434/v1",
                  effective_from="2020-01-01", source="local", input=i, output=i * 2)
             for i, name in enumerate("AB", 1)]
    price = lab.runner.base_dir / "config/pricing.yaml"
    price.write_text(yaml.safe_dump({"rates": rates}), encoding="utf-8")
    # Начинаем с меньшего окна, чтобы первый резерв гарантированно помещался.
    exact = {"max_requests": 2, "max_seconds": 2, "max_tokens": 14 + 32768 + 8192,
             "max_cost_usd_nano": 36000 + (32768 + 8192 * 2) * 1000}
    limits = WorkflowLimits(**{limit: exact[limit] - short})

    def respond(messages):
        lab.clock.advance(1)
        return reply("done")

    lab.provider.extend([respond, respond])
    result = lab.runner.start(*lab.args, step_profiles={"s0": "B", "s1": "A"}, limits=limits)
    assert result.status == ("LIMIT" if short else "COMPLETED")
    assert result.sent_requests == len(lab.log) == 2 - short
    assert result.total_tokens == (2 - short) * 14
    assert result.cost_usd_nano == (36000 if short else 54000)
    assert result.elapsed_ms == (2 - short) * 1000
    price.unlink()
    lab.clock.advance(10)
    assert lab.runner.status(result.id) == result


def test_unknown_cost_of_second_blocks_only_second(routed):
    lab = routed
    price = lab.runner.base_dir / "config/pricing.yaml"
    rate = dict(provider="local", model="engine-A", base_url="http://localhost:11434/v1",
                effective_from="2020-01-01", source="local", input=1, output=2)
    price.write_text(yaml.safe_dump({"rates": [rate]}), encoding="utf-8")
    lab.provider.extend([reply("done"), reply("unexpected")])
    result = lab.runner.start(*lab.args, step_profiles=lab.routes,
                              limits=WorkflowLimits(max_cost_usd_nano=10**10))
    assert result.error_code == "cost_limit" and result.cost_usd_nano == 18000
    assert [a.sent for a in result.attempts] == [True, False]
    assert [p for p, _, _ in lab.log] == ["A"]


def test_length_consumes_limit_and_keeps_partial_answer(routed):
    lab = routed
    lab.provider.extend([reply("draft"), reply("partial", "length"), reply("unexpected")])
    first = lab.runner.start(*lab.args, step_profiles=lab.routes, limits=WorkflowLimits(max_requests=2))
    assert first.status == "FAILED" and first.error_code == "incomplete_response"
    assert first.attempts[-1].finish_reason == "length" and first.steps[-1].answer == "partial"
    second = lab.runner.resume(first.id)
    assert second.status == "LIMIT" and second.total_tokens == 28
    assert [a.sent for a in second.attempts] == [True, True, False]
    assert second.sent_requests == len(lab.log) == 2
    assert second.steps[-1].answer == "partial"
    assert second.steps[-1].request_id == first.steps[-1].request_id != second.attempts[-1].request_id
    assert second.attempts[-1].status == "NOT_SENT"
    with WorkflowRunner(lab.runner.database, base_dir=lab.runner.base_dir,
                        provider_factory=lab.runner.client._provider_factory, clock=lab.clock) as other:
        assert other.status(first.id) == second


def test_resume_replaces_partial_only_when_new_answer_arrives(routed):
    lab = routed
    lab.provider.extend([reply("draft"), reply("partial", "length"), TimeoutError(), reply("final")])
    first = lab.runner.start(*lab.args, step_profiles=lab.routes)
    failed = lab.runner.resume(first.id)
    assert failed.status == "UNKNOWN" and failed.steps[-1].answer == "partial"
    assert failed.steps[-1].request_id == first.steps[-1].request_id
    assert lab.runner.resume(first.id).status == "UNKNOWN" and len(lab.log) == 3
    done = lab.runner.resume(first.id, retry_unknown=True)
    assert done.status == "COMPLETED" and done.steps[-1].answer == "final"
    assert done.steps[-1].request_id == done.attempts[-1].request_id != first.steps[-1].request_id
    assert len(lab.log) == 4 and done.steps[0] == first.steps[0]
