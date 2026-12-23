"""Оценка входа и расход отдельного запроса без внешнего API."""
import json

import pytest

from llm_client import UsageComparison
from llm_client.providers.base import ChatResult, Usage
from llm_client.usage import estimated_input


@pytest.mark.parametrize("usage, status, delta, percent", [
    (Usage(8, 4, 12, 3), "complete", 2, 25.0),
    (Usage(10, 4, 14), "complete", 0, 0.0),
    (Usage(15, 5, 20), "complete", -5, -100 / 3),
    (Usage(0, 0, 0), "complete", 10, None),
    (Usage(prompt=8), "partial", 2, 25.0),
    (Usage(8, 4, None, 2), "partial", 2, 25.0),
    (Usage(completion=0, total=0), "partial", None, None),
    (Usage(reasoning=0), "partial", None, None),
    (Usage(), "missing", None, None),
])
def test_comparison(run_client, usage, status, delta, percent):
    run_client.chat.return_value = ChatResult("Ответ", "stop", usage)
    result = run_client.client.ask()
    report = result.usage_comparison
    assert isinstance(report, UsageComparison)
    assert report.estimated_prompt_tokens == sum(result.plan.tokens_by_section.values()) == 10
    assert report.status == status
    assert report.delta_tokens == delta
    assert report.delta_percent == percent
    assert report.total_tokens == usage.total
    assert report.completion_tokens == usage.completion
    assert report.reasoning_tokens == usage.reasoning
    assert report.summary() in result.output_path.read_text("utf-8")
    if percent is None:
        assert "%" not in report.summary()
    # Нули формата 2 не используются для сравнения.
    session = json.loads(result.session_path.read_text("utf-8"))
    assert session["messages"][-1]["usage"] == usage.legacy_json()


def test_cli_only_after_generation(run_client, capsys):
    run_client("--dry-run")
    assert "[usage]" not in capsys.readouterr().out
    run_client.chat.return_value = ChatResult("Ответ", "length", Usage(8, 4, 12, 3))
    run_client()
    output = capsys.readouterr().out
    assert "[usage] статистика: полная" in output
    assert "оценка 10, факт 8, отклонение +2 (+25.00%)" in output
    assert "ответ 4 | рассуждения 3 | всего 12" in output


def test_partial_stream_does_not_replace_valid_counts():
    usage = Usage.from_api({"prompt_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 0}})
    usage.update_from_api({"prompt_tokens": -1, "completion_tokens": False, "total_tokens": "invalid"})
    assert usage == Usage(12, None, None, 0)
    usage.update_from_api({"completion_tokens": 6, "total_tokens": 18})
    assert usage == Usage(12, 6, 18, 0)
    assert UsageComparison.from_usage(9, usage).delta_percent == -25


@pytest.mark.parametrize("sections", [None, {}, {"task": 0}, [1, 2],
                                      dict(system=1, history=0, materials=0, task=False)])
def test_missing_estimate_is_not_zero(sections):
    comparison = UsageComparison.from_usage(estimated_input(sections), Usage(8, 0, 8))
    assert comparison.estimated_prompt_tokens is None and comparison.status == "complete"
    assert comparison.delta_tokens is None and comparison.delta_percent is None
