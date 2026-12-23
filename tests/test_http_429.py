"""Локальная диагностика HTTP 429 без сетевых вызовов."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import APIStatusError

from llm_client.providers import retry
from llm_client.settings.profiles import load_profile


def error(body, after=None):
    headers = {"Retry-After": after} if after is not None else {}
    response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                               headers=headers, history=[], next_request=None)
    return APIStatusError("private-marker", response=response, body=body)


def test_pplx_profile_preserves_budget():
    profile = load_profile("pplx-glm")
    assert (profile.context_window, profile.max_output_limit) == (1_000_000, 131_072)
    assert (profile.usable_context, profile.max_output, profile.prompt_budget) == (120_000, 64_000, 56_000)
    caps = profile.capabilities
    assert caps.stream and caps.stream_usage and caps.reasoning and caps.json_schema


@pytest.mark.parametrize("body, reason", [
    ({"message": "Request rate limit exceeded, please try again later."}, "request_rate"),
    ({"error": {"message": "Token rate limit exceeded, please try again later."}}, "token_rate"),
    ({"message": "upstream model is overloaded, please try again later"}, "overloaded"),
    ({"type": "rate_limit_error", "message": "private-marker"}, "unknown"),
    (None, "unknown"),
])
def test_exhaustion_safe(body, reason, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(retry.time, "sleep", sleep)
    send = Mock(side_effect=error(body, "2"))
    logs = []
    with pytest.raises(retry.RateLimitExceeded) as exc:
        retry.with_retry(send, log=logs.append)
    assert exc.value.event.reason == reason and exc.value.event.delay is None
    assert "private-marker" not in str(logs) + str(exc.value)
    assert exc.value.__context__ is None
    assert send.call_count == len(logs) == 3
    assert "3/3" in logs[-1] and "HTTP 429" in logs[-1]
    assert [c.args for c in sleep.call_args_list] == [(2,), (2,)]


@pytest.mark.parametrize("header, expected", [
    ("0", 0), ("1.5", 1.5), ("Wed, 21 Oct 2015 07:28:00 GMT", 5),
    ("bad", None), ("-1", None), ("NaN", None), (None, None),
])
def test_pause_and_recovery(header, expected, monkeypatch):
    monkeypatch.setattr(retry.time, "time", lambda: 1445412475)
    monkeypatch.setattr(retry.random, "uniform", lambda *_: 0.25)
    sleep = Mock()
    monkeypatch.setattr(retry.time, "sleep", sleep)
    events = []
    with retry.observe_rate_limits(lambda event, total: events.append(event)):
        assert retry.with_retry(Mock(side_effect=[error(None, header), "ok"])) == "ok"
    assert events[0].retry_after == expected
    sleep.assert_called_once_with(2.25 if expected is None else expected)
    logs = []
    retry.with_retry(Mock(side_effect=[error(None), "ok"]), log=logs.append)
    assert len(logs) == len(events) == 1
