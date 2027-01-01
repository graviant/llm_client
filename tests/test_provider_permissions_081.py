"""P01: метки не дают полномочий. Все попытки идут в подставной SDK."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from openai import APIStatusError
import pytest

from llm_client.providers import retry
from provider_harness_081 import Allowance, DATASET, Grant, MODES, TARGETS, adapter, messages


FULL = Grant(MODES, frozenset(TARGETS), DATASET, 2, 20, True)


def test_unmarked_not_authorized(provider_adapter):
    transport = Mock()
    provider = provider_adapter("free-081", transport)
    with pytest.raises(PermissionError):
        provider.chat(messages())
    transport.assert_not_called()


@pytest.mark.parametrize("markers,profile,options", [
    ({"live_api"}, "free-081", {"modes": frozenset()}),
    ({"local_llm"}, "local-081", {"modes": {"live_api"}}),
    ({"live_api"}, "paid-081", {"paid": False}),
    ({"live_api"}, "unknown-081", {}),
    ({"live_api"}, "paid-081", {"max_cost_nano": 9}),
    ({"live_api"}, "free-081", {"max_cost_nano": None}),
    ({"live_api"}, "free-081", {"max_calls": None}),
    ({"live_api"}, "free-081", {"max_calls": 0}),
    ({"live_api"}, "free-081", {"max_calls": True}),
    ({"live_api"}, "free-081", {"dataset": None}),
    ({"live_api"}, "free-081", {"dataset": "private"}),
    ({"live_api"}, "free-081", {"profiles": {"local-081"}}),
    ({"live_api"}, "other", {"profiles": {"other"}}),
    ({"benchmark"}, "paid-081", {}),
    ({"local_llm"}, "free-081", {}),
    ({"live_api", "benchmark"}, "paid-081", {"modes": {"benchmark"}}),
    ({"live_api", "benchmark"}, "paid-081", {"modes": {"live_api"}}),
    (MODES, "local-081", {"modes": {"local_llm", "benchmark"}}),
    (MODES, "paid-081", {"paid": False}),
])
def test_denied_even_direct_sdk(markers, profile, options):
    grant = replace(FULL, **options)
    allowance = Allowance(grant)
    transport = Mock()
    provider = adapter(allowance, markers, profile, transport)
    with pytest.raises(PermissionError):
        provider.chat(messages())
    with pytest.raises(PermissionError):
        provider.client.chat.completions.create(model=profile, messages=messages(), max_tokens=4)
    transport.assert_not_called()
    assert allowance.calls == allowance.reserved == 0


@pytest.mark.parametrize("override", [
    {"model": "other"}, {"messages": [{"role": "user", "content": "private"}]},
    {"headers": {"Authorization": "private"}}, {"max_tokens": 5},
])
def test_unapproved_payload(override):
    transport = Mock()
    provider = adapter(Allowance(FULL), MODES, "free-081", transport)
    params = {"model": "free-081", "messages": messages(), "max_tokens": 4}
    with pytest.raises(PermissionError):
        provider.client.chat.completions.create(**(params | override))
    transport.assert_not_called()


@pytest.mark.parametrize("options", [{"max_calls": 1}, {"max_cost_nano": 19}])
def test_retry_reserves_again(monkeypatch, options):
    monkeypatch.setattr(retry.time, "sleep", Mock())
    response = SimpleNamespace(status_code=429, headers={}, request=SimpleNamespace(headers={}),
                               history=[], next_request=None)
    transport = Mock(side_effect=APIStatusError("limit", response=response, body={}))
    allowance = Allowance(replace(FULL, **options))
    provider = adapter(allowance, MODES, "paid-081", transport)
    with pytest.raises(PermissionError):
        provider.chat(messages())
    transport.assert_called_once_with("paid-081", messages())
    assert (allowance.calls, allowance.reserved) == (1, 10)


def test_shared_exact_budget():
    allowance = Allowance(FULL)
    transport = Mock(return_value="ok")

    def attempt(_):
        provider = adapter(allowance, MODES, "paid-081", transport)
        try:
            return provider.client.chat.completions.create(
                model="paid-081", messages=messages(), max_tokens=4)
        except PermissionError:
            return "denied"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(8)))
    assert results.count("ok") == transport.call_count == allowance.calls == 2
    assert allowance.reserved == 20


def test_marker_registration_and_combined_selection(pytestconfig):
    from conftest import pytest_collection_modifyitems

    names = {s.split(":")[0] for s in pytestconfig.getini("markers")}
    assert MODES <= names
    config = Mock()
    options = dict(allow_local_llm=False, allow_live_api=False, allow_benchmark=True,
                   allow_paid_api=True, provider_profile=["paid-081"], provider_dataset=DATASET,
                   provider_max_calls=1, provider_max_cost_nano=10)
    config.getoption = options.__getitem__

    def item(*names):
        return SimpleNamespace(iter_markers=lambda: [SimpleNamespace(name=n) for n in names])

    plain, bench, mixed, all_modes = item(), item("benchmark"), item("benchmark", "live_api"), item(*MODES)
    items = [plain, bench, mixed, all_modes]
    pytest_collection_modifyitems(config, items)
    assert items == [plain, bench]
    config.hook.pytest_deselected.assert_called_once_with(items=[mixed, all_modes])
    options["allow_live_api"] = True
    items = [mixed, all_modes]
    pytest_collection_modifyitems(config, items)
    assert items == [mixed]
