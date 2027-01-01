"""Изолированное окружение без ключей API и запросов к моделям."""
import sys
from unittest.mock import Mock

import pytest
import tiktoken

import llm_client
from llm_client.providers.base import ChatResult, Usage
from llm_client.settings import profiles
from provider_harness_081 import Allowance, Grant, MODES, adapter


def pytest_addoption(parser):
    group = parser.getgroup("provider-081", "Испытания провайдеров (только имитация)")
    for mode in ("local-llm", "live-api", "benchmark", "paid-api"):
        group.addoption("--allow-" + mode, action="store_true")
    group.addoption("--provider-profile", action="append", default=[])
    group.addoption("--provider-dataset")
    group.addoption("--provider-max-calls", type=int)
    group.addoption("--provider-max-cost-nano", type=int)


def _grant(config):
    get = config.getoption
    return Grant(frozenset(m for m in MODES if get("allow_" + m)),
                 frozenset(get("provider_profile")), get("provider_dataset"),
                 get("provider_max_calls"), get("provider_max_cost_nano"), get("allow_paid_api"))


def _modes(item):
    return MODES.intersection(mark.name for mark in item.iter_markers())


def pytest_collection_modifyitems(config, items):
    grant = _grant(config)
    allowed, denied = [], []
    for item in items:
        (allowed if grant.enabled(_modes(item)) else denied).append(item)
    if denied:
        items[:] = allowed
        config.hook.pytest_deselected(items=denied)


@pytest.fixture(scope="session")
def _provider_allowance(pytestconfig):
    return Allowance(_grant(pytestconfig))


@pytest.fixture
def provider_adapter(request, _provider_allowance):
    modes = _modes(request.node)
    return lambda profile, transport: adapter(_provider_allowance, modes, profile, transport)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    # Даже разрешённые режимы используют только имитацию. Охватываем подготовку
    # и завершение фикстур, в том числе прямое создание SDK вместо provider_adapter.
    if _modes(item):
        from rag_fixture import offline
        with offline():
            yield
    else:
        yield


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "ROOT", tmp_path)
    monkeypatch.setattr(profiles, "load_dotenv", Mock())
    (tmp_path / "config").mkdir()
    path = tmp_path / "config/models.yaml"
    path.write_text("""
default: cloud
presets:
  code: {temperature: 0.2, top_p: 0.9}
profiles:
  cloud:
    provider: openai_compat
    model: test-cloud
    base_url: https://example.invalid/v1
    api_key_env: LLMC_TEST_KEY
    context_window: 1500
    usable_context: 1200
    max_output: 200
    tokenizer_safety: 1.0
    preset: code
    sampling: {temperature: 0.1}
  local:
    provider: openai_compat
    model: test-local
    base_url: http://localhost:11434/v1
    api_key_env: null
    context_window: 600
    max_output: 100
    tokenizer_safety: 1.0
""", encoding="utf-8")
    return path


@pytest.fixture
def context(monkeypatch):
    # И при пустом кеше используем только заглушку: один символ = один токен.
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: Mock(encode_ordinary=list))
    monkeypatch.delitem(sys.modules, "llm_client.context_manager", raising=False)
    monkeypatch.delattr(llm_client, 'context_manager', raising=False)
    from llm_client import context_manager
    monkeypatch.setattr(context_manager, "_enc", tiktoken.get_encoding(context_manager.TOKENIZER))

    yield context_manager
    sys.modules.pop('llm_client.context_manager', None)
    del llm_client.context_manager


@pytest.fixture
def run_client(tmp_path, monkeypatch, config, context):
    monkeypatch.chdir(tmp_path)
    import main

    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("Роль", encoding="utf-8")
    (tmp_path / "task.md").write_text("Задача", encoding="utf-8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Ответ", "stop", Usage(10, 4, 14))
    factory = Mock(return_value=provider)
    client = llm_client.LLMClient(tmp_path, provider_factory=factory, log=print)

    def run(*args):
        main.main(list(map(str, args)), client=client)

    run.client = client
    run.factory = factory
    run.chat = provider.chat
    return run


class ScriptedProvider:
    """Очередь синтетических ответов, исключений и управляемых действий."""
    def __init__(self):
        from collections import deque
        self.queue = deque()
        self.calls = []

    def extend(self, items):
        self.queue.extend(items)

    def chat(self, messages, **kwargs):
        from copy import deepcopy
        self.calls.append(deepcopy(messages))
        item = self.queue.popleft()
        if isinstance(item, BaseException):
            raise item
        return item(messages) if callable(item) else item


@pytest.fixture
def scripted_provider():
    return ScriptedProvider()


@pytest.fixture
def controlled_clock():
    class Clock:
        value = 100.0
        def __call__(self):
            return self.value
        def advance(self, seconds):
            self.value += seconds
    return Clock()
