"""Изолированное окружение без ключей API и запросов к моделям."""
import sys
from unittest.mock import Mock

import pytest
import tiktoken

import llm_client
from llm_client.providers.base import ChatResult, Usage
from llm_client.settings import profiles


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
    # context_manager создаёт токенизатор при импорте. Один символ = один токен.
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: Mock(encode_ordinary=list))
    monkeypatch.delitem(sys.modules, "llm_client.context_manager", raising=False)
    monkeypatch.delattr(llm_client, 'context_manager', raising=False)
    from llm_client import context_manager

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
