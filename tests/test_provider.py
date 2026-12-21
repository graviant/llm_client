from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from llm_client.providers import openai_compat
from llm_client.providers.base import Usage
from llm_client.providers.registry import create_provider
from llm_client.settings.profiles import Capabilities, load_profile


def test_non_streaming_request(config, monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    create = sdk.return_value.chat.completions.create
    message = SimpleNamespace(content="Ответ", reasoning_content="Пояснение")
    create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )
    profile = replace(load_profile("local", config), reasoning_field="reasoning_content",
                      sampling={"top_k": 40, "temperature": 0.2})
    messages = [{"role": "user", "content": "Вопрос"}]
    result = create_provider(profile).chat(messages, max_tokens=50)
    create.assert_called_once_with(model="test-local", messages=messages,
                                   temperature=0.2, max_tokens=50, extra_body={"top_k": 40})
    assert result.content == "Ответ"
    assert result.reasoning == "Пояснение"
    assert result.usage == Usage(5, 3, 8)


def test_stream_with_final_usage_only_chunk(config, monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    create = sdk.return_value.chat.completions.create

    def chunk(content, reason=None):
        choice = SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=reason)
        return SimpleNamespace(choices=[choice])

    usage = SimpleNamespace(prompt_tokens=2, completion_tokens=2, total_tokens=4)
    create.return_value = [chunk("При"), chunk("вет"), chunk(None, "stop"),
                           SimpleNamespace(choices=[], usage=usage)]
    profile = replace(load_profile("local", config), capabilities=Capabilities(stream_usage=True))
    parts = []
    result = create_provider(profile).chat([{"role": "user", "content": "Тест"}],
                                           on_token=parts.append)
    assert create.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert parts == ["При", "вет"]
    assert result.content == "Привет"
    assert result.finish_reason == "stop"
    assert result.usage == Usage(2, 2, 4)
