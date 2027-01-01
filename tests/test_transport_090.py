"""Возможности и закрытая обработка потока. Только подставные SDK и HTTP."""
from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_client.providers import openai_compat
from llm_client.providers.base import ChatResult, TransportProgress, Usage, chat_with_progress
from llm_client.providers.gemini_native import GeminiProvider, NativeResponse
from llm_client.providers.registry import create_provider, transport_capabilities
from llm_client.settings.profiles import Capabilities, ModelProfile


MESSAGES = [{"role": "user", "content": "Синтетическая задача"}]


def profile(adapter, *, stream=True, stream_usage=False):
    return ModelProfile("demo", adapter, "example", "https://example.invalid/v1", None,
                        4096, 2048, 100, capabilities=Capabilities(stream=stream, stream_usage=stream_usage))


@pytest.mark.parametrize("adapter", ["openai_compat", "gemini_native"])
@pytest.mark.parametrize("stream,include", [(False, False), (True, False), (True, True)])
def test_declared_transport_matches_adapter(monkeypatch, adapter, stream, include):
    p = profile(adapter, stream=stream, stream_usage=include)
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    features = transport_capabilities(p, stream=stream)
    assert not sdk.called
    assert features.stream is stream and features.final_usage
    assert not (features.interim_usage or features.stop_reading or
                features.interrupt_connection or features.confirm_generation_stopped)
    assert features.request_stream_usage == (adapter == "openai_compat" and include)
    if not stream:
        with pytest.raises(ValueError, match="stream"):
            transport_capabilities(p, stream=True)
    if adapter == "openai_compat":
        create = sdk.return_value.chat.completions.create
        item = SimpleNamespace(content="Пример")
        choice = SimpleNamespace(message=item, delta=item, finish_reason="stop")
        response = SimpleNamespace(choices=[choice], usage={"prompt_tokens": 3, "completion_tokens": 1,
                                                            "total_tokens": 4})
        create.return_value = [response] if stream else response
        provider = create_provider(p)
    else:
        data = json.dumps({"candidates": [{"content": {"parts": [{"text": "Пример"}]},
                                           "finishReason": "STOP"}],
                           "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1,
                                             "totalTokenCount": 4}})
        payload = ("data: " + data + "\n\n" if stream else data).encode()
        transport = Mock(return_value=NativeResponse(200, BytesIO(payload)))
        provider = GeminiProvider(p, transport=transport)
    events = []
    answer = chat_with_progress(provider, MESSAGES, stream=stream, observer=events.append)
    assert answer.content == "Пример" and answer.usage.total == 4
    assert events == ([TransportProgress()] if stream else [])
    if adapter == "openai_compat":
        assert create.call_count == 1
        options = create.call_args.kwargs
        assert options.get("stream", False) is stream
        assert options.get("stream_options") == ({"include_usage": True} if include else None)
    else:
        assert transport.call_count == 1
        assert ("streamGenerateContent" in transport.call_args.args[0].full_url) is stream


def test_late_native_block_never_reaches_observer():
    parts = [{"candidates": [{"content": {"parts": [{"text": "private"}]}}]},
             {"candidates": [{"finishReason": "SAFETY"}], "usageMetadata": {"totalTokenCount": 9}}]
    payload = "".join("data: " + json.dumps(item) + "\n\n" for item in parts).encode()
    transport = Mock(return_value=NativeResponse(200, BytesIO(payload)))
    events = []
    result = chat_with_progress(GeminiProvider(profile("gemini_native"), transport=transport),
                                MESSAGES, stream=True, observer=events.append)
    assert events == [TransportProgress()] and "private" not in repr(events)
    assert result.content == result.reasoning == "" and result.finish_reason == "content_filter"
    assert result.usage.total == 9 and transport.call_count == 1


@pytest.mark.parametrize("blocked", [False, True])
def test_broken_observer_does_not_change_outcome(blocked):
    original = ChatResult("private", "content_filter" if blocked else "stop", Usage(5, 2, 7), "hidden")

    def chat(messages, *, on_token):
        assert messages == MESSAGES
        on_token("pri")
        on_token("vate")
        return original

    observer = Mock(side_effect=RuntimeError("Ошибка подписчика"))
    provider = SimpleNamespace(chat=Mock(side_effect=chat))
    answer = chat_with_progress(provider, MESSAGES, stream=True, observer=observer)
    observer.assert_called_once_with(TransportProgress())
    assert provider.chat.call_count == 1
    assert answer == (replace(original, content="", reasoning="") if blocked else original)
    assert answer.usage.total == 7
