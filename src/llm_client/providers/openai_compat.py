"""Любой OpenAI-совместимый сервер: Perplexity, vLLM, llama.cpp, LM Studio, Ollama /v1."""
from __future__ import annotations

import time
from typing import Callable

from openai import OpenAI

from llm_client.providers.base import ChatResult, Usage
from llm_client.providers.retry import dispatch_timeout, with_retry
from llm_client.providers.validation import validate_generation
from llm_client.settings.profiles import ModelProfile

# Всё, чего нет в этом списке (top_k, min_p, repeat_penalty, reasoning_effort...),
# уходит в extra_body — так нестандартные параметры доходят до сервера.
STANDARD = {"model", "messages", "max_tokens", "temperature", "top_p", "stop",
            "seed", "presence_penalty", "frequency_penalty", "response_format"}


class OpenAICompatProvider:
    # dispatch_timeout вызывается ровно один раз перед каждой передачей SDK.
    dispatch_at_transport = True

    def __init__(self, profile: ModelProfile):
        self.profile = profile
        self.client = OpenAI(
            api_key=profile.api_key() or "local",
            base_url=profile.base_url,
            timeout=profile.timeout,
            max_retries=0,  # повторы делает with_retry, с логом
        )

    def chat(self, messages: list[dict],
             on_token: Callable[[str], None] | None = None,
             **overrides) -> ChatResult:
        stream = on_token is not None
        params = self.generation_parameters(self.profile, stream, overrides)
        params.update(model=self.profile.model, messages=messages)
        t0 = time.perf_counter()
        def send():
            create = self.client.chat.completions.create
            timeout = dispatch_timeout(self.profile.timeout)
            return create(**params, **({"timeout": timeout} if timeout is not None else {}))
        resp = with_retry(send)
        result = self._collect(resp, on_token) if stream else self._single(resp)
        result.usage = result.usage.for_endpoint(self.profile.provider, self.profile.model, self.profile.base_url)
        result.elapsed = time.perf_counter() - t0
        return result

    @staticmethod
    def generation_parameters(p: ModelProfile, stream: bool, overrides: dict) -> dict:
        """Общий расчёт настроек для SDK и подготовки метаданных без создания клиента."""
        p.validate()
        if not isinstance(overrides, dict) or any(not isinstance(k, str) or not k.strip() for k in overrides):
            raise ValueError("Переопределения должны быть словарём со строковыми ключами")
        reserved = {"messages", "model", "extra_body", "stream", "stream_options", "max_completion_tokens"}
        if reserved & overrides.keys():
            raise ValueError(f"Нельзя переопределять служебные поля запроса: {sorted(reserved & overrides.keys())}")
        merged = {"max_tokens": p.max_output, **p.extra, **p.sampling, **overrides}
        validate_generation(p, merged, stream)
        params = {k: v for k, v in merged.items() if k in STANDARD}
        extra = {k: v for k, v in merged.items() if k not in STANDARD}
        if extra:
            params["extra_body"] = extra
        if stream:
            params["stream"] = True
            if p.capabilities.stream_usage:
                params["stream_options"] = {"include_usage": True}
        return params

    def _single(self, resp) -> ChatResult:
        choice = resp.choices[0]
        return ChatResult(content=choice.message.content or "",
                          finish_reason=choice.finish_reason,
                          usage=Usage.from_api(getattr(resp, "usage", None)),
                          reasoning=self._reasoning(choice.message))

    def _collect(self, stream, on_token) -> ChatResult:
        parts, thoughts, finish, usage = [], [], None, Usage()
        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage.update_from_api(chunk.usage)
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            if ch.delta.content:
                parts.append(ch.delta.content)
                on_token(ch.delta.content)
            if r := self._reasoning(ch.delta):
                thoughts.append(r)
            if ch.finish_reason:
                finish = ch.finish_reason
        return ChatResult("".join(parts), finish, usage, "".join(thoughts))

    def _reasoning(self, obj) -> str:
        name = self.profile.reasoning_field
        if not name:
            return ""
        value = getattr(obj, name, None)
        if value is None:
            value = (getattr(obj, "model_extra", None) or {}).get(name)
        return value or ""
