"""Нативный Gemini Developer API: generateContent и SSE (только текст)."""
from __future__ import annotations

import json
import re
import time
from typing import Callable
from urllib.parse import urlsplit

from types import SimpleNamespace
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, HTTPRedirectHandler, build_opener
from openai import APIStatusError

from .base import ChatResult, Usage
from .retry import dispatch_timeout, with_retry
from .validation import validate_generation
from ..settings.profiles import ModelProfile
from ..usage import account_usage


_FIELDS = {"max_tokens": "maxOutputTokens", "temperature": "temperature", "top_p": "topP",
           "top_k": "topK", "seed": "seed", "presence_penalty": "presencePenalty",
           "frequency_penalty": "frequencyPenalty", "stop": "stopSequences"}
_ALLOWED = set(_FIELDS) | {"reasoning_effort", "response_format"}
_FINISH = {"STOP": "stop", "MAX_TOKENS": "length", "SAFETY": "content_filter",
           "RECITATION": "content_filter", "BLOCKLIST": "content_filter", "PROHIBITED_CONTENT": "content_filter",
           "SPII": "content_filter", "MALFORMED_FUNCTION_CALL": "tool_calls", "UNEXPECTED_TOOL_CALL": "tool_calls"}
_GENERATION_COUNTS = ("completion", "reasoning", "tool_tokens", "total")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class NativeResponse:
    def __init__(self, status_code, stream, headers=None):
        self.status_code, self.stream, self.headers = status_code, stream, headers or {}

    def json(self):
        return json.loads(self.stream.read())

    def iter_lines(self):
        for line in self.stream:
            yield line.decode("utf-8").rstrip("\r\n")

    def close(self):
        self.stream.close()


def _send_http(request, timeout):
    try:
        response = build_opener(_NoRedirect()).open(request, timeout=timeout)
    except HTTPError as exc:
        response = exc
    return NativeResponse(response.code, response, response.headers)


class GeminiProvider:
    # Проверка и регистрация отправки только после подготовки HTTP-запроса.
    dispatch_at_transport = True

    def __init__(self, profile: ModelProfile, *, transport: Callable | None = None):
        profile.validate()
        self.profile = profile
        self.transport = transport or _send_http
        self._validate_endpoint(profile)

    @staticmethod
    def _validate_endpoint(profile):
        endpoint = urlsplit(profile.base_url)
        if endpoint.scheme != "https" or endpoint.query or endpoint.fragment or not re.fullmatch(r"[A-Za-z0-9_.-]+", profile.model):
            raise ValueError("Некорректный адрес нативного Gemini или имя модели")
        if endpoint.path.rstrip("/").endswith("/openai"):
            raise ValueError("Для Gemini native нужен нативный адрес API")

    @staticmethod
    def generation_parameters(p: ModelProfile, stream: bool, overrides: dict) -> dict:
        p.validate()
        GeminiProvider._validate_endpoint(p)
        if not isinstance(overrides, dict) or any(not isinstance(k, str) for k in overrides):
            raise ValueError("Некорректные параметры Gemini")
        merged = {"max_tokens": p.max_output, **p.extra, **p.sampling, **overrides}
        if set(merged) - _ALLOWED:
            raise ValueError("Неподдерживаемый параметр Gemini")
        validate_generation(p, merged, stream)
        if merged.get("reasoning_effort") == "none":
            raise ValueError("Отключение рассуждений недоступно в этом адаптере Gemini")
        if p.model == "gemini-helium" and {"temperature", "top_p", "top_k"} & merged.keys():
            raise ValueError("Helium не поддерживает переопределение параметров сэмплирования")
        if p.model == "gemini-helium" and {"presence_penalty", "frequency_penalty", "seed"} & merged.keys():
            raise ValueError("Helium не поддерживает эти параметры генерации")
        if "stop" in merged:
            stops = merged["stop"] if isinstance(merged["stop"], list) else [merged["stop"]]
            if len(stops) > 5:
                raise ValueError("Gemini допускает не более пяти стоп-последовательностей")
        return merged

    @staticmethod
    def _contents(messages: list[dict]) -> dict:
        body = {"contents": []}
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError("Gemini принимает только текстовые сообщения")
            role, part = message.get("role"), {"text": message["content"]}
            if role == "system":
                if index != 0:
                    raise ValueError("Допускается одна системная инструкция в начале")
                body["systemInstruction"] = {"parts": [part]}
            elif role in ("user", "assistant"):
                role = "model" if role == "assistant" else "user"
                contents = body["contents"]
                if contents and contents[-1]["role"] == role:
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": role, "parts": [part]})
            else:
                raise ValueError("Неподдерживаемая роль сообщения Gemini")
        if not body["contents"] or body["contents"][0]["role"] != "user" or body["contents"][-1]["role"] != "user":
            raise ValueError("Сообщения Gemini должны начинаться и заканчиваться ролью user")
        return body

    def _body(self, messages, stream, overrides):
        params = self.generation_parameters(self.profile, stream, overrides)
        config = {_FIELDS[k]: v for k, v in params.items() if k in _FIELDS}
        if isinstance(config.get("stopSequences"), str):
            config["stopSequences"] = [config["stopSequences"]]
        if "reasoning_effort" in params:
            config["thinkingConfig"] = {"thinkingLevel": params["reasoning_effort"].upper(), "includeThoughts": False}
        elif self.profile.capabilities.reasoning:
            config["thinkingConfig"] = {"includeThoughts": False}
        fmt = params.get("response_format")
        if fmt and fmt["type"] != "text":
            config["responseMimeType"] = "application/json"
            if fmt["type"] == "json_schema":
                config["responseJsonSchema"] = fmt["json_schema"]["schema"]
        return {**self._contents(messages), "generationConfig": config}

    def _response(self, method, body, stream):
        url = f"{self.profile.base_url.rstrip('/')}/models/{self.profile.model}:{method}"
        key = self.profile.api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["x-goog-api-key"] = key
        if stream:
            url += "?alt=sse"
        try:
            request = Request(url, data=json.dumps(body, ensure_ascii=False).encode(), headers=headers, method="POST")
            timeout = dispatch_timeout(self.profile.timeout)
            response = self.transport(request, self.profile.timeout if timeout is None else timeout)
        except TimeoutError:
            raise TimeoutError("Истёк срок ожидания запроса Gemini") from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError("Истёк срок ожидания запроса Gemini") from None
            raise RuntimeError("Ошибка HTTP-транспорта Gemini") from None
        except (OSError, HTTPException, ValueError):
            raise RuntimeError("Ошибка HTTP-транспорта Gemini") from None
        if not 200 <= response.status_code < 300:
            code = response.status_code
            after = response.headers.get("retry-after") or response.headers.get("Retry-After")
            response.close()
            clean = SimpleNamespace(status_code=code, request=SimpleNamespace(headers={}),
                                    headers={"retry-after": after} if after else {}, history=[], next_request=None)
            raise APIStatusError(f"Gemini HTTP {code}", response=clean, body=None)
        return response

    @staticmethod
    def _events(response):
        data = []
        for line in response.iter_lines():
            if not line:
                if data:
                    payload = "\n".join(data)
                    data.clear()
                    if payload == "[DONE]":
                        return
                    yield json.loads(payload)
            elif line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif not line.startswith((":", "event:", "id:", "retry:")):
                raise ValueError("Некорректное событие SSE")
        if data:
            payload = "\n".join(data)
            if payload != "[DONE]":
                yield json.loads(payload)

    @staticmethod
    def _collect(events, on_token, stream):
        usage = Usage(adapter="gemini_native")
        parts, finish, blocked = [], None, False
        final_reason = None
        stale_counts: set[str] = set()
        seen = False
        for event in events:
            if not isinstance(event, dict) or "error" in event:
                raise ValueError("Некорректный ответ Gemini")
            seen = True
            metadata = event.get("usageMetadata")
            if "usageMetadata" in event and not isinstance(metadata, dict):
                raise ValueError("Некорректная статистика Gemini")
            feedback = event.get("promptFeedback", {})
            if not isinstance(feedback, dict):
                raise ValueError("Некорректные данные проверки запроса Gemini")
            if feedback.get("blockReason") not in (None, "BLOCK_REASON_UNSPECIFIED"):
                blocked = True
            candidates = event.get("candidates", [])
            if not isinstance(candidates, list) or len(candidates) > 1:
                raise ValueError("Некорректные варианты ответа Gemini")
            candidate = candidates[0] if candidates else {}
            if not isinstance(candidate, dict):
                raise ValueError("Некорректный вариант ответа Gemini")
            reason = candidate.get("finishReason")
            if reason in (None, "FINISH_REASON_UNSPECIFIED"):
                reason = None
            else:
                if not isinstance(reason, str):
                    raise ValueError("Некорректная причина завершения Gemini")
                if stream and final_reason is not None and reason != final_reason:
                    raise ValueError("Противоречивое завершение потока Gemini")
                finish = _FINISH.get(reason, "other")
                if finish == "content_filter":
                    blocked = True
            content = candidate.get("content", {})
            if not isinstance(content, dict) or not isinstance(content.get("parts", []), list):
                raise ValueError("Некорректные части ответа Gemini")
            chunk = []
            generated = False
            for part in content.get("parts", []):
                if not isinstance(part, dict) or type(part.get("thought", False)) is not bool:
                    raise ValueError("Некорректная часть ответа Gemini")
                value = part.get("text")
                if isinstance(value, str) and value:
                    if stream and final_reason is not None:
                        raise ValueError("Текст после завершения потока Gemini")
                    generated = True
                if part.get("thought") or blocked:
                    continue
                if not isinstance(value, str):
                    raise ValueError("Нетекстовый ответ Gemini не поддерживается")
                if final_reason is None:
                    chunk.append(value)
            if stream and generated:
                stale_counts.update(name for name in _GENERATION_COUNTS if getattr(usage, name) is not None)
            if metadata is not None:
                # Статистика того же события учитывает его текст. Обновляются только переданные поля.
                incoming = usage.update_from_native(metadata)
                stale_counts.difference_update(name for name in _GENERATION_COUNTS
                                               if getattr(incoming, name) is not None
                                               and getattr(incoming, name) == getattr(usage, name))
            if stream and reason is not None:
                final_reason = reason
            parts.extend(chunk)
            if on_token is not None:
                for value in chunk:
                    on_token(value)
        if stale_counts:
            # Промежуточный снимок остаётся нижней границей, а не итогом запроса.
            usage.observed_minimum = max(account_usage(usage).minimum, usage.total or 0)
            for name in stale_counts:
                setattr(usage, name, None)
        if blocked:
            return ChatResult("", "content_filter", usage)
        if not seen or (stream and finish is None):
            raise ValueError("Незавершённый поток Gemini")
        if parts and finish is None:
            raise ValueError("Незавершённый ответ Gemini")
        return ChatResult("".join(parts), finish, usage)

    def chat(self, messages: list[dict], on_token: Callable[[str], None] | None = None, **overrides) -> ChatResult:
        stream = on_token is not None
        body = self._body(messages, stream, overrides)
        started = time.perf_counter()
        method = "streamGenerateContent" if stream else "generateContent"
        response = with_retry(lambda: self._response(method, body, stream))
        try:
            result = self._collect(self._events(response) if stream else [response.json()], on_token, stream)
        except TimeoutError:
            raise TimeoutError("Истёк срок ожидания ответа Gemini") from None
        except (ValueError, TypeError, OSError, HTTPException):
            raise RuntimeError("Некорректный или незавершённый ответ Gemini") from None
        finally:
            response.close()
        result.elapsed = time.perf_counter() - started
        return result

    def count_tokens(self, messages: list[dict]) -> int:
        """Явный вызов countTokens; при подготовке автоматически не вызывается."""
        body = {"generateContentRequest": {"model": f"models/{self.profile.model}", **self._contents(messages)}}
        response = with_retry(lambda: self._response("countTokens", body, False))
        try:
            value = response.json()["totalTokens"]
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError
        except (ValueError, TypeError, KeyError, OSError, HTTPException):
            raise RuntimeError("Некорректное число токенов Gemini") from None
        finally:
            response.close()
        return value
