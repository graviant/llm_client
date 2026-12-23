"""Проверка итоговых параметров OpenAI-совместимого запроса без сети."""
from __future__ import annotations

import json
import math

from llm_client.settings.profiles import ModelProfile


_RANGES = {
    "temperature": (0, 2),
    "top_p": (0, 1),
    "min_p": (0, 1),
    "typical_p": (0, 1),
    "presence_penalty": (-2, 2),
    "frequency_penalty": (-2, 2),
}


def _number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_generation(profile: ModelProfile, params: dict, stream: bool) -> None:
    """Проверяется единый набор до разделения на поля SDK и extra_body."""
    caps = profile.capabilities
    if type(stream) is not bool or (stream and not caps.stream):
        raise ValueError(f"{profile.name}: для потокового запроса требуется stream: true")
    limit = params["max_tokens"]
    if type(limit) is not int or not 0 < limit <= profile.max_output:
        raise ValueError(f"{profile.name}: max_tokens должен быть целым от 1 до {profile.max_output}")
    if profile.supported_parameters is not None:
        unsupported = params.keys() - set(profile.supported_parameters) - {"max_tokens"}
        if unsupported:
            raise ValueError(f"{profile.name}: профиль не поддерживает параметры {sorted(unsupported)}")

    _validate_sampling(profile, params)
    if "response_format" in params:
        _validate_format(profile, params["response_format"])
    if {"reasoning_effort", "enable_thinking", "thinking_budget"} & params.keys():
        _validate_reasoning(profile, params, limit)
    try:
        json.dumps(params, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{profile.name}: параметры генерации несовместимы с JSON") from None


def _validate_sampling(profile: ModelProfile, params: dict) -> None:
    for key, (low, high) in _RANGES.items():
        if key in params and (not _number(params[key]) or not low <= params[key] <= high):
            raise ValueError(f"{profile.name}: {key} должен быть числом от {low} до {high}")
    for key in ("repeat_penalty", "repetition_penalty"):
        if key in params and (not _number(params[key]) or params[key] <= 0):
            raise ValueError(f"{profile.name}: {key} должен быть положительным числом")
    for key in ("top_k", "seed", "n", "thinking_budget"):
        if key in params and type(params[key]) is not int:
            raise ValueError(f"{profile.name}: {key} должен быть целым")
    if params.get("top_k", 0) < 0:
        raise ValueError(f"{profile.name}: top_k должен быть неотрицательным")
    if params.get("n", 1) != 1:
        raise ValueError(f"{profile.name}: клиент обрабатывает один ответ, требуется n=1")
    if type(params.get("logprobs", False)) is not bool:
        raise ValueError(f"{profile.name}: logprobs должен быть логическим")
    if "top_logprobs" in params:
        count = params["top_logprobs"]
        if type(count) is not int or count < 0 or not params.get("logprobs"):
            raise ValueError(f"{profile.name}: top_logprobs требует целого числа ≥ 0 и logprobs: true")
    if "stop" in params:
        stop = params["stop"]
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list) or not stop or not all(isinstance(s, str) and s for s in stop):
            raise ValueError(f"{profile.name}: stop должен содержать непустые строки")


def _validate_format(profile: ModelProfile, fmt: dict) -> None:
    if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object", "json_schema"):
        raise ValueError(f"{profile.name}: неверный тип response_format")
    if fmt["type"] != "json_schema":
        if "json_schema" in fmt:
            raise ValueError(f"{profile.name}: json_schema требует соответствующий тип response_format")
        return
    if not profile.capabilities.json_schema:
        raise ValueError(f"{profile.name}: требуется capabilities.json_schema: true")
    schema = fmt.get("json_schema")
    if not isinstance(schema, dict) or not isinstance(schema.get("name"), str) or not schema["name"].strip():
        raise ValueError(f"{profile.name}: требуется имя response_format.json_schema.name")
    if not isinstance(schema.get("schema"), dict) or type(schema.get("strict", False)) is not bool:
        raise ValueError(f"{profile.name}: проверьте поля schema и strict в json_schema")


def _validate_reasoning(profile: ModelProfile, params: dict, limit: int) -> None:
    if not profile.capabilities.reasoning:
        raise ValueError(f"{profile.name}: требуется capabilities.reasoning: true")
    enabled = params.get("enable_thinking")
    if "enable_thinking" in params and type(enabled) is not bool:
        raise ValueError(f"{profile.name}: enable_thinking должен быть логическим")
    effort = params.get("reasoning_effort")
    if "reasoning_effort" in params and effort not in ("none", "minimal", "low", "medium", "high", "xhigh"):
        raise ValueError(f"{profile.name}: неверный reasoning_effort")
    if "thinking_budget" in params and not 0 < params["thinking_budget"] < limit:
        raise ValueError(f"{profile.name}: thinking_budget должен быть положительным и меньше max_tokens")
    disabled = enabled is False or effort == "none"
    requested = enabled is True or effort not in (None, "none") or "thinking_budget" in params
    if disabled and requested:
        raise ValueError(f"{profile.name}: противоречивые параметры reasoning")
