"""Оснастка P01/P02. Содержит только искусственные профили и подставной транспорт."""
from __future__ import annotations

from dataclasses import dataclass
import json
from threading import Lock
from types import MappingProxyType, SimpleNamespace

from llm_client.pricing import Tariff, calculate_cost
from llm_client.providers.openai_compat import OpenAICompatProvider
from llm_client.settings.profiles import ModelProfile


DATASET = "synthetic-081"
PROMPT = "2+2"
MODES = frozenset({"local_llm", "live_api", "benchmark"})


@dataclass(frozen=True)
class Target:
    mode: str
    upper_nano: int | None
    paid: bool


# Не принимаем оценку цены, признаки локальности и платности от вызывающего теста.
TARGETS = MappingProxyType({
    "local-081": Target("local_llm", 0, False),
    "free-081": Target("live_api", 0, False),
    "paid-081": Target("live_api", 10, True),
    "unknown-081": Target("live_api", None, True),
})


@dataclass(frozen=True)
class Grant:
    modes: frozenset[str] = frozenset()
    profiles: frozenset[str] = frozenset()
    dataset: str | None = None
    max_calls: int | None = None
    max_cost_nano: int | None = None
    paid: bool = False

    def __post_init__(self):
        object.__setattr__(self, "modes", frozenset(self.modes))
        object.__setattr__(self, "profiles", frozenset(self.profiles))

    def enabled(self, markers):
        modes = MODES.intersection(markers)
        if not modes.issubset(self.modes):
            return False
        if modes - {"benchmark"}:
            if (not self.profiles or not self.profiles.issubset(TARGETS)
                    or self.dataset != DATASET or type(self.max_calls) is not int
                    or self.max_calls < 1 or type(self.max_cost_nano) is not int
                    or self.max_cost_nano < 0):
                return False
        return True


class Allowance:
    """Общий на прогон резерв. Даже после сбоя вызова верхняя оценка не возвращается."""

    def __init__(self, grant):
        self._grant = grant
        self._lock = Lock()
        self.calls = self.reserved = 0

    def reserve(self, markers, profile):
        with self._lock:
            grant = self._grant
            target = TARGETS.get(profile)
            if (not target or target.mode not in markers or not grant.enabled(markers)
                    or profile not in grant.profiles or (target.paid and grant.paid is not True)
                    or target.upper_nano is None or self.calls >= grant.max_calls
                    or self.reserved + target.upper_nano > grant.max_cost_nano):
                raise PermissionError("Нет разрешения на попытку")
            self.calls += 1
            self.reserved += target.upper_nano


def messages():
    return [{"role": "user", "content": PROMPT}]


def adapter(allowance, markers, profile, transport):
    """Возвращается настоящий адаптер с единственным (охраняемым) входом в подставной SDK."""
    markers = frozenset(markers)
    expected = {"model": profile, "messages": messages(), "max_tokens": 4}

    def create(**params):
        if params != expected or type(params["max_tokens"]) is not int:
            raise PermissionError("Вне разрешённого набора данных")
        allowance.reserve(markers, profile)
        # Не передаём изменяемые данные от теста. Повтор SDK также проходит через create.
        return transport(profile, messages())

    provider = object.__new__(OpenAICompatProvider)
    url = "http://127.0.0.1:1/v1" if profile == "local-081" else "https://synthetic.invalid/v1"
    provider.profile = ModelProfile(profile, "openai_compat", profile, url, None, 128, 128, 4)
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return provider


def synthetic(case):
    """Закрытый набор ответов и независимых ожидаемых результатов (не из разбора)."""
    if type(case) is not str:
        raise ValueError("Неизвестный пример")
    if case == "error":
        return {"error": "unavailable"}, ["ERROR", None, None, None, None, None, None]
    if case not in ("success", "length", "missing"):
        raise ValueError("Неизвестный пример")
    content, reason, status = ("4", "stop", "OK")
    if case == "length":
        content, reason, status = "1", "length", "TRUNCATED"
    raw = {"choices": [{"message": {"content": content}, "finish_reason": reason}]}
    stats = [None] * 4
    if case != "missing":
        raw["usage"] = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        stats = [3, 1, 4, 5]
    return raw, [status, content, reason, *stats]


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _record(case):
    raw, expected = synthetic(case)
    return {"dataset": DATASET, "profile": "free-081", "case": case,
            "response": raw, "expected": expected}


def record(path, case, response, *, allowed=False):
    # Не фильтруем произвольный текст регулярными выражениями. Даже после полного
    # совпадения пишем свежую каноническую копию, а не присланный объект.
    if allowed is not True:
        raise PermissionError("Запись не согласована")
    data = _record(case)
    if _canonical(response) != _canonical(data["response"]):
        raise ValueError("Ответ вне синтетического набора")
    with path.open("x", encoding="ascii") as file:
        file.write(_canonical(data))


def replay(path, calls):
    text = path.read_text(encoding="ascii")
    data = json.loads(text)
    if text != _canonical(_record(data["case"])):
        raise ValueError("Запись изменена")

    def transport(profile, request):
        calls.append((profile, request))
        raw = data["response"]
        if "error" in raw:
            raise ConnectionError(raw["error"])
        return json.loads(_canonical(raw), object_hook=lambda row: SimpleNamespace(**row))

    mode = frozenset({"live_api"})
    grant = Grant(mode, frozenset({"free-081"}), DATASET, 1, 0)
    provider = adapter(Allowance(grant), mode, data["profile"], transport)
    try:
        result = provider.chat(messages())
    except ConnectionError as exc:
        if str(exc) != "unavailable":
            raise
        actual = ["ERROR", None, None, None, None, None, None]
    else:
        usage = result.usage
        tariff = Tariff("test", "free-081", "2026-01-01", "local", "0.001", "0.002")
        status = "TRUNCATED" if result.finish_reason == "length" else "OK"
        actual = [status, result.content, result.finish_reason, usage.prompt,
                  usage.completion, usage.total, calculate_cost(usage, tariff)]
    if actual != data["expected"]:
        raise AssertionError("Результат разбора отличается от контрольного")
    return actual
