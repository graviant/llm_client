"""Тариф на момент подготовки запроса и расчёт в миллиардных долях USD."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Context, Decimal, ROUND_CEILING, ROUND_HALF_UP, localcontext
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import yaml

from .file_policy import FilePolicy
from .providers.base import Usage
from .settings.profiles import ModelProfile
from .usage import account_usage

if TYPE_CHECKING:
    from .application import ContextPlan


def plan_upper_bound(plan: ContextPlan) -> tuple[int, int | None]:
    """Общий предел по полному плану до очистки адреса для отображения."""
    from .catalog import InputError

    # Оценка токенизатора не является верхней границей. Используем физическое
    # окно профиля и отдельно резерв ответа, без предположения о скидке кеша.
    if plan.context_window is None or plan.max_output is None:
        raise InputError("Неизвестны пределы контекста модели.")
    tokens = plan.context_window + plan.max_output
    if not 0 < tokens < 2**63:
        raise InputError("Предел контекста не представим в SQLite.")
    t = plan.tariff
    if t is None or "perplexity" in t.provider.lower() or "perplexity" in plan.base_url.lower():
        return tokens, None  # дополнительные платежи за поиск не описаны тарифом
    with localcontext(Context(prec=80, rounding=ROUND_CEILING)):
        with_regular = max(Decimal(t.input), Decimal(t.cached_input or t.input))
        if plan.provider == "gemini_native" or t.provider.lower() == "gemini" or "generativelanguage.googleapis.com" in plan.base_url:
            # Предел видимого вывода не обязательно ограничивает все оплачиваемые рассуждения.
            # Считаем весь консервативный резерв по максимальной известной ставке.
            amount = tokens * max(with_regular, Decimal(t.output), Decimal(t.tool_input or "0")) * 1000
        else:
            amount = (plan.context_window * with_regular + plan.max_output * Decimal(t.output)) * 1000
        cost = int(amount.to_integral_value(rounding=ROUND_CEILING))
    return tokens, cost if cost < 2**63 else None


class _RateLoader(yaml.BaseLoader):
    """Сохраняем десятичные строки и не допускаем тихой подмены одинаковых ключей."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Повторяющийся ключ")
        return mapping


@dataclass(frozen=True)
class Tariff:
    """Ставки хранятся строками, чтобы YAML и JSON не округляли их через float."""

    provider: str
    model: str
    effective_from: str
    source: str
    input: str
    output: str
    cached_input: str | None = None
    unit: str = "usd_per_1m_tokens"
    rounding: str = ROUND_HALF_UP
    tool_input: str | None = None
    tier: str | None = None

    def __post_init__(self) -> None:
        if self.unit != "usd_per_1m_tokens" or self.rounding != ROUND_HALF_UP:
            raise ValueError("Неизвестная единица тарификации или способ округления")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.provider) or not self.model.strip():
            raise ValueError("Проверьте поставщика и модель")
        if date.fromisoformat(self.effective_from).isoformat() != self.effective_from:
            raise ValueError("Дата тарифа должна быть в формате ГГГГ-ММ-ДД")
        source = urlsplit(self.source)
        if self.source != "local" and (
            source.scheme != "https" or not source.hostname or source.username is not None
            or source.query or source.fragment or any(c.isspace() for c in self.source)
        ):
            raise ValueError("Нужен публичный HTTPS-адрес источника или local")
        rates = (self.input, self.output)
        if self.cached_input is not None:
            rates += (self.cached_input,)
        if self.tool_input is not None:
            rates += (self.tool_input,)
        if self.tier is not None and not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.tier):
            raise ValueError("Некорректный уровень тарифа")
        for rate in rates:
            if not isinstance(rate, str) or not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,18})?", rate):
                raise ValueError("Ставка должна быть неотрицательным десятичным числом")


def load_tariff(path: Path, profile: ModelProfile, policy: FilePolicy,
                *, on_date: date | None = None) -> Tariff | None:
    """Выбираем последнюю действующую ставку по адресу сервиса и точному ID модели."""
    if not path.exists():
        return None
    today = on_date or datetime.now(timezone.utc).date()
    try:
        config = yaml.load(path.read_text("utf-8-sig"), Loader=_RateLoader)
        if not isinstance(config, dict) or not isinstance(config.get("rates"), list):
            raise ValueError
    except (ValueError, yaml.YAMLError):
        raise ValueError("Проверьте список rates в pricing.yaml") from None

    selected = None
    seen = set()
    for index, row in enumerate(config["rates"], 1):
        try:
            if not isinstance(row, dict) or not all(isinstance(v, str) for v in row.values()):
                raise ValueError
            row = row.copy()
            endpoint = row.pop("base_url").rstrip("/")
            url = urlsplit(endpoint)
            if (url.scheme not in ("https", "http") or not url.hostname
                    or url.username is not None or url.query or url.fragment):
                raise ValueError
            tariff = Tariff(**row)
            effective = date.fromisoformat(tariff.effective_from)
            key = endpoint, tariff.model, tariff.tier, effective
            if key in seen:
                raise ValueError
            seen.add(key)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Проверьте запись тарифа №{index} в pricing.yaml и отсутствие дублей") from None
        if endpoint != profile.base_url.rstrip("/") or tariff.model != profile.model or tariff.tier != profile.tariff_tier or effective > today:
            continue
        if selected is None or effective > date.fromisoformat(selected.effective_from):
            selected = tariff
    if selected:
        for value in (selected.provider, selected.model, selected.source):
            policy.check_text(value, "тариф")
    return selected


@dataclass(frozen=True)
class CostCalculation:
    nano: int | None
    reason: str | None = None


def usage_for_tariff(usage: Usage, tariff: Tariff | None) -> Usage:
    # Публичный расчёт может получить тариф без профиля и сетевого адреса.
    if tariff is None:
        return usage
    return usage.for_endpoint(usage.adapter, tariff.model, "", tariff_provider=tariff.provider)


def calculate_cost_details(usage: Usage, tariff: Tariff | None) -> CostCalculation:
    if tariff is None:
        return CostCalculation(None, "unknown_tariff")
    usage = usage_for_tariff(usage, tariff)
    accounting = account_usage(usage)
    if accounting.inconsistent:
        return CostCalculation(None, "inconsistent_usage")
    if accounting.unattributed:
        return CostCalculation(None, "unattributed_tokens")
    prompt, output, cached, tool = usage.prompt, accounting.output, usage.cached, usage.tool_tokens
    # Ноль, вычисленный из полного неотрицательного итога, не равен нулю от API.
    if accounting.unattributed == 0 and output is None and usage.completion is not None:
        output = usage.completion
    if accounting.unattributed == 0 and tool is None:
        tool = 0
    if prompt is None or output is None or accounting.total is None or accounting.unattributed is None:
        return CostCalculation(None, "incomplete_usage")
    if tool is None:
        return CostCalculation(None, "incomplete_usage")
    if tool and tariff.tool_input is None:
        return CostCalculation(None, "unknown_tool_rate")
    regular = Decimal(tariff.input)
    discounted = Decimal(tariff.cached_input) if tariff.cached_input is not None else regular
    if cached is None:
        if prompt and discounted != regular:
            return CostCalculation(None, "unknown_cache")
        cached = 0
    if cached > prompt:
        return CostCalculation(None, "inconsistent_usage")
    with localcontext(Context(prec=64, rounding=ROUND_HALF_UP)):
        amount = ((prompt - cached) * regular + cached * discounted + output * Decimal(tariff.output)
                  + tool * Decimal(tariff.tool_input or "0"))
        nano = int((amount * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    return CostCalculation(nano) if nano < 2**63 else CostCalculation(None, "cost_overflow")


def calculate_cost(usage: Usage, tariff: Tariff | None) -> int | None:
    return calculate_cost_details(usage, tariff).nano


def format_cost(nano: int | None) -> str:
    if nano is None:
        return "нет данных"
    dollars, fraction = divmod(nano, 1_000_000_000)
    return f"{dollars}.{fraction:09d} USD"


_COST_REASONS = {'unknown_tariff': 'тариф не выбран или неизвестен', 'inconsistent_usage': 'противоречивые счётчики', 'unattributed_tokens': 'есть токены без категории', 'incomplete_usage': 'неполная статистика', 'unknown_tool_rate': 'неизвестна ставка инструментов', 'unknown_cache': 'неизвестны токены кеша', 'cost_overflow': 'стоимость выходит за допустимую границу'}

def format_cost_reason(code: str | None) -> str:
    return _COST_REASONS.get(code, code or "")
