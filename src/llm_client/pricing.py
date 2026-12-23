"""Тариф на момент подготовки запроса и расчёт в миллиардных долях USD."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .file_policy import FilePolicy
from .providers.base import Usage
from .settings.profiles import ModelProfile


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
            key = endpoint, tariff.model, effective
            if key in seen:
                raise ValueError
            seen.add(key)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Проверьте запись тарифа №{index} в pricing.yaml и отсутствие дублей") from None
        if endpoint != profile.base_url.rstrip("/") or tariff.model != profile.model or effective > today:
            continue
        if selected is None or effective > date.fromisoformat(selected.effective_from):
            selected = tariff
    if selected:
        for value in (selected.provider, selected.model, selected.source):
            policy.check_text(value, "тариф")
    return selected


def calculate_cost(usage: Usage, tariff: Tariff | None) -> int | None:
    """Платим за весь ответ один раз. Кеш входит в число входных токенов."""
    prompt, output, cached = usage.prompt, usage.completion, usage.cached
    if tariff is None or prompt is None or output is None:
        return None
    if any(type(n) is not int or not 0 <= n < 2**63 for n in (prompt, output, cached) if n is not None):
        return None
    regular = Decimal(tariff.input)
    discounted = Decimal(tariff.cached_input) if tariff.cached_input is not None else regular
    if cached is None:
        if prompt and discounted != regular:
            return None
        cached = 0
    if cached > prompt:
        return None
    # До 19 цифр у счётчика, до 36 у ставки. Округление только после суммирования.
    with localcontext(Context(prec=64, rounding=ROUND_HALF_UP)):
        amount = (prompt - cached) * regular + cached * discounted + output * Decimal(tariff.output)
        nano = int((amount * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    return nano if nano < 2**63 else None


def format_cost(nano: int | None) -> str:
    if nano is None:
        return "нет данных"
    dollars, fraction = divmod(nano, 1_000_000_000)
    return f"{dollars}.{fraction:09d} USD"
