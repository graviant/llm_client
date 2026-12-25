"""Профили моделей из config/models.yaml."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv

# profiles.py → settings → llm_client → src → корень проекта
ROOT = Path(__file__).resolve().parents[3]
MODELS_YAML = ROOT / "config" / "models.yaml"


@dataclass(frozen=True)
class Capabilities:
    stream: bool = True          # сервер умеет потоковый вывод
    stream_usage: bool = False   # отдаёт usage в потоке (stream_options)
    json_schema: bool = False    # response_format с JSON-схемой
    reasoning: bool = False      # модель рассуждает (тратит max_output)
    merge_user_messages: bool = False  # шаблон требует чередования user/assistant


@dataclass(frozen=True)
class ContextMode:
    usable_context: int
    max_output: int


CONTEXT_MODES = {
    "16k": ContextMode(16_384, 8_192),
    "32k": ContextMode(32_768, 8_192),
}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: str
    model: str
    base_url: str
    api_key_env: str | None
    context_window: int          # заявленное окно модели
    usable_context: int          # сколько реально отдаём (промпт + ответ)
    max_output: int
    timeout: int = 300
    tokenizer_safety: float = 1.3
    reasoning_field: str | None = None
    sampling: dict = field(default_factory=dict)  # temperature, top_p, top_k, min_p...
    extra: dict = field(default_factory=dict)     # прочее для сервера (extra_body)
    capabilities: Capabilities = field(default_factory=Capabilities)

    context: str = "default"
    preset: str | None = None
    max_output_limit: int | None = None  # ограничение сервера для всех режимов
    supported_parameters: tuple[str, ...] | None = None

    tariff_tier: str | None = None

    @property
    def prompt_budget(self) -> int:
        return self.usable_context - self.max_output

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        key = os.getenv(self.api_key_env)
        if not key:
            raise ValueError(f"{self.name}: задайте {self.api_key_env} в .env или окружении")
        return key

    def validate(self) -> None:
        for key in ("context_window", "usable_context", "max_output", "timeout"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{self.name}: {key} должен быть положительным целым числом")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"{self.name}: не задана модель")
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError(f"{self.name}: не задан provider")
        if self.api_key_env is not None and (not isinstance(self.api_key_env, str)
                                             or not self.api_key_env.strip()):
            raise ValueError(f"{self.name}: укажите имя переменной api_key_env или null")
        if not isinstance(self.base_url, str):
            raise ValueError(f"{self.name}: base_url должен быть строкой")
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
            raise ValueError(f"{self.name}: нужен адрес HTTP(S) без учётных данных в base_url")
        if self.tariff_tier is not None and (not isinstance(self.tariff_tier, str) or not self.tariff_tier.strip()):
            raise ValueError("Некорректный уровень тарифа")
        if self.max_output_limit is not None:
            if type(self.max_output_limit) is not int or self.max_output_limit <= 0:
                raise ValueError(f"{self.name}: max_output_limit должен быть положительным целым")
            if self.max_output > self.max_output_limit:
                raise ValueError(f"{self.name}: max_output ({self.max_output}) превышает "
                                 f"max_output_limit ({self.max_output_limit})")
        if self.supported_parameters is not None and (
            not isinstance(self.supported_parameters, tuple)
            or any(not isinstance(k, str) or not k.strip() for k in self.supported_parameters)
        ):
            raise ValueError(f"{self.name}: supported_parameters должен быть списком имён")
        caps = self.capabilities
        if not isinstance(caps, Capabilities) or any(type(getattr(caps, f.name)) is not bool
                                                    for f in fields(Capabilities)):
            raise ValueError(f"{self.name}: проверьте логические значения capabilities")
        if caps.stream_usage and not caps.stream:
            raise ValueError(f"{self.name}: stream_usage требует stream: true")
        reserved = {"messages", "model", "stream", "stream_options", "max_tokens",
                    "max_completion_tokens", "extra_body"}
        for block in ("sampling", "extra"):
            params = getattr(self, block)
            if not isinstance(params, dict) or any(not isinstance(k, str) or not k.strip() for k in params):
                raise ValueError(f"{self.name}: {block} должен быть словарём со строковыми ключами")
            conflicts = reserved.intersection(params)
            if conflicts:
                raise ValueError(f"{self.name}: служебные поля в {block}: {sorted(conflicts)}")
        if self.usable_context > self.context_window:
            raise ValueError(f"{self.name}: usable_context больше context_window")
        if self.prompt_budget <= 0:
            raise ValueError(f"{self.name}: проверьте usable_context и max_output")
        if (type(self.tokenizer_safety) not in (int, float)
                or not math.isfinite(self.tokenizer_safety) or self.tokenizer_safety < 1):
            raise ValueError(f"{self.name}: tokenizer_safety должен быть не меньше 1")


_FIELDS = {f.name for f in fields(ModelProfile)}


def _parse_profiles(text: str, path: Path) -> dict:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError(f"{path}: ожидается словарь profiles")
    for section in ("profiles", "presets"):
        values = data.get(section, {})
        if not isinstance(values, dict) or any(
            not isinstance(k, str) or not isinstance(v, dict) for k, v in values.items()
        ):
            raise ValueError(f"{path}: неверная структура {section}")
    return data


def _read(path: Path) -> dict:
    return _parse_profiles(path.read_text("utf-8-sig"), path)


def list_profiles(path: Path = MODELS_YAML) -> tuple[str | None, list[str]]:
    data = _read(path)
    return data.get("default"), list(data.get("profiles", {}))


class IndexKeyPolicy:
    """Разрешает имена ключей из действующей конфигурации клиента, не хранит значения."""

    def __init__(self, base_dir: Path, api_key_env=None):
        self.base = Path(base_dir).resolve()
        self.set_explicit(api_key_env)
        self._seen_config = False
        self._cache = None

    def set_explicit(self, names):
        # Меняется только явная часть. Известная доверенная конфигурация
        # остаётся обязательной, даже если вызывающий убрал все явные имена.
        self.explicit = names if isinstance(names, str) else tuple(names or ())

    def names(self):
        path = self.base / "config" / "models.yaml"
        explicit = self.explicit
        try:
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                # Клиент может работать без файла профилей с самого начала.
                # Исчезновение уже известной политики нельзя понимать как снятие запретов.
                if self._seen_config:
                    raise ValueError
                raw = None
            else:
                self._seen_config = True
            # mtime и размер не отличают две разные конфигурации. Читаем байты
            # заново; однократный кеш разбора хранит только хеш и имена переменных.
            digest = sha256(raw).digest() if raw is not None else None
            cached = self._cache
            if cached is not None and cached[:2] == (digest, explicit):
                return cached[2]
            keys = [explicit] if isinstance(explicit, str) else list(explicit)
            if raw is not None:
                profiles = _parse_profiles(raw.decode("utf-8-sig"), path)["profiles"]
                keys.extend(p.get("api_key_env") for p in profiles.values())
            if any(k is not None and (not isinstance(k, str) or not k.strip()) for k in keys):
                raise ValueError
            names = tuple(dict.fromkeys(k for k in keys if k is not None))
            if names:
                load_dotenv(self.base / ".env", override=False)
        except (OSError, UnicodeError, yaml.YAMLError, ValueError):
            # Исключение парсера может включать содержимое конфигурации.
            raise ValueError("Не удалось прочитать политику ключей для локального индекса.") from None
        result = explicit if isinstance(explicit, str) and names == (explicit,) else names
        self._cache = digest, explicit, result
        return result

    def ensure_current(self, snapshot):
        """Не публикуем результаты, полученные при иной политике внутри операции."""
        def as_set(names):
            return {names} if isinstance(names, str) else set(names)

        if as_set(self.names()) != as_set(snapshot):
            raise ValueError("Политика ключей изменилась во время операции. Повторите операцию.")


def index_key_env(base_dir: Path, api_key_env=None):
    """Имена ключей для разовой проверки без хранения состояния индексатора."""
    return IndexKeyPolicy(base_dir, api_key_env).names()


def load_profile(name: str | None = None, path: Path = MODELS_YAML, *,
                 env_file: Path | None = None, context: str = "default",
                 preset: str | None = None) -> ModelProfile:
    load_dotenv(env_file or ROOT / ".env", override=False)
    data = _read(path)
    profiles, presets = data.get("profiles", {}), data.get("presets", {})
    name = name or data.get("default")
    if name not in profiles:
        raise ValueError(f"Неизвестный профиль: {name}. Доступны: {list(profiles)}")

    raw = dict(profiles[name])
    default_preset = raw.pop("preset", None)
    if preset is None:
        preset = default_preset
    if preset is not None and (not isinstance(preset, str) or preset not in presets):
        raise ValueError(f"{name}: неизвестный preset. Доступны: {list(presets)}")
    # параметры профиля перекрывают параметры пресета
    overrides = raw.pop("sampling", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"{name}: sampling должен быть словарём")
    sampling = {**presets.get(preset, {}), **overrides}
    flags = raw.pop("capabilities", {})
    allowed = {f.name for f in fields(Capabilities)}
    if not isinstance(flags, dict) or set(flags) - allowed or any(type(v) is not bool for v in flags.values()):
        raise ValueError(f"{name}: проверьте названия и логические значения capabilities")
    caps = Capabilities(**flags)
    raw.setdefault("usable_context", raw.get("context_window"))
    if isinstance(raw.get("supported_parameters"), list):
        raw["supported_parameters"] = tuple(raw["supported_parameters"])

    required = {"model", "provider", "base_url", "api_key_env", "context_window", "max_output"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"{name}: отсутствуют поля {sorted(missing)}")
    unknown = set(raw) - (_FIELDS - {"name", "context", "preset"})
    if unknown:  # ловит опечатки в YAML
        raise ValueError(f"{name}: неизвестные поля {sorted(unknown)}")

    if context != "default":
        if not isinstance(context, str) or context not in CONTEXT_MODES:
            raise ValueError(f"{name}: неизвестный режим контекста. Доступны: default, "
                             + ", ".join(CONTEXT_MODES))
        mode = CONTEXT_MODES[context]
        raw.update(usable_context=mode.usable_context, max_output=mode.max_output)

    profile = ModelProfile(name=name, sampling=sampling, capabilities=caps,
                           context=context, preset=preset, **raw)
    profile.validate()
    return profile
