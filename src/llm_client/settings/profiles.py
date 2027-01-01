"""Профили моделей из config/models.yaml."""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field, fields
from hashlib import sha256
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv

# Разделяем ресурсы пакета и рабочие данные. Текущий каталог процесса
# не является доверенным источником профилей и ключей.
_PACKAGE = Path(__file__).resolve().parents[1]
ROOT = _PACKAGE.parent.parent
_BUNDLED_CONFIG = _PACKAGE / "config"
_FROM_SOURCE = _PACKAGE.parent.name == "src" and not _BUNDLED_CONFIG.is_dir()


def config_dir(base_dir: Path) -> Path:
    """Только установленный клиент с базой по умолчанию использует YAML из wheel."""
    if not _FROM_SOURCE and base_dir == _PACKAGE.parent.parent:
        return _BUNDLED_CONFIG
    return base_dir / "config"


MODELS_YAML = config_dir(ROOT) / "models.yaml"


def _safe_scale_limit(max_count: int) -> float:
    """Безопасная граница коэффициента для положительного предельного счётчика."""
    limit = sys.float_info.max / max_count
    # При округлении частного вверх обратное умножение может дать inf
    # (в частности, для 2**31 - 1). Берём соседний меньший float.
    return limit if math.isfinite(limit * max_count) else math.nextafter(limit, 0.0)


# Число токенов получается через len и не может превышать sys.maxsize.
_MAX_TOKENIZER_SAFETY = _safe_scale_limit(sys.maxsize)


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
    tokenizer: str | None = None

    # Сведения о файле, а не параметр генерации: не добавляем ключ в
    # конструктор, YAML-поля, asdict, сравнение или представление профиля.
    _has_embedding_profiles: ClassVar[bool] = False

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
        if self.tokenizer not in (None, "cl100k_base", "utf8_bytes"):
            raise ValueError("Неизвестный локальный токенизатор профиля.")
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
        safety = self.tokenizer_safety
        if (type(safety) not in (int, float) or safety < 1
                or type(safety) is float and not math.isfinite(safety)):
            raise ValueError(f"{self.name}: tokenizer_safety должен быть не меньше 1")
        # Сравнение не требует опасного преобразования огромного int во float.
        if safety > _MAX_TOKENIZER_SAFETY:
            raise ProfileConfigurationError("Коэффициент tokenizer_safety слишком велик для оценки токенов.")


_FIELDS = {f.name for f in fields(ModelProfile)}


class ProfileConfigurationError(ValueError):
    """Безопасная диагностика разбора или структуры конфигурации профилей."""

    def __init__(self, message: str, *, safe_reason: str | None = None):
        super().__init__(message)
        self.safe_reason = message if safe_reason is None else safe_reason


def _parse_profiles(text: str | bytes, path: Path) -> dict:
    # И загрузчик профиля, и политика ключей получают одинаковую
    # обезличенную ошибку. Не выводим путь и фрагменты YAML из исключения.
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8-sig")
        except UnicodeError:
            raise ProfileConfigurationError("Конфигурация профилей должна быть в UTF-8.") from None
    try:
        data = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, IndexError, KeyError, AttributeError):
        # Некоторые конструкторы скаляров PyYAML (даты, !!int,
        # !!bool, !!timestamp) поднимают ошибки преобразования
        # вместо YAMLError. Перехватываем их только на границе разбора.
        raise ProfileConfigurationError("Некорректный YAML конфигурации профилей.") from None
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ProfileConfigurationError("В конфигурации ожидается словарь profiles.")
    for section in ("profiles", "presets", "embedding_profiles"):
        values = data.get(section, {})
        if not isinstance(values, dict) or any(
            not isinstance(k, str) or not isinstance(v, dict)
            or any(not isinstance(field, str) for field in v)
            for k, v in values.items()
        ):
            raise ProfileConfigurationError(f"Неверная структура раздела {section}.")
    return data


def _read(path: Path) -> dict:
    return _parse_profiles(path.read_bytes(), path)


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

    def _configured_names(self):
        path = config_dir(self.base) / "models.yaml"
        explicit = self.explicit
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            # Исчезновение известной политики нельзя понимать как снятие запретов.
            if self._seen_config:
                raise ValueError from None
            raw = None
        else:
            self._seen_config = True
        digest = sha256(raw).digest() if raw is not None else None
        cached = self._cache
        if cached is not None and cached[:2] == (digest, explicit):
            return cached[2]
        keys = [explicit] if isinstance(explicit, str) else list(explicit)
        if raw is not None:
            data = _parse_profiles(raw, path)
            for section in ("profiles", "embedding_profiles"):
                keys.extend(p.get("api_key_env") for p in data.get(section, {}).values())
        if any(k is not None and (not isinstance(k, str) or not k.strip()) for k in keys):
            raise ValueError
        names = tuple(dict.fromkeys(k for k in keys if k is not None))
        result = explicit if isinstance(explicit, str) and names == (explicit,) else names
        self._cache = digest, explicit, result
        return result

    def names(self):
        try:
            names = self._configured_names()
            if names:
                # Кешируется только разбор YAML: отсутствующее в процессе значение
                # могло появиться в доверенном .env и при прежнем наборе имён.
                load_dotenv(self.base / ".env", override=False)
            return names
        except ProfileConfigurationError as exc:
            # Сохраняем прежнюю диагностику индексатора (D05), но
            # передаём уже обезличенную конкретную причину для B03.
            raise ProfileConfigurationError(
                "Не удалось прочитать политику ключей для локального индекса.",
                safe_reason=exc.safe_reason) from None
        except (OSError, UnicodeError, yaml.YAMLError, ValueError):
            # Исключение чтения или разбора может содержать закрытые сведения.
            raise ValueError("Не удалось прочитать политику ключей для локального индекса.") from None

    @staticmethod
    def _name_set(names):
        return {names} if isinstance(names, str) else set(names)

    def snapshot(self):
        """Снимок имён и действующих ограничений только на время одной операции."""
        names = self.names()
        # Отпечатки не попадают в кеш, БД или диагностику. Отсутствующее
        # и пустое значения одинаково не добавляют ограничения в FilePolicy.
        stamp = {name: sha256((os.getenv(name) or "").encode("utf-8", "surrogatepass")).digest()
                 for name in self._name_set(names)}
        return names, stamp

    def ensure_current(self, names, stamp=None):
        """Перед фиксацией или выдачей заново проверяем в том числе значения."""
        current, current_stamp = self.snapshot()
        if self._name_set(current) != self._name_set(names) or (stamp is not None and stamp != current_stamp):
            raise ValueError("Политика ключей изменилась во время операции. Повторите операцию.")


def index_key_env(base_dir: Path, api_key_env=None):
    """Имена ключей для разовой проверки без хранения состояния индексатора."""
    return IndexKeyPolicy(base_dir, api_key_env).names()


def load_profile(name: str | None = None, path: Path = MODELS_YAML, *,
                 env_file: Path | None = None, context: str = "default",
                 preset: str | None = None) -> ModelProfile:
    load_dotenv(env_file or ROOT / ".env", override=False)
    data = _read(path)
    return profile_from_data(data, name, context=context, preset=preset)


def profile_from_data(data: dict, name: str | None, *, context: str = "default",
                      preset: str | None = None) -> ModelProfile:
    """Собрать профиль из одного уже проверенного снимка конфигурации."""
    profiles, presets = data.get("profiles", {}), data.get("presets", {})
    if name is None or (type(name) is str and not name):
        name = data.get("default")
        if type(name) is not str or not name.strip():
            raise ProfileConfigurationError("Имя профиля по умолчанию должно быть непустой строкой.")
    elif type(name) is not str or not name.strip():
        raise ProfileConfigurationError("Имя профиля должно быть непустой строкой.")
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
    if data.get("embedding_profiles"):
        object.__setattr__(profile, "_has_embedding_profiles", True)
    return profile
