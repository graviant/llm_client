"""Профили моделей из config/models.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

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
        if self.usable_context > self.context_window:
            raise ValueError(f"{self.name}: usable_context больше context_window")
        if self.max_output <= 0 or self.prompt_budget <= 0:
            raise ValueError(f"{self.name}: проверьте usable_context и max_output")
        if self.tokenizer_safety < 1:
            raise ValueError(f"{self.name}: tokenizer_safety должен быть не меньше 1")


_FIELDS = {f.name for f in fields(ModelProfile)}


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8-sig")) or {}


def list_profiles(path: Path = MODELS_YAML) -> tuple[str | None, list[str]]:
    data = _read(path)
    return data.get("default"), list(data.get("profiles", {}))


def load_profile(name: str | None = None, path: Path = MODELS_YAML) -> ModelProfile:
    load_dotenv(ROOT / ".env", override=False)
    data = _read(path)
    profiles, presets = data.get("profiles", {}), data.get("presets", {})
    name = name or data.get("default")
    if name not in profiles:
        raise ValueError(f"Неизвестный профиль: {name}. Доступны: {list(profiles)}")

    raw = dict(profiles[name])
    preset = raw.pop("preset", None)
    if preset is not None and preset not in presets:
        raise ValueError(f"{name}: неизвестный preset {preset}. Доступны: {list(presets)}")
    # параметры профиля перекрывают параметры пресета
    sampling = {**presets.get(preset, {}), **(raw.pop("sampling", None) or {})}
    caps = Capabilities(**(raw.pop("capabilities", None) or {}))
    raw.setdefault("usable_context", raw.get("context_window"))

    unknown = set(raw) - _FIELDS
    if unknown:  # ловит опечатки в YAML
        raise ValueError(f"{name}: неизвестные поля {sorted(unknown)}")

    profile = ModelProfile(name=name, sampling=sampling, capabilities=caps, **raw)
    profile.validate()
    return profile
