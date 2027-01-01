"""Назначения моделей: нормализация без диска, разрешение и сверка перед отправкой."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import asdict
from hashlib import sha256
from ipaddress import ip_address
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

from .catalog import InputError
from .file_policy import FilePolicy
from .preparation import _safe_parameters
from .providers.registry import generation_parameters
from .settings import profiles
from .workflow_spec import WorkflowSpec, profile_name


def _assignments(values, known):
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise InputError("Назначения должны быть отображением имён в профили.")
    result = {}
    for key, value in values.items():
        if type(key) is not str or key not in known or key in result:
            raise InputError("Неизвестное или повторное имя роли либо шага.")
        result[key] = profile_name(value)
    return dict(sorted(result.items()))


def normalize_routes(spec: WorkflowSpec, role_profiles=None, step_profiles=None,
                     allow_external_profiles=None) -> dict:
    """Сохраняем только явные аргументы. Назначения YAML остаются в самом spec."""
    allowed = () if allow_external_profiles is None else allow_external_profiles
    if not isinstance(allowed, Collection) or isinstance(allowed, (str, bytes, Mapping)):
        raise InputError("Разрешения требуют коллекцию имён профилей.")
    names = sorted(profile_name(name) for name in allowed)
    if len(set(names)) != len(names):
        raise InputError("Повтор разрешения внешнего профиля.")
    return {
        "role_profiles": _assignments(role_profiles, {s.prompt for s in spec.steps}),
        "step_profiles": _assignments(step_profiles, {s.name for s in spec.steps}),
        "allow_external_profiles": names,
    }


class _ProfileLoader(yaml.SafeLoader):
    """В доверенном YAML допускается наследование, но не повтор явного ключа."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            name = "<<" if key.tag == "tag:yaml.org,2002:merge" else self.construct_object(key)
            if name in seen:
                raise InputError("Повтор ключа в конфигурации профилей.")
            seen.add(name)
        return super().construct_mapping(node, deep=deep)


_INVALID = (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError,
            RecursionError, OverflowError, yaml.YAMLError)


def _configuration(base_dir):
    path = profiles.config_dir(Path(base_dir)) / "models.yaml"
    data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_ProfileLoader)
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise InputError("Требуется секция профилей генерации.")
    return data


def route_policy(base_dir, routes) -> FilePolicy:
    """Включаем ключи всех профилей, в том числе следующих шагов и эмбеддингов."""
    try:
        base = Path(base_dir).resolve()
        if not (profiles.config_dir(base) / "models.yaml").is_file():
            raise InputError("Отсутствует конфигурация профилей генерации.")
        return FilePolicy(profiles.IndexKeyPolicy(base).names())
    except _INVALID:
        raise InputError("Не удалось проверить политику доступа цепочки.") from None


def _tokenizer(profile):
    from .context_manager import TOKENIZER, TOKENIZER_VERSION

    name = profile.tokenizer or TOKENIZER
    return name, "1" if name == "utf8_bytes" else TOKENIZER_VERSION


def profile_fingerprint(profile) -> str:
    """Учитываем полный URL и параметры, но не читаем значение ключа API."""
    payload = {"profile": asdict(profile), "tokenizer": _tokenizer(profile)}
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def _destination(url):
    # Не разрешаем неоднозначное толкование адреса различными HTTP-клиентами.
    if "\\" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise InputError("Некорректный адрес профиля.")
    parts = urlsplit(url)
    host = parts.hostname
    if not host or parts.username is not None or parts.scheme not in {"http", "https"}:
        raise InputError("Некорректный адрес профиля.")
    try:
        address = ip_address(host)
    except ValueError:
        if not re.fullmatch(r"[a-z0-9_.-]+", host):
            raise InputError("Некорректное имя получателя.") from None
        local = host == "localhost"
        authority = host
    else:
        if "%" in host:
            raise InputError("Адрес с областью интерфейса не поддерживается.")
        local = address.is_loopback
        authority = f"[{host}]" if address.version == 6 else host
    port = parts.port
    if port == 0 or parts.netloc.lower() != authority + (f":{port}" if port else ""):
        raise InputError("Неоднозначный адрес получателя.")
    # Путь развёртывания тоже способен содержать ключ. Полный адрес закреплён хешем.
    path = parts.path if parts.path.rstrip("/") in {"/v1", "/v1beta", "/v1beta/openai"} else ""
    return f"{parts.scheme}://{parts.netloc}{path}", not local


def _snapshot(profile, policy):
    endpoint, external = _destination(profile.base_url)
    for text in (profile.name, profile.model, profile.provider, endpoint, profile.preset or ""):
        if not text.isprintable():
            raise InputError("В сведениях о получателе недопустимы управляющие символы.")
        policy.check_text(text, "получатель цепочки")
    params = _safe_parameters(generation_parameters(profile, False, {}), policy)
    tokenizer, version = _tokenizer(profile)
    return {
        "profile": profile.name, "provider": profile.provider, "model": profile.model,
        "endpoint": endpoint, "external": external, "context": profile.context,
        "preset": profile.preset, "fingerprint": profile_fingerprint(profile),
        "tokenizer": tokenizer, "tokenizer_version": version,
        "tokenizer_safety": profile.tokenizer_safety, "context_window": profile.context_window,
        "usable_context": profile.usable_context, "max_output": profile.max_output,
    }, params


def _choose(spec, step, requested, model, special):
    options = [
        ("step_profiles", requested["step_profiles"].get(step.name)),
        ("yaml.step", step.profile),
        ("role_profiles", requested["role_profiles"].get(step.prompt)),
        ("yaml.role", spec.role_profiles.get(step.prompt)),
        ("model", model),
    ]
    selected = [(source, name) for source, name in options if name is not None]
    if not selected:
        if special:
            raise InputError("Шаг без назначения требует явного общего профиля.")
        return "default", None, False
    source, name = selected[0]
    return source, name, len(selected) > 1


def resolve_routes(base_dir, spec, model, context, preset, requested) -> dict:
    """Разрешаем весь маршрут до первого запроса, не создавая провайдеров."""
    spec = WorkflowSpec.from_mapping(spec.as_mapping())
    requested = normalize_routes(spec, **requested)
    special_names = [*spec.role_profiles.values(), *(s.profile for s in spec.steps if s.profile),
                     *requested["role_profiles"].values(), *requested["step_profiles"].values()]
    allowed = requested["allow_external_profiles"]
    names = [*special_names, *allowed]
    if model is not None:
        names.append(profile_name(model))
    policy = route_policy(base_dir, {})
    routes = {}
    try:
        data = _configuration(base_dir)
        for name in names:
            policy.check_text(name, "имя профиля")
        if set(names) - data["profiles"].keys():
            raise InputError("Неизвестный профиль генерации.")
        snapshots = {}
        for step in spec.steps:
            source, name, overridden = _choose(spec, step, requested, model, bool(special_names))
            if name not in snapshots:
                profile = profiles.profile_from_data(data, name, context=context, preset=preset)
                profile_name(profile.name)
                snapshots[name], _ = _snapshot(profile, policy)
            snapshot = snapshots[name]
            blocked = bool(special_names) and snapshot["external"] and snapshot["profile"] not in allowed
            routes[step.name] = dict(snapshot, source=source, overridden=overridden,
                                     blocked=blocked, requested_preset=preset)
    except InputError:
        raise
    except _INVALID:
        raise InputError("Некорректная конфигурация профиля, контекста или пресета.") from None
    return routes


def require_allowed(routes) -> None:
    if any(route["blocked"] for route in routes.values()):
        raise InputError("Для внешнего профиля требуется отдельное разрешение.")


def check_routes(base_dir, routes, name=None, plan=None) -> FilePolicy:
    """Один новый снимок на проверку всей цепочки, без кэша между попытками."""
    try:
        data = _configuration(base_dir)
        policy = route_policy(base_dir, routes)
        checked = {}
        if not routes or (plan is not None and name not in routes):
            raise ValueError
        for key, route in routes.items():
            identity = (route["profile"], route["context"], route["requested_preset"])
            if identity not in checked:
                profile = profiles.profile_from_data(data, route["profile"], context=route["context"],
                                                     preset=route["requested_preset"])
                checked[identity] = (profile, *_snapshot(profile, policy))
            profile, snapshot, params = checked[identity]
            if any(route[field] != value for field, value in snapshot.items()):
                raise ValueError
            if plan is not None and key == name:
                endpoint = urlsplit(profile.base_url)._replace(query="", fragment="").geturl()
                fields = ("profile", "provider", "model", "context", "preset",
                          "context_window", "usable_context", "max_output")
                if any(getattr(plan, field) != snapshot[field] for field in fields) or (
                    plan.base_url, plan.profile_fingerprint, plan.parameters, plan.prompt_budget
                ) != (endpoint, snapshot["fingerprint"], params, profile.prompt_budget):
                    raise ValueError
        return policy
    except _INVALID:
        raise InputError("Изменилось назначение или параметры профиля цепочки.") from None


def check_route(base_dir, route, plan=None) -> None:
    """Сверяем исходный выбор с конфигурацией и с фактическим планом ядра."""
    check_routes(base_dir, {"step": route}, "step", plan)
