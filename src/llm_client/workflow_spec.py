"""Декларативные цепочки: только данные, без исполняемого YAML."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re

import yaml

from .catalog import InputError
from .file_policy import FilePolicy
from .prompt_catalog import _RESERVED_NAME

_NAME = re.compile(r"[\w-]{1,80}")
_PROFILE = re.compile(r"[\w-][\w.-]{0,127}")


def profile_name(value):
    """Сценарий может ссылаться только на псевдоним, не на адрес или путь."""
    if type(value) is not str or not _PROFILE.fullmatch(value):
        raise InputError("Требуется имя профиля генерации.")
    try:
        FilePolicy().check_text(value, "имя профиля")
    except ValueError:
        raise InputError("Недопустимое имя профиля генерации.") from None
    return value


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value) or _RESERVED_NAME.fullmatch(value):
        raise InputError("Некорректное имя сценария, шага или роли.")
    FilePolicy().check_text(value, "имя сценария, шага или роли")
    return value


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise InputError("Повторяющийся ключ YAML.")
        return result


@dataclass(frozen=True)
class WorkflowStepSpec:
    name: str
    prompt: str
    task: str
    depends_on: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    profile: str | None = None


@dataclass(frozen=True)
class WorkflowSpec:
    name: str
    steps: tuple[WorkflowStepSpec, ...]
    role_profiles: dict[str, str] = field(default_factory=dict, hash=False)

    @classmethod
    def from_mapping(cls, value):
        try:
            if not isinstance(value, dict) or set(value) - {"role_profiles"} != {"name", "steps"}:
                raise InputError("Сценарий требует name и steps.")
            name = _name(value["name"])
            rows = value["steps"]
            if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 128:
                raise InputError("Сценарий требует от 1 до 128 шагов.")
            steps = []
            for item in rows:
                if not isinstance(item, dict) or not {"name", "prompt", "task"} <= item.keys() or (
                    item.keys() - {"name", "prompt", "task", "depends_on", "inputs", "profile"}
                ):
                    raise InputError("Некорректные поля шага.")
                step_name, prompt = _name(item["name"]), _name(item["prompt"])
                task = item["task"]
                if not isinstance(task, str) or not task.strip():
                    raise InputError("Задача шага пуста.")
                FilePolicy().check_text(task, "задача шага")
                deps = item.get("depends_on", ())
                inputs = item.get("inputs", deps)
                if not all(isinstance(v, (list, tuple)) for v in (deps, inputs)):
                    raise InputError("depends_on и inputs должны быть списками.")
                deps, inputs = tuple(map(_name, deps)), tuple(map(_name, inputs))
                if len(set(deps)) != len(deps) or len(set(inputs)) != len(inputs) or set(inputs) - set(deps):
                    raise InputError("Входы должны быть неповторяющимися зависимостями.")
                profile = profile_name(item["profile"]) if "profile" in item else None
                steps.append(WorkflowStepSpec(step_name, prompt, task.strip(), deps, inputs, profile))
            roles = value.get("role_profiles", {})
            if not isinstance(roles, dict) or roles.keys() - {s.prompt for s in steps}:
                raise InputError("role_profiles требует словарь известных ролей.")
            roles = {_name(key): profile_name(profile) for key, profile in roles.items()}
        except (TypeError, KeyError) as exc:
            raise InputError("Некорректная структура сценария.") from exc
        if len({s.name for s in steps}) != len(steps):
            raise InputError("Имена шагов должны быть уникальны.")
        known = {s.name for s in steps}
        if any(set(s.depends_on) - known for s in steps):
            raise InputError("Неизвестная зависимость.")
        # Стабильная топологическая сортировка: порядок декларации разрешает равенство.
        ordered = []
        completed = set()
        while len(ordered) < len(steps):
            ready = next((s for s in steps if s.name not in completed and set(s.depends_on) <= completed), None)
            if ready is None:
                raise InputError("Цикл зависимостей.")
            ordered.append(ready)
            completed.add(ready.name)
        return cls(name, tuple(ordered), roles)

    @classmethod
    def from_yaml(cls, text: str):
        if not isinstance(text, str) or len(text) > 250_000:
            raise InputError("Сценарий слишком велик.")
        try:
            if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(text)):
                raise InputError("YAML-ссылки не разрешены.")
            data = yaml.load(text, Loader=_Loader)
        except InputError:
            raise
        except (yaml.YAMLError, RecursionError, TypeError, ValueError, KeyError, IndexError,
                AttributeError, OverflowError):
            raise InputError("Некорректный YAML сценария.") from None
        return cls.from_mapping(data)

    @classmethod
    def load(cls, base: Path, name: str):
        policy = FilePolicy()
        directory = policy.require(base / "workflows", directory=True)
        path = policy.require(directory / f"{_name(name)}.yaml")
        if path.parent != directory or not path.is_file():
            raise InputError("Сценарий не найден.")
        try:
            if path.stat().st_size > 1_000_000:
                raise InputError("Сценарий слишком велик.")
            text = path.read_text("utf-8-sig")
        except (OSError, UnicodeError):
            raise InputError("Сценарий не читается как UTF-8.") from None
        return cls.from_yaml(text)

    def as_mapping(self):
        # Сравнение при повторном UUID требует точной структуры старых записей.
        result = asdict(self)
        if result["role_profiles"] == {}:
            del result["role_profiles"]
        for row in result["steps"]:
            if row["profile"] is None:
                del row["profile"]
        return result
