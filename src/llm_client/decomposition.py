"""Автономный контракт декомпозиции: только данные, без выполнения плана."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

from .catalog import InputError
from .file_policy import FileBlocked, FilePolicy

_MAX_ROWS = 128
_MAX_CONDITIONS = 128
_MAX_BYTES = 1_000_000
_MAX_TEXT = 250_000
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,79}")
_SUBJECT = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,119}")


class PlanError(InputError):
    """Проверка отклонена; код причины пригоден для будущего исполнителя."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def __reduce__(self):
        # BaseException.args содержит готовую диагностическую строку,
        # а для восстановления нужны код и отдельное сообщение.
        return type(self), (self.code, self.message), self.__dict__


def _fail(code, message):
    # Не выводим исходные данные и пути из внутренних исключений.
    # Код и безопасное сообщение остаются доступны клиенту.
    raise PlanError(code, message) from None


def _row(value, required, optional=()):
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - set(optional):
        _fail("structure", "Некорректные поля объекта плана или требований.")


def _rows(value, limit, *, empty=False):
    if type(value) not in (list, tuple) or not (0 if empty else 1) <= len(value) <= limit:
        _fail("structure", "Недопустимый список или число элементов.")
    return value


def _text(value, label, limit=16_384, *, exact=False):
    # Описание должно быть содержательным, а точное строковое значение
    # может само быть разделителем. Zs — пробелы, не управляющие символы.
    if (type(value) is not str or len(value) > limit
            or not (value if exact else value.strip())
            or any(not (c.isprintable() or c in "\n\r\t"
                        or unicodedata.category(c) == "Zs") for c in value)):
        _fail("structure", f"Некорректный текст: {label}.")
    try:
        FilePolicy().check_text(value, label)
    except FileBlocked:
        _fail("blocked", "План или требования содержат возможный секрет.")
    return value if exact else value.strip()


def _identifier(value, *, subject=False):
    matcher = _SUBJECT if subject else _ID
    if type(value) is not str or not matcher.fullmatch(value):
        _fail("structure", "Некорректный идентификатор.")
    return _text(value, "идентификатор")


def _normalized(text):
    # Каноническое сравнение без учёта регистра: casefold может изменить
    # форму Unicode. Применяется только к описаниям, не к значениям условий.
    folded = unicodedata.normalize("NFD", text).casefold()
    return " ".join(unicodedata.normalize("NFC", folded).split())


@dataclass(frozen=True, eq=False)
class PlanCondition:
    subject: str
    operator: str
    value: bool | int | str

    def _identity(self):
        # Логическое значение не равно числу даже при сравнении двух
        # отдельных допустимых снимков плана.
        return self.subject, self.operator, type(self.value), self.value

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self):
        return hash(self._identity())


@dataclass(frozen=True)
class PlanRequirement:
    id: str
    text: str
    conditions: tuple[PlanCondition, ...]


@dataclass(frozen=True)
class PlanSubtask:
    id: str
    task: str
    requirements: tuple[str, ...]
    depends_on: tuple[str, ...]
    conditions: tuple[PlanCondition, ...]


def _conditions(value):
    conditions = []
    for row in _rows(value, _MAX_CONDITIONS, empty=True):
        _row(row, {"subject", "operator", "value"})
        subject = _identifier(row["subject"], subject=True)
        op, val = row["operator"], row["value"]
        if type(op) is not str or op not in ("eq", "ne", "gt", "ge", "lt", "le"):
            _fail("structure", "Неизвестный оператор условия.")
        if type(val) is str:
            val = _text(val, "значение условия", exact=True)
        elif type(val) is int:
            if val.bit_length() > 4096:
                _fail("structure", "Целое значение условия слишком велико.")
        elif type(val) is not bool:
            _fail("structure", "Условие требует целое число, строку или логическое значение.")
        if op not in ("eq", "ne") and type(val) is not int:
            _fail("structure", "Сравнение границ допустимо только для целых чисел.")
        condition = PlanCondition(subject, op, val)
        # bool и int в Python могут быть равны, но здесь это разные типы.
        if any(c.subject == subject and c.operator == op and type(c.value) is type(val)
               and c.value == val for c in conditions):
            _fail("duplicate_condition", "Условие повторяется в одном элементе.")
        conditions.append(condition)
    return tuple(conditions)


def _references(values, *, empty):
    refs = tuple(_identifier(v) for v in _rows(values, _MAX_ROWS, empty=empty))
    if len(set(refs)) != len(refs):
        _fail("duplicate_reference", "Повторная ссылка в одном элементе плана.")
    return refs


def _parse_requirements(value):
    _row(value, {"requirements"})
    result = []
    for row in _rows(value["requirements"], _MAX_ROWS):
        _row(row, {"id", "text"}, ("conditions",))
        result.append(PlanRequirement(_identifier(row["id"]), _text(row["text"], "требование"),
                                      _conditions(row.get("conditions", ()))))
    _unique(result, "text", "requirement")
    return tuple(result)


def _parse_subtasks(value):
    _row(value, {"subtasks"})
    result = []
    for row in _rows(value["subtasks"], _MAX_ROWS):
        _row(row, {"id", "task", "requirements", "depends_on"}, ("conditions",))
        result.append(PlanSubtask(_identifier(row["id"]), _text(row["task"], "подзадача"),
                                  _references(row["requirements"], empty=False),
                                  _references(row["depends_on"], empty=True),
                                  _conditions(row.get("conditions", ()))))
    _unique(result, "task", "subtask")
    return tuple(result)


def _unique(rows, attr, kind):
    if len({r.id for r in rows}) != len(rows):
        _fail(f"duplicate_{kind}_id", "Идентификаторы должны быть уникальны.")
    if len({_normalized(getattr(r, attr)) for r in rows}) != len(rows):
        _fail(f"duplicate_{kind}_text", "Повторяющийся текст после нормализации регистра и пробелов.")


def _check_coverage(requirements, subtasks):
    owners = {}
    known = {r.id for r in requirements}
    for task in subtasks:
        for ref in task.requirements:
            if ref not in known:
                _fail("unknown_requirement", "Подзадача ссылается на необъявленное требование.")
            if ref in owners:
                _fail("duplicate_coverage", "У требования несколько ответственных подзадач.")
            owners[ref] = task.id
    missing = [str(i) for i, req in enumerate(requirements, 1) if req.id not in owners]
    if missing:
        _fail("missing_requirement", "Не покрыты требования с номерами: " + ", ".join(missing) + ".")


def _ordered(subtasks):
    known = {s.id for s in subtasks}
    if any(set(s.depends_on) - known for s in subtasks):
        _fail("unknown_dependency", "Подзадача имеет неизвестную зависимость.")
    order = []
    completed = set()
    while len(order) < len(subtasks):
        item = next((s for s in subtasks if s.id not in completed and set(s.depends_on) <= completed), None)
        if item is None:
            _fail("dependency_cycle", "В графе подзадач есть цикл.")
        order.append(item.id)
        completed.add(item.id)
    return tuple(order)


def _check_conditions(requirements, subtasks):
    # Все условия одного предмета действуют одновременно. Независимые
    # предметы или разные области должны иметь разные идентификаторы.
    groups = {}
    for row in (*requirements, *subtasks):
        for condition in row.conditions:
            groups.setdefault(condition.subject, []).append(condition)
    for position, conditions in enumerate(groups.values(), 1):
        types = {type(c.value) for c in conditions}
        if len(types) != 1:
            _fail("condition_type", f"Несогласованный тип предмета условия {position}.")
        kind = next(iter(types))
        equals = {c.value for c in conditions if c.operator == "eq"}
        excluded = {c.value for c in conditions if c.operator == "ne"}
        conflict = len(equals) > 1 or bool(equals & excluded)
        if kind is bool:
            conflict |= not ({True, False} - excluded)
        if kind is int:
            lower = max((c.value + (c.operator == "gt") for c in conditions
                         if c.operator in ("gt", "ge")), default=None)
            upper = min((c.value - (c.operator == "lt") for c in conditions
                         if c.operator in ("lt", "le")), default=None)
            if equals:
                value = next(iter(equals))
                conflict |= (lower is not None and value < lower) or (upper is not None and value > upper)
            if lower is not None and upper is not None:
                # Интервал целых не перебирается даже при очень больших границах.
                free = upper - lower + 1 - sum(lower <= v <= upper for v in excluded)
                conflict |= free <= 0
        if conflict:
            _fail("condition_conflict", f"Несовместимые условия предмета {position}.")


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_json_key", "Повторный ключ JSON.")
        result[key] = value
    return result


def _json(text):
    if type(text) is not str or len(text) > _MAX_TEXT:
        _fail("structure", "Документ плана или требований слишком велик.")
    def reject_constant(_):
        # Python допускает NaN/Infinity по умолчанию, но это не числа JSON.
        _fail("structure", "Некорректная числовая константа JSON плана или требований.")

    try:
        return json.loads(text, object_pairs_hook=_strict_object, parse_constant=reject_constant)
    except PlanError:
        raise
    except (ValueError, RecursionError):
        _fail("structure", "Некорректный JSON плана или требований.")


def _read(path):
    try:
        original = Path(path)
        checked = FilePolicy().require(original)
        if not checked.is_file():
            _fail("unreadable", "Файл плана или требований не найден.")
        with checked.open("rb") as file:
            raw = file.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            _fail("structure", "Файл плана или требований слишком велик.")
        if FilePolicy().require(original) != checked:
            _fail("blocked", "Файл плана или требований изменился во время проверки.")
        return raw.decode("utf-8-sig")
    except PlanError:
        raise
    except (OSError, UnicodeError, TypeError, ValueError):
        _fail("unreadable", "Не удалось безопасно прочитать файл плана или требований.")


@dataclass(frozen=True, init=False)
class DecompositionPlan:
    """Независимые требования и проверенный неизменяемый граф; без запуска."""
    requirements: tuple[PlanRequirement, ...]
    subtasks: tuple[PlanSubtask, ...]
    order: tuple[str, ...]

    def __init__(self, requirements, plan):
        reqs = _parse_requirements(requirements)
        tasks = _parse_subtasks(plan)
        _check_coverage(reqs, tasks)
        order = _ordered(tasks)
        _check_conditions(reqs, tasks)
        # До завершения всей проверки объект не становится доступным.
        object.__setattr__(self, "requirements", reqs)
        object.__setattr__(self, "subtasks", tasks)
        object.__setattr__(self, "order", order)

    @classmethod
    def from_mapping(cls, requirements, plan):
        return cls(requirements, plan)

    @classmethod
    def from_json(cls, requirements: str, plan: str):
        return cls(_json(requirements), _json(plan))

    @classmethod
    def load(cls, requirements: Path, plan: Path):
        """Прочитать два явно выбранных JSON, без открытия проекта, БД или модели."""
        return cls.from_json(_read(requirements), _read(plan))

    def ordered_subtasks(self) -> tuple[PlanSubtask, ...]:
        """Порядок допустимых шагов, не их выполнение или отметка об успехе."""
        by_id = {s.id: s for s in self.subtasks}
        return tuple(by_id[i] for i in self.order)
