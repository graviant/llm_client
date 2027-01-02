"""Версионированная идентичность одиночного запроса и его точного плана."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID

from .catalog import InputError, check_counter, parse_id
from .file_policy import FilePolicy
from .pricing import plan_upper_bound
from .project_loader import normalize_ranges

if TYPE_CHECKING:
    from .application import ContextPlan, TaskRequest
    from .preparation import RequestData


@dataclass(frozen=True)
class PreparedPlan:
    """Копия для просмотра. Ни сообщения, ни параметры из неё не идут в транспорт."""

    plan: ContextPlan = field(repr=False)
    session_revision: int
    intent_fingerprint: str
    plan_fingerprint: str
    upper_tokens: int
    upper_cost_usd_nano: int | None
    adaptive_fingerprint: str = field(repr=False)
    external: bool


def _encode(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, bytes):
        # Подготовленный вектор, не сам текст запроса эмбеддингов.
        return {"bytes_sha256": sha256(value).hexdigest()}
    raise TypeError("Недопустимое поле отпечатка")


def _fingerprint(version: str, **payload) -> str:
    raw = json.dumps([version, payload], separators=(",", ":"), sort_keys=True,
                     allow_nan=False, default=_encode)
    return f"{version}:{sha256(raw.encode()).hexdigest()}"


def range_specs(request: TaskRequest) -> dict[UUID, tuple[str, tuple[tuple[int, int], ...]]]:
    """Проверка только входа: доступ к каталогу нужен после проверки повтора UUID."""
    if type(request.explicit_selection) is not bool:
        raise InputError("explicit_selection должен быть логическим значением")
    items = request.file_ranges
    if not isinstance(items, (list, tuple)) or len(items) > 1000:
        raise InputError("Нужен список до 1000 диапазонов")
    if items and (request.no_files or request.project is not None or request.workflow_step):
        raise InputError("Диапазоны несовместимы с выбранным режимом файлов")
    grouped = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"file_id", "sha256", "start_line", "end_line"}:
            raise InputError("Нужны версия, SHA-256 и границы фрагмента")
        uid = parse_id(item["file_id"], "file_id")
        digest = item["sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise InputError("Неверный SHA-256 исходника")
        first, last = item["start_line"], item["end_line"]
        check_counter(first, "start_line")
        check_counter(last, "end_line")
        if not 1 <= first <= last:
            raise InputError("Неверные границы строк")
        expected, ranges = grouped.setdefault(uid, (digest, []))
        if expected != digest:
            raise InputError("Для одной версии переданы разные SHA-256")
        ranges.append((first, last))
    return {uid: (digest, normalize_ranges(ranges)) for uid, (digest, ranges) in grouped.items()}


def intent_fingerprint(request: TaskRequest, session_revision: int) -> str:
    """Только вход. Без обращения к текущей конфигурации, выбору CLI, истории и диску."""
    check_counter(session_revision, "session_revision")
    if (request.new_session or request.task_file is not None or not isinstance(request.task, str)
            or not request.task.strip()):
        raise InputError("Укажите текст задачи и существующий диалог")
    values = asdict(request)
    # UUID сопоставляется отдельно; режим просмотра не меняет намерение.
    del values["request_id"], values["dry_run"]
    specs = range_specs(request)
    if not request.explicit_selection or request.no_files or request.files or specs or request.project is not None:
        del values["explicit_selection"]
    if specs:
        values["file_ranges"] = [(uid, digest, ranges) for uid, (digest, ranges) in specs.items()]
    else:
        # Старые UUID без фрагментов сохраняют прежний отпечаток.
        del values["file_ranges"]
    values["task"] = request.task.strip()
    for key in ("project_id", "session_id"):
        values[key] = parse_id(values[key], key)
    for key in ("search_pin", "search_exclude"):
        if not isinstance(values[key], (list, tuple)):
            raise InputError("Нужен список UUID фрагментов")
        values[key] = list(dict.fromkeys(parse_id(v, key) for v in values[key]))
    for key in ("files", "add"):
        if not isinstance(values[key], (list, tuple)):
            raise InputError("Нужен список путей к файлам")
        values[key] = [Path(item).as_posix() for item in values[key]]
    if request.project is not None:
        values["project"] = Path(request.project).as_posix()
    return _fingerprint("intent-v1", kind="request", revision=session_revision, request=values)


def _adaptive(request: TaskRequest, plan: ContextPlan, data: RequestData, limits) -> str:
    # Новая реплика порождает другой вектор и иную историю. Сравниваем
    # разрешённые каналы и реально отобранные материалы, а не саму реплику.
    settings = replace(request, task="adaptive", files=(), add=(), file_ranges=(), explicit_selection=False,
                       project=None, semantic=None)
    semantic = request.semantic
    embedding = (dict(profile=asdict(semantic.profile), mode=semantic.mode, rerank=semantic.rerank)
                 if semantic is not None else None)
    # Смена ранга, объяснения или позиции того же фрагмента меняет точный
    # план, но не разрешённые источники. Область привязана к версии и байтам.
    selected = {}
    if plan.search:
        for d in plan.search.decisions:
            if d.included:
                selected[str(d.chunk_id)] = (
                    d.source_kind, d.path, d.file_version_id, d.session_id, d.message_id, d.question_id,
                    d.start_char, d.end_char, d.source_sha256, d.text_sha256, d.question_sha256,
                    d.answer_sha256, d.split_version, d.historical,
                )
    summary = dict(data.metadata.history_summary or {})
    summary.pop("revision", None)
    return _fingerprint("adaptive-v1", settings=intent_fingerprint(settings, 0),
                        profile=plan.profile_fingerprint, instruction=plan.instruction_sha256,
                        instruction_name=plan.prompt_name, parameters=plan.parameters,
                        files={item.relative_path: (item.sha256, item.file_id, item.ranges)
                               if item.ranges else item.sha256 for item in data.selected_files or ()},
                        embedding=embedding, selected=selected, summary=summary,
                        tariff=asdict(plan.tariff) if plan.tariff else None, limits=limits)


def _check_fields(value, policy: FilePolicy) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _check_fields(item, policy)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_fields(item, policy)
    elif isinstance(value, str):
        policy.check_text(value, "поле плана")
        if PureWindowsPath(value).anchor or "://" in value:
            raise InputError("Недопустимый путь или адрес в полях плана")


def prepared_plan(request: TaskRequest, revision: int, plan: ContextPlan, data: RequestData,
                  root: Path, policy: FilePolicy) -> PreparedPlan:
    from .workflow_routing import _destination

    intent = intent_fingerprint(request, revision)
    limits = plan_upper_bound(plan)
    # Учитываем полную конфигурацию через profile_fingerprint, а не по очищенному
    # адресу или сокращённым параметрам журнала. Данные сняты до публикации.
    exact = _fingerprint("plan-v1", intent=intent, plan=asdict(plan), limits=limits,
                         metadata=asdict(replace(data.metadata, search=plan.search)),
                         fragments=[asdict(item) for item in data.fragments])
    sanitized_url, external = _destination(plan.base_url)
    host = urlsplit(sanitized_url).netloc
    _check_fields((host, plan.profile, plan.model, plan.provider, plan.context, plan.preset,
                   plan.prompt_name, plan.parameters, asdict(plan.search) if plan.search else None), policy)
    view = replace(plan, base_url=host, files=[path.relative_to(root) for path in plan.files])
    return PreparedPlan(view, revision, intent, exact, *limits, _adaptive(request, plan, data, limits), external)


def matches_preview(previous: PreparedPlan, current: PreparedPlan) -> bool:
    # Вложенные словари и списки в ContextPlan изменяемы. Дополнительное
    # сравнение JSON отличает в том числе логические значения от 0 и 1.
    return (previous == current
            and _fingerprint("view-v1", plan=asdict(previous.plan))
            == _fingerprint("view-v1", plan=asdict(current.plan)))
