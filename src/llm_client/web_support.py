"""Операции локального клиента с явной областью. Не зависят от HTTP и FastAPI."""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
from threading import RLock
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from .catalog import InputError, NotFound, require_session
from .embeddings import load_embedding_profile
from .file_policy import FileBlocked, FilePolicy
from .markdown import render_answer
from .operations import PreparedPlan
from .operation_journal import CoordinationError
from .preparation import _safe_parameters
from .pricing import calculate_cost
from .prompt_catalog import PromptCatalog
from .providers.base import Usage
from .providers.registry import generation_parameters
from .reports import StatsFilter
from .search_index import SearchIndex
from .settings.profiles import CONTEXT_MODES, IndexKeyPolicy, _read, config_dir, profile_from_data
from .storage.entities import RequestStatus
from .workflow_routing import _destination, profile_fingerprint


def check_scope(client, project_id: UUID, session_id: UUID | None = None) -> None:
    if session_id is not None:
        binding = client._scope(project_id, session_id)
        with client.unit_of_work() as work:
            require_session(work, binding)
    elif not any(project.id == project_id for project in client.list_projects()):
        raise NotFound("Проект не найден")


def _public_name(value: str, policy: FilePolicy) -> str:
    policy.check_text(value, "название")
    if not value.isprintable() or PureWindowsPath(value).anchor or "://" in value:
        raise InputError("Закрытые сведения в названии")
    return value


def _destination_fields(profile, policy):
    endpoint, external = _destination(profile.base_url)
    return {
        "name": _public_name(profile.name, policy),
        "provider": _public_name(profile.provider, policy),
        "model": _public_name(profile.model, policy),
        "host": _public_name(urlsplit(endpoint).netloc, policy),
        "external": external,
    }


def _choices(data, name, variants, field, policy):
    choices = []
    for value in variants:
        try:
            profile = profile_from_data(data, name, **{field: value})
            generation_parameters(profile, False, {})
            choices.append(_public_name(value, policy))
        except (ValueError, TypeError):
            continue
    return choices


def profiles(client, project_id: UUID) -> dict:
    check_scope(client, project_id)
    guard = IndexKeyPolicy(client.base_dir)
    names, stamp = guard.snapshot()
    policy = FilePolicy(names)
    path = config_dir(client.base_dir) / "models.yaml"
    data = _read(path)
    items, embeddings = [], []
    for name in data["profiles"]:
        try:
            profile = profile_from_data(data, name)
            params = generation_parameters(profile, False, {})
            available = profile.supported_parameters
            items.append({
                "profile_revision": profile_fingerprint(profile),
                **_destination_fields(profile, policy), "stream": profile.capabilities.stream,
                "context_window": profile.context_window, "usable_context": profile.usable_context,
                "max_output": profile.max_output, "max_output_limit": profile.max_output_limit or profile.max_output,
                "temperature": params.get("temperature"),
                "temperature_supported": ("temperature" not in profile.extra
                                          and (available is None or "temperature" in available)),
                "contexts": _choices(data, name, ["default", *CONTEXT_MODES], "context", policy),
                "presets": _choices(data, name, data.get("presets", {}), "preset", policy),
            })
        except (ValueError, TypeError):
            continue
    for name in data.get("embedding_profiles", {}):
        try:
            profile = load_embedding_profile(name, path)
            embeddings.append({**_destination_fields(profile, policy), "external": not profile.is_local})
        except (ValueError, TypeError):
            continue
    guard.ensure_current(names, stamp)
    default = data.get("default")
    return {"default": default if any(item["name"] == default for item in items) else None,
            "items": items, "embedding_profiles": embeddings}


def estimate_selection(client, project_id, model, file_ids, file_ranges):
    """Стоимость ручных материалов без истории, RAG, черновика и вызовов модели."""
    from .context_manager import estimate_tokens, require_local_tokenizer, use_tokenizer
    from .project_loader import render_materials, split_source

    catalog = client._project_files(project_id)
    data = _read(config_dir(client.base_dir) / "models.yaml")
    profile = profile_from_data(data, model)
    require_local_tokenizer(profile.tokenizer)
    selections = {key: [] for key in file_ids}
    if len(selections) != len(file_ids) or max(len(file_ids), len(file_ranges)) > 1000:
        raise InputError("Недопустимый размер выбора")
    for part in file_ranges:
        key = part["file_id"]
        if key in file_ids:
            raise InputError("Нельзя одновременно выбрать весь файл и его часть")
        selections.setdefault(key, []).append(part)
    chunks, items = [], []
    size = 0
    for key, parts in selections.items():
        item, source = catalog._get(key)
        items.append(item)
        if any(p["sha256"] != item.sha256 for p in parts):
            raise NotFound("Изменился исходный файл")
        ranges = tuple(sorted((p["start_line"], p["end_line"]) for p in parts))
        for chunk in split_source(source, item.path, ranges=ranges, log=lambda _: None):
            size += len(chunk["text"])
            if size > 8_000_000:
                raise InputError("Для предварительной оценки выберите меньше файлов")
            chunks.append(chunk)
    with use_tokenizer(profile.tokenizer):
        tokens = estimate_tokens(render_materials(chunks), profile.tokenizer_safety) if chunks else 0
    for item in items:
        catalog._verify(item)
    return {"tokens": tokens, "items": [{"file_id": item.file_id, "path": item.path} for item in items]}


def prompts(client, project_id: UUID) -> dict:
    check_scope(client, project_id)
    guard = IndexKeyPolicy(client.base_dir)
    names, stamp = guard.snapshot()
    catalog = PromptCatalog(client.base_dir, FilePolicy(names))
    result = [{"name": name, "content": catalog.load(name)[1]} for name in catalog.names()]
    guard.ensure_current(names, stamp)
    return {"items": result}


def check_draft(client, payload):
    """Не сохранять в памяти черновик, из которого затем можно прочесть секрет."""
    policy = FilePolicy(IndexKeyPolicy(client.base_dir).names())

    def check(value):
        if isinstance(value, str):
            policy.check_text(value, "черновик")
        elif isinstance(value, dict):
            for name, field in value.items():
                check(name)
                check(field)
        elif isinstance(value, list):
            for field in value:
                check(field)

    check(payload)


_PREFERENCE_LOCK = RLock()
_DISPLAY = ("show_recipient", "show_estimate", "warn_new_files")


def _preference_path(client) -> Path:
    # Настройки рядом с локальным выбором CLI, но не в его файле.
    key = sha256(str(client._database).casefold().encode()).hexdigest()
    directory = client.base_dir / "data"
    if directory.resolve() != directory:
        raise FileBlocked("Недоступен каталог настроек")
    return directory / f"web_preferences_{key}.json"


def _preferences(path: Path) -> dict:
    if path.is_symlink():
        raise FileBlocked("Недоступен файл настроек")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (UnicodeError, json.JSONDecodeError):
        raise InputError("Некорректный формат настроек") from None
    if not isinstance(raw, dict):
        raise InputError("Некорректный формат настроек")
    return raw


def _validated(value) -> dict:
    if not isinstance(value, dict) or value.get("mode") not in ("simple", "full", "adaptive"):
        return {}
    threshold = value.get("threshold_nano")
    if threshold is not None and (type(threshold) is not int or not 0 <= threshold < 2**63):
        return {}
    return {"mode": value["mode"], "threshold_nano": threshold,
            **{key: value.get(key) is not False for key in _DISPLAY}}


def load_preference(client, profile_fingerprint: str) -> dict:
    """Предпочтение настоящего профиля, никогда не разрешение на передачу."""
    with _PREFERENCE_LOCK:
        saved = _validated(_preferences(_preference_path(client)).get(profile_fingerprint))
    return {key: saved[key] for key in ("mode", "threshold_nano") if key in saved}


def verify_profile(client, request, expected_revision, prepared):
    """Сверить профиль из меню и фактический план на одном снимке настроек."""
    from .application import _configured

    data = _read(config_dir(client.base_dir) / "models.yaml")
    base = profile_from_data(data, request.model)
    configured = profile_from_data(data, request.model, context=request.context, preset=request.preset)
    if (profile_fingerprint(base) != expected_revision or
            profile_fingerprint(_configured(configured, request)) != prepared.plan.profile_fingerprint):
        raise CoordinationError("profile_changed")


def preferences(client, project_id: UUID, model: str, *, update: dict | None = None,
                expected_revision: str | None = None) -> dict:
    check_scope(client, project_id)
    profile = profile_from_data(_read(config_dir(client.base_dir) / "models.yaml"), model)
    key = profile_fingerprint(profile)
    if expected_revision is not None and expected_revision != key:
        raise CoordinationError("profile_changed")
    _, external = _destination(profile.base_url)
    path = _preference_path(client)
    with _PREFERENCE_LOCK:
        records = _preferences(path)
        previous = _validated(records.get(key))
        if update is None:
            return {"mode": "full" if external else "simple", "threshold_nano": None,
                    **dict.fromkeys(_DISPLAY, True), **previous, "remembered": bool(previous)}
        current = _validated({**previous, **update})
        if not current:
            raise InputError("Некорректные предпочтения")
        records[key] = current
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_name(f".{uuid4()}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(records, stream, ensure_ascii=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return {**current, "remembered": True}


def _search_index(client, project_id, session_id, all_sessions, include_history):
    check_scope(client, project_id, session_id)
    if session_id is None and include_history and not all_sessions:
        raise InputError("Нужен диалог или явный поиск по проекту")
    if client._execution is not None and (all_sessions or session_id != client._execution.binding.session_id):
        raise NotFound("Неизвестная область поиска")
    if not client._use_database:
        raise InputError("Поиск требует явной базы данных")
    return SearchIndex(client._database, base_dir=client.base_dir)


def prepare_semantic(client, project_id, session_id, query, embedding_profile, *,
                     all_sessions, include_history, include_files, search_mode, search_rerank):
    with _search_index(client, project_id, session_id, all_sessions, include_history) as index:
        index.require_semantic_index(project_id, embedding_profile, session_id=None if all_sessions else session_id,
                                     all_sessions=all_sessions, include_files=include_files,
                                     include_history=include_history)
        return index.prepare_semantic(project_id, query, embedding_profile, session_id=session_id,
                                      mode=search_mode, rerank=search_rerank)


def search(client, project_id, session_id, query, *, all_sessions, include_history,
           include_files, limit, semantic=None):
    with _search_index(client, project_id, session_id, all_sessions, include_history) as index:
        return index.search(project_id, query, session_id=session_id, use_active=False, limit=limit,
                            all_sessions=all_sessions, include_history=include_history,
                            include_files=include_files, semantic=semantic)


def stats(client, project_id: UUID, session_id: UUID | None = None, **kwargs) -> dict:
    if client._execution is not None and session_id is None:
        session_id = client._execution.binding.session_id
    check_scope(client, project_id, session_id)
    filters = StatsFilter(project_id, session_id, **kwargs)
    with client.unit_of_work() as work:
        report = work.requests.stats(filters)
    policy = FilePolicy()

    def row(value):
        data = asdict(value)
        if value.key is not None:
            data["key"] = _public_name(value.key, policy)
        return {**data, "requests": value.requests, "cost_unknown": value.cost_unknown}

    return {"total": row(report.total), "group_by": report.group_by,
            "groups": [row(item) for item in report.groups]}


def _stored_answer(client, request_id, project_id, session_id, *, with_fragments=False):
    binding = client._scope(project_id, session_id)
    with client.unit_of_work() as work:
        require_session(work, binding)
        state = work.requests.get(request_id)
        if state is None or state.session_id != binding.session_id or state.status != RequestStatus.COMPLETED:
            raise NotFound("Нет сохранённого ответа")
        answer = work.requests.get_answer(request_id)
        fragments = work.contexts.list_fragments(request_id) if with_fragments else ()
    if answer is None:
        raise NotFound("Нет сохранённого ответа")
    policy = FilePolicy()
    _public_name(answer.profile_name, policy)
    _public_name(answer.model_name, policy)
    return answer, fragments


def export(client, request_id: UUID, project_id: UUID, session_id: UUID) -> str:
    answer, _ = _stored_answer(client, request_id, project_id, session_id)
    if answer.finish_reason not in {None, "stop", "length", "content_filter", "tool_calls", "function_call"}:
        answer = replace(answer, finish_reason="unknown")
    text = render_answer(answer)
    FilePolicy().check_text(text, "экспорт")
    return text


def answer_sources(client, request_id: UUID, project_id: UUID, session_id: UUID) -> dict:
    """По явному действию сопоставляем историю только с текущими разрешёнными версиями."""
    answer, fragments = _stored_answer(client, request_id, project_id, session_id, with_fragments=True)
    wanted = {}
    for fragment in fragments:
        wanted.setdefault((fragment.relative_path, fragment.sha256), []).append(fragment)
    result = {"profile": answer.profile_name, "model": answer.model_name, "sources": []}
    if not wanted:
        return result
    catalog = client._project_files(project_id)
    cursor = ""
    candidates = []
    while wanted and (rows := catalog._current(after_path=cursor)):
        cursor = rows[-1].path
        for item in rows:
            parts = wanted.pop((item.path, item.sha256), None)
            if parts:
                candidates.append((item, parts))
    for item, parts in candidates:
        try:
            catalog._verify(item)
        except NotFound:
            continue
        for start, end in dict.fromkeys((part.start_line, part.end_line) for part in parts):
            result["sources"].append({"file_id": item.file_id, "path": item.path,
                                      "start_line": start, "end_line": end})
    return result


def public_plan(prepared: PreparedPlan, messages=None) -> dict:
    """Проекция уже проверенного плана. Не выдаём тариф, настройки SDK и сырые пути."""
    plan = prepared.plan
    decisions = None
    if plan.search is not None:
        decisions = {"status": plan.search.status, "fts_available": plan.search.fts_available,
                     "decisions": [{**asdict(item), "explanation": item.explanation}
                                   for item in plan.search.decisions if item.reason != "unavailable"]}
    # Ориентир при заполнении резерва и без скидки. Это не граница допуска.
    estimate = calculate_cost(Usage(prompt=plan.estimated_tokens, completion=plan.max_output,
                                    total=plan.estimated_tokens + plan.max_output, cached=0), plan.tariff)
    return {
        "profile": plan.profile, "provider": plan.provider, "model": plan.model,
        "host": plan.base_url, "external": prepared.external,
        "messages": [{"role": m["role"], "content": m["content"]}
                     for m in (messages if messages is not None else plan.messages)],
        "files": [path.as_posix() for path in plan.files], "search": decisions,
        "file_ranges": plan.file_ranges,
        "prompt_name": plan.prompt_name, "context": plan.context, "preset": plan.preset,
        "parameters": _safe_parameters(plan.parameters, FilePolicy()), "stream": plan.stream,
        "estimated_tokens": plan.estimated_tokens, "tokens_by_section": plan.tokens_by_section,
        "context_window": plan.context_window, "usable_context": plan.usable_context,
        "prompt_budget": plan.prompt_budget, "max_output": plan.max_output,
        "remaining_tokens": plan.remaining_tokens, "history_pairs_included": plan.history_pairs_included,
        "history_pairs_skipped": plan.history_pairs_skipped, "summary_pairs": plan.summary_pairs,
        "summary_level": plan.summary_level, "estimated_cost_usd_nano": estimate,
        "upper_tokens": prepared.upper_tokens, "upper_cost_usd_nano": prepared.upper_cost_usd_nano,
    }
