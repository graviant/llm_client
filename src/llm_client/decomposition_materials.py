"""Автономный подбор материалов декомпозиции; запросы не выполняются."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
import re
from pathlib import Path, PurePosixPath
from uuid import UUID
from typing import Callable

from sqlalchemy.exc import SQLAlchemyError
from yaml import YAMLError

from .catalog import parse_id
from .code_index import CodeIndex, IndexEntry, _module
from .context.builder import RequiredBudgetExceeded, build_messages
from .decomposition import DecompositionPlan, PlanError, _MAX_BYTES, _json, _row, _rows, _text, _identifier
from .file_policy import FilePolicy
from .project_loader import render_materials, split_source
from .prompt_catalog import PromptCatalog
from .providers.registry import generation_parameters
from .retrieval import SearchRequest, current_source, prepare_retrieval
from .search_index import SearchHit, SearchIndex, SearchUnavailable
from .settings.profiles import IndexKeyPolicy, ModelProfile, ProfileConfigurationError, ROOT, load_profile, config_dir
from .storage.entities import SearchPlan

_MAX_ITEMS = 128


@dataclass(frozen=True, slots=True)
class MaterialIssue:
    """Номер якоря в списке, без раскрытия отсутствующего имени или пути."""
    position: int
    required: bool
    reason: str


@dataclass(frozen=True, slots=True)
class MaterialFile:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class MaterialScope:
    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class MaterialMessage:
    role: str
    content: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class StepMaterials:
    step_id: str
    status: str
    prompt_budget: int
    required_tokens: int | None = None
    estimated_tokens: int | None = None
    required_files: tuple[MaterialFile, ...] = ()
    issues: tuple[MaterialIssue, ...] = ()
    search: SearchPlan | None = None
    messages: tuple[MaterialMessage, ...] = field(default=(), repr=False)
    tokens_by_section: tuple[tuple[str, int], ...] = ()
    optional_scope: tuple[MaterialScope, ...] = ()
    # Номер исходной декларации (с единицы), а не номер проверки.
    # MaterialPlanner заполняет его из проверенного снимка плана.
    plan_position: int | None = None

    @property
    def deficit(self) -> int | None:
        return None if self.required_tokens is None else max(0, self.required_tokens - self.prompt_budget)


@dataclass(frozen=True, slots=True)
class DecompositionMaterials:
    """Результат только предпросмотра; не статус исполнения и не запрос к API."""
    project_id: UUID
    session_id: UUID
    profile: str
    context: str
    prompt: str
    prompt_budget: int
    max_output: int
    steps: tuple[StepMaterials, ...]

    @property
    def ready(self) -> bool:
        return all(step.status == "ready" for step in self.steps)


@dataclass(frozen=True, slots=True)
class _Anchor:
    kind: str
    value: str | UUID = field(repr=False)


@dataclass(frozen=True, slots=True)
class _StepSpec:
    required: tuple[_Anchor, ...]
    optional: tuple[_Anchor, ...]
    include_related: bool


@dataclass(frozen=True)
class _Proof:
    request: SearchRequest
    selected: tuple[SearchHit, ...] = field(repr=False)
    detailed: tuple[SearchHit, ...] = field(repr=False)
    scope_signature: str | None = field(repr=False)


@dataclass(frozen=True, repr=False)
class _ExecutionMaterials:
    """Закрытый интерфейс исполнения: снимок и повторная проверка, не публичный preview."""
    profile: ModelProfile
    parameters: dict
    names: str | tuple[str, ...]
    indexed_paths: tuple[str, ...]
    verify: Callable
    prepare_step: Callable


def _error(code, message):
    raise PlanError(code, message) from None


def _same_typed(left, right):
    """Равенство снимков настроек с сохранением типов вложенных значений."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        # Обычное равенство словарей считает True, 1 и 1.0 одним ключом
        # и равными значениями. Порядок полей настройки роли не играет.
        keys = {(type(key), key) for key in left}
        if keys != {(type(key), key) for key in right}:
            return False
        return all(_same_typed(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same_typed(a, b) for a, b in zip(left, right))
    return left == right


def _validated(plan):
    if type(plan) is not DecompositionPlan:
        _error("material_structure", "Требуется проверенный DecompositionPlan.")
    # Повторно проверяем контракт на границе нового этапа; не доверяем
    # произвольно восстановленному объекту или порядку, переданному извне.
    try:
        checked = DecompositionPlan.from_mapping(
            {"requirements": [asdict(r) for r in plan.requirements]},
            {"subtasks": [asdict(s) for s in plan.subtasks]})
        if checked == plan:
            return checked
    except (TypeError, AttributeError, ValueError):
        pass
    _error("material_structure", "Снимок декомпозиции не прошёл повторную проверку.")


def _anchors(rows, *, required):
    values = []
    for row in _rows(rows, _MAX_ITEMS, empty=not required):
        if type(row) is not dict or len(row) != 1:
            _error("material_structure", "Якорь должен содержать одно поле.")
        kind, value = next(iter(row.items()))
        allowed = {"path", "symbol", "chunk_id"} if required else {"path", "symbol"}
        if kind not in allowed:
            _error("material_structure", "Неизвестный тип якоря.")
        value = _text(value, "якорь материалов", limit=1024, exact=True)
        if kind == "path":
            path = PurePosixPath(value)
            if (path.is_absolute() or value != path.as_posix() or value == "."
                    or ".." in path.parts or "\\" in value or ":" in value
                    or any(c in value for c in "\r\n\t")):
                _error("material_structure", "Нужен точный относительный путь из индекса.")
        elif kind == "symbol":
            if not all(part.isidentifier() for part in value.split(".")):
                _error("material_structure", "Нужно точное имя символа с необязательным модулем.")
        else:
            try:
                value = UUID(value)
            except ValueError:
                _error("material_structure", "Некорректный UUID обязательного фрагмента.")
        values.append(_Anchor(kind, value))
    if len(set(values)) != len(values):
        _error("material_structure", "Якорь повторяется в одном списке.")
    return tuple(values)


def _spec(plan, value):
    _row(value, {"steps"})
    out = {}
    for row in _rows(value["steps"], _MAX_ITEMS):
        _row(row, {"id", "required"}, ("optional", "include_related"))
        uid = _identifier(row["id"])
        related = row.get("include_related", True)
        required = _anchors(row["required"], required=True)
        optional = _anchors(row.get("optional", ()), required=False)
        if uid in out or type(related) is not bool or set(required) & set(optional):
            _error("material_structure", "Повтор шага, противоречивые якоря или неверный флаг связей.")
        out[uid] = _StepSpec(required, optional, related)
    if set(out) != set(plan.order):
        _error("material_structure", "Нужна запись материалов для каждой и только каждой подзадачи.")
    return out


def _check_data(plan, specs, policy):
    for row in (*plan.requirements, *plan.subtasks):
        policy.check_text(row.id, "идентификатор плана")
        policy.check_text(row.text if hasattr(row, "text") else row.task, "описание плана")
        for condition in row.conditions:
            policy.check_text(condition.subject, "предмет условия")
            if type(condition.value) is str:
                policy.check_text(condition.value, "значение условия")
    for spec in specs.values():
        for anchor in (*spec.required, *spec.optional):
            if anchor.kind != "chunk_id":
                policy.check_text(anchor.value, "якорь материалов")


def _resolve(anchor, entries):
    if anchor.kind == "path":
        matches = [anchor.value] if anchor.value in entries else []
    else:
        matches = [path for path, entry in entries.items()
                   if any(anchor.value in (symbol.name, f"{_module(path)}.{symbol.name}")
                          for symbol in entry.symbols)]
        # Два разных определения в одном файле также нельзя выдавать за
        # однозначно найденный символ; пользователь может выбрать путь.
        count = sum(sum(anchor.value in (s.name, f"{_module(path)}.{s.name}")
                        for s in entries[path].symbols) for path in matches)
        if count > 1:
            return None, "ambiguous"
    return (matches[0], None) if len(matches) == 1 else (None, "unavailable")


def _neighbors(entries, anchors):
    # Один переход по подтверждённым импортам в обе стороны; динамические
    # связи и неоднозначные цели не расширяют область автоматически.
    result = set()
    for path, entry in entries.items():
        for dependency in entry.dependencies:
            target = dependency.target_path
            if target not in entries or dependency.uncertain:
                continue
            if path in anchors:
                result.add(target)
            if target in anchors:
                result.add(path)
    return result - anchors


def _search_hint(paths, text):
    # Полная задача остаётся в сообщении; ограничиваем только подсказку
    # для FTS5, включая число разных слов, а не обязательный набор.
    parts, words, size = [], set(), 0
    for part in (*sorted(paths), *re.findall(r"\w+(?:\.\w+)*", text)):
        terms = set(re.findall(r"\w+", part.casefold()))
        if size + len(part) + 1 > 4096 or len(words | terms) > 128:
            continue
        parts.append(part)
        words.update(terms)
        size += len(part) + 1
    return " ".join(parts) or "материалы"


def _task(step, plan, *, executing=False):
    requirements = {r.id: r for r in plan.requirements}
    rows = [f"Подзадача {step.id}: {step.task}", "Исходные требования к подзадаче:"]
    for uid in step.requirements:
        req = requirements[uid]
        rows.append(f"{req.id}: {req.text}")
        if req.conditions:
            rows.append("Условия требования: " + json.dumps([asdict(c) for c in req.conditions], ensure_ascii=False))
    if step.conditions:
        rows.append("Условия подзадачи: " + json.dumps([asdict(c) for c in step.conditions], ensure_ascii=False))
    if step.depends_on:
        label = "Зависимости по плану (результаты отдельно): " if executing else "Зависимости по плану (результатов пока нет): "
        rows.append(label + ", ".join(step.depends_on))
    return "\n".join(rows)


def _document(path, names):
    # Читаем только явно переданный пользователем документ, без сохранения
    # пути или содержимого в сообщении об ошибке.
    try:
        original = Path(path)
        policy = FilePolicy(names)
        resolved = policy.require(original)
        if not resolved.is_file():
            raise ValueError
        with resolved.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES or FilePolicy(names).require(original) != resolved:
            raise ValueError
        text = raw.decode("utf-8-sig")
        FilePolicy(names).check_text(text, "документ декомпозиции")
        return text, (resolved, sha256(raw).digest())
    except (ValueError, OSError, UnicodeError, TypeError):
        _error("material_document", "Документ плана или материалов недоступен либо превышает предел.")


class MaterialPlanner:
    """Подбор на существующем индексе; не создаёт запросы, сессии и снимки БД."""

    def __init__(self, database: str | Path, *, base_dir: str | Path = ROOT):
        self.database = Path(database).resolve()
        self.base_dir = Path(base_dir).resolve()

    def prepare_files(self, requirements, plan, materials, **options) -> DecompositionMaterials:
        # Файловый интерфейс проверяет оба документа плана и независимые
        # якоря по всей действующей политике, а затем сверяет их хеши.
        key_policy = IndexKeyPolicy(self.base_dir)
        try:
            try:
                names, stamp = key_policy.snapshot()
            except ProfileConfigurationError as exc:
                _error("material_profile", exc.safe_reason)
            paths = (requirements, plan, materials)
            docs = [_document(path, names) for path in paths]
            checked = DecompositionPlan.from_json(docs[0][0], docs[1][0])
            def verify_documents():
                if any(_document(path, names)[1] != saved[1] for path, saved in zip(paths, docs)):
                    _error("material_changed", "Документы декомпозиции изменились. Повторите предпросмотр.")
                key_policy.ensure_current(names, stamp)

            return self._prepare(checked, _json(docs[2][0]), verify_documents=verify_documents, **options)
        except PlanError:
            raise
        except (ValueError, OSError, UnicodeError, SQLAlchemyError):
            _error("material_changed", "Не удалось подтвердить документы или политику материалов.")

    def prepare(self, plan: DecompositionPlan, materials, *, project_id: UUID | str,
                session_id: UUID | str, model: str | None = None, context: str = "default",
                preset: str | None = None, prompt: str | None = None,
                search_limit: int = 20) -> DecompositionMaterials:
        """Независимые обязательные якоря и ограниченный отбор для каждого шага."""
        return self._prepare(plan, materials, project_id=project_id, session_id=session_id,
                             model=model, context=context, preset=preset, prompt=prompt,
                             search_limit=search_limit)

    def _prepare(self, plan, materials, *, project_id, session_id, model=None, context="default",
                  preset=None, prompt=None, search_limit=20, verify_documents=None,
                  _execution_capture=None, _task_suffixes=None):
        checked = _validated(plan)
        specs = _spec(checked, materials)
        if type(search_limit) is not int or not 1 <= search_limit <= 1000:
            _error("material_structure", "Лимит необязательного поиска должен быть от 1 до 1000.")
        try:
            pid = parse_id(project_id, "project_id")
            sid = parse_id(session_id, "session_id")
            def read_profile():
                return load_profile(model, config_dir(self.base_dir) / "models.yaml",
                                    env_file=self.base_dir / ".env", context=context, preset=preset)

            try:
                profile = read_profile()
            except ProfileConfigurationError as exc:
                _error("material_profile", exc.safe_reason)
            key_policy = IndexKeyPolicy(self.base_dir, profile.api_key_env)
            names, stamp = key_policy.snapshot()
            policy = FilePolicy(names)
            _check_data(checked, specs, policy)
            policy.check_text(profile.name, "имя профиля")
            policy.check_text(profile.context, "режим контекста")
            prompt_name, instruction = PromptCatalog(self.base_dir, policy).load(prompt)
            parameters = generation_parameters(profile, False, {})
            # Храним отдельный снимок, а не изменяемые словари профиля
            # и результата адаптера. Значения не попадают в диагностику.
            profile_snapshot = asdict(profile)
            parameters_snapshot = deepcopy(parameters)
            max_output = parameters["max_tokens"]
            budget = profile.usable_context - max_output

            with CodeIndex(self.database, base_dir=self.base_dir, _key_policy=key_policy) as code, \
                    SearchIndex(self.database, base_dir=self.base_dir, api_key_env=names) as search:
                with search.factory() as db:
                    _, _, root = search._scope(db, pid, sid, names)
                original = code.entries(pid)
                entries = {entry.path: entry for entry in original}
                previews, proofs = [], {}
                plan_positions = {step.id: i for i, step in enumerate(checked.subtasks, 1)}
                for step in checked.ordered_subtasks():
                    preview, proof = self._prepare_step(
                        step, checked, specs[step.id], entries, root, search, pid, sid,
                        names, profile, instruction, budget, search_limit,
                        **({"task_suffix": _task_suffixes[step.id]} if _task_suffixes is not None else {}))
                    previews.append(replace(preview, plan_position=plan_positions[step.id]))
                    if proof is not None:
                        proofs[step.id] = proof

                def verify_indices(code, search, extra=()):
                    # До выдачи и перед отправкой проверяем полный снимок, в
                    # том числе области других шагов, от которых зависит сборка.
                    for _ in range(2):
                        if verify_documents is not None:
                            verify_documents()
                        with search.factory() as db:
                            _, _, latest_root = search._scope(db, pid, sid, names)
                        if latest_root != root or code.entries(pid) != original:
                            _error("material_changed", "Проект или индекс изменился. Уточните и повторите предпросмотр.")
                        for proof in (*proofs.values(), *extra):
                            state = proof.request.validate(proof.selected, proof.detailed,
                                                           scope_signature=proof.scope_signature)
                            if not state.selected_ok or state.invalid:
                                _error("material_changed", "Материалы изменились или недоступны. Повторите предпросмотр.")
                    if code.entries(pid) != original:
                        _error("material_changed", "Индекс изменился. Повторите предпросмотр.")
                    try:
                        latest_profile = read_profile()
                        latest_parameters = generation_parameters(latest_profile, False, {})
                        same = (_same_typed(profile_snapshot, asdict(latest_profile))
                                and _same_typed(parameters_snapshot, latest_parameters))
                    except (TypeError, ValueError, OSError, UnicodeError, YAMLError):
                        same = False
                    if not same:
                        _error("material_changed", "Профиль или параметры изменились. Повторите предпросмотр.")

                verify_indices(code, search)

            def verify_settings(messages=()):
                latest_name, latest_instruction = PromptCatalog(self.base_dir, FilePolicy(names)).load(prompt)
                if (latest_name, latest_instruction) != (prompt_name, instruction):
                    _error("material_changed", "Инструкция изменилась. Повторите предпросмотр.")
                key_policy.ensure_current(names, stamp)
                for message in messages:
                    FilePolicy(names).check_text(message.content, "контекст подзадачи")

            verify_settings(tuple(m for preview in previews for m in preview.messages))
            if _execution_capture is not None and all(p.status == "ready" for p in previews):
                def recheck(proof=None, messages=()):
                    try:
                        with (CodeIndex(self.database, base_dir=self.base_dir, _key_policy=key_policy) as code,
                                SearchIndex(self.database, base_dir=self.base_dir, api_key_env=names) as search):
                            extra = (proof,) if proof is not None and proof not in proofs.values() else ()
                            verify_indices(code, search, extra)
                        verify_settings(messages)
                    except (ValueError, OSError, UnicodeError, SQLAlchemyError):
                        _error("material_changed", "Снимок материалов изменился или недоступен. Повторите подготовку.")

                def prepare_execution_step(uid, suffix):
                    # Зависимые результаты входят в обязательную задачу до
                    # расчёта бюджета, а необязательное заново отбирается.
                    step = next(s for s in checked.subtasks if s.id == uid)
                    recheck()
                    if suffix == _task_suffixes[uid]:
                        initial = next(item for item in previews if item.step_id == uid)
                        return initial, proofs[uid]
                    try:
                        with SearchIndex(self.database, base_dir=self.base_dir, api_key_env=names) as search:
                            preview, proof = self._prepare_step(
                                step, checked, specs[uid], entries, root, search, pid, sid,
                                names, profile, instruction, budget, search_limit, task_suffix=suffix)
                        if proof is not None and proof.scope_signature != proofs[uid].scope_signature:
                            _error("material_changed", "Область поиска изменилась. Повторите подготовку.")
                        recheck(proof, preview.messages)
                        return replace(preview, plan_position=plan_positions[uid]), proof
                    except (ValueError, OSError, UnicodeError, SQLAlchemyError):
                        _error("material_changed", "Не удалось подтвердить материалы подзадачи.")

                # Профиль для провайдера отделён от снимков B02 и внутренних
                # функций проверки: вложенные словари не передаются по ссылке.
                _execution_capture(_ExecutionMaterials(deepcopy(profile), deepcopy(parameters_snapshot),
                                                       names, tuple(sorted(entries)), recheck, prepare_execution_step))
            return DecompositionMaterials(pid, sid, profile.name, profile.context, prompt_name,
                                          budget, max_output, tuple(previews))
        except PlanError:
            raise
        except ProfileConfigurationError:
            # Первоначальный профиль уже проверен; новая ошибка разбора
            # означает изменение конфигурации в ходе подготовки (B02).
            _error("material_changed", "Конфигурация профиля изменилась. Повторите предпросмотр.")
        except SearchUnavailable:
            _error("material_index", "Поисковый индекс недоступен. Обновите индекс проекта.")
        except (ValueError, OSError, UnicodeError, SQLAlchemyError):
            _error("material_context", "Не удалось подтвердить проект, диалог, профиль, индекс или доступ к материалам.")

    def _prepare_step(self, step, plan, spec, entries: dict[str, IndexEntry], root, search, pid, sid,
                      names, profile, instruction, budget, limit, *, task_suffix=None):
        manual_paths, optional_paths = set(), set()
        pins = tuple(anchor.value for anchor in spec.required if anchor.kind == "chunk_id")
        # Закрепление проверяется отдельно от лимита автоматических кандидатов;
        # исторические фрагменты даже при известном UUID здесь не допускаются.
        known_pins = {}
        if pins:
            result = search.search(pid, "материалы", session_id=sid, use_active=False,
                                   include_history=False, limit=1, pinned=pins,
                                   _require_pins=False, _allowed_paths=frozenset())
            known_pins = {hit.id: hit for hit in result.hits if hit.id in pins and
                          hit.project_id == pid and hit.is_current and not hit.historical and
                          hit.path in entries and hit.source_sha256 == entries[hit.path].sha256}
        issues = []
        for required, anchors, chosen in ((True, spec.required, manual_paths),
                                          (False, spec.optional, optional_paths)):
            for position, anchor in enumerate(anchors, 1):
                if anchor.kind == "chunk_id":
                    if anchor.value not in known_pins:
                        issues.append(MaterialIssue(position, True, "unavailable"))
                    continue
                path, reason = _resolve(anchor, entries)
                if reason:
                    issues.append(MaterialIssue(position, required, reason))
                else:
                    chosen.add(path)
        issues = tuple(issues)
        if any(issue.required for issue in issues):
            return StepMaterials(step.id, "missing", budget, issues=issues), None

        # Целый файл по точному пути или однозначному имени символа является
        # обязательным: не отрезаем тело и импорты при недостатке места.
        manual = {}
        files = []
        chunks = []
        for path in sorted(manual_paths):
            source = current_source(root / path, names)
            entry = entries[path]
            if source.sha256 != entry.sha256 or source.encoding != entry.encoding:
                _error("material_changed", "Обязательный источник изменился. Повторите индексацию.")
            manual[source.path] = source
            files.append(MaterialFile(path, source.sha256))
            chunks.extend(split_source(source, path, log=lambda _: None))
        rendered = render_materials(chunks) if chunks else ""
        task = _task(step, plan, executing=task_suffix is not None)
        if task_suffix is not None:
            task += "\n\n" + task_suffix
        FilePolicy(names).check_text(task, "задача подзадачи")
        FilePolicy(names).check_text(rendered, "обязательные материалы")

        anchor_paths = manual_paths | {hit.path for hit in known_pins.values()}
        related_paths = _neighbors(entries, anchor_paths) if spec.include_related else set()
        explicit_optional = optional_paths.copy()
        optional_paths |= related_paths
        optional_paths -= manual_paths
        scope = tuple(MaterialScope(path, "explicit" if path in explicit_optional else "related")
                      for path in sorted(optional_paths))

        # Имена подтверждённых связанных файлов добавляются к поисковому
        # запросу: это поиск по текущему коду даже без FTS5, а не угадывание
        # обязательности по одному совпадению свободного текста.
        # Ограничиваем подсказку поиска; полный текст задачи не сокращается.
        query = _search_hint(optional_paths, step.task)
        request = SearchRequest(self.database, self.base_dir, pid, sid, query,
                                include_history=False, include_files=True, all_sessions=False,
                                limit=limit, pinned=pins, api_key_env=names,
                                allowed_paths=frozenset(optional_paths))

        def build(candidates):
            return build_messages(instruction=instruction, history=[], materials=rendered,
                                  task=task, budget=budget, safety=profile.tokenizer_safety,
                                  merge_user_messages=profile.capabilities.merge_user_messages,
                                  search_materials=candidates)

        # Не запускаем даже поиск необязательного, если обязательное ядро
        # без закреплений заведомо не помещается.
        if not pins:
            try:
                mandatory = build(())
            except RequiredBudgetExceeded as exc:
                return StepMaterials(step.id, "budget", budget, exc.required, issues=issues), None

        retrieval = prepare_retrieval(request, root, manual, snapshot=False, safety=profile.tokenizer_safety)
        if retrieval.plan.status != "ready":
            _error("material_index", "Поисковый индекс недоступен. Обновите индекс проекта.")
        for uid in pins:
            hit = retrieval.hits.get(uid)
            initial = known_pins[uid]
            if hit is None or (hit.path, hit.source_sha256, hit.text_sha256, hit.file_version_id) != (
                    initial.path, initial.source_sha256, initial.text_sha256, initial.file_version_id):
                _error("material_changed", "Обязательный фрагмент изменился или недоступен.")
        detailed = tuple(retrieval.hits[d.chunk_id] for d in retrieval.decisions
                         if d.source_kind is not None)
        if pins:
            try:
                mandatory = build(tuple(item for item in retrieval.materials if item.pinned))
            except RequiredBudgetExceeded as exc:
                proof = _Proof(request, tuple(retrieval.hits[uid] for uid in pins), detailed,
                               retrieval.scope_signature)
                return StepMaterials(step.id, "budget", budget, exc.required, issues=issues), proof
        prepared = build(retrieval.materials)
        plan_search, _ = retrieval.finish(prepared.search_ids, prepared.search_reasons)
        proof = _Proof(request, tuple(retrieval.hits[uid] for uid in
                      dict.fromkeys((*prepared.search_ids, *pins))), detailed, retrieval.scope_signature)
        for msg in prepared.messages:
            FilePolicy(names).check_text(msg["content"], "контекст подзадачи")
        return StepMaterials(
            step.id, "ready", budget, sum(mandatory.tokens.values()), sum(prepared.tokens.values()),
            tuple(files), issues, plan_search,
            tuple(MaterialMessage(msg["role"], msg["content"]) for msg in prepared.messages),
            tuple(prepared.tokens.items()), scope), proof

