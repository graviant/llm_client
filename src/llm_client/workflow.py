"""Последовательное исполнение YAML-сценариев с проверяемым состоянием SQLite."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from openai import APIStatusError

from .application import ContextPlan, LLMClient, TaskRequest
from .catalog import InputError, parse_id
from .context.builder import RequiredBudgetExceeded
from .file_policy import ContextChanged, FileBlocked, FilePolicy
from .project_loader import read_source
from .pricing import plan_upper_bound as _upper
from .prompt_catalog import PromptCatalog
from .providers.registry import create_provider
from .providers.retry import RateLimitExceeded, limit_retries
from .settings.profiles import ROOT
from .storage import models as m
from .storage.database import create_session_factory, create_sqlite_engine, is_coordinated
from .storage.entities import RequestStatus
from .workflow_spec import WorkflowSpec
from .workflow_reporting import StepOutcome, WorkflowResult, workflow_result
from .workflow_routing import check_route, check_routes, normalize_routes, require_allowed, resolve_routes, route_policy
from .usage import account_usage, usage_from_record
from .providers.base import Usage


@dataclass(frozen=True)
class WorkflowLimits:
    max_requests: int | None = 128
    max_tokens: int | None = None
    max_seconds: int | None = 3600
    max_cost_usd_nano: int | None = None

    def __post_init__(self):
        if any(value is not None and (type(value) is not int or not 0 <= value < 2**63)
               for value in asdict(self).values()):
            raise InputError("Лимиты должны быть целыми неотрицательными числами.")


@dataclass(frozen=True)
class StepPreview:
    name: str
    prompt: str
    pending_inputs: tuple[str, ...]
    estimated_known_tokens: int
    upper_tokens: int
    upper_cost_usd_nano: int | None
    profile: str = ""
    provider: str = ""
    model: str = ""
    endpoint: str = ""
    context: str = "default"
    preset: str | None = None
    fingerprint: str = ""
    external: bool = False
    blocked: bool = False
    source: str = ""
    overridden: bool = False
    tokenizer: str = ""
    tokenizer_version: str = ""
    tokenizer_safety: float | None = None
    context_window: int | None = None
    usable_context: int | None = None
    max_output: int | None = None
    requested_preset: str | None = None
    files: tuple[str, ...] = ()
    data_types: tuple[str, ...] = ()
    conditional: bool = False


class WorkflowStop(RuntimeError):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


def _tariff(plan):
    if plan.tariff is None:
        return None
    return sha256(json.dumps(asdict(plan.tariff), sort_keys=True).encode()).hexdigest()


def _read_cli_input(path: Path):
    """Текст и отпечаток получаем из одних байтов, без повторного открытия."""
    checked = FilePolicy().require(path)
    raw = checked.read_bytes()
    if FilePolicy().require(path) != checked:
        raise InputError("Источник изменился при чтении.")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return text, (str(checked), sha256(raw).hexdigest())


def _check_cli_inputs(sources, policy):
    # Эти файлы могут быть вне корня проекта. Их пути не входят в сообщения.
    for name, digest in sources:
        path = Path(name)
        if not path.is_absolute() or policy.require(path) != path:
            raise InputError("Источник недоступен.")
        if sha256(path.read_bytes()).hexdigest() != digest or FilePolicy().require(path) != path:
            raise InputError("Исходные данные изменились. Повторите предпросмотр.")


def _route(definition, name):
    # В старом формате получатель уже закреплён, даже при неявном model.
    if "route_version" not in definition and "routes" not in definition:
        return {**definition, "model": definition["model_name"]}
    return definition["routes"][name]


def _task(original, step, inputs):
    # Результаты других ролей остаются данными в user, не system.
    return json.dumps({"original_task": original, "step_task": step.task, "inputs": inputs},
                      ensure_ascii=False, sort_keys=True)


class WorkflowRunner:
    def __init__(self, database, *, base_dir=ROOT, provider_factory=create_provider,
                 clock=time.time, log=None):
        self.database = Path(database).resolve()
        if not self.database.is_file():
            raise InputError("База не найдена. Сначала выполните миграции Alembic.")
        self.engine = create_sqlite_engine(self.database)
        try:
            if not sa.inspect(self.engine).has_table("workflow_runs"):
                raise InputError("Для цепочек нужна миграция Alembic 0004.")
            with self.engine.begin() as connection:
                self.coordinated = is_coordinated(connection)
        except BaseException:
            self.engine.dispose()
            raise
        self.factory = create_session_factory(self.engine)
        self.write_engine = create_sqlite_engine(self.database, immediate=True)
        self.write_factory = create_session_factory(self.write_engine)
        self.base_dir = Path(base_dir).resolve()
        # Диагностика одиночного запроса содержит пути и появляется до
        # проверки всей цепочки. Не транслируем её подписчику WorkflowRunner.
        self.client = LLMClient(self.base_dir, database=self.database, provider_factory=provider_factory)
        self._log = log
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.client.close()
        self.write_engine.dispose()
        self.engine.dispose()

    @contextmanager
    def _write(self):
        # Первое соединение отдельного писателя может открыться после миграции.
        with self.write_factory.begin() as db:
            if is_coordinated(db) != self.coordinated:
                raise InputError("Схема базы изменилась. Откройте исполнитель заново.")
            yield db

    @staticmethod
    def _project(db, pid):
        project = db.get(m.Project, pid)
        if project is None:
            raise InputError("Проект не найден.")
        root = Path(project.root_path)
        if not root.is_absolute():
            raise InputError("Корень проекта должен быть абсолютным путём.")
        return FilePolicy().require(root, directory=True)

    @staticmethod
    def _run(db, rid):
        run = db.get(m.WorkflowRun, rid)
        if run is None:
            raise InputError("Цепочка не найдена.")
        session = db.get(m.ChatSession, run.session_id)
        if session is None or session.project_id != run.project_id:
            raise InputError("Нарушена принадлежность диалога цепочки.")
        return run

    @staticmethod
    def _steps(db, rid):
        return db.scalars(sa.select(m.WorkflowStep).where(m.WorkflowStep.run_id == rid)
                          .order_by(m.WorkflowStep.position)).all()

    @staticmethod
    def _attempts(db, rid):
        return db.scalars(sa.select(m.WorkflowAttempt).join(m.WorkflowStep)
                          .where(m.WorkflowStep.run_id == rid)).all()

    @staticmethod
    def _answer(db, run, rid):
        req = db.get(m.LLMRequest, rid)
        if req is None or req.session_id != run.session_id or req.status != "COMPLETED":
            return None
        return db.scalar(sa.select(m.Message.content).where(m.Message.request_id == rid,
                         m.Message.session_id == run.session_id, m.Message.role == "assistant"))

    def _files(self, root, files, policy=None):
        out = {}
        for file in files:
            path = Path(file)
            original = path if path.is_absolute() else root / path
            access = policy or FilePolicy()
            checked = access.require(original)
            if not checked.is_relative_to(root):
                raise InputError("Материалы цепочки должны находиться в проекте.")
            source = read_source(checked, policy=access)
            if FilePolicy().require(original) != source.path or not source.path.is_relative_to(root):
                raise InputError("Материалы изменились при чтении.")
            out[checked.relative_to(root).as_posix()] = source.sha256
        for path in out:
            if FilePolicy().require(root / path) != root / path:
                raise InputError("Материалы изменились при чтении.")
        return list(out.items())

    @staticmethod
    def _req(definition, step, root, pid, sid, inputs, *, dry_run=False, rid=None):
        files = [root / path for path, _ in definition["files"]]
        route = _route(definition, step.name)
        return TaskRequest(task=_task(definition["task"], step, inputs),
                           project_id=pid, session_id=sid, new_session=sid is None,
                           request_id=rid, model=route["profile"], context=route["context"],
                           preset=route["preset"], prompt=step.prompt,
                           files=files, no_files=not files, dry_run=dry_run, include_history=False, workflow_step=True)

    def _prepare(self, spec, project_id, task, files, model, context, preset, limits, *,
                 role_profiles=None, step_profiles=None, allow_external_profiles=(), routes=None, cli_inputs=()):
        spec = WorkflowSpec.from_mapping(spec.as_mapping())
        files = tuple(files)
        if not isinstance(task, str) or not task.strip():
            raise InputError("Исходная задача пуста.")
        FilePolicy().check_text(task, "исходная задача")
        pid = parse_id(project_id, "project_id")
        with self.factory() as db:
            root = self._project(db, pid)
        if not isinstance(limits, WorkflowLimits):
            raise InputError("Требуется WorkflowLimits.")
        requested = normalize_routes(spec, role_profiles, step_profiles, allow_external_profiles)
        if routes is None:
            routes = resolve_routes(self.base_dir, spec, model, context, preset, requested)
        policy = route_policy(self.base_dir, routes)
        try:
            checked = self._files(root, files, policy)
        except (OSError, ValueError):
            raise InputError("Материалы цепочки недоступны.") from None
        definition = {"spec": _jsonable(spec.as_mapping()), "task": task.strip(), "files": checked,
                      "route_version": 1, "requested_routes": requested, "routes": routes,
                      "profile": model, "context": context, "preset": preset, "limits": asdict(limits),
                      "requested_model": model, "requested_preset": preset,
                      "requested_files": [str(f) for f in files], "prompt_hashes": {}}
        if cli_inputs:
            definition["cli_inputs"] = _jsonable(cli_inputs)
        previews = []
        names = tuple(path for path, _ in checked)
        if any(not path.isprintable() for path in names):
            raise InputError("Недопустимое имя материала цепочки.")
        for step in spec.steps:
            # Будущие результаты не подменяем вымышленным текстом.
            try:
                plan = self.client.run(self._req(definition, step, root, pid, None, {}, dry_run=True))
            except (FileBlocked, ContextChanged, OSError):
                raise InputError("Материалы или инструкция цепочки недоступны.") from None
            route = routes[step.name]
            check_route(self.base_dir, route, plan)
            if not previews:
                definition.update(profile=plan.profile, model_name=plan.model, endpoint=route["endpoint"],
                                  preset=plan.preset)
            if tuple(plan.source_hashes) != tuple(d for _, d in definition["files"]):
                raise InputError("Модель или материалы изменились во время предпросмотра.")
            old_hash = definition["prompt_hashes"].setdefault(step.prompt, plan.instruction_sha256)
            if old_hash != plan.instruction_sha256:
                raise InputError("Инструкция изменилась во время предпросмотра.")
            tokens, cost = _upper(plan)
            if self.coordinated:
                definition.setdefault("bounds", {})[step.name] = [tokens, cost]
                definition.setdefault("tariffs", {})[step.name] = _tariff(plan)
            kinds = ("task", "instruction") + (("files",) if names else ()) + (("inputs",) if step.inputs else ())
            previews.append(StepPreview(step.name, plan.prompt_name, step.inputs, plan.estimated_tokens, tokens, cost,
                                        files=names, data_types=kinds, **route))
        if self._log is not None:
            self._log(f"[workflow] Проверка плана, шагов: {len(previews)}")
        self._validate_prepared(definition, root, preview=True)
        return pid, _jsonable(definition), tuple(previews)

    def preview(self, spec, project_id, task, *, files=(), model=None, context="default",
                preset=None, limits=WorkflowLimits(), role_profiles=None, step_profiles=None,
                allow_external_profiles=(), _cli_inputs=()):
        return self._prepare(spec, project_id, task, files, model, context, preset, limits,
                             role_profiles=role_profiles, step_profiles=step_profiles,
                             allow_external_profiles=allow_external_profiles, cli_inputs=_cli_inputs)[2]

    def start(self, spec, project_id, task, *, files=(), model=None, context="default",
              preset=None, limits=WorkflowLimits(), run_id=None, role_profiles=None,
              step_profiles=None, allow_external_profiles=(), on_preview=None, _cli_inputs=()):
        rid = parse_id(run_id, "run_id") if run_id is not None else uuid4()
        pid = parse_id(project_id, "project_id")
        spec = WorkflowSpec.from_mapping(spec.as_mapping())
        files = tuple(files)
        if not isinstance(task, str) or not isinstance(limits, WorkflowLimits):
            raise InputError("Некорректная задача или лимиты.")
        requested = normalize_routes(spec, role_profiles, step_profiles, allow_external_profiles)
        # Повтор UUID не перечитывает удалённые исходники и не отправляет запрос.
        with self.factory() as db:
            old = db.get(m.WorkflowRun, rid)
            if old is not None:
                if self.coordinated:
                    from .workflow_coord import require_standalone
                    require_standalone(db, rid)
                if old.project_id != pid or old.definition["spec"] != _jsonable(spec.as_mapping()) or (
                    old.definition["task"] != task.strip() or old.definition["requested_files"] != [str(f) for f in files]
                    or old.definition["requested_model"] != model or old.definition["context"] != context
                    or old.definition["requested_preset"] != preset or old.definition["limits"] != asdict(limits)
                    or old.definition.get("requested_routes", normalize_routes(spec)) != requested
                ):
                    raise InputError("UUID уже принадлежит другой цепочке.")
                return self.status(rid)
        started = self.clock()
        pid, definition, previews = self._prepare(spec, pid, task, files, model, context, preset, limits,
                                                  cli_inputs=_cli_inputs, **requested)
        if on_preview is not None:
            on_preview(previews)
        return self._start_prepared(rid, pid, definition, started_clock=started)

    @staticmethod
    def _register(db, rid, pid, definition, started_clock):
        spec = WorkflowSpec.from_mapping(definition["spec"])
        session = m.ChatSession(project_id=pid, title=f"Workflow: {spec.name}")
        db.add(session)
        db.flush()
        db.add(m.WorkflowRun(id=rid, project_id=pid, session_id=session.id, definition=definition,
                             status="READY", cancel_requested=False, started_clock=started_clock))
        db.flush()
        for pos, step in enumerate(spec.steps):
            db.add(m.WorkflowStep(run_id=rid, position=pos, name=step.name, status="READY", inputs=[]))
        db.flush()

    def _start_prepared(self, rid, pid, definition, *, started_clock=None):
        if self.coordinated:
            from .workflow_coord import start_sync
            return start_sync(self, rid, pid, definition, started_clock)
        try:
            with self._write() as db:
                self._validate_prepared(definition, self._project(db, pid))
                self._register(db, rid, pid, definition, self.clock() if started_clock is None else started_clock)
        except IntegrityError:
            with self.factory() as db:
                old = db.get(m.WorkflowRun, rid)
                if old is None or old.project_id != pid:
                    raise
                if {k: v for k, v in old.definition.items() if k != "elapsed_ms"} != definition:
                    raise InputError("UUID уже принадлежит другой цепочке.") from None
            return self.status(rid)
        return self._execute(rid)

    def status(self, run_id):
        rid = parse_id(run_id, "run_id")
        with self.factory() as db:
            run = self._run(db, rid)
            return workflow_result(db, run, self._steps(db, rid), self._attempts(db, rid), self._answer)

    def cancel(self, run_id):
        rid = parse_id(run_id, "run_id")
        if self.coordinated:
            from .workflow_coord import cancel_sync
            return cancel_sync(self, rid)
        with self._write() as db:
            self._run(db, rid)
            db.execute(sa.update(m.WorkflowRun).where(m.WorkflowRun.id == rid, m.WorkflowRun.status != "COMPLETED")
                       .values(cancel_requested=True, status=sa.case((m.WorkflowRun.owner.is_(None), "CANCELLED"),
                                                                    else_=m.WorkflowRun.status)))
        return self.status(rid)

    def resume(self, run_id, *, recover_stopped=False, retry_unknown=False, attempt_id=None,
               command_id=None, expected_revision=None):
        if self.coordinated:
            from .workflow_coord import resume_sync
            return resume_sync(self, parse_id(run_id, "run_id"), "workflow", command_id,
                               expected_revision, retry_unknown, attempt_id)
        return self._execute(parse_id(run_id, "run_id"), resume=True,
                             recover_stopped=recover_stopped, retry_unknown=retry_unknown)

    def _claim(self, rid, owner, resume, recover, lease=None):
        with self._write() as db:
            condition = m.WorkflowRun.id == rid
            if self.coordinated:
                from .workflow_coord import check_child
                check_child(db, lease, rid)
                condition = sa.and_(condition, m.WorkflowRun.cancel_requested.is_(False))
                recover = False
            if not recover:
                condition = sa.and_(condition, m.WorkflowRun.owner.is_(None))
            allowed = ["READY"] if not resume else ["READY", "RUNNING", "FAILED", "CANCELLED", "UNKNOWN", "LIMIT"]
            result = db.execute(sa.update(m.WorkflowRun).where(condition, m.WorkflowRun.status.in_(allowed))
                                .values(owner=owner, status="RUNNING", cancel_requested=False, error_code=None))
            if result.rowcount == 1:
                return True
            run = self._run(db, rid)
            if run.owner is not None:
                raise InputError("Цепочка уже выполняется; восстановление только после подтверждения остановки.")
            return False

    @staticmethod
    def _owner(run, owner):
        if run.owner != owner:
            raise WorkflowStop("UNKNOWN", "ownership_lost")

    def _check(self, run, owner):
        self._owner(run, owner)
        if run.cancel_requested:
            raise WorkflowStop("CANCELLED", "cancel_requested")
        maximum = run.definition["limits"]["max_seconds"]
        if maximum is not None:
            now = self.clock()
            remaining = maximum - (now - run.started_clock)
            if now < run.started_clock or not math.isfinite(remaining) or remaining < 1:
                raise WorkflowStop("LIMIT", "time_limit")
            return remaining
        return None

    @staticmethod
    def _accounting(req, endpoint):
        if req is None:
            return None
        details = req.plan_metadata.get("usage_details")
        usage = usage_from_record(details) if details and details.get("version") == 1 else Usage(
            req.prompt_tokens, req.completion_tokens, req.total_tokens, req.reasoning_tokens)
        # Для прежних записей восстанавливаем контракт по сохранённой модели и адресу.
        tariff = req.plan_metadata.get("tariff") or {}
        return account_usage(usage.for_endpoint(req.provider, req.model_name, endpoint,
                                                 tariff_provider=tariff.get("provider")))

    def _validate_routes(self, definition, *, preview=False, name=None, plan=None):
        try:
            routes = definition.get("routes")
            if "route_version" not in definition and "routes" not in definition:
                # При восстановлении 0.8.0 сравниваем только зафиксированные
                # тогда поля, не приписываем старым запросам новый отпечаток.
                spec = WorkflowSpec.from_mapping(definition["spec"])
                routes = resolve_routes(self.base_dir, spec, definition["profile"], definition["context"],
                                        definition["preset"], normalize_routes(spec))
                old = _route(definition, "")
                # В 0.8.0 адрес плана включал нестандартный путь. Не сравниваем
                # его с сокращённой подписью для публикации в 0.8.1.
                if (plan is not None and plan.base_url != old["endpoint"]) or any(
                        any(r[k] != old[k] for k in ("profile", "model", "context", "preset"))
                        for r in routes.values()):
                    raise WorkflowStop("FAILED", "model_changed")
            else:
                steps = definition["spec"]["steps"]
                if definition["route_version"] != 1 or set(routes) != {s["name"] for s in steps}:
                    raise WorkflowStop("FAILED", "model_changed")
                if not preview:
                    require_allowed(routes)
                    requested = definition["requested_routes"]
                    special = (requested["role_profiles"] or requested["step_profiles"]
                               or definition["spec"].get("role_profiles") or any(s.get("profile") for s in steps))
                    if special and any(r["external"] and r["profile"] not in requested["allow_external_profiles"]
                                       for r in routes.values()):
                        raise WorkflowStop("FAILED", "external_not_allowed")
            return check_routes(self.base_dir, routes, name, plan)
        except (OSError, ValueError, TypeError, KeyError):
            raise WorkflowStop("FAILED", "model_changed") from None

    def _validate_sources(self, definition, root, policy, *, messages=()):
        try:
            if "registered_spec" in definition:
                spec = WorkflowSpec.load(self.base_dir, definition["registered_spec"])
                if _jsonable(spec.as_mapping()) != definition["spec"]:
                    raise WorkflowStop("FAILED", "inputs_changed")
            policy.check_text(json.dumps(definition, ensure_ascii=False), "план цепочки")
            _check_cli_inputs(definition.get("cli_inputs", ()), policy)
            policy.check_text(definition["task"], "задача")
            for step in definition["spec"]["steps"]:
                policy.check_text(step["task"], "задача шага")
            for msg in messages:
                policy.check_text(msg["content"], "контекст запроса")
            expected = definition["files"]
            actual = self._files(root, [path for path, _ in expected], policy)
            if _jsonable(actual) != _jsonable(expected):
                raise WorkflowStop("FAILED", "inputs_changed")
        except (ValueError, OSError):
            raise WorkflowStop("FAILED", "inputs_changed") from None
        try:
            for prompt, digest in definition["prompt_hashes"].items():
                _, instruction = PromptCatalog(self.base_dir, policy).load(prompt)
                if sha256(instruction.encode()).hexdigest() != digest:
                    raise WorkflowStop("FAILED", "prompt_changed")
            # Отзыв доступа во время чтения не должен остаться в кэше правил.
            fresh = FilePolicy()
            directory = fresh.require(self.base_dir / "prompts", directory=True)
            for prompt in definition["prompt_hashes"]:
                path = fresh.require(directory / f"{prompt}.md")
                if path.parent != directory or not path.is_file():
                    raise WorkflowStop("FAILED", "prompt_changed")
        except (ValueError, OSError):
            raise WorkflowStop("FAILED", "prompt_changed") from None

    def _validate_prepared(self, definition, root, *, preview=False):
        if not preview:
            require_allowed(definition["routes"])
        try:
            policy = self._validate_routes(definition, preview=preview)
            self._validate_sources(definition, root, policy)
        except WorkflowStop as exc:
            raise InputError(f"План цепочки недействителен: {exc.code}.") from None

    @staticmethod
    def _usage_bound(attempt, stats, actual, upper, coordinated):
        measured, bound = getattr(attempt, actual), getattr(attempt, upper)
        minimum = stats.minimum if stats is not None and actual == "actual_tokens" else 0
        if coordinated and (attempt.error_code or "").startswith("http_429_"):
            return max(measured or 0, minimum)
        # Для UNKNOWN с неполным учётом адаптера заполненное поле факта
        # (включая 0) возможно только после отдельной доверенной сверки.
        if (coordinated and attempt.status == "UNKNOWN" and measured is not None
                and stats is not None and not stats.inconsistent and stats.total is None):
            return max(measured, minimum)
        if stats is None or stats.inconsistent or stats.total is None or attempt.error_code == "inconsistent_usage":
            return max(measured or 0, minimum, bound) if bound is not None else None
        if actual == "actual_tokens":
            return (max(measured, stats.total) if measured is not None
                    else max(bound, stats.total) if bound is not None else None)
        return measured if measured is not None else bound

    @classmethod
    def _check_budget(cls, db, run_ids, limits, tokens, cost):
        # При ревью все дети и все поколения используют один исходный лимит.
        endpoints = {}
        sent = []
        for rid in run_ids:
            definition = cls._run(db, rid).definition
            endpoints.update({s.id: _route(definition, s.name)["endpoint"] for s in cls._steps(db, rid)})
            sent.extend(a for a in cls._attempts(db, rid) if a.sent)
        if limits.max_requests is not None and len(sent) >= limits.max_requests:
            raise WorkflowStop("LIMIT", "request_limit")
        # Причина завершения попытки не определяет достоверность статистики.
        # При повторном запуске читаем неизменяемые данные исходного запроса.
        accounting = {a.id: cls._accounting(db.get(m.LLMRequest, a.id), endpoints[a.step_id])
                      for a in sent}
        coordinated = bool(sent) and is_coordinated(db)

        def used(actual, upper):
            values = [cls._usage_bound(a, accounting[a.id], actual, upper, coordinated)
                      for a in sent]
            return sum(values) if all(v is not None for v in values) else None
        for maximum, now, prior, code in (
            (limits.max_tokens, tokens, used("actual_tokens", "upper_tokens"), "token_limit"),
            (limits.max_cost_usd_nano, cost, used("actual_cost", "upper_cost"), "cost_limit"),
        ):
            if maximum is not None and (now is None or prior is None or now + prior > maximum):
                raise WorkflowStop("LIMIT", code)

    def _guard(self, rid, aid, owner, step, plan, lease=None):
        with self._write() as db:
            run = self._run(db, rid)
            self._check(run, owner)
            definition = run.definition
            policy = self._validate_routes(definition, name=step.name, plan=plan)
            self._validate_sources(definition, self._project(db, run.project_id), policy, messages=plan.messages)
            if plan.instruction_sha256 != definition["prompt_hashes"][step.prompt] or (
                tuple(plan.source_hashes) != tuple(d for _, d in definition["files"])
            ):
                raise WorkflowStop("FAILED", "inputs_changed")
            limits = WorkflowLimits(**definition["limits"])
            tokens, cost = _upper(plan)
            if lease is not None and (definition["bounds"][step.name] != [tokens, cost]
                                      or definition["tariffs"][step.name] != _tariff(plan)):
                raise WorkflowStop("FAILED", "tariff_changed")
            ids = (rid,)
            if lease is not None:
                from .workflow_coord import check_child
                ids = check_child(db, lease, rid)
            self._check_budget(db, ids, limits, tokens, cost)
            attempt = db.get(m.WorkflowAttempt, aid)
            if attempt.sent or attempt.status != "READY":
                raise WorkflowStop("UNKNOWN", "duplicate_attempt")
            attempt.status = "RUNNING"
            attempt.upper_tokens, attempt.upper_cost = tokens, cost
            return self._check(run, owner)

    def _send_guard(self, rid, aid, owner, expected, plan, lease=None):
        # Атомарно фиксируем отправку после всех проверок, непосредственно
        # перед вызовом провайдера. С этого момента исход может быть неизвестен.
        with self._write() as db:
            run = self._run(db, rid)
            self._check(run, owner)
            if run.definition != expected:
                raise WorkflowStop("FAILED", "model_changed")
            attempt = db.get(m.WorkflowAttempt, aid)
            if attempt.sent or attempt.status != "RUNNING":
                raise WorkflowStop("UNKNOWN", "duplicate_attempt")
            step = db.get(m.WorkflowStep, attempt.step_id)
            policy = self._validate_routes(expected, name=step.name, plan=plan)
            root = self._project(db, run.project_id)
            self._validate_sources(expected, root, policy, messages=plan.messages)
            # Повторяем с новой политикой: доступ или модель могли измениться
            # в процессе чтения файлов и инструкций.
            policy = self._validate_routes(expected, name=step.name, plan=plan)
            self._validate_sources(expected, root, policy, messages=plan.messages)
            remaining = self._check(run, owner)
            attempt.sent = True
            if lease is not None:
                from .workflow_coord import check_child
                check_child(db, lease, rid, runner=self)
                lease.step_dispatch(db, attempt, _route(expected, step.name))
                extra = lease.check(db)
                if extra is not None:
                    remaining = extra if remaining is None else min(remaining, extra)
            return remaining

    def _release(self, rid, owner, status, code=None):
        with self._write() as db:
            run = self._run(db, rid)
            if run.owner == owner:
                elapsed = self.clock() - run.started_clock
                elapsed_ms = round(elapsed * 1000) if math.isfinite(elapsed) and elapsed >= 0 else None
                if "route_version" in run.definition:
                    run.definition = {**run.definition, "elapsed_ms": elapsed_ms}
                run.owner, run.status, run.error_code = None, status, code

    def _settle(self, rid, owner, sid, aid, error=None, elapsed_ms=None, lease=None):
        with self._write() as db:
            run = self._run(db, rid)
            self._owner(run, owner)
            status = self._record_result(db, run, sid, aid, error, elapsed_ms)
            if lease is not None:
                lease.step_settle(db, db.get(m.WorkflowAttempt, aid))
            return status

    @classmethod
    def _record_result(cls, db, run, sid, aid, error=None, elapsed_ms=None):
        step, attempt = db.get(m.WorkflowStep, sid), db.get(m.WorkflowAttempt, aid)
        req = db.get(m.LLMRequest, aid)
        if req is not None and req.session_id != run.session_id:
            raise WorkflowStop("UNKNOWN", "foreign_request")
        inconsistent = False
        if req is not None:
            if attempt.sent and req.elapsed_ms is None and elapsed_ms is not None:
                req.elapsed_ms = elapsed_ms
            accounting = cls._accounting(req, _route(run.definition, step.name)["endpoint"])
            attempt.actual_tokens = accounting.total
            inconsistent = accounting.inconsistent
            attempt.actual_cost = (req.cost_usd_nano if not inconsistent and accounting.total is not None
                                   and req.cost_usd_nano is not None and req.cost_usd_nano >= 0 else None)
        if req is not None and req.status == "COMPLETED":
            attempt.sent = True
            answer = cls._answer(db, run, aid)
            if answer:
                step.result_id = aid
            limits = run.definition["limits"]
            if not answer or req.finish_reason != "stop":
                code = "incomplete_response"
            elif inconsistent:
                code = "inconsistent_usage"
            elif (limits["max_tokens"] is not None and attempt.actual_tokens is None or
                  limits["max_cost_usd_nano"] is not None and attempt.actual_cost is None):
                code = "missing_usage"
            elif ((attempt.actual_tokens is not None and attempt.upper_tokens is not None
                   and attempt.actual_tokens > attempt.upper_tokens)
                  or (attempt.actual_cost is not None and attempt.upper_cost is not None
                      and attempt.actual_cost > attempt.upper_cost)):
                code = "usage_exceeds_bound"
            else:
                code = None
            attempt.status = step.status = "FAILED" if code else "COMPLETED"
        elif isinstance(error, WorkflowStop) and not attempt.sent:
            attempt.status = "NOT_SENT"
            step.status, code = error.status, error.code
        elif not attempt.sent:
            # Флаг отправки ставится только после контекстной регистрации
            # и непосредственно перед обращением к провайдеру.
            attempt.status = "NOT_SENT"
            step.status = "FAILED"
            # Клиент может обнаружить отзыв доступа ещё до _send_guard.
            if isinstance(error, RequiredBudgetExceeded):
                code = "context_limit"
            else:
                code = "inputs_changed" if isinstance(error, ContextChanged) else "preflight_error"
        elif isinstance(error, RateLimitExceeded) or (
            isinstance(error, APIStatusError) and error.status_code in {400, 401, 403, 404, 429}
        ):
            attempt.status = step.status = "FAILED"
            code = "provider_rejected"
            if "bounds" in run.definition and req and (req.error_code or "").startswith("http_429"):
                code = req.error_code
        elif req is not None and req.status == "FAILED" and (
                req.error_code in {"context_error", "empty_response", "blocked_response"}
                or (req.error_code or "").startswith("http_429_")):
            attempt.status = step.status = "FAILED"
            code = req.error_code
        else:
            attempt.status = step.status = "UNKNOWN"
            code = "outcome_unknown"
        if "bounds" in run.definition and code and code.startswith("http_429_"):
            # Запрос физически состоялся, но сервер явно отказал до генерации.
            attempt.actual_tokens = attempt.actual_tokens or 0
            attempt.actual_cost = attempt.actual_cost or 0
        attempt.error_code = code
        return step.status, code

    def _recover_step(self, rid, owner, step_id, retry_unknown):
        with self.factory() as db:
            run = self._run(db, rid)
            self._owner(run, owner)
            step = db.get(m.WorkflowStep, step_id)
            last = db.scalar(sa.select(m.WorkflowAttempt).where(m.WorkflowAttempt.step_id == step_id)
                             .order_by(m.WorkflowAttempt.position.desc()).limit(1))
            if last is None or last.status in {"COMPLETED", "FAILED", "NOT_SENT"}:
                return False
            aid, pid, session = last.id, run.project_id, run.session_id
            req = db.get(m.LLMRequest, aid)
            status = req.status if req else None
            sent = last.sent
            if req is not None and req.session_id != session:
                raise WorkflowStop("UNKNOWN", "foreign_request")
        if status == "COMPLETED":
            state, code = self._settle(rid, owner, step_id, aid)
            if state != "COMPLETED":
                raise WorkflowStop(state, code)
            return True
        if not sent or (status == "PENDING" and not self.coordinated):
            if status in {"PENDING", "RUNNING"}:
                final = self.client.confirm_stopped(aid, RequestStatus.INTERRUPTED,
                                                    project_id=pid, session_id=session)
                if final.status != RequestStatus.INTERRUPTED:
                    raise WorkflowStop("UNKNOWN", "recovery_conflict")
            with self._write() as db:
                self._owner(self._run(db, rid), owner)
                last = db.get(m.WorkflowAttempt, aid)
                last.status, last.sent, last.error_code = "NOT_SENT", False, "before_send"
            return False
        if sent and status is None:
            raise WorkflowStop("UNKNOWN", "missing_registered_request")
        if self.coordinated and last.status == "UNKNOWN" and status in ("INTERRUPTED", "FAILED"):
            # В закрытом поколении уже записан итог, возможна и поздняя сверка
            # расхода. Новое согласие не должно переписывать прежнюю попытку.
            if not retry_unknown:
                raise WorkflowStop("UNKNOWN", "outcome_unknown")
            return False
        if not retry_unknown or status == "FAILED":
            # До остановки расход мог сохраниться только в LLMRequest.
            # Закрываем старую попытку до расчёта остатка следующей.
            state, code = self._settle(rid, owner, step_id, aid)
            if state == "COMPLETED":
                return True
            if not retry_unknown:
                raise WorkflowStop(state, code)
            if state == "FAILED":
                return False
        if status == "RUNNING":
            final = self.client.confirm_stopped(aid, RequestStatus.INTERRUPTED,
                                                project_id=pid, session_id=session)
            if final.status == RequestStatus.COMPLETED:
                state, code = self._settle(rid, owner, step_id, aid)
                if state != "COMPLETED":
                    raise WorkflowStop(state, code)
                return True
            if final.status != RequestStatus.INTERRUPTED:
                raise WorkflowStop("UNKNOWN", "recovery_conflict")
        # Старый UUID никогда не используется повторно; резерв неизвестного исхода остаётся.
        with self._write() as db:
            self._owner(self._run(db, rid), owner)
            last = db.get(m.WorkflowAttempt, aid)
            last.status, last.error_code = "UNKNOWN", "explicit_retry"
        return False

    def _execute(self, rid, *, resume=False, recover_stopped=False, retry_unknown=False, lease=None):
        owner = uuid4()
        if not self._claim(rid, owner, resume, recover_stopped, lease):
            return self.status(rid)
        terminal, code = "UNKNOWN", "interrupted"
        try:
            with self.factory() as db:
                run = self._run(db, rid)
                definition, pid, session = run.definition, run.project_id, run.session_id
                try:
                    root = self._project(db, pid)
                except (ValueError, OSError):
                    raise WorkflowStop("FAILED", "inputs_changed") from None
                ordered = self._steps(db, rid)
                ids = [s.id for s in ordered]
            spec = WorkflowSpec.from_mapping(definition["spec"])
            for step, step_id in zip(spec.steps, ids, strict=True):
                with self.factory() as db:
                    run = self._run(db, rid)
                    self._owner(run, owner)
                    row = db.get(m.WorkflowStep, step_id)
                    if row.status == "COMPLETED":
                        continue
                if self._recover_step(rid, owner, step_id, retry_unknown):
                    continue
                aid = uuid4()
                with self._write() as db:
                    run = self._run(db, rid)
                    self._check(run, owner)
                    row = db.get(m.WorkflowStep, step_id)
                    # Неотправленный повтор не отменяет неопределённый итог
                    # последней реальной отправки. Разрешение одноразовое.
                    previous = db.scalar(sa.select(m.WorkflowAttempt).where(
                        m.WorkflowAttempt.step_id == step_id, m.WorkflowAttempt.sent.is_(True)
                    ).order_by(m.WorkflowAttempt.position.desc()).limit(1))
                    prior = previous.id if previous is not None and previous.status == "UNKNOWN" else None
                    if prior is not None and (not retry_unknown or
                            lease is not None and prior != lease.unknown_attempt_id):
                        raise WorkflowStop("UNKNOWN", "outcome_unknown")
                    by_name = {s.name: s for s in self._steps(db, rid)}
                    if any(by_name[n].status != "COMPLETED" for n in step.depends_on):
                        raise WorkflowStop("FAILED", "dependency_incomplete")
                    inputs = {n: self._answer(db, run, by_name[n].result_id) for n in step.inputs}
                    if any(v is None for v in inputs.values()):
                        raise WorkflowStop("FAILED", "missing_input")
                    row.inputs = [str(by_name[n].result_id) for n in step.inputs]
                    # Ссылка принадлежит последнему полученному ответу, а не
                    # новой попытке. Заменяем её в _settle только вместе с ответом.
                    row.status = "RUNNING"
                    ordinal = db.scalar(sa.select(sa.func.count()).select_from(m.WorkflowAttempt)
                                        .where(m.WorkflowAttempt.step_id == step_id))
                    attempt = m.WorkflowAttempt(id=aid, step_id=step_id, position=ordinal, status="READY", sent=False)
                    db.add(attempt)
                    if lease is not None:
                        from .workflow_coord import check_child
                        check_child(db, lease, rid)
                        db.flush()
                        lease.bind_step(db, attempt, prior)
                error = None
                dispatched = None
                plan = None

                def before_send(prepared):
                    nonlocal plan
                    plan = prepared
                    return self._guard(rid, aid, owner, step, prepared, lease)

                def send_guard():
                    nonlocal dispatched
                    remaining = self._send_guard(rid, aid, owner, definition, plan, lease)
                    dispatched = self.clock()
                    return remaining

                try:
                    if self._log is not None:
                        self._log(f"[workflow] Подготовка шага, попытка: {ordinal + 1}")
                    policy = self._validate_routes(definition)
                    self._validate_sources(definition, root, policy)
                    with limit_retries(1):
                        self.client.run(self._req(definition, step, root, pid, session, inputs, rid=aid),
                                        before_send=before_send, send_guard=send_guard)
                except Exception as exc:
                    error = exc
                    if lease is not None and getattr(exc, "code", None) in ("cancelled", "execution_timeout"):
                        error = (WorkflowStop("CANCELLED", "cancel_requested") if exc.code == "cancelled"
                                 else WorkflowStop("LIMIT", "execution_timeout"))
                elapsed = self.clock() - dispatched if dispatched is not None else None
                elapsed_ms = (round(elapsed * 1000) if elapsed is not None and math.isfinite(elapsed)
                              and 0 <= elapsed < 2**63 / 1000 else None)
                state, code = self._settle(rid, owner, step_id, aid, error, elapsed_ms, lease)
                if state != "COMPLETED":
                    raise WorkflowStop(state, code)
            terminal, code = "COMPLETED", None
        except WorkflowStop as exc:
            terminal, code = exc.status, exc.code
        finally:
            self._release(rid, owner, terminal, code)
        return self.status(rid)
