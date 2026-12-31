"""Последовательное исполнение YAML-сценариев с проверяемым состоянием SQLite."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, ROUND_CEILING, localcontext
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
from .file_policy import ContextChanged, FilePolicy
from .project_loader import read_source
from .prompt_catalog import PromptCatalog
from .providers.registry import create_provider
from .providers.retry import RateLimitExceeded, limit_retries
from .settings.profiles import ROOT
from .storage import models as m
from .storage.database import create_session_factory, create_sqlite_engine
from .storage.entities import RequestStatus
from .workflow_spec import WorkflowSpec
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


@dataclass(frozen=True)
class StepOutcome:
    name: str
    status: str
    request_id: UUID | None
    answer: str | None = field(default=None, repr=False)
    error_code: str | None = None


@dataclass(frozen=True)
class WorkflowResult:
    id: UUID
    session_id: UUID
    status: str
    steps: tuple[StepOutcome, ...]
    sent_requests: int
    total_tokens: int | None
    cost_usd_nano: int | None
    error_code: str | None = None


class WorkflowStop(RuntimeError):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


def _upper(plan: ContextPlan) -> tuple[int, int | None]:
    # Оценка токенизатора не является верхней границей. Используем физическое
    # окно профиля и отдельно резерв ответа, без предположения о скидке кеша.
    if plan.context_window is None or plan.max_output is None:
        raise InputError("Неизвестны пределы контекста модели.")
    tokens = plan.context_window + plan.max_output
    if not 0 < tokens < 2**63:
        raise InputError("Предел контекста не представим в SQLite.")
    t = plan.tariff
    if t is None or "perplexity" in t.provider.lower() or "perplexity" in plan.base_url.lower():
        return tokens, None  # дополнительные платежи за поиск не описаны тарифом
    with localcontext(Context(prec=80, rounding=ROUND_CEILING)):
        with_regular = max(Decimal(t.input), Decimal(t.cached_input or t.input))
        if plan.provider == "gemini_native" or t.provider.lower() == "gemini" or "generativelanguage.googleapis.com" in plan.base_url:
            # Предел видимого вывода не обязательно ограничивает все оплачиваемые рассуждения.
            # Считаем весь консервативный резерв по максимальной известной ставке.
            amount = tokens * max(with_regular, Decimal(t.output), Decimal(t.tool_input or "0")) * 1000
        else:
            amount = (plan.context_window * with_regular + plan.max_output * Decimal(t.output)) * 1000
        cost = int(amount.to_integral_value(rounding=ROUND_CEILING))
    return tokens, cost if cost < 2**63 else None


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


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
        except BaseException:
            self.engine.dispose()
            raise
        self.factory = create_session_factory(self.engine)
        self.write_engine = create_sqlite_engine(self.database, immediate=True)
        self.write_factory = create_session_factory(self.write_engine)
        self.base_dir = Path(base_dir).resolve()
        self.client = LLMClient(self.base_dir, database=self.database,
                                provider_factory=provider_factory, log=log)
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.client.close()
        self.write_engine.dispose()
        self.engine.dispose()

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

    def _files(self, root, files):
        out = {}
        for file in files:
            path = Path(file)
            original = path if path.is_absolute() else root / path
            policy = FilePolicy()
            checked = policy.require(original)
            if not checked.is_relative_to(root):
                raise InputError("Материалы цепочки должны находиться в проекте.")
            source = read_source(checked, policy=policy)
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
        return TaskRequest(task=_task(definition["task"], step, inputs),
                           project_id=pid, session_id=sid, new_session=sid is None,
                           request_id=rid, model=definition["profile"], context=definition["context"],
                           preset=definition["preset"], prompt=step.prompt,
                           files=files, no_files=not files, dry_run=dry_run, include_history=False)

    def _prepare(self, spec, project_id, task, files, model, context, preset, limits):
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
        definition = {"spec": _jsonable(spec.as_mapping()), "task": task.strip(), "files": self._files(root, files),
                      "profile": model, "context": context, "preset": preset, "limits": asdict(limits),
                      "requested_model": model, "requested_preset": preset,
                      "requested_files": [str(f) for f in files], "prompt_hashes": {}}
        previews = []
        for step in spec.steps:
            # Будущие результаты не подменяем вымышленным текстом.
            plan = self.client.run(self._req(definition, step, root, pid, None, {},
                                             dry_run=True))
            if not previews:
                definition.update(profile=plan.profile, model_name=plan.model, endpoint=plan.base_url, preset=plan.preset)
            if plan.profile != definition["profile"] or plan.model != definition["model_name"] or (
                    tuple(plan.source_hashes) != tuple(d for _, d in definition["files"])):
                raise InputError("Модель или материалы изменились во время предпросмотра.")
            old_hash = definition["prompt_hashes"].setdefault(step.prompt, plan.instruction_sha256)
            if old_hash != plan.instruction_sha256:
                raise InputError("Инструкция изменилась во время предпросмотра.")
            tokens, cost = _upper(plan)
            previews.append(StepPreview(step.name, plan.prompt_name, step.inputs, plan.estimated_tokens, tokens, cost))
        return pid, _jsonable(definition), tuple(previews)

    def preview(self, spec, project_id, task, *, files=(), model=None, context="default",
                preset=None, limits=WorkflowLimits()):
        return self._prepare(spec, project_id, task, files, model, context, preset, limits)[2]

    def start(self, spec, project_id, task, *, files=(), model=None, context="default",
              preset=None, limits=WorkflowLimits(), run_id=None):
        rid = parse_id(run_id, "run_id") if run_id is not None else uuid4()
        pid = parse_id(project_id, "project_id")
        spec = WorkflowSpec.from_mapping(spec.as_mapping())
        files = tuple(files)
        if not isinstance(task, str) or not isinstance(limits, WorkflowLimits):
            raise InputError("Некорректная задача или лимиты.")
        # Повтор UUID не перечитывает удалённые исходники и не отправляет запрос.
        with self.factory() as db:
            old = db.get(m.WorkflowRun, rid)
            if old is not None:
                if old.project_id != pid or old.definition["spec"] != _jsonable(spec.as_mapping()) or (
                    old.definition["task"] != task.strip() or old.definition["requested_files"] != [str(f) for f in files]
                    or old.definition["requested_model"] != model or old.definition["context"] != context
                    or old.definition["requested_preset"] != preset or old.definition["limits"] != asdict(limits)
                ):
                    raise InputError("UUID уже принадлежит другой цепочке.")
                return self.status(rid)
        pid, definition, _ = self._prepare(spec, pid, task, files, model, context, preset, limits)
        return self._start_prepared(rid, pid, definition)

    def _start_prepared(self, rid, pid, definition, *, started_clock=None):
        spec = WorkflowSpec.from_mapping(definition["spec"])
        try:
            with self.write_factory.begin() as db:
                session = m.ChatSession(project_id=pid, title=f"Workflow: {spec.name}")
                db.add(session)
                db.flush()
                db.add(m.WorkflowRun(id=rid, project_id=pid, session_id=session.id, definition=definition,
                                     status="READY", cancel_requested=False,
                                     started_clock=self.clock() if started_clock is None else started_clock))
                db.flush()
                for pos, step in enumerate(WorkflowSpec.from_mapping(definition["spec"]).steps):
                    db.add(m.WorkflowStep(run_id=rid, position=pos, name=step.name, status="READY", inputs=[]))
        except IntegrityError:
            with self.factory() as db:
                old = db.get(m.WorkflowRun, rid)
                if old is None or old.project_id != pid or old.definition != definition:
                    raise
            return self.status(rid)
        return self._execute(rid)

    def status(self, run_id):
        rid = parse_id(run_id, "run_id")
        with self.factory() as db:
            run = self._run(db, rid)
            steps = []
            for s in self._steps(db, rid):
                last = db.scalar(sa.select(m.WorkflowAttempt).where(m.WorkflowAttempt.step_id == s.id)
                                 .order_by(m.WorkflowAttempt.position.desc()).limit(1))
                steps.append(StepOutcome(s.name, s.status, s.result_id or (last.id if last else None),
                                         self._answer(db, run, s.result_id) if s.result_id else None,
                                         last.error_code if last else None))
            sent = [a for a in self._attempts(db, rid) if a.sent]
            def sum_known(name):
                values = [getattr(a, name) for a in sent]
                return sum(values) if all(v is not None for v in values) else None
            return WorkflowResult(rid, run.session_id, run.status, tuple(steps), len(sent),
                                  sum_known("actual_tokens"), sum_known("actual_cost"), run.error_code)

    def cancel(self, run_id):
        rid = parse_id(run_id, "run_id")
        with self.write_factory.begin() as db:
            self._run(db, rid)
            db.execute(sa.update(m.WorkflowRun).where(m.WorkflowRun.id == rid, m.WorkflowRun.status != "COMPLETED")
                       .values(cancel_requested=True, status=sa.case((m.WorkflowRun.owner.is_(None), "CANCELLED"),
                                                                    else_=m.WorkflowRun.status)))
        return self.status(rid)

    def resume(self, run_id, *, recover_stopped=False, retry_unknown=False):
        return self._execute(parse_id(run_id, "run_id"), resume=True,
                             recover_stopped=recover_stopped, retry_unknown=retry_unknown)

    def _claim(self, rid, owner, resume, recover):
        with self.write_factory.begin() as db:
            condition = m.WorkflowRun.id == rid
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

    def _guard(self, rid, aid, owner, step, plan):
        with self.write_factory.begin() as db:
            run = self._run(db, rid)
            remaining = self._check(run, owner)
            definition = run.definition
            if (plan.profile, plan.model, plan.base_url, plan.context, plan.preset) != (
                    definition["profile"], definition["model_name"], definition["endpoint"],
                    definition["context"], definition["preset"]):
                raise WorkflowStop("FAILED", "model_changed")
            if plan.instruction_sha256 != definition["prompt_hashes"][step.prompt] or (
                tuple(plan.source_hashes) != tuple(d for _, d in definition["files"])
            ):
                raise WorkflowStop("FAILED", "inputs_changed")
            limits = WorkflowLimits(**definition["limits"])
            tokens, cost = _upper(plan)
            sent = [a for a in self._attempts(db, rid) if a.sent]
            if limits.max_requests is not None and len(sent) >= limits.max_requests:
                raise WorkflowStop("LIMIT", "request_limit")
            # Причина завершения попытки не определяет достоверность статистики.
            # При повторном запуске читаем неизменяемые данные исходного запроса.
            accounting = {a.id: self._accounting(db.get(m.LLMRequest, a.id), definition["endpoint"])
                          for a in sent}
            def used(actual, upper):
                values = []
                for a in sent:
                    measured, bound = getattr(a, actual), getattr(a, upper)
                    stats = accounting[a.id]
                    if (stats is None or stats.inconsistent or stats.total is None
                            or a.error_code == "inconsistent_usage"):
                        minimum = stats.minimum if stats is not None and actual == "actual_tokens" else 0
                        values.append(max(measured or 0, minimum, bound) if bound is not None else None)
                    elif actual == "actual_tokens":
                        values.append(max(measured, stats.total) if measured is not None
                                      else max(bound, stats.total) if bound is not None else None)
                    else:
                        values.append(measured if measured is not None else bound)
                return sum(values) if all(v is not None for v in values) else None
            for maximum, now, prior, code in (
                (limits.max_tokens, tokens, used("actual_tokens", "upper_tokens"), "token_limit"),
                (limits.max_cost_usd_nano, cost, used("actual_cost", "upper_cost"), "cost_limit"),
            ):
                if maximum is not None and (now is None or prior is None or now + prior > maximum):
                    raise WorkflowStop("LIMIT", code)
            attempt = db.get(m.WorkflowAttempt, aid)
            if attempt.sent or attempt.status != "READY":
                raise WorkflowStop("UNKNOWN", "duplicate_attempt")
            attempt.status = "RUNNING"
            attempt.upper_tokens, attempt.upper_cost = tokens, cost
            return remaining

    def _send_guard(self, rid, aid, owner):
        with self.factory() as db:
            run = self._run(db, rid)
            self._check(run, owner)
            root = self._project(db, run.project_id)
            expected = run.definition["files"]
            attempt = db.get(m.WorkflowAttempt, aid)
            step = db.get(m.WorkflowStep, attempt.step_id)
            prompt = run.definition["spec"]["steps"][step.position]["prompt"]
            prompt_hash = run.definition["prompt_hashes"][prompt]
        try:
            actual = _jsonable(self._files(root, [path for path, _ in expected]))
        except (ValueError, OSError):
            raise WorkflowStop("FAILED", "inputs_changed") from None
        if actual != expected:
            raise WorkflowStop("FAILED", "inputs_changed")
        # Атомарно фиксируем отправку после всех проверок, непосредственно
        # перед вызовом провайдера. С этого момента исход может быть неизвестен.
        with self.write_factory.begin() as db:
            self._check(self._run(db, rid), owner)
            attempt = db.get(m.WorkflowAttempt, aid)
            if attempt.sent or attempt.status != "RUNNING":
                raise WorkflowStop("UNKNOWN", "duplicate_attempt")
            # Повторно читаем с актуальными правилами после блокировки записи: правила подготовки в кеше могли устареть.
            try:
                for _ in range(2):
                    _, instruction = PromptCatalog(self.base_dir, FilePolicy()).load(prompt)
                    if sha256(instruction.encode()).hexdigest() != prompt_hash:
                        raise WorkflowStop("FAILED", "prompt_changed")
                policy = FilePolicy()
                directory = policy.require(self.base_dir / "prompts", directory=True)
                path = policy.require(directory / f"{prompt}.md")
                if path.parent != directory or not path.is_file():
                    raise WorkflowStop("FAILED", "prompt_changed")
            except (ValueError, OSError):
                raise WorkflowStop("FAILED", "prompt_changed") from None
            remaining = self._check(self._run(db, rid), owner)
            attempt.sent = True
            return remaining

    def _release(self, rid, owner, status, code=None):
        with self.write_factory.begin() as db:
            db.execute(sa.update(m.WorkflowRun).where(m.WorkflowRun.id == rid, m.WorkflowRun.owner == owner)
                       .values(owner=None, status=status, error_code=code))

    def _settle(self, rid, owner, sid, aid, error=None):
        with self.write_factory.begin() as db:
            run = self._run(db, rid)
            self._owner(run, owner)
            step, attempt = db.get(m.WorkflowStep, sid), db.get(m.WorkflowAttempt, aid)
            req = db.get(m.LLMRequest, aid)
            if req is not None and req.session_id != run.session_id:
                raise WorkflowStop("UNKNOWN", "foreign_request")
            inconsistent = False
            if req is not None:
                accounting = self._accounting(req, run.definition["endpoint"])
                attempt.actual_tokens = accounting.total
                inconsistent = accounting.inconsistent
                attempt.actual_cost = (req.cost_usd_nano if not inconsistent and accounting.total is not None
                                       and req.cost_usd_nano is not None and req.cost_usd_nano >= 0 else None)
            if req is not None and req.status == "COMPLETED":
                attempt.sent = True
                answer = self._answer(db, run, aid)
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
                code = "inputs_changed" if isinstance(error, ContextChanged) else "preflight_error"
            elif isinstance(error, RateLimitExceeded) or (
                isinstance(error, APIStatusError) and error.status_code in {400, 401, 403, 404, 429}
            ):
                attempt.status = step.status = "FAILED"
                code = "provider_rejected"
            elif req is not None and req.status == "FAILED" and req.error_code in {"context_error", "empty_response", "blocked_response"}:
                attempt.status = step.status = "FAILED"
                code = req.error_code
            else:
                attempt.status = step.status = "UNKNOWN"
                code = "outcome_unknown"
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
        if not sent or status == "PENDING":
            if status in {"PENDING", "RUNNING"}:
                final = self.client.confirm_stopped(aid, RequestStatus.INTERRUPTED,
                                                    project_id=pid, session_id=session)
                if final.status != RequestStatus.INTERRUPTED:
                    raise WorkflowStop("UNKNOWN", "recovery_conflict")
            with self.write_factory.begin() as db:
                self._owner(self._run(db, rid), owner)
                last = db.get(m.WorkflowAttempt, aid)
                last.status, last.sent, last.error_code = "NOT_SENT", False, "before_send"
            return False
        if sent and status is None:
            raise WorkflowStop("UNKNOWN", "missing_registered_request")
        if not retry_unknown:
            self._settle(rid, owner, step_id, aid)
            raise WorkflowStop("UNKNOWN", "outcome_unknown")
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
        with self.write_factory.begin() as db:
            self._owner(self._run(db, rid), owner)
            last = db.get(m.WorkflowAttempt, aid)
            last.status, last.error_code = "UNKNOWN", "explicit_retry"
        return False

    def _execute(self, rid, *, resume=False, recover_stopped=False, retry_unknown=False):
        owner = uuid4()
        if not self._claim(rid, owner, resume, recover_stopped):
            return self.status(rid)
        terminal, code = "UNKNOWN", "interrupted"
        try:
            with self.factory() as db:
                run = self._run(db, rid)
                definition, pid, session = run.definition, run.project_id, run.session_id
                root = self._project(db, pid)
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
                with self.write_factory.begin() as db:
                    run = self._run(db, rid)
                    self._check(run, owner)
                    row = db.get(m.WorkflowStep, step_id)
                    by_name = {s.name: s for s in self._steps(db, rid)}
                    if any(by_name[n].status != "COMPLETED" for n in step.depends_on):
                        raise WorkflowStop("FAILED", "dependency_incomplete")
                    inputs = {n: self._answer(db, run, by_name[n].result_id) for n in step.inputs}
                    if any(v is None for v in inputs.values()):
                        raise WorkflowStop("FAILED", "missing_input")
                    row.inputs = [str(by_name[n].result_id) for n in step.inputs]
                    row.status, row.result_id = "RUNNING", None
                    ordinal = db.scalar(sa.select(sa.func.count()).select_from(m.WorkflowAttempt)
                                        .where(m.WorkflowAttempt.step_id == step_id))
                    db.add(m.WorkflowAttempt(id=aid, step_id=step_id, position=ordinal, status="READY", sent=False))
                error = None
                try:
                    expected_files = definition["files"]
                    try:
                        actual_files = _jsonable(self._files(root, [path for path, _ in expected_files]))
                    except (ValueError, OSError):
                        raise WorkflowStop("FAILED", "inputs_changed") from None
                    if actual_files != expected_files:
                        raise WorkflowStop("FAILED", "inputs_changed")
                    with limit_retries(1):
                        self.client.run(self._req(definition, step, root, pid, session, inputs, rid=aid),
                                        before_send=lambda p: self._guard(rid, aid, owner, step, p),
                                        send_guard=lambda: self._send_guard(rid, aid, owner))
                except Exception as exc:
                    error = exc
                state, code = self._settle(rid, owner, step_id, aid, error)
                if state != "COMPLETED":
                    raise WorkflowStop(state, code)
            terminal, code = "COMPLETED", None
        except WorkflowStop as exc:
            terminal, code = exc.status, exc.code
        finally:
            self._release(rid, owner, terminal, code)
        return self.status(rid)
