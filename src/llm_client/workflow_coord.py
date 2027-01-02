"""Связь исполнителей цепочек с общей координацией. Вложенной очереди нет."""
from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta
from hashlib import sha256
import json
import math
from uuid import uuid4

import sqlalchemy as sa

from .catalog import InputError, parse_id
from .confirmation import PreviewTarget
from .coordination import Coordinator, CoordinationError
from .file_policy import FilePolicy
from .review import ReviewResult, ReviewRunner, _content, _digest, _spec, parse_verdict
from .storage import models as m
from .storage.coord_schema import metadata_for
from .workflow import WorkflowLimits, WorkflowRunner, WorkflowStop, _jsonable
from .workflow_reporting import report_fields, workflow_result
from .workflow_spec import WorkflowSpec


_tables = metadata_for(False).tables
_ids, _roots, _reviews, _actions, _dispatches = (
    _tables["op_" + key] for key in ("ids", "roots", "reviews", "review_actions", "dispatches")
)


def _hash(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return "chain-v1:" + sha256(raw.encode()).hexdigest()


def _definition(run):
    return {k: v for k, v in run.definition.items() if k != "elapsed_ms"}


def _root(db, rid):
    row = db.execute(sa.select(_roots).where(_roots.c.root_id == rid)).one_or_none()
    if row is None or row.kind not in ("workflow", "review"):
        raise CoordinationError("not_found", 404)
    return row


def _review(db, rid):
    return db.execute(sa.select(_reviews).where(_reviews.c.review_id == rid)).one()


def _children(db, rid):
    return db.execute(sa.select(_actions).where(_actions.c.review_id == rid)
                      .order_by(_actions.c.iteration, _actions.c.action)).all()


def require_standalone(db, rid):
    role = db.scalar(sa.select(_ids.c.role).where(_ids.c.id == rid))
    if role != "legacy" and (role != "workflow" or _root(db, rid).source_session_id is not None):
        raise InputError("Нельзя запускать дочернюю или связанную с диалогом цепочку отдельно.")


def _update(db, rid, **fields):
    db.execute(_reviews.update().where(_reviews.c.review_id == rid).values(**fields))
    db.execute(_roots.update().where(_roots.c.root_id == rid).values(revision=_roots.c.revision + 1))


def _child_definition(template, action, content):
    spec = _spec(action)
    role = spec.steps[0].prompt
    route = template["routes"][action]
    return dict(template, spec=_jsonable(spec.as_mapping()), task=json.dumps(content, ensure_ascii=False),
                routes={action: route}, prompt_hashes={role: template["prompt_hashes"][role]},
                profile=route["profile"], model_name=route["model"], endpoint=route["endpoint"],
                preset=route["preset"])


def _allocate(db, root, row, definition):
    cid = uuid4()
    db.execute(_ids.insert().values(id=cid, role="child_run"))
    WorkflowRunner._register(db, cid, root.project_id, definition, root.started_clock)
    db.execute(_actions.insert().values(review_id=root.root_id, iteration=row.iteration, action=row.action,
                                        child_run_id=cid, candidate_hash=row.candidate_hash))
    return cid


def _register(runner, rid, pid, definition, started, review):
    def register(db):
        runner._validate_prepared(definition, runner._project(db, pid))
        if review is None:
            runner._register(db, rid, pid, definition, started)
            return None

        def after_root(db):
            # Исходный ввод хранится один раз в определении первого ребёнка.
            content = json.loads(definition["task"])
            refs = dict(version=1, template={k: v for k, v in definition.items() if k != "task"},
                        tool=review.get("tool"))
            db.execute(_reviews.insert().values(
                review_id=rid, input_refs=refs, candidate_hash=content["candidate_sha256"],
                criteria_hash=_hash(content["criteria"]), route_hash=_hash(definition["routes"]),
                max_corrections=review["max_corrections"],
                tool_status=_tool(refs, content["candidate_sha256"])))
            _allocate(db, _root(db, rid), _review(db, rid), _child_definition(definition, "check", content))
        return after_root
    return register


def _tool(refs, digest):
    tool = refs.get("tool")
    return tool["status"] if tool and tool["candidate_sha256"] == digest else "NOT_RUN"


def _plan_hash(definition, review=None):
    return _hash([definition, review])


def _deadline(coordinator, runner, definition, started):
    seconds = definition["limits"]["max_seconds"]
    if seconds is None:
        return None
    elapsed = runner.clock() - started
    if not math.isfinite(elapsed) or elapsed < 0:
        raise CoordinationError("time_limit")
    try:
        return coordinator.now() + timedelta(seconds=seconds - elapsed)
    except OverflowError:
        raise CoordinationError("invalid_deadline", 422) from None


def _inputs(db, root, row, children):
    if not children or row.input_refs.get("version") != 1:
        raise CoordinationError("input_unavailable")
    first = WorkflowRunner._run(db, children[0].child_run_id)
    if "task" not in first.definition or "template" not in row.input_refs:
        raise CoordinationError("input_unavailable")
    template = dict(row.input_refs["template"], task=first.definition["task"])
    options = dict(max_corrections=row.max_corrections, tool=row.input_refs.get("tool"))
    if (first.project_id != root.project_id or _plan_hash(template, options) != root.plan_fingerprint
            or row.route_hash != _hash(template["routes"]) or root.limits != template["limits"]):
        raise CoordinationError("plan_changed")
    content = json.loads(template["task"])
    if row.iteration:
        previous = next((c for c in children if c.iteration == row.iteration - 1 and c.action == "fix"), None)
        if not previous or not previous.applied_at:
            raise CoordinationError("input_unavailable")
        run = WorkflowRunner._run(db, previous.child_run_id)
        candidate = WorkflowRunner._answer(db, run, row.candidate_request_id)
        if not candidate or run.project_id != root.project_id:
            raise CoordinationError("input_unavailable")
        content = _content(content["task"], content["criteria"], candidate)
    if row.candidate_hash != _digest(content["candidate"]) or row.criteria_hash != _hash(content["criteria"]):
        raise CoordinationError("candidate_changed")
    if row.action == "fix":
        verdict = _verdict(db, row, children)
        if not verdict or verdict.verdict != "rejected" or row.iteration >= row.max_corrections:
            raise CoordinationError("invalid_verdict")
        content.update(violations=list(verdict.violations), recommendations=list(verdict.recommendations))
    return template, content


def _verdict(db, row, children):
    if row.verdict is None or row.verdict_candidate_hash != row.candidate_hash:
        return None
    check = next((c for c in children if c.action == "check" and c.iteration == row.iteration), None)
    if not check or not check.applied_at or check.candidate_hash != row.candidate_hash:
        return None
    run = WorkflowRunner._run(db, check.child_run_id)
    answer = WorkflowRunner._answer(db, run, row.verdict_request_id)
    if not answer:
        return None
    verdict = parse_verdict(answer, row.candidate_hash)
    if verdict != parse_verdict(json.dumps(row.verdict), row.candidate_hash):
        return None
    FilePolicy().check_text(answer, "вердикт")
    return verdict


def _current(row, children):
    return next((item for item in children if item.iteration == row.iteration and item.action == row.action), None)


def check_child(db, lease, rid, *, runner=None):
    """Только владелец текущего интервала может выделить попытку или перейти к вызову."""
    if lease is None:
        raise InputError("Для запуска требуется действующая регистрация.")
    try:
        lease.check(db)
        root = _root(db, lease.root_id)
        run = WorkflowRunner._run(db, rid)
        if run.project_id != root.project_id or run.started_clock != root.started_clock:
            raise WorkflowStop("FAILED", "plan_changed")
        if root.kind == "workflow":
            if rid != root.root_id or _plan_hash(_definition(run)) != root.plan_fingerprint:
                raise WorkflowStop("FAILED", "plan_changed")
            return (rid,)
        row, children = _review(db, root.root_id), _children(db, root.root_id)
        current = _current(row, children)
        if row.cancel_requested:
            raise WorkflowStop("CANCELLED", "cancel_requested")
        if not current or current.child_run_id != rid or current.applied_at or current.candidate_hash != row.candidate_hash:
            raise WorkflowStop("FAILED", "action_changed")
        template, content = _inputs(db, root, row, children)
        if _definition(run) != _child_definition(template, row.action, content):
            raise WorkflowStop("FAILED", "plan_changed")
        if runner is not None:
            # Условное исправление остаётся частью единого согласованного маршрута.
            runner._validate_prepared(template, runner._project(db, root.project_id))
        return tuple(c.child_run_id for c in children)
    except CoordinationError as exc:
        raise WorkflowStop("CANCELLED" if exc.code == "cancelled" else "FAILED", exc.code) from None


def _apply(db, row, item, run):
    """Переход и отметка применения всегда фиксируются вместе."""
    rid = row.review_id
    step, = WorkflowRunner._steps(db, run.id)
    answer = WorkflowRunner._answer(db, run, step.result_id)
    if (not answer or step.status != "COMPLETED" or item.candidate_hash != row.candidate_hash
            or row.cancel_requested or item.applied_at):
        raise CoordinationError("result_unavailable")
    now = m.utc_now()
    if db.execute(_actions.update().where(_actions.c.child_run_id == run.id,
                  _actions.c.applied_at.is_(None)).values(applied_at=now)).rowcount != 1:
        raise CoordinationError("action_changed")
    if row.action == "check":
        try:
            verdict = parse_verdict(answer, row.candidate_hash)
        except InputError:
            _update(db, rid, status="FAILED", finished_at=now, error_code="invalid_verdict")
            return
        accepted = verdict.verdict == "approved"
        done = accepted or row.iteration >= row.max_corrections
        _update(db, rid, verdict=asdict(verdict), verdict_candidate_hash=row.candidate_hash,
                verdict_request_id=step.result_id, action="check" if done else "fix",
                status="COMPLETED" if done else "RUNNING", finished_at=now if done else None,
                error_code="correction_limit" if done and not accepted else None)
    elif _digest(answer) == row.candidate_hash:
        _update(db, rid, status="FAILED", finished_at=now, error_code="unchanged_candidate")
    else:
        digest = _digest(answer)
        _update(db, rid, iteration=row.iteration+1, action="check", candidate_hash=digest,
                candidate_request_id=step.result_id, tool_status=_tool(row.input_refs, digest),
                verdict=None, verdict_candidate_hash=None, verdict_request_id=None,
                status="RUNNING", error_code=None)


def _run_review(runner, lease):
    rid = lease.root_id
    while True:
        with runner._write() as db:
            lease.owned(db)
            root, row, children = _root(db, rid), _review(db, rid), _children(db, rid)
            if row.finished_at:
                return row.status
            if row.cancel_requested:
                _update(db, rid, status="CANCELLED", finished_at=m.utc_now(), error_code="cancel_requested")
                return "CANCELLED"
            item = _current(row, children)
            template, content = _inputs(db, root, row, children)
            definition = _child_definition(template, row.action, content)
            if item is not None:
                run = runner._run(db, item.child_run_id)
                if run.project_id != root.project_id or _definition(run) != definition:
                    raise CoordinationError("plan_changed")
                if run.status == "COMPLETED":
                    _apply(db, row, item, run)
                    continue
            lease.check(db)
            runner._validate_prepared(template, runner._project(db, root.project_id))
            cid = item.child_run_id if item else _allocate(db, root, row, definition)
            _update(db, rid, status="RUNNING", error_code=None)
        result = runner._execute(cid, lease=lease, resume=True, retry_unknown=lease.unknown_attempt_id is not None)
        if result.status != "COMPLETED":
            with runner._write() as db:
                lease.owned(db)
                row = _review(db, rid)
                status = "CANCELLED" if row.cancel_requested and result.status != "UNKNOWN" else result.status
                _update(db, rid, status=status, error_code=result.error_code,
                        finished_at=m.utc_now() if status == "CANCELLED" else None)
            return status


def _execute(runner, kind, lease):
    try:
        if kind == "workflow":
            status = runner._execute(lease.root_id, lease=lease, resume=lease.generation > 1,
                                     retry_unknown=lease.unknown_attempt_id is not None).status
        else:
            status = _run_review(runner, lease)
    except (WorkflowStop, CoordinationError, ValueError, OSError) as exc:
        code = getattr(exc, "code", "inputs_changed")
        if code == "ownership_lost":
            raise
        status = "CANCELLED" if code in ("cancel_requested", "cancelled") else "FAILED"
        with runner._write() as db:
            lease.owned(db)
            if kind == "review":
                _update(db, lease.root_id, status=status, error_code=code)
            else:
                run = runner._run(db, lease.root_id)
                run.status, run.error_code = status, code
    return {"COMPLETED": "completed", "UNKNOWN": "unknown", "CANCELLED": "cancelled",
            "LIMIT": "paused", "PAUSED": "paused"}.get(status, "failed")


def _result(db, rid):
    run = WorkflowRunner._run(db, rid)
    return workflow_result(db, run, WorkflowRunner._steps(db, rid), WorkflowRunner._attempts(db, rid),
                           WorkflowRunner._answer)


def _review_result(db, rid):
    row, children = _review(db, rid), _children(db, rid)
    _, content = _inputs(db, _root(db, rid), row, children)
    ids = tuple(item.child_run_id for item in children)
    steps = tuple(step for cid in ids for step in _result(db, cid).steps)
    verdict = _verdict(db, row, children)
    return ReviewResult(content["candidate"], verdict.verdict.upper() if verdict else "UNVERIFIED",
                        row.tool_status, row.iteration, row.verdict_candidate_hash, verdict, ids,
                        error_code=row.error_code, steps=steps, review_id=rid, review_revision=_root(db, rid).revision,
                        **report_fields(steps, None))


def _unknown(db, cid):
    for step in WorkflowRunner._steps(db, cid):
        if step.status != "COMPLETED":
            previous = db.scalar(sa.select(m.WorkflowAttempt).where(
                m.WorkflowAttempt.step_id == step.id, m.WorkflowAttempt.sent.is_(True))
                .order_by(m.WorkflowAttempt.position.desc()).limit(1))
            if previous and previous.status == "UNKNOWN":
                return previous.id
    return None


def reconcile_step(db, operation_id, attempt_id, *, actual_cost=None, actual_tokens=None):
    """Доверенный факт заменяет резерв, но не снимает неопределённость исхода."""
    dispatch = db.execute(sa.select(_dispatches).where(
        _dispatches.c.root_id == operation_id, _dispatches.c.step_attempt_id == attempt_id,
        _dispatches.c.dispatch_at.is_not(None), _dispatches.c.finished_at.is_not(None),
        _dispatches.c.outcome == "unknown")).mappings().one_or_none()
    if not dispatch:
        raise CoordinationError("attempt_not_found", 404)
    attempt = db.get(m.WorkflowAttempt, attempt_id)
    if not attempt.sent or attempt.status != "UNKNOWN":
        raise CoordinationError("usage_conflict")
    step = db.get(m.WorkflowStep, attempt.step_id)
    run = WorkflowRunner._run(db, step.run_id)
    stats = WorkflowRunner._accounting(db.get(m.LLMRequest, attempt_id),
                                       run.definition["routes"][step.name]["endpoint"])
    if stats is None or stats.inconsistent:
        raise CoordinationError("usage_conflict")
    updates = {}
    for name, value in (("actual_cost", actual_cost), ("actual_tokens", actual_tokens)):
        if value is None:
            continue
        if type(value) is not int or not 0 <= value < 2**63:
            raise CoordinationError("invalid_usage", 422)
        if name == "actual_tokens" and stats and value < stats.minimum:
            raise CoordinationError("usage_conflict")
        existing = getattr(attempt, name)
        if existing is not None and existing != value:
            raise CoordinationError("usage_conflict")
        if existing is None:
            updates[name] = value
    if updates:
        for key, value in updates.items():
            setattr(attempt, key, value)
        db.execute(_roots.update().where(_roots.c.root_id == operation_id).values(revision=_roots.c.revision + 1))
    return bool(updates)


def chain_status(db, kind, root_id):
    """Только чтение журнала. Не загружает источники, не готовит запросы."""
    root = _root(db, root_id)
    if root.kind != kind:
        raise CoordinationError("not_found", 404)
    if kind == "workflow":
        run = WorkflowRunner._run(db, root_id)
        data = asdict(_result(db, root_id))
        data.pop("session_id")
        data.pop("id")
        data.update(cancel_requested=run.cancel_requested,
                    can_resume=not run.cancel_requested and run.status in ("FAILED", "LIMIT", "UNKNOWN"))
        current_id = root_id
    else:
        row = _review(db, root_id)
        children = _children(db, root_id)
        current = _current(row, children)
        current_id = current.child_run_id if current else None
        ids = tuple(item.child_run_id for item in children)
        if any(WorkflowRunner._run(db, cid).project_id != root.project_id for cid in ids):
            raise CoordinationError("not_found", 404)
        steps = tuple(step for cid in ids for step in _result(db, cid).steps)
        try:
            verdict = _verdict(db, row, children)
            if verdict is not None:
                _inputs(db, root, row, children)
        except (ValueError, KeyError):
            verdict = None
        data = dict(status=row.status, cancel_requested=row.cancel_requested, error_code=row.error_code,
                    review_revision=root.revision, candidate_sha256=row.candidate_hash,
                    iteration=row.iteration, action=row.action, max_corrections=row.max_corrections,
                    workflow_ids=ids, tool_status=row.tool_status, steps=[asdict(step) for step in steps],
                    verdict=asdict(verdict) if verdict else None,
                    model_status=verdict.verdict.upper() if verdict else "UNVERIFIED",
                    can_resume=not row.cancel_requested and not row.finished_at
                    and row.status in ("FAILED", "LIMIT", "PAUSED", "UNKNOWN"))
        totals = report_fields(steps, None)
        for field in ("attempts", "models"):
            totals[field] = [asdict(item) for item in totals[field]]
        data.update(totals)
    data["unknown_attempt_id"] = _unknown(db, current_id) if current_id else None
    bounds = {item.id: item for item in db.scalars(sa.select(m.WorkflowAttempt).join(
        _dispatches, _dispatches.c.step_attempt_id == m.WorkflowAttempt.id).where(
            _dispatches.c.root_id == root_id, m.WorkflowAttempt.sent.is_(True)))}
    for attempt in (*data["attempts"], *(a for step in data["steps"] for a in step["attempts"])):
        attempt["attempt_id"] = attempt["request_id"]
        old = bounds.get(attempt["request_id"])
        if old and attempt["cost_usd_nano"] is None:
            attempt["reserved_cost_usd_nano"] = old.upper_cost
        if old and attempt["total_tokens"] is None:
            attempt["reserved_tokens"] = old.upper_tokens
    policy = FilePolicy()
    for step in data["steps"]:
        try:
            policy.check_text(step.get("answer") or "", "ответ")
        except ValueError:
            step["answer"] = None
    return json.loads(json.dumps(data, default=str))


def chain_cancel(db, kind, root_id):
    cid = root_id
    if kind == "review":
        row = _review(db, root_id)
        if row.finished_at or row.cancel_requested:
            return
        item = _current(row, _children(db, root_id))
        cid = item.child_run_id if item else None
    running = False
    if cid:
        run = WorkflowRunner._run(db, cid)
        running = run.owner is not None
        if run.status != "COMPLETED":
            run.cancel_requested = True
            if not running and run.status != "UNKNOWN":
                run.status, run.error_code = "CANCELLED", "cancel_requested"
    if kind == "review":
        fields = dict(cancel_requested=True)
        if not running:
            fields.update(status="UNKNOWN" if row.status == "UNKNOWN" else "CANCELLED",
                          finished_at=m.utc_now(), error_code="cancel_requested")
        db.execute(_reviews.update().where(_reviews.c.review_id == root_id).values(**fields))
    db.flush()


def _recover_run(db, run):
    """Только после доказанного завершения владельца; передача здесь невозможна."""
    run.owner = None
    steps = WorkflowRunner._steps(db, run.id)
    for step in steps:
        if step.status == "COMPLETED":
            continue
        attempt = db.scalar(sa.select(m.WorkflowAttempt).where(m.WorkflowAttempt.step_id == step.id)
                            .order_by(m.WorkflowAttempt.position.desc()).limit(1))
        if not attempt:
            break
        request = db.get(m.LLMRequest, attempt.id)
        if request is not None and request.session_id != run.session_id:
            raise CoordinationError("foreign_request")
        if request and (request.status == "COMPLETED" or
                        (request.status == "FAILED" and attempt.sent and attempt.status in ("READY", "RUNNING"))):
            WorkflowRunner._record_result(db, run, step.id, attempt.id)
            if request.status == "COMPLETED":
                outcome = "completed"
            elif (request.error_code or "").startswith("http_429_"):
                outcome = "rate_limited"
            else:
                outcome = "unknown" if attempt.status == "UNKNOWN" else "failed"
        elif attempt.status in ("READY", "RUNNING"):
            if request and request.status in ("PENDING", "RUNNING"):
                request.status = "INTERRUPTED"
                request.finished_at = m.utc_now()
                request.error_code = "outcome_unknown" if attempt.sent else "before_send"
            attempt.status = "UNKNOWN" if attempt.sent else "NOT_SENT"
            attempt.error_code = "outcome_unknown" if attempt.sent else "before_send"
            step.status = "UNKNOWN" if attempt.sent else "FAILED"
            outcome = "unknown" if attempt.sent else "not_sent"
        else:
            break
        db.execute(_dispatches.update().where(_dispatches.c.attempt_id == attempt.id).values(
            outcome=outcome, finished_at=sa.func.coalesce(_dispatches.c.finished_at, m.utc_now())))
        if step.status != "COMPLETED":
            run.status, run.error_code = step.status, attempt.error_code
            break
    if steps and all(step.status == "COMPLETED" for step in steps):
        run.status, run.error_code = "COMPLETED", None
    elif run.cancel_requested and run.status != "UNKNOWN":
        run.status, run.error_code = "CANCELLED", "cancel_requested"
    elif run.status in ("READY", "RUNNING"):
        run.status = "FAILED"
        run.error_code = ("interrupted_between_attempts" if any(s.status == "COMPLETED" for s in steps)
                          else "before_send")
    db.flush()


def chain_recover(db, kind, root_id):
    if kind == "workflow":
        run = WorkflowRunner._run(db, root_id)
        _recover_run(db, run)
        status = run.status
    else:
        row, children = _review(db, root_id), _children(db, root_id)
        item = _current(row, children)
        if not row.finished_at and item:
            run = WorkflowRunner._run(db, item.child_run_id)
            _recover_run(db, run)
            if run.status == "COMPLETED" and not row.cancel_requested:
                try:
                    _inputs(db, _root(db, root_id), row, children)
                    _apply(db, row, item, run)
                except (CoordinationError, InputError):
                    _update(db, root_id, status="PAUSED", error_code="input_unavailable")
            elif run.status == "UNKNOWN":
                _update(db, root_id, status="UNKNOWN", error_code="outcome_unknown")
            elif run.status == "FAILED":
                _update(db, root_id, status="PAUSED", error_code=run.error_code)
        row = _review(db, root_id)
        status = row.status
        if not row.finished_at and status != "UNKNOWN":
            status = "CANCELLED" if row.cancel_requested else "PAUSED"
            _update(db, root_id, status=status, error_code=row.error_code or "before_send",
                    finished_at=m.utc_now() if row.cancel_requested else None)
    return {"COMPLETED": "completed", "CANCELLED": "cancelled", "UNKNOWN": "unknown",
            "PAUSED": "paused"}.get(status, "interrupted")


def _resume_guard(db, runner, rid, kind, digest, unknown):
    root = _root(db, rid)
    if root.kind != kind or root.cancel_requested:
        raise CoordinationError("resume_not_allowed")
    ids = (rid,)
    if kind == "review":
        row, children = _review(db, rid), _children(db, rid)
        if row.cancel_requested or row.finished_at or row.status in ("COMPLETED", "CANCELLED", "RUNNING"):
            raise CoordinationError("resume_not_allowed")
        if row.candidate_hash != digest:
            raise CoordinationError("candidate_changed")
        template, content = _inputs(db, root, row, children)
        item = _current(row, children)
        ids = tuple(child.child_run_id for child in children)
        cid = item.child_run_id if item else None
        definition = _child_definition(template, row.action, content)
        if item and (item.applied_at or item.candidate_hash != digest
                     or definition != _definition(runner._run(db, cid))):
            raise CoordinationError("plan_changed")
        name = row.action
    else:
        cid = rid
        template = _definition(runner._run(db, cid))
        if digest is not None or _plan_hash(template) != root.plan_fingerprint:
            raise CoordinationError("plan_changed")
        name = next((s.name for s in runner._steps(db, cid) if s.status != "COMPLETED"), None)
    if cid:
        run = runner._run(db, cid)
        if run.project_id != root.project_id or run.cancel_requested or run.owner or run.started_clock != root.started_clock:
            raise CoordinationError("resume_not_allowed")
        if run.status == "COMPLETED":
            if kind != "review" or unknown:
                raise CoordinationError("resume_not_allowed")
            return  # Осталась лишь локальная фиксация результата.
    pending = _unknown(db, cid) if cid else None
    if pending != unknown:
        raise CoordinationError("outcome_unknown" if pending else "retry_not_allowed")
    if root.limits != template["limits"] or not name:
        raise CoordinationError("plan_changed")
    limits = WorkflowLimits(**root.limits)
    elapsed = runner.clock() - root.started_clock
    if limits.max_seconds is not None and (not math.isfinite(elapsed) or elapsed < 0
                                           or limits.max_seconds - elapsed < 1):
        raise CoordinationError("time_limit")
    try:
        runner._validate_prepared(template, runner._project(db, root.project_id))
        runner._check_budget(db, ids, limits, *template["bounds"][name])
    except WorkflowStop as exc:
        raise CoordinationError(exc.code) from None
    except (InputError, OSError):
        raise CoordinationError("plan_changed") from None


def _resume(coordinator, runner, scope, rid, command, revision, digest, unknown, execute, *, sync=False):
    intent = _hash([scope, rid, revision, digest, unknown])

    def register(db):
        _resume_guard(db, runner, rid, scope["kind"], digest, unknown)

    return coordinator.resume(rid, command, revision, intent, register, execute, **scope,
                              unknown_attempt_id=unknown, sync=sync)


def _sync_scope(db, coordinator, rid, kind):
    root = _root(db, rid)
    if root.kind != kind or root.source_session_id is not None or coordinator.owner_id != root.owner_id:
        raise InputError("Нельзя управлять дочерней цепочкой или чужой операцией.")
    return dict(project_id=root.project_id, session_id=None, kind=kind), root.revision


def start_sync(runner, rid, pid, definition, started, review=None, intent=None):
    coordinator = Coordinator(runner.client)
    kind = "review" if review else "workflow"
    plan = _plan_hash(definition, review)
    try:
        coordinator.run_sync(rid, kind, pid, None, intent or plan, plan,
                             _register(runner, rid, pid, definition, started, review),
                             lambda lease: _execute(runner, kind, lease),
                             limits=definition["limits"], started_clock=started,
                             deadline_at=_deadline(coordinator, runner, definition, started))
    except CoordinationError as exc:
        if exc.code != "uuid_conflict" or not coordinator.replay(
                rid, intent or plan, project_id=pid, session_id=None, kind=kind):
            raise
    with runner.factory() as db:
        return _review_result(db, rid) if review else _result(db, rid)


def resume_sync(runner, rid, kind, command, revision, retry_unknown, attempt_id, digest=None):
    if bool(retry_unknown) != (attempt_id is not None):
        raise InputError("Повтор требует явного согласия и UUID неопределённой попытки.")
    coordinator = Coordinator(runner.client)
    with runner.factory() as db:
        scope, actual = _sync_scope(db, coordinator, rid, kind)
    _resume(coordinator, runner, scope, rid, parse_id(command, "command_id") if command else uuid4(),
            actual if revision is None else revision, digest, parse_id(attempt_id, "attempt_id") if attempt_id else None,
            lambda lease: _execute(runner, kind, lease), sync=True)
    with runner.factory() as db:
        return _review_result(db, rid) if kind == "review" else _result(db, rid)


def cancel_sync(runner, rid, kind="workflow"):
    coordinator = Coordinator(runner.client)
    with runner.factory() as db:
        scope, _ = _sync_scope(db, coordinator, rid, kind)
    coordinator.cancel(rid, **scope)
    with runner.factory() as db:
        return _review_result(db, rid) if kind == "review" else _result(db, rid)


def _project_step(step, dependencies):
    fields = asdict(step)
    for key in ("endpoint", "fingerprint"):
        fields.pop(key)
    return dict(fields, depends_on=dependencies)


class ChainService:
    """Явная область Web; всё решение о допуске остаётся в ядре."""

    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.client = coordinator.client

    def _runner(self):
        return WorkflowRunner(self.client._database, base_dir=self.client.base_dir,
                              provider_factory=self.client._provider_factory,
                              clock=lambda: self.coordinator.now().timestamp())

    def definitions(self, project_id):
        with self.client.unit_of_work() as work:
            if work.projects.get(project_id) is None:
                raise CoordinationError("not_found", 404)
        items = []
        directory = self.client.base_dir / "workflows"
        if directory.is_dir():
            directory = FilePolicy().require(directory, directory=True)
            for path in sorted(directory.glob("*.yaml")):
                try:
                    spec = WorkflowSpec.load(self.client.base_dir, path.stem)
                except (OSError, ValueError):
                    continue
                steps = [{k: v for k, v in asdict(step).items() if k != "task"} for step in spec.steps]
                items.append(dict(name=path.stem, steps=steps))
        return {"items": items}

    def _prepare(self, runner, scope, operation_id, did, revision, draft):
        coordinator = self.coordinator
        stored = coordinator.get_draft(did, **scope)
        if stored["payload"] != draft:
            raise CoordinationError("draft_changed")
        with coordinator.transaction(False) as (work, db):
            coordinator._open(db, did, revision, scope)
            history = coordinator._session(work, **scope)
        data, pid = draft["input"], scope["project_id"]
        files = []
        if data.get("file_ids"):
            catalog = self.client._project_files(pid)
            for key in data["file_ids"]:
                item, _ = catalog._get(parse_id(key, "file_id"))
                catalog._verify(item)
                files.append(item)
        limits = dict(data.get("limits") or {})
        if draft["limit_nano"] is not None:
            cap = limits.get("max_cost_usd_nano")
            limits["max_cost_usd_nano"] = min(cap, draft["limit_nano"]) if cap is not None else draft["limit_nano"]
        args = (pid, data["task"], [file.path for file in files], data.get("model"),
                data.get("context", "default"), data.get("preset"))
        routes = dict(role_profiles=data.get("role_profiles"), step_profiles=data.get("step_profiles"),
                      allow_external_profiles=data.get("allow_external_profiles", ()))
        review = None
        if scope["kind"] == "workflow":
            spec = WorkflowSpec.load(self.client.base_dir, data["spec"])
            _, definition, previews = runner._prepare(spec, *args, WorkflowLimits(**limits), **routes)
            definition["registered_spec"] = data["spec"]
            steps = [_project_step(p, s.depends_on) for s, p in zip(spec.steps, previews, strict=True)]
        elif scope["kind"] == "review":
            review = dict(max_corrections=data.get("max_corrections", 1), tool=None)
            _, definition, previews = ReviewRunner(runner)._prepare(
                pid, data["task"], data["criteria"], data["candidate"], *args[2:],
                review["max_corrections"], WorkflowLimits(**limits), None, **routes, cli_inputs=())
            steps = [_project_step(p, p.pending_inputs) for p in previews]
        else:
            raise CoordinationError("invalid_kind", 422)
        if definition["files"] != [[file.path, file.sha256] for file in files]:
            raise CoordinationError("inputs_changed")
        definition["draft_hash"] = _hash([scope, history, draft])
        plan = dict(steps=steps, limits=definition["limits"])
        if review:
            plan.update(candidate_sha256=_digest(data["candidate"]), max_corrections=review["max_corrections"])
        costs = [step.upper_cost_usd_nano for step in previews]
        upper = None if None in costs else sum(costs)
        if upper is not None and upper >= 2**63:
            upper = None
        target = PreviewTarget(coordinator.owner_id, operation_id=operation_id, draft_id=did,
                               draft_revision=revision, session_revision=history, **scope,
                               plan_fingerprint=_plan_hash(definition, review), upper_cost_usd_nano=upper)
        return target, plan, definition, review

    def preview(self, *, project_id, session_id, kind, operation_id, draft_id, draft_revision, payload,
                mode=None, threshold_nano=None, limit_nano=None):
        scope = dict(project_id=project_id, session_id=session_id, kind=kind)
        draft = dict(input=payload, mode=mode, threshold_nano=threshold_nano, limit_nano=limit_nano)
        with self._runner() as runner:
            target, plan, _, _ = self._prepare(runner, scope, operation_id, draft_id, draft_revision, draft)
            preview = self.coordinator.issue(target)
        return dict(preview_id=preview.id, expires_at=preview.expires_at, session_revision=target.session_revision,
                    plan_fingerprint=target.plan_fingerprint, plan=plan, reason="confirmation_required")

    def _execute(self, kind):
        def execute(lease):
            with self._runner() as runner:
                return _execute(runner, kind, lease)
        return execute

    def submit(self, *, project_id, session_id, kind, operation_id, draft_id, draft_revision, payload,
               session_revision, preview_id=None, confirmed=False, mode=None, threshold_nano=None, limit_nano=None):
        coordinator = self.coordinator
        scope = dict(project_id=project_id, session_id=session_id, kind=kind)
        draft = dict(input=payload, mode=mode, threshold_nano=threshold_nano, limit_nano=limit_nano)
        intent = _hash([scope, draft, session_revision])
        previous = coordinator.replay(operation_id, intent, draft_id=draft_id, draft_revision=draft_revision, **scope)
        if previous is not None:
            return previous
        started = coordinator.now().timestamp()
        with self._runner() as runner:
            target, plan, definition, review = self._prepare(runner, scope, operation_id, draft_id, draft_revision, draft)
            if session_revision != target.session_revision:
                raise CoordinationError("plan_changed")
            if any(step["blocked"] for step in plan["steps"]):
                raise CoordinationError("external_not_allowed", 403)
            try:
                runner._check_budget(None, (), WorkflowLimits(**definition["limits"]),
                                     *next(iter(definition["bounds"].values())))
            except WorkflowStop as exc:
                raise CoordinationError(exc.code, 403) from None
            return coordinator.accept(target, intent, preview_id, confirmed,
                                      _register(runner, operation_id, project_id, definition, started, review),
                                      self._execute(kind), limits=definition["limits"], started_clock=started,
                                      deadline_at=_deadline(coordinator, runner, definition, started))

    def resume(self, *, project_id, session_id, kind, operation_id, command_id, revision,
               unknown_attempt_id=None, candidate_sha256=None):
        scope = dict(project_id=project_id, session_id=session_id, kind=kind)
        with self._runner() as runner:
            return _resume(self.coordinator, runner, scope, operation_id, command_id, revision,
                           candidate_sha256, unknown_attempt_id, self._execute(kind))

    def report(self, *, project_id, session_id, kind, operation_id):
        return self.coordinator.status(operation_id, project_id=project_id, session_id=session_id, kind=kind)
