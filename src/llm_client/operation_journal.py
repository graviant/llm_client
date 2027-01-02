"""Атомарные переходы общего журнала операций. Не зависит от HTTP."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from time import sleep
from uuid import uuid4

import sqlalchemy as sa

from .storage.coord_schema import metadata_for
from .storage.entities import RequestStatus as Status
from .storage.models import LLMRequest, WorkflowRun, WorkflowStep, WorkflowAttempt


_tables = metadata_for(False).tables
ids, drafts, bindings, roots, intervals, dispatches, grants, slots = (
    _tables["op_" + name] for name in
    ("ids", "drafts", "bindings", "roots", "intervals", "dispatches", "retry_grants", "model_slots"))
_current = ContextVar("operation_lease", default=None)


def current_lease():
    return _current.get()


class CoordinationError(ValueError):
    def __init__(self, code, status=409):
        self.code, self.status = code, status
        super().__init__(code)


def utcnow():
    return datetime.now(timezone.utc)


def row(db, table, **keys):
    return db.execute(sa.select(table).filter_by(**keys)).mappings().one_or_none()


def insert(db, table, **values):
    db.execute(table.insert().values(**values))


def change(db, table, where, **values):
    result = db.execute(table.update().filter_by(**where).values(**values))
    if result.rowcount != 1:
        raise CoordinationError("ownership_lost")


def check_reservation(db, request):
    """Обратная сторона резерва: прямая запись не обходит занятую сессию."""
    if row(db, intervals, source_session_id=request.session_id, finished_at=None):
        raise CoordinationError("session_busy")
    service = db.scalar(sa.select(WorkflowRun.id).where(WorkflowRun.session_id == request.session_id))
    lease = current_lease()
    if service is not None:
        if lease is None or lease.kind == "request":
            raise CoordinationError("service_session")
        lease.check(db)
        if not row(db, dispatches, **lease.key, step_attempt_id=request.id, outcome="prepared"):
            raise CoordinationError("invalid_attempt")
        run = db.scalar(sa.select(WorkflowStep.run_id).join(
            WorkflowAttempt, WorkflowAttempt.step_id == WorkflowStep.id).where(WorkflowAttempt.id == request.id))
        if run != service:
            raise CoordinationError("invalid_attempt")
    elif not db.info.get("registering_root") == request.id:
        if db.get(LLMRequest, request.id) is None:
            raise CoordinationError("registration_required")


def ensure_free(db, session_id):
    if session_id is None:
        return
    if (row(db, intervals, source_session_id=session_id, finished_at=None)
            or db.scalar(sa.select(LLMRequest.id).where(LLMRequest.session_id == session_id,
                                                        LLMRequest.status.in_(("PENDING", "RUNNING"))))
            or db.scalar(sa.select(WorkflowRun.id).where(WorkflowRun.session_id == session_id))):
        raise CoordinationError("session_busy")


def close_interval(db, interval, outcome, now, error=None):
    key = dict(root_id=interval.root_id, generation=interval.generation)
    change(db, intervals, dict(**key, holder=interval.holder, finished_at=None),
           finished_at=now, outcome=outcome, error_code=error)
    db.execute(slots.delete().filter_by(**key))
    db.execute(grants.update().filter_by(**key, state="armed").values(state="revoked"))
    change(db, roots, dict(root_id=interval.root_id), revision=roots.c.revision + 1)


def stop_request(work, rid, status, now, error):
    state = work.requests.get(rid)
    if state and state.status in (Status.PENDING, Status.RUNNING):
        if not work.requests.transition(state.status, replace(
                state, status=status, finished_at=now, error_code=error)):
            raise CoordinationError("ownership_lost")


def remaining(db, rid, limit):
    """Резерв семейства retry. NULL без границы не превращается в ноль."""
    if limit is None:
        return "unlimited"
    if type(limit) is not int or not 0 <= limit < 2**63:
        raise CoordinationError("invalid_limit", 422)
    if rid is None:
        return limit
    while True:
        parent = row(db, roots, root_id=rid)
        if not parent:
            raise CoordinationError("not_found", 404)
        prior = parent.limits.get("limit_nano")
        if prior is not None:
            limit = min(prior, limit)
        if parent.retry_of is None:
            break
        rid = parent.retry_of
    family = sa.select(roots.c.root_id).where(roots.c.root_id == rid).cte(recursive=True)
    family = family.union_all(sa.select(roots.c.root_id).where(roots.c.retry_of == family.c.root_id))
    for item in db.execute(sa.select(dispatches).where(
            dispatches.c.root_id.in_(sa.select(family.c.root_id)))).mappings():
        if item.actual_cost is None and item.outcome in ("not_sent", "rejected", "rate_limited"):
            continue
        cost = item.actual_cost if item.actual_cost is not None else item.upper_cost
        if cost is None:
            return None
        limit -= cost
    if limit < 0:
        raise CoordinationError("cost_limit", 403)
    return limit


class Lease:
    """Полномочия одного захвата. Дети наследуют его, но не завершают корень."""

    def __init__(self, coordinator, root, interval, unknown_attempt_id=None):
        self.coordinator, self.root_id, self.kind = coordinator, root.root_id, root.kind
        self.session_id = root.source_session_id
        self.channel = interval.channel
        self.generation, self.holder = interval.generation, interval.holder
        self.key = dict(root_id=self.root_id, generation=self.generation)
        self.unknown_attempt_id = unknown_attempt_id
        self._prior = {}
        self._model = None
        self._attempt = None
        self.waited = False
        self._limits = root.limits
        self._now = coordinator.now
        self._started = coordinator.monotonic()
        self._deadline = interval.execution_deadline
        self._seconds = ((self._deadline - interval.started_at).total_seconds()
                         if self._deadline is not None else None)

    def owned(self, db):
        interval = row(db, intervals, **self.key, holder=self.holder, finished_at=None)
        if not interval or interval.dispatcher_instance != self.coordinator.instance:
            raise CoordinationError("ownership_lost")
        return interval

    def check(self, db=None):
        if db is None:
            with self.coordinator.transaction(False) as (_, db):
                return self.check(db)
        self.owned(db)
        root = row(db, roots, root_id=self.root_id)
        if root.cancel_requested:
            raise CoordinationError("cancelled")
        now = self._now()
        times = [(d - now).total_seconds() for d in (root.deadline_at, self._deadline) if d]
        if self._seconds is not None:
            times.append(self._seconds - (self.coordinator.monotonic() - self._started))
        if times and min(times) <= 0:
            raise CoordinationError("execution_timeout")
        return min(times) if times else None

    def cancelled(self):
        try:
            self.check()
        except CoordinationError:
            return True
        return False

    def acquire(self, profile):
        from .workflow_routing import _destination
        from urllib.parse import urlsplit
        _, external = _destination(profile.base_url)
        if external:
            self.check()
            return
        url = urlsplit(profile.base_url)
        port = url.port or (443 if url.scheme == "https" else 80)
        key = sha256(f"loopback:{port}/{profile.model.casefold()}".encode()).hexdigest()
        while True:
            with self.coordinator.transaction() as (_, db):
                self.check(db)
                if not row(db, slots, model_key=key, slot_no=1):
                    insert(db, slots, model_key=key, slot_no=1, **self.key)
                    self._model = key
                    return
            self.waited = True
            sleep(0.025)

    def release(self):
        if self._model:
            with self.coordinator.transaction() as (_, db):
                self.owned(db)
                db.execute(slots.delete().filter_by(**self.key, model_key=self._model))
            self._model = None

    def _consume(self, db, attempt_id, prior_id):
        if prior_id is not None:
            change(db, grants, dict(**self.key, state="armed", unknown_attempt_id=prior_id),
                   used_by=attempt_id, state="used")

    def dispatch(self, profile, verify):
        if self._model is None:
            self.acquire(profile)
        verify()
        with self.coordinator.transaction() as (_, db):
            left = self.check(db)
            if self._model and not row(db, slots, **self.key, model_key=self._model):
                raise CoordinationError("ownership_lost")
            if self._attempt is not None:
                raise CoordinationError("outcome_unknown")
            request = db.get(LLMRequest, self.root_id)
            if not request or request.session_id != self.session_id or request.status != Status.RUNNING.value:
                raise CoordinationError("ownership_lost")
            upper = self._limits.get("upper_cost")
            balance = remaining(db, self.root_id, self._limits.get("limit_nano"))
            if balance != "unlimited" and (balance is None or upper is None or upper > balance):
                raise CoordinationError("cost_limit", 403)
            ordinal = 1 + db.scalar(sa.select(sa.func.count()).select_from(dispatches).filter_by(**self.key))
            attempt_id = uuid4()
            insert(db, ids, id=attempt_id, role="request_attempt")
            insert(db, dispatches, **self.key, attempt_id=attempt_id, request_id=self.root_id,
                   ordinal=ordinal, outcome="dispatch_intent", dispatch_at=self._now(),
                   upper_tokens=self._limits.get("upper_tokens"), upper_cost=upper)
            if ordinal == 1:
                self._consume(db, attempt_id, self.unknown_attempt_id)
        self._attempt = attempt_id
        return left

    def rate_limited(self):
        if self._attempt:
            with self.coordinator.transaction() as (_, db):
                self.owned(db)
                change(db, dispatches, dict(**self.key, attempt_id=self._attempt, outcome="dispatch_intent"),
                       outcome="rate_limited", finished_at=self._now())
                db.execute(slots.delete().filter_by(**self.key))
            self._model = self._attempt = None

    def open_attempt(self, db):
        return row(db, dispatches, **self.key, outcome="dispatch_intent", finished_at=None)

    def started(self, db):
        # Подписчик сразу читает снимок. До COMMIT он ещё увидел бы PENDING.
        if self.kind == "request":
            self._after_commit(db, "status", Status.RUNNING.value)

    def finish(self, db, state):
        interval = self.owned(db)
        if self.kind != "request":
            return
        now = self._now()
        attempt = self.open_attempt(db)
        if attempt:
            uncertain = state.error_code in ("provider_error", "completion_error") or state.status == Status.INTERRUPTED
            outcome = "unknown" if uncertain else ("completed" if state.status == Status.COMPLETED else "failed")
            change(db, dispatches, dict(**self.key, attempt_id=attempt.attempt_id, outcome="dispatch_intent"),
                   outcome=outcome, finished_at=now, actual_cost=state.stats.cost_usd_nano,
                   actual_tokens=state.stats.total_tokens)
        close_interval(db, interval, state.status.value.lower(), now, state.error_code)
        self._after_commit(db, "usage", state.status.value, total_tokens=state.stats.total_tokens,
                           cost_usd_nano=state.stats.cost_usd_nano, elapsed_ms=state.stats.elapsed_ms)

    def _after_commit(self, db, event, status, **fields):
        if self.channel == "web":
            sa.event.listen(db, "after_commit",
                            lambda _: self.coordinator._emit(self.root_id, event, status,
                                                             generation=self.generation, **fields),
                            once=True)

    def bind_step(self, db, attempt, prior_id=None):
        self.check(db)
        db.flush()
        insert(db, ids, id=attempt.id, role="step_attempt")
        insert(db, dispatches, **self.key, attempt_id=attempt.id, step_attempt_id=attempt.id, ordinal=1)
        if prior_id:
            if prior_id != self.unknown_attempt_id or db.get(WorkflowAttempt, prior_id).step_id != attempt.step_id:
                raise CoordinationError("retry_not_allowed")
            self._prior[attempt.id] = prior_id

    def bind_request(self, db, rid):
        self.check(db)
        change(db, dispatches, dict(**self.key, step_attempt_id=rid, request_id=None,
                                   outcome="prepared"), request_id=rid)

    def step_dispatch(self, db, attempt, route):
        left = self.check(db)
        if not route.get("external") and (not self._model or not row(db, slots, **self.key, model_key=self._model)):
            raise CoordinationError("model_busy")
        change(db, dispatches, dict(**self.key, step_attempt_id=attempt.id, request_id=attempt.id,
                                   outcome="prepared", dispatch_at=None),
               dispatch_at=self._now(), outcome="dispatch_intent")
        self._consume(db, attempt.id, self._prior.get(attempt.id))
        self._after_commit(db, "step_started", "RUNNING",
                           step=db.get(WorkflowStep, attempt.step_id).position, attempt=attempt.position)
        return left

    def step_settle(self, db, attempt):
        self.owned(db)
        result = {"COMPLETED": "completed", "UNKNOWN": "unknown", "NOT_SENT": "not_sent",
                  "FAILED": "failed"}[attempt.status]
        if (attempt.error_code or "").startswith("http_429"):
            result = "rate_limited"
        change(db, dispatches, dict(**self.key, step_attempt_id=attempt.id, finished_at=None),
               outcome=result, finished_at=self._now())
        self._after_commit(db, "step_completed", attempt.status,
                           step=db.get(WorkflowStep, attempt.step_id).position, attempt=attempt.position,
                           total_tokens=attempt.actual_tokens, cost_usd_nano=attempt.actual_cost)
