"""Регистрация, захват и восстановление операций Python, CLI и локального окна."""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

import sqlalchemy as sa

from .confirmation import Preview, PreviewTarget, confirmation_decision, confirmation_mode
from .file_policy import ContextChanged
from .operation_journal import (
    CoordinationError, Lease, _current, bindings, change, check_reservation, close_interval,
    current_lease, dispatches, drafts, ensure_free, grants, ids, insert, intervals, remaining,
    roots, row, stop_request, utcnow,
)
from .operations import _fingerprint, intent_fingerprint
from .storage.entities import RequestStatus as Status
from .storage.repositories import StorageConflict


def _scope(target):
    return dict(project_id=target.project_id, session_id=target.session_id, kind=target.kind)


def _comparison(request, prepared, threshold, limit):
    """Сравнить категории, не сохраняя прежние пути, фрагменты и тексты."""
    plan = prepared.plan
    parts = {
        "получатель": (plan.profile, plan.provider, plan.model, plan.base_url, prepared.external),
        "инструкция": (plan.prompt_name, plan.instruction_sha256),
        "файлы": (request.no_files, tuple(plan.files), plan.source_hashes, plan.file_ranges),
        "поиск и фрагменты": (request.search, request.search_all_sessions, request.search_limit,
                              request.search_pin, request.search_exclude,
                              sorted((str(d.chunk_id), d.text_sha256) for d in plan.search.decisions
                                     if d.included) if plan.search else None),
        "история и сжатие": (request.include_history, request.history_summary, request.history_summary_level),
        "параметры генерации": (plan.preset, plan.parameters, plan.stream),
        "окно, резерв и лимиты": (plan.context, plan.context_window, plan.max_output,
                                   prepared.upper_cost_usd_nano, threshold, limit),
    }
    return tuple((name, _fingerprint("display-v1", value=value)) for name, value in parts.items())


def _process_start(pid):
    import psutil
    return datetime.fromtimestamp(psutil.Process(pid).create_time(), timezone.utc)


def _lost(pid, start):
    import psutil
    try:
        return _process_start(pid) != start
    except psutil.NoSuchProcess:
        return True
    except (psutil.Error, OSError):
        return False


def _recent(mapping, key, value, maximum=256):
    mapping[key] = value
    mapping.move_to_end(key)
    while len(mapping) > maximum:
        mapping.popitem(last=False)


class Coordinator:
    """Исполняемые снимки живут только у принявшего процесса. Истина о приёме в БД."""

    def __init__(self, client, *, workers=2, waiting=10, queue_timeout=300,
                 execution_timeout=None, now=utcnow, monotonic=time.monotonic, owner_id=None):
        from .storage.database import is_coordinated
        self.client = client
        self.instance = uuid4()
        self.owner_id = owner_id or uuid5(NAMESPACE_URL, "llmc:local:" + str(Path.home()).casefold())
        self.now, self.monotonic = now, monotonic
        self.workers, self.waiting = workers, waiting
        self.queue_timeout, self.execution_timeout = queue_timeout, execution_timeout
        self._lock = RLock()
        self._drafts, self._previews, self._confirmed, self._queries = (OrderedDict() for _ in range(4))
        self._jobs = {}
        self._closed = False
        self.publish = None
        with client.unit_of_work() as work:
            db = getattr(work.requests, "db", None)
            self.available = db is not None and is_coordinated(db)
        if self.available:
            self.process_start = _process_start(os.getpid())

    @contextmanager
    def transaction(self, write=True):
        if not self.available:
            raise CoordinationError("migration_required", 409)
        receipt = None
        try:
            with self.client.unit_of_work() as work:
                db = work.requests.db
                if write:
                    db.connection(execution_options={"coord_write": True})
                yield work, db
                if write:
                    receipt = db.info.get("interval_receipt")
                    work.commit()
        except Exception as exc:
            # После закрытия исходной транзакции различаем откат и потерю
            # подтверждения COMMIT. До выхода из _lock снимок ещё не выдан.
            if receipt:
                with self.transaction(False) as (_, check):
                    if row(check, intervals, **receipt):
                        return
            if isinstance(exc, (StorageConflict, sa.exc.IntegrityError)):
                raise CoordinationError("registration_conflict") from exc
            raise

    def _emit(self, rid, event, status, *, generation=1, **fields):
        if self.publish:
            try:
                self.publish(str(rid), event, dict(status=status, generation=generation, **fields))
            except Exception:
                # После COMMIT отказ подписчика не меняет судьбу операции.
                pass

    def _check(self, record, project_id, session_id, kind="request"):
        if (not record or record.owner_id != self.owner_id or record.project_id != project_id
                or record.source_session_id != session_id or record.kind != kind):
            raise CoordinationError("not_found", 404)
        return record

    @staticmethod
    def _session(work, project_id, session_id, kind="request"):
        info = work.sessions.get_info(session_id)
        if not info or info.project_id != project_id:
            raise CoordinationError("not_found", 404)
        return info.revision

    def remember_semantic(self, query, *, project_id, session_id):
        key = uuid4()
        with self._lock:
            _recent(self._queries, (project_id, session_id, key), deepcopy(query), 64)
        return key

    def semantic(self, semantic_id, *, project_id, session_id):
        with self._lock:
            query = self._queries.get((project_id, session_id, semantic_id))
            if query is None:
                raise CoordinationError("semantic_expired")
            return deepcopy(query)

    def create_draft(self, *, project_id, session_id, kind="request", payload=None):
        did = uuid4()
        with self._lock:
            with self.transaction() as (work, db):
                self._session(work, project_id, session_id)
                insert(db, drafts, draft_id=did, owner_id=self.owner_id, project_id=project_id,
                       source_session_id=session_id, kind=kind)
            _recent(self._drafts, did, (0, deepcopy(payload)))
            return self.get_draft(did, project_id=project_id, session_id=session_id, kind=kind)

    def get_draft(self, draft_id, **scope):
        with self._lock, self.transaction(False) as (work, db):
            draft = self._check(row(db, drafts, draft_id=draft_id), **scope)
            version, payload = self._drafts.get(draft_id, (None, None))
            preview = self._previews.get(draft_id)
            return dict(draft_id=draft_id, draft_revision=draft.revision, state=draft.state,
                        preview_required=draft.preview_required, project_id=draft.project_id,
                        session_id=draft.source_session_id, kind=draft.kind,
                        session_revision=self._session(work, **scope),
                        payload=deepcopy(payload) if version == draft.revision else None,
                        preview_id=preview.id if preview and version == draft.revision else None)

    def _open(self, db, did, revision, scope, payload=None):
        draft = self._check(row(db, drafts, draft_id=did), **scope)
        binding = row(db, bindings, draft_id=did, draft_revision=revision)
        if binding and binding.outcome == "preparation_cancelled":
            raise CoordinationError("preparation_cancelled")
        if draft.revision != revision or draft.state != "open":
            raise CoordinationError("draft_changed")
        if payload is not None and self._drafts.get(did) != (revision, payload):
            raise CoordinationError("draft_changed")
        return draft

    def edit_draft(self, draft_id, draft_revision, *, payload=None, **scope):
        with self._lock:
            with self.transaction() as (_, db):
                self._open(db, draft_id, draft_revision, scope)
                change(db, drafts, dict(draft_id=draft_id, revision=draft_revision, state="open"),
                       revision=draft_revision + 1)
            self._previews.pop(draft_id, None)
            _recent(self._drafts, draft_id, (draft_revision + 1, deepcopy(payload)))
            return self.get_draft(draft_id, **scope)

    def discard_draft(self, draft_id, draft_revision, **scope):
        with self._lock:
            with self.transaction() as (_, db):
                draft = self._check(row(db, drafts, draft_id=draft_id), **scope)
                if draft.state != "discarded" or draft.revision != draft_revision:
                    self._open(db, draft_id, draft_revision, scope)
                    change(db, drafts, dict(draft_id=draft_id, revision=draft_revision, state="open"),
                           state="discarded")
            self._forget(draft_id)
            return self.get_draft(draft_id, **scope)

    def _forget(self, did):
        self._drafts.pop(did, None)
        self._previews.pop(did, None)

    def issue(self, target):
        with self._lock:
            with self.transaction() as (work, db):
                self._open(db, target.draft_id, target.draft_revision, _scope(target))
                if self._session(work, **_scope(target)) != target.session_revision:
                    raise CoordinationError("plan_changed")
                change(db, drafts, dict(draft_id=target.draft_id, state="open",
                                        revision=target.draft_revision), preview_required=True)
                preview = Preview.issue(target, now=self.now())
            _recent(self._previews, target.draft_id, preview)
            return preview

    def _prepare(self, request, did, revision, mode, threshold, limit, file_ids, semantic_id, payload):
        scope = dict(project_id=request.project_id, session_id=request.session_id)
        with self.transaction(False) as (_, db):
            self._open(db, did, revision, scope, payload)
        if file_ids:
            catalog = self.client._project_files(request.project_id)
            request = replace(request, files=tuple(catalog._get(key)[0].path for key in file_ids))
        if semantic_id is not None:
            query = self.semantic(semantic_id, **scope)
            values = (payload or {}).get("input", {})
            for key, expected in (("embedding_profile", query.profile.name),
                                  ("search_mode", query.mode), ("search_rerank", query.rerank)):
                if values.get(key) is not None and values[key] != expected:
                    raise CoordinationError("semantic_expired")
            request = replace(request, semantic=query)
        if request.workflow_step or request.task_file is not None or request.new_session or request.embedding_profile:
            raise CoordinationError("invalid_request", 422)
        captured = []
        prepared = self.client._run(replace(deepcopy(request), dry_run=True), prepare_only=True,
                                    capture=captured.append)
        expected_revision = (payload or {}).get("input", {}).get("profile_revision")
        if expected_revision is not None:
            from .web_support import verify_profile
            verify_profile(self.client, request, expected_revision, prepared)
        if mode is None or threshold is None:
            from .web_support import load_preference
            pref = load_preference(self.client, prepared.plan.profile_fingerprint) or {}
            if mode is None:
                mode = pref.get("mode")
            if threshold is None:
                threshold = pref.get("threshold_nano")
        mode = confirmation_mode(prepared, current=mode)
        target = PreviewTarget.request(prepared, owner_id=self.owner_id, operation_id=request.request_id,
                                       draft_id=did, draft_revision=revision)
        target = replace(target, comparison=_comparison(request, prepared, threshold, limit),
                         plan_fingerprint=_fingerprint("approval-v1", plan=prepared.plan_fingerprint,
                         threshold=threshold, limit=limit, mode=mode),
                         adaptive_fingerprint=_fingerprint("scope-v1", scope=prepared.adaptive_fingerprint,
                                                           threshold=threshold, limit=limit))
        return request, prepared, captured[0], target, mode, threshold

    def preview(self, request, *, draft_id, draft_revision, mode=None, threshold_nano=None,
                limit_nano=None, file_ids=(), semantic_id=None, payload=None):
        request, prepared, data, target, mode, threshold = self._prepare(
            request, draft_id, draft_revision, mode, threshold_nano, limit_nano, file_ids, semantic_id, payload)
        last = self._confirmed.get(target.session_id)
        decision = confirmation_decision(target, now=self.now(), mode=mode, threshold_nano=threshold,
                                         previous_confirmation=last,
                                         history_continues=bool(last and target.session_revision == last.session_revision + 1),
                                         remaining_nano=limit_nano if limit_nano is not None else "unlimited")
        with self._lock:
            earlier = self._previews.get(draft_id)
            baseline = earlier.target if earlier else last
            preview = self.issue(target)
        changes = []
        if baseline:
            prior = dict(baseline.comparison)
            changes = [key for key, value in target.comparison if prior.get(key) != value]
            expected = baseline.session_revision + (0 if earlier else 1)
            if target.session_revision != expected:
                changes.append("ревизия диалога")
            if not changes and baseline.adaptive_fingerprint != target.adaptive_fingerprint:
                changes.append("конфигурация профиля, тарифа или источников")
        return dict(preview_id=preview.id, expires_at=preview.expires_at, session_revision=target.session_revision,
                    changes=changes,
                    prepared=prepared, messages=deepcopy(data.messages), reason=decision.reason, mode=mode,
                    plan_fingerprint=target.plan_fingerprint, action=decision.action)

    def _existing(self, db, operation_id, intent, scope, did, rev):
        existing = row(db, ids, id=operation_id)
        if existing:
            if existing.role in ("legacy", "command", "child_run", "request_attempt", "step_attempt"):
                raise CoordinationError("uuid_conflict")
            if existing.role == "cancelled_intent":
                binding = row(db, bindings, operation_id=operation_id)
                if not binding or binding.draft_id != did or binding.draft_revision != rev:
                    raise CoordinationError("uuid_conflict")
                self._check(row(db, drafts, draft_id=did), **scope)
                raise CoordinationError("preparation_cancelled")
            root = self._check(row(db, roots, root_id=operation_id), **scope)
            if root.intent_fingerprint != intent or (did and not row(
                    db, bindings, operation_id=operation_id, draft_id=did, draft_revision=rev)):
                raise CoordinationError("uuid_conflict")
            return True
        if did is not None:
            self._open(db, did, rev, scope)
        return False

    def replay(self, operation_id, intent, *, draft_id=None, draft_revision=None, **scope):
        with self.transaction(False) as (_, db):
            if not self._existing(db, operation_id, intent, scope, draft_id, draft_revision):
                return None
        return self.status(operation_id, **scope)

    def submit(self, request, *, draft_id, draft_revision, session_revision, mode=None, threshold_nano=None,
               limit_nano=None, preview_id=None, confirmed=False, retry_of=None, unknown_attempt_id=None,
               file_ids=(), semantic_id=None, payload=None):
        request = deepcopy(request)
        rid = request.request_id
        scope = dict(project_id=request.project_id, session_id=request.session_id)
        intent = _fingerprint("web-v1", request=intent_fingerprint(request, session_revision),
                              files=file_ids, semantic=semantic_id, mode=mode, threshold=threshold_nano,
                              limit=limit_nano, retry_of=retry_of, unknown=unknown_attempt_id,
                              semantic_options={k: v for k, v in (payload or {}).get("input", {}).items()
                                                if k in ("embedding_profile", "search_mode", "search_rerank",
                                                         "profile_revision")})
        prior = self.replay(rid, intent, **scope, draft_id=draft_id, draft_revision=draft_revision)
        if prior:
            return prior
        try:
            request, prepared, data, target, mode, threshold = self._prepare(
                request, draft_id, draft_revision, mode, threshold_nano, limit_nano, file_ids, semantic_id, payload)
        except (ValueError, OSError, KeyError) as error:
            prior = self.replay(rid, intent, **scope, draft_id=draft_id, draft_revision=draft_revision)
            if prior:
                return prior
            if preview_id and not isinstance(error, CoordinationError):
                raise CoordinationError("plan_changed") from None
            raise
        if target.session_revision != session_revision:
            prior = self.replay(rid, intent, **scope, draft_id=draft_id, draft_revision=draft_revision)
            if prior:
                return prior
            raise CoordinationError("plan_changed")

        def register(db):
            from .storage.repositories import SQLRequestRepository
            from .execution import pending_request
            db.info["registering_root"] = rid
            _, created = SQLRequestRepository(db).reserve(pending_request(data.request), self.now())
            if not created:
                raise CoordinationError("uuid_conflict")

        def execute(lease):
            self.client._run(replace(request, dry_run=False), accepted=prepared,
                             observer=lambda _: self._emit(rid, "status", "RUNNING"))
            return "completed"

        limits = dict(upper_cost=prepared.upper_cost_usd_nano, upper_tokens=prepared.upper_tokens,
                      limit_nano=limit_nano)
        return self.accept(target, intent, preview_id, confirmed, register, execute, limits=limits,
                           mode=mode, threshold=threshold, retry_of=retry_of, unknown_attempt_id=unknown_attempt_id)

    def _capacity(self, db):
        if self._closed:
            raise CoordinationError("dispatcher_closed", 503)
        count = db.scalar(sa.select(sa.func.count()).select_from(intervals).filter_by(
            dispatcher_instance=self.instance, channel="web", started_at=None, finished_at=None))
        if count >= self.waiting:
            raise CoordinationError("queue_full", 503)

    def _interval(self, db, rid, session_id, generation=1, *, sync=False, **command):
        now = self.now()
        insert(db, intervals, root_id=rid, generation=generation, source_session_id=session_id,
               dispatcher_instance=self.instance, pid=os.getpid(), process_started_at=self.process_start,
               queued_at=now, channel="python" if sync else "web",
               queue_deadline=None if sync or self.queue_timeout is None else now + timedelta(seconds=self.queue_timeout),
               **command)
        db.info["interval_receipt"] = dict(root_id=rid, generation=generation,
                                           dispatcher_instance=self.instance, holder=None,
                                           command_id=command.get("command_id"), finished_at=None)

    def _grant(self, db, rid, generation, original, attempt):
        possible = db.scalars(sa.select(dispatches.c.attempt_id).filter_by(root_id=original, outcome="unknown")).all()
        unresolved = [item for item in possible if not db.scalar(sa.select(grants.c.root_id).where(
            grants.c.unknown_attempt_id == item, grants.c.state.in_(("armed", "used"))))]
        if attempt is not None and attempt in unresolved:
            insert(db, grants, root_id=rid, generation=generation, unknown_attempt_id=attempt)
        elif possible or attempt is not None:
            if unresolved or attempt is not None or original != rid:
                raise CoordinationError("outcome_unknown")

    def reconcile_attempt(self, operation_id, attempt_id, *, project_id, session_id, kind="request",
                          actual_cost=None, actual_tokens=None):
        """Только доверенная сверка Python, не ввод из браузера. Не создаёт права повтора."""
        if actual_cost is None and actual_tokens is None:
            raise CoordinationError("missing_usage", 422)
        with self.transaction() as (_, db):
            self._check(row(db, roots, root_id=operation_id), project_id, session_id, kind)
            if kind in ("workflow", "review"):
                from .workflow_coord import reconcile_step
                return reconcile_step(db, operation_id, attempt_id,
                                      actual_cost=actual_cost, actual_tokens=actual_tokens)
            attempt = row(db, dispatches, root_id=operation_id, attempt_id=attempt_id)
            if not attempt or attempt.step_attempt_id or not attempt.finished_at:
                raise CoordinationError("attempt_not_found", 404)
            updates = {}
            for name, value in (("actual_cost", actual_cost), ("actual_tokens", actual_tokens)):
                if value is None:
                    continue
                if type(value) is not int or not 0 <= value < 2**63:
                    raise CoordinationError("invalid_usage", 422)
                if attempt[name] is None:
                    updates[name] = value
                elif attempt[name] != value:
                    raise CoordinationError("usage_conflict")
            if updates:
                change(db, dispatches, dict(attempt_id=attempt_id), **updates)
            return bool(updates)

    def _register(self, db, rid, project_id, session_id, kind, revision, intent, plan,
                  register, limits, started_clock, deadline_at, *, retry_of=None, sync=False):
        ensure_free(db, session_id)
        insert(db, ids, id=rid, role=kind)
        after = register(db)
        db.flush()
        insert(db, roots, root_id=rid, kind=kind, owner_id=self.owner_id, project_id=project_id,
               source_session_id=session_id, session_revision=revision, intent_fingerprint=intent,
               plan_fingerprint=plan, request_id=rid if kind == "request" else None, retry_of=retry_of,
               run_id=rid if kind == "workflow" else None, limits=limits or {},
               started_clock=started_clock, deadline_at=deadline_at)
        if callable(after):
            after(db)
            db.flush()
        self._interval(db, rid, session_id, sync=sync)

    def accept(self, target, intent, preview_id, confirmed, register, execute, *, limits=None,
               started_clock=None, deadline_at=None, mode="full", threshold=None, retry_of=None,
               unknown_attempt_id=None):
        rid, did, rev = target.operation_id, target.draft_id, target.draft_revision
        scope = _scope(target)
        if target.owner_id != self.owner_id:
            raise CoordinationError("not_found", 404)
        with self._lock:
            with self.transaction() as (work, db):
                duplicate = self._existing(db, rid, intent, scope, did, rev)
                if not duplicate:
                    draft = self._open(db, did, rev, scope)
                    if self._session(work, **scope) != target.session_revision:
                        raise CoordinationError("plan_changed")
                    limits = dict(limits or {})
                    if retry_of:
                        old = self._check(row(db, roots, root_id=retry_of), **scope)
                        previous = row(db, intervals, root_id=retry_of, generation=1)
                        if previous.outcome not in ("failed", "interrupted", "cancelled"):
                            raise CoordinationError("retry_not_allowed")
                        cap = old.limits.get("limit_nano")
                        if cap is not None:
                            value = limits.get("limit_nano")
                            limits["limit_nano"] = min(value, cap) if value is not None else cap
                    elif unknown_attempt_id:
                        raise CoordinationError("retry_not_allowed")
                    preview = self._previews.get(did)
                    last = self._confirmed.get(target.session_id)
                    decision = confirmation_decision(
                        target, now=self.now(), mode=mode, preview=preview,
                        confirmed_preview_id=preview_id if confirmed is True else None,
                        review_required=draft.preview_required or bool(unknown_attempt_id) or bool(preview_id),
                        threshold_nano=threshold, previous_confirmation=last,
                        history_continues=bool(last and target.session_revision == last.session_revision + 1),
                        remaining_nano=remaining(db, retry_of, limits.get("limit_nano")))
                    if decision.action == "deny":
                        raise CoordinationError(decision.reason, 403)
                    if decision.action != "satisfied":
                        code = decision.reason if decision.reason in ("plan_changed", "preview_expired") else "confirmation_required"
                        raise CoordinationError(code)
                    self._capacity(db)
                    self._register(db, rid, target.project_id, target.session_id, target.kind,
                                   target.session_revision, intent, target.plan_fingerprint, register,
                                   limits, started_clock, deadline_at, retry_of=retry_of)
                    if retry_of:
                        self._grant(db, rid, 1, retry_of, unknown_attempt_id)
                    self._seal(db, did, rev, rid, "accepted")
            if not duplicate:
                self._jobs[rid] = (execute, target if decision.reason == "confirmed" or mode == "adaptive" else None)
                self._forget(did)
                self._emit(rid, "status", "PENDING" if target.kind == "request" else "READY")
            return self.status(rid, **scope)

    def _seal(self, db, did, revision, rid, outcome):
        change(db, drafts, dict(draft_id=did, revision=revision, state="open"), state="sealed")
        insert(db, bindings, draft_id=did, draft_revision=revision, operation_id=rid, outcome=outcome)

    def status(self, operation_id, **scope):
        if not self.available:
            raise CoordinationError("not_found", 404)
        with self.transaction(False) as (work, db):
            if row(db, ids, id=operation_id, role="legacy"):
                raise CoordinationError("legacy", 404)
            root = self._check(row(db, roots, root_id=operation_id), **scope)
            interval = db.execute(sa.select(intervals).filter_by(root_id=operation_id).order_by(
                intervals.c.generation.desc()).limit(1)).mappings().one()
            latest = db.execute(sa.select(dispatches).filter_by(root_id=operation_id).order_by(
                dispatches.c.generation.desc(), dispatches.c.dispatch_at.desc(),
                dispatches.c.ordinal.desc()).limit(1)).mappings().first()
            now = self.now()
            if root.kind == "request":
                state = work.requests.get(operation_id)
                answer = work.requests.get_answer(operation_id) if state.status == Status.COMPLETED else None
                stats = {k: getattr(state.stats, k) for k in (
                    "prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens",
                    "elapsed_ms", "cost_usd_nano")}
                result = dict(status=state.status.value, answer=answer.content if answer else None,
                              error_code=state.error_code, stats=stats, finish_reason=state.finish_reason)
                if latest and latest.outcome == "unknown":
                    result.update(reserved_cost_usd_nano=latest.upper_cost if latest.actual_cost is None else None,
                                  reserved_tokens=latest.upper_tokens if latest.actual_tokens is None else None,
                                  reconciled_cost_usd_nano=latest.actual_cost,
                                  reconciled_tokens=latest.actual_tokens)
            else:
                from .workflow_coord import chain_status
                result = chain_status(db, root.kind, operation_id)
            result.update(operation_id=operation_id, kind=root.kind, project_id=root.project_id,
                          session_id=root.source_session_id, generation=interval.generation,
                          session_revision=self._session(work, **scope) if root.source_session_id else None,
                          revision=root.revision, cancel_requested=root.cancel_requested,
                          terminal=interval.finished_at is not None, queued_at=interval.queued_at,
                          started_at=interval.started_at, finished_at=interval.finished_at,
                          dispatch_at=latest.dispatch_at if latest else None,
                          unknown_attempt_id=result.get("unknown_attempt_id") or (
                              latest.attempt_id if latest and latest.outcome == "unknown" else None),
                          queue_ms=max(0, int(((interval.started_at or interval.finished_at or now)
                                              - interval.queued_at).total_seconds() * 1000)),
                          execution_ms=None if not interval.started_at else max(0, int(
                              ((interval.finished_at or now) - interval.started_at).total_seconds() * 1000)))
            if interval.error_code:
                result["error_code"] = interval.error_code
            return result

    def _stop(self, work, db, root, interval, outcome, error=None):
        now = self.now()
        if root.kind == "request":
            stop_request(work, root.root_id, Status(outcome.upper()), now, error)
        elif outcome == "cancelled":
            from .workflow_coord import chain_cancel
            chain_cancel(db, root.kind, root.root_id)
        elif not interval.command_id:
            from .workflow_coord import chain_recover
            chain_recover(db, root.kind, root.root_id)
        close_interval(db, interval, outcome, now, error)

    def cancel_preparation(self, operation_id, draft_id, draft_revision, **scope):
        return self._cancel(operation_id, scope, draft_id, draft_revision)

    def cancel(self, operation_id, **scope):
        return self._cancel(operation_id, scope)

    def _cancel(self, rid, scope, did=None, rev=None):
        preparation = False
        event = None
        with self._lock:
            with self.transaction() as (work, db):
                if did is not None:
                    self._check(row(db, drafts, draft_id=did), **scope)
                    bound = row(db, bindings, draft_id=did, draft_revision=rev)
                    if bound:
                        if bound.operation_id != rid:
                            raise CoordinationError("uuid_conflict")
                        preparation = bound.outcome == "preparation_cancelled"
                    else:
                        self._open(db, did, rev, scope)
                        view = self._previews.get(did)
                        if (view and view.target.operation_id != rid) or row(db, ids, id=rid):
                            raise CoordinationError("uuid_conflict")
                        insert(db, ids, id=rid, role="cancelled_intent")
                        self._seal(db, did, rev, rid, "preparation_cancelled")
                        preparation = True
                if not preparation:
                    root = self._check(row(db, roots, root_id=rid), **scope)
                    interval = row(db, intervals, root_id=rid, finished_at=None)
                    if interval and not root.cancel_requested:
                        change(db, roots, dict(root_id=rid, revision=root.revision),
                               cancel_requested=True, revision=root.revision + 1)
                        if not interval.started_at:
                            self._stop(work, db, root, interval, "cancelled")
                            db.info["cancelled_operation"] = rid
                            event = "done"
                        else:
                            if root.kind != "request":
                                from .workflow_coord import chain_cancel
                                chain_cancel(db, root.kind, rid)
                            event = "cancel_requested"
            if preparation:
                self._forget(did)
                return dict(operation_id=rid, status="preparation_cancelled", terminal=True)
            if event == "done":
                self._jobs.pop(rid, None)
            if event:
                self._emit(rid, event, "CANCELLED" if event == "done" else "CANCEL_REQUESTED",
                           generation=interval.generation)
        return self.status(rid, **scope)

    def _expire(self, rid, generation):
        with self._lock:
            with self.transaction() as (work, db):
                interval = row(db, intervals, root_id=rid, generation=generation, finished_at=None,
                               started_at=None, dispatcher_instance=self.instance)
                if not interval or not interval.queue_deadline or self.now() < interval.queue_deadline:
                    return
                self._stop(work, db, row(db, roots, root_id=rid), interval, "failed", "queue_timeout")
            self._jobs.pop(rid, None)
            self._emit(rid, "error", "FAILED", generation=generation)

    def pending(self):
        if not self.available:
            return []
        with self.transaction(False) as (_, db):
            entries = db.execute(sa.select(intervals).filter_by(
                dispatcher_instance=self.instance, channel="web", started_at=None, finished_at=None
            ).order_by(intervals.c.queued_at, intervals.c.root_id)).mappings().all()
        result = []
        for item in entries:
            if item.queue_deadline and self.now() >= item.queue_deadline:
                self._expire(item.root_id, item.generation)
            else:
                result.append(str(item.command_id or item.root_id))
        return result

    def _claim(self, token):
        with self.transaction() as (work, db):
            interval = db.execute(sa.select(intervals).filter_by(
                dispatcher_instance=self.instance, started_at=None, finished_at=None
            ).where(sa.or_(intervals.c.command_id == token, sa.and_(
                intervals.c.root_id == token, intervals.c.generation == 1)))).mappings().one_or_none()
            if interval is None:
                return None
            rid = interval.root_id
            root = row(db, roots, root_id=rid)
            now = self.now()
            if root.cancel_requested:
                return None
            if interval.queue_deadline and now >= interval.queue_deadline:
                self._stop(work, db, root, interval, "failed", "queue_timeout")
                return rid, interval.generation
            key = dict(root_id=rid, generation=interval.generation)
            deadline = (now + timedelta(seconds=self.execution_timeout)
                        if self.execution_timeout is not None else None)
            change(db, intervals, dict(**key, started_at=None, finished_at=None, holder=None,
                                       dispatcher_instance=self.instance),
                   started_at=now, holder=uuid4(), execution_deadline=deadline)
            grant = row(db, grants, **key, state="armed")
            claimed = row(db, intervals, **key)
            db.info["interval_receipt"] = dict(**key, holder=claimed.holder,
                                               dispatcher_instance=self.instance, finished_at=None)
            return Lease(self, root, claimed, grant.unknown_attempt_id if grant else None)

    def execute(self, operation_id):
        with self._lock:
            lease = self._claim(UUID(str(operation_id)))
            if lease is None:
                return
            if isinstance(lease, tuple):
                rid, generation = lease
                self._jobs.pop(rid, None)
                self._emit(rid, "error", "FAILED", generation=generation)
                return
            job = self._jobs.pop(lease.root_id, None)
        self._run_job(lease, job)

    def _run_job(self, lease, job, *, sync=False):
        try:
            return self._perform_job(lease, job, sync=sync)
        except BaseException:
            # Стек исполнения уже размотан. При потере подтверждения COMMIT
            # проверяем свой конкретный захват, а не все работы текущего PID.
            with self.transaction(False) as (_, db):
                entry = row(db, intervals, **lease.key, holder=lease.holder,
                            dispatcher_instance=self.instance)
            if entry and entry.finished_at:
                event = "done" if entry.outcome in ("completed", "cancelled") else "error"
                self._emit(lease.root_id, event, entry.outcome.upper(), generation=lease.generation)
            elif entry and self._recover([entry], own=True):
                self._emit(lease.root_id, "error", "INTERRUPTED", generation=lease.generation)
            raise

    def _perform_job(self, lease, job, *, sync):
        rid = lease.root_id
        if lease.kind != "request":
            self._emit(rid, "status", "RUNNING", generation=lease.generation)
        marker = _current.set(lease)
        result, failure, error = None, None, None
        try:
            if not job:
                raise CoordinationError("missing_snapshot")
            lease.check()
            result = job[0](lease)
        except BaseException as exc:
            failure = exc
            if isinstance(exc, CoordinationError):
                error = exc.code
            elif isinstance(exc, (ContextChanged, ValueError, KeyError, OSError)):
                error = "context_changed"
            else:
                error = "execution_failed"
        finally:
            _current.reset(marker)
        with self.transaction() as (work, db):
            root = row(db, roots, root_id=rid)
            interval = row(db, intervals, **lease.key)
            if not interval.finished_at:
                lease.owned(db)
                if root.kind == "request":
                    outcome = "cancelled" if root.cancel_requested else "failed"
                    attempt = lease.open_attempt(db)
                    if attempt:
                        outcome, error = "interrupted", "outcome_unknown"
                        change(db, dispatches, dict(attempt_id=attempt.attempt_id, outcome="dispatch_intent"),
                               outcome="unknown", finished_at=self.now())
                    self._stop(work, db, root, interval, outcome, error or "missing_result")
                else:
                    from .workflow_coord import chain_status, chain_recover
                    if failure:
                        outcome = chain_recover(db, root.kind, rid)
                    else:
                        outcome = result if isinstance(result, str) else chain_status(db, root.kind, rid)["status"]
                        outcome = outcome.lower()
                        if outcome not in ("completed", "failed", "paused", "unknown", "interrupted", "cancelled"):
                            outcome = "failed"
                    close_interval(db, interval, outcome, self.now(), error)
            else:
                outcome = interval.outcome
        if job and job[1] is not None and outcome == "completed":
            with self._lock:
                _recent(self._confirmed, job[1].session_id, job[1])
        self._emit(rid, "done" if outcome in ("completed", "cancelled") else "error", outcome.upper(),
                   generation=lease.generation)
        if failure and (sync or not isinstance(failure, Exception)):
            raise failure
        return result

    def run_request(self, data, session, new_session, plan, perform):
        """Синхронный Python/CLI: тот же резерв, без черновика и без очереди Web."""
        from .execution import pending_request
        from .pricing import plan_upper_bound
        request = data.request
        rid = request.id
        identity = _fingerprint("sync-v1", revision=request.revision, messages=data.messages,
                                parameters=data.parameters, model=request.model_name)
        exact = _fingerprint("sync-plan-v1", identity=identity, endpoint=plan.base_url,
                             hashes=plan.source_hashes, profile=plan.profile)
        tokens, cost = plan_upper_bound(plan)
        with self.transaction() as (work, db):
            existing = work.requests.get(rid)
            if existing is not None:
                if request.session_id != existing.session_id:
                    raise CoordinationError("uuid_conflict")
                return existing
            if new_session is not None:
                work.sessions.create(new_session)

            def register(db):
                db.info["registering_root"] = rid
                _, created = work.requests.reserve(pending_request(request), self.now())
                if not created:
                    raise CoordinationError("uuid_conflict")

            self._register(db, rid, request.project_id, request.session_id, "request",
                           request.revision, identity, exact, register, dict(upper_tokens=tokens, upper_cost=cost),
                           None, None, sync=True)
        lease = self._claim(rid)
        if not isinstance(lease, Lease):
            raise CoordinationError("ownership_lost")
        return self._run_job(lease, (perform, None), sync=True)

    def run_sync(self, root_id, kind, project_id, session_id, intent, plan_fingerprint,
                 register, execute, *, limits=None, started_clock=None, deadline_at=None):
        with self.transaction() as (work, db):
            if row(db, ids, id=root_id):
                raise CoordinationError("uuid_conflict")
            revision = self._session(work, project_id, session_id) if session_id else None
            self._register(db, root_id, project_id, session_id, kind, revision, intent, plan_fingerprint,
                           register, limits, started_clock, deadline_at, sync=True)
        lease = self._claim(root_id)
        if not isinstance(lease, Lease):
            raise CoordinationError("ownership_lost")
        return self._run_job(lease, (execute, None), sync=True)

    def resume(self, root_id, command_id, expected_revision, intent, register, execute, *,
               project_id, session_id, kind, unknown_attempt_id=None, sync=False):
        scope = dict(project_id=project_id, session_id=session_id, kind=kind)
        if kind not in ("workflow", "review"):
            raise CoordinationError("invalid_kind", 422)
        with self._lock:
            with self.transaction() as (_, db):
                root = self._check(row(db, roots, root_id=root_id), **scope)
                replay = row(db, intervals, command_id=command_id)
                if replay:
                    if (replay.root_id != root_id or replay.expected_revision != expected_revision
                            or replay.command_fingerprint != intent):
                        raise CoordinationError("uuid_conflict")
                else:
                    if root.revision != expected_revision or root.cancel_requested:
                        raise CoordinationError("revision_conflict")
                    if root.deadline_at and self.now() >= root.deadline_at:
                        raise CoordinationError("execution_timeout")
                    previous = db.execute(sa.select(intervals).filter_by(root_id=root_id)
                                          .order_by(intervals.c.generation.desc()).limit(1)).mappings().one()
                    if previous.outcome not in ("failed", "paused", "interrupted", "unknown"):
                        raise CoordinationError("resume_not_allowed")
                    ensure_free(db, session_id)
                    if not sync:
                        self._capacity(db)
                    generation = previous.generation + 1
                    insert(db, ids, id=command_id, role="command")
                    self._interval(db, root_id, session_id, generation, sync=sync, command_id=command_id,
                                   expected_revision=expected_revision, command_fingerprint=intent)
                    if register:
                        register(db)
                    self._grant(db, root_id, generation, root_id, unknown_attempt_id)
                    change(db, roots, dict(root_id=root_id, revision=expected_revision),
                           revision=expected_revision + 1)
            if not replay and not sync:
                self._jobs[root_id] = (execute, None)
                self._emit(root_id, "status", "QUEUED", generation=generation)
                return self.status(root_id, **scope)
        if not replay and sync:
            lease = self._claim(command_id)
            if isinstance(lease, Lease):
                self._run_job(lease, (execute, None), sync=True)
        return self.status(root_id, **scope)

    def shutdown(self):
        """После остановки доставки отзываем только свои ещё не выданные задания."""
        if not self.available:
            return
        with self._lock:
            self._closed = True
            with self.transaction(False) as (_, db):
                waiting = db.execute(sa.select(intervals).filter_by(
                    dispatcher_instance=self.instance, channel="web", holder=None,
                    started_at=None, finished_at=None)).mappings().all()
            stopped = self._recover(waiting, own=True)
            for item in waiting:
                if item.root_id in stopped:
                    self._jobs.pop(item.root_id, None)
                    self._emit(item.root_id, "error", "INTERRUPTED", generation=item.generation)

    def recover(self):
        """Отсутствие подписчика и возраст записи не доказывают потерю владельца."""
        if not self.available:
            return []
        with self.transaction(False) as (_, db):
            opened = db.execute(sa.select(intervals).filter_by(finished_at=None)).mappings().all()
        return self._recover(opened)

    def _recover(self, opened, *, own=False):
        recovered = []
        for entry in opened:
            if own:
                if entry.dispatcher_instance != self.instance:
                    continue
            elif not _lost(entry.pid, entry.process_started_at):
                continue
            key = dict(root_id=entry.root_id, generation=entry.generation)
            with self.transaction() as (work, db):
                current = row(db, intervals, **key, finished_at=None, holder=entry.holder,
                              dispatcher_instance=entry.dispatcher_instance)
                if current is None:
                    continue
                now = self.now()
                root = row(db, roots, root_id=entry.root_id)
                attempts = db.execute(sa.select(dispatches).filter_by(**key)).mappings().all()
                reason = "interrupted_between_attempts" if any(a.dispatch_at for a in attempts) else "before_send"
                for item in attempts:
                    if item.finished_at:
                        continue
                    if item.dispatch_at:
                        reason = "outcome_unknown"
                    state = work.requests.get(item.request_id) if item.request_id else None
                    outcome = "unknown" if item.dispatch_at else "not_sent"
                    if state and state.status == Status.COMPLETED:
                        outcome = "completed"
                    elif state and state.status == Status.FAILED and (state.error_code or "").startswith("http_429_"):
                        outcome, reason = "rate_limited", state.error_code
                    elif state and state.status == Status.FAILED and state.error_code in ("empty_response", "blocked_response"):
                        outcome, reason = "failed", state.error_code
                    elif state:
                        stop_request(work, item.request_id, Status.INTERRUPTED, now, reason)
                    change(db, dispatches, dict(attempt_id=item.attempt_id, finished_at=None),
                           finished_at=now, outcome=outcome)
                if root.kind == "request":
                    state = work.requests.get(entry.root_id)
                    if state.status in (Status.RUNNING, Status.PENDING):
                        self._stop(work, db, root, entry, "interrupted", reason)
                    else:
                        close_interval(db, entry, state.status.value.lower(), now, state.error_code)
                else:
                    from .workflow_coord import chain_recover
                    outcome = chain_recover(db, root.kind, entry.root_id)
                    close_interval(db, entry, outcome, now, None if outcome == "completed" else reason)
                recovered.append(entry.root_id)
        return recovered
