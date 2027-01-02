"""Неизменяемый снимок coord_0005 / coord_0006. Следующие ревизии не правят этот DDL."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

import sqlalchemy as sa


BASE = "coord_0005"
VECTOR = "coord_0006"
PARENTS = {BASE: "0005", VECTOR: "0006"}
SESSION_INDEX = "uq_sessions_project_id_id"
KINDS = ("request", "workflow", "review")
ROLES = ("legacy", "cancelled_intent", *KINDS, "command", "child_run", "step_attempt", "request_attempt")
OUTCOMES = ("completed", "failed", "interrupted", "cancelled", "unknown", "paused")
DISPATCHES = ("prepared", "dispatch_intent", "completed", "rejected", "rate_limited", "unknown",
              "not_sent", "failed")
REVIEWS = ("READY", "RUNNING", "COMPLETED", "CANCELLED", "FAILED", "UNKNOWN", "LIMIT", "PAUSED")


def _uuid(name, ref=None, *, pk=False, optional=False, unique=False):
    links = [sa.ForeignKey(ref, ondelete="RESTRICT")] if ref else []
    return sa.Column(name, sa.Uuid(), *links, primary_key=pk, nullable=optional, unique=unique)


def _number(name, *, optional=False, positive=False, pk=False, default=None):
    check = f"typeof({name})='integer' AND {name} >= {int(positive)}"
    if optional:
        check = f"{name} IS NULL OR ({check})"
    return sa.Column(name, sa.BigInteger(), sa.CheckConstraint(check), primary_key=pk,
                     nullable=optional, server_default=default)


def _text(name, *, optional=False):
    return sa.Column(name, sa.String(), sa.CheckConstraint(f"length(trim({name})) > 0"), nullable=optional)


def _choice(name, values, *, optional=False, default=None):
    return sa.Column(name, sa.String(), sa.CheckConstraint(f"{name} IN {tuple(values)}"),
                     nullable=optional, server_default=default)


def _flag(name):
    return sa.Column(name, sa.Boolean(), sa.CheckConstraint(f"{name} IN (0,1)"),
                     nullable=False, server_default=sa.false())


def _json(name, *, optional=False):
    return sa.Column(name, sa.JSON(none_as_null=True), nullable=optional,
                     server_default=None if optional else sa.text("'{}'"))


def _scope():
    return (_uuid("owner_id"), _uuid("project_id", "projects.id"), _uuid("source_session_id", optional=True),
            sa.ForeignKeyConstraint(["project_id", "source_session_id"], ["sessions.project_id", "sessions.id"],
                                    ondelete="RESTRICT"), _choice("kind", KINDS))


def _interval():
    return sa.ForeignKeyConstraint(["root_id", "generation"],
                                   ["op_intervals.root_id", "op_intervals.generation"], ondelete="RESTRICT")


def _define(md, timestamp):
    def time(name, *, required=False, now=False):
        return sa.Column(name, timestamp, nullable=not required,
                         default=(lambda: datetime.now(timezone.utc)) if now else None)

    sessions = md.tables["sessions"].c
    sa.Index(SESSION_INDEX, sessions.project_id, sessions.id, unique=True)
    ids = sa.Table("op_ids", md,
                   _uuid("id", pk=True), _choice("role", ROLES), time("created_at", now=True),
                   sa.UniqueConstraint("id", "role"),
                   sa.CheckConstraint("(role='legacy') = (created_at IS NULL)"))
    drafts = sa.Table("op_drafts", md, _uuid("draft_id", pk=True), *_scope(),
                      _number("revision", default="0"), _choice("state", ("open", "sealed", "discarded"), default="open"),
                      _flag("preview_required"), sa.CheckConstraint("source_session_id IS NOT NULL"))
    bindings = sa.Table("op_bindings", md, _uuid("draft_id", "op_drafts.draft_id", pk=True),
                        _number("draft_revision", pk=True), _uuid("operation_id", "op_ids.id", unique=True),
                        _choice("outcome", ("accepted", "preparation_cancelled")),
                        time("created_at", required=True, now=True))
    roots = sa.Table("op_roots", md, _uuid("root_id", "op_ids.id", pk=True), *_scope(),
                     _number("session_revision", optional=True),
                     _uuid("request_id", "llm_requests.id", optional=True, unique=True),
                     _uuid("run_id", "workflow_runs.id", optional=True, unique=True),
                     _uuid("retry_of", "op_roots.root_id", optional=True),
                     _text("intent_fingerprint"), _text("plan_fingerprint"),
                     _number("revision", default="0"), _flag("cancel_requested"), _json("limits"),
                     sa.Column("started_clock", sa.Float()), time("deadline_at"),
                     sa.ForeignKeyConstraint(["source_session_id", "request_id"],
                                             ["llm_requests.session_id", "llm_requests.id"], ondelete="RESTRICT"),
                     sa.CheckConstraint("(kind='request' AND request_id IS NOT NULL AND request_id=root_id "
                                        "AND source_session_id IS NOT NULL AND run_id IS NULL) OR "
                                        "(kind='workflow' AND run_id IS NOT NULL AND run_id=root_id AND request_id IS NULL) OR "
                                        "(kind='review' AND request_id IS NULL AND run_id IS NULL)"),
                     sa.CheckConstraint("retry_of IS NULL OR (kind='request' AND retry_of<>root_id)"))
    intervals = sa.Table("op_intervals", md, _uuid("root_id", "op_roots.root_id", pk=True),
                         _number("generation", positive=True, pk=True), _uuid("source_session_id", optional=True),
                         _uuid("command_id", "op_ids.id", optional=True, unique=True),
                         _number("expected_revision", optional=True), _text("command_fingerprint", optional=True),
                         _choice("channel", ("web", "python", "cli")), _uuid("dispatcher_instance"),
                         _number("pid", positive=True), time("process_started_at", required=True),
                         _uuid("holder", optional=True), time("queued_at", required=True, now=True),
                         time("started_at"), time("finished_at"), time("queue_deadline"), time("execution_deadline"),
                         _choice("outcome", OUTCOMES, optional=True), _text("error_code", optional=True),
                         sa.UniqueConstraint("root_id", "expected_revision"),
                         sa.CheckConstraint("(generation=1 AND command_id IS NULL AND expected_revision IS NULL "
                                            "AND command_fingerprint IS NULL) OR "
                                            "(generation>1 AND command_id IS NOT NULL AND expected_revision IS NOT NULL "
                                            "AND command_fingerprint IS NOT NULL)"),
                         sa.CheckConstraint("(finished_at IS NULL) = (outcome IS NULL)"),
                         sa.CheckConstraint("finished_at IS NOT NULL OR (holder IS NULL) = (started_at IS NULL)"))
    reviews = sa.Table("op_reviews", md, _uuid("review_id", "op_roots.root_id", pk=True),
                       _choice("status", REVIEWS, default="READY"), _json("input_refs"), _text("candidate_hash"),
                       _text("criteria_hash"), _text("route_hash"),
                       _uuid("candidate_request_id", "llm_requests.id", optional=True),
                       _uuid("verdict_request_id", "llm_requests.id", optional=True),
                       _number("max_corrections"), _number("iteration", default="0"),
                       _choice("action", ("check", "fix"), default="check"), _flag("cancel_requested"),
                       _json("verdict", optional=True), _text("verdict_candidate_hash", optional=True),
                       _choice("tool_status", ("PASSED", "FAILED", "UNAVAILABLE", "NOT_RUN"), default="NOT_RUN"),
                       time("finished_at"), _text("error_code", optional=True),
                       sa.CheckConstraint("iteration<=max_corrections"))
    actions = sa.Table("op_review_actions", md, _uuid("review_id", "op_reviews.review_id", pk=True),
                       _number("iteration", pk=True),
                       sa.Column("action", sa.String(), sa.CheckConstraint("action IN ('check','fix')"), primary_key=True),
                       _uuid("child_run_id", "workflow_runs.id", unique=True),
                       sa.ForeignKeyConstraint(["child_run_id"], ["op_ids.id"], ondelete="RESTRICT"),
                       _text("candidate_hash"), time("applied_at"))
    dispatches = sa.Table("op_dispatches", md, _uuid("attempt_id", "op_ids.id", pk=True),
                          _uuid("root_id"), _number("generation", positive=True), _interval(),
                          _uuid("request_id", "llm_requests.id", optional=True),
                          _number("ordinal", positive=True), _uuid("step_attempt_id", "workflow_attempts.id",
                                                                    optional=True, unique=True),
                          time("dispatch_at"), _choice("outcome", DISPATCHES, default="prepared"), time("finished_at"),
                          *(_number(key, optional=True) for key in ("upper_tokens", "upper_cost", "actual_tokens", "actual_cost")),
                          sa.UniqueConstraint("request_id", "ordinal"),
                          sa.CheckConstraint("dispatch_at IS NULL OR request_id IS NOT NULL"),
                          sa.CheckConstraint("(step_attempt_id IS NULL AND request_id IS NOT NULL AND "
                                             "request_id=root_id AND attempt_id<>root_id AND dispatch_at IS NOT NULL) OR "
                                             "(step_attempt_id IS NOT NULL AND attempt_id=step_attempt_id AND ordinal=1 "
                                             "AND (request_id IS NULL OR request_id=attempt_id))"))
    grants = sa.Table("op_retry_grants", md, _uuid("root_id", pk=True), _number("generation", positive=True, pk=True),
                      _interval(), _uuid("unknown_attempt_id", "op_dispatches.attempt_id"),
                      _uuid("used_by", "op_dispatches.attempt_id", optional=True, unique=True),
                      _choice("state", ("armed", "used", "revoked"), default="armed"),
                      sa.CheckConstraint("(state='used') = (used_by IS NOT NULL)"),
                      sa.CheckConstraint("used_by IS NULL OR used_by<>unknown_attempt_id"))
    slots = sa.Table("op_model_slots", md, sa.Column("model_key", sa.String(), primary_key=True),
                     _number("slot_no", positive=True, pk=True), _uuid("root_id"), _number("generation", positive=True),
                     _interval(), sa.UniqueConstraint("root_id", "generation"))

    c = intervals.c
    active = c.finished_at.is_(None)
    sa.Index("uq_op_active_root", c.root_id, unique=True, sqlite_where=active)
    sa.Index("uq_op_active_session", c.source_session_id, unique=True,
             sqlite_where=active & c.source_session_id.is_not(None))
    sa.Index("ix_op_queue", c.dispatcher_instance, c.queued_at, c.root_id, c.generation,
             sqlite_where=active & c.started_at.is_(None))
    sa.Index("ix_op_recovery", c.dispatcher_instance, c.generation, sqlite_where=active)
    sa.Index("uq_op_retry_unknown", grants.c.unknown_attempt_id, unique=True,
             sqlite_where=grants.c.state.in_(("armed", "used")))
    sa.Index("ix_op_dispatch_interval", dispatches.c.root_id, dispatches.c.generation, dispatches.c.dispatch_at)
    for table in (drafts, roots):
        sa.Index(f"ix_{table.name}_scope", table.c.project_id, table.c.source_session_id)
    for column in (roots.c.retry_of, reviews.c.candidate_request_id, reviews.c.verdict_request_id,
                   grants.c.unknown_attempt_id):
        sa.Index(f"ix_{column.table.name}_{column.name}", column)
    return ids, drafts, bindings, roots, intervals, reviews, actions, dispatches, grants, slots


@lru_cache(maxsize=2)
def metadata_for(semantic: bool) -> sa.MetaData:
    """Прикладное отображение. Существующие метаданные обеих линий не изменяются."""
    from .models import Base, UTCDateTime

    source = Base.metadata
    if semantic:
        from .vector_schema import metadata as source
    metadata = sa.MetaData()
    for table in source.tables.values():
        table.to_metadata(metadata)
    _define(metadata, UTCDateTime())
    return metadata


def migration_objects():
    """DDL не зависит от будущей ORM. Заглушки разрешают FK, но не создаются."""
    md = sa.MetaData()
    for name, columns in {"projects": ("id",), "sessions": ("id", "project_id"),
                          "llm_requests": ("id", "session_id"), "workflow_runs": ("id",),
                          "workflow_attempts": ("id",)}.items():
        sa.Table(name, md, *(_uuid(key) for key in columns))
    tables = _define(md, sa.DateTime(timezone=True))
    return next(iter(md.tables["sessions"].indexes)), tables
