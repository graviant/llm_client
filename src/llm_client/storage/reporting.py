"""Агрегирование статистики без загрузки текстов, файлов или объектов ORM."""
from __future__ import annotations

from collections import Counter
from dataclasses import fields

import sqlalchemy as sa
from sqlalchemy.orm import Session

from ..reports import OtherUsage, StatsFilter, StatsReport, StatsRow
from .coord_schema import metadata_for
from .database import is_coordinated
from .entities import RequestStatus
from .models import ChatSession, LLMRequest as Request


def _count(condition):
    return sa.func.count().filter(condition)


def _sum_known(model, rows):
    totals = {}
    for field in fields(model):
        if field.name in {"key", "finish_reasons", "other_usage"}:
            continue
        known = [value for row in rows if (value := getattr(row, field.name)) is not None]
        if known:
            totals[field.name] = sum(known)
    return totals


def _total(groups: tuple[StatsRow, ...]) -> StatsRow:
    # Не превращаем неизвестный расход в ноль и не усредняем проценты разных групп.
    totals = _sum_known(StatsRow, groups)
    totals["other_usage"] = OtherUsage(**_sum_known(OtherUsage, [row.other_usage for row in groups]))
    reasons = Counter()
    for row in groups:
        reasons.update(row.finish_reasons)
    return StatsRow(**totals, finish_reasons=dict(reasons))


def query_stats(db: Session, filters: StatsFilter) -> StatsReport:
    recorded = Request.plan_metadata[("usage_details", "version")].as_integer() == 1
    provider = sa.case((recorded, sa.func.coalesce(Request.plan_metadata[("tariff", "provider")].as_string(),
                                                  Request.provider)),
                       else_=Request.plan_metadata[("tariff", "provider")].as_string())
    accounted = sa.case((recorded, Request.plan_metadata[("usage_details", "accounted_total")].as_integer()),
                        else_=Request.total_tokens)
    tool = Request.plan_metadata[("usage_details", "counts", "tool_tokens")].as_integer()
    unattributed = Request.plan_metadata[("usage_details", "unattributed_tokens")].as_integer()
    dimensions = {
        "project": ChatSession.project_id, "session": Request.session_id,
        "provider": provider, "model": Request.model_name, "profile": Request.profile_name,
    }
    done = Request.status == RequestStatus.COMPLETED.value
    required = (Request.prompt_tokens, Request.completion_tokens, Request.total_tokens)
    complete = sa.and_(*(col.is_not(None) for col in required),
                      sa.or_(~sa.func.coalesce(recorded, False),
                             sa.and_(Request.plan_metadata[("usage_details", "inconsistent")].as_boolean() == False,
                                     unattributed == 0)))
    cached = sa.case((recorded, Request.plan_metadata[("usage_details", "counts", "cached")].as_integer()),
                     else_=Request.plan_metadata["cached_tokens"].as_integer())
    observed_minimum = Request.plan_metadata[("usage_details", "observed_minimum")].as_integer()
    missing = sa.and_(*(col.is_(None) for col in (*required, Request.reasoning_tokens, tool, cached,
                                                observed_minimum)))
    counters = [(col.key.removesuffix("_tokens"), col) for col in (*required, Request.reasoning_tokens)]
    counters.extend((("accounted", accounted), ("tool", tool), ("unattributed", unattributed)))
    cost = Request.cost_usd_nano
    unit = 1_000_000_000
    # Не переносим в отчёт произвольные поля SDK. Неизвестные причины считаем отдельно.
    known_reasons = ("stop", "length", "content_filter", "tool_calls", "function_call")
    # Складываем целые доллары и остатки отдельно, чтобы избежать переполнения SUM в SQLite.
    columns = [
        *(_count(Request.status == status.value).label(status.value.lower()) for status in RequestStatus),
        _count(done & complete).label("complete"),
        _count(done & missing).label("missing"),
        sa.func.count(Request.elapsed_ms).filter(done).label("elapsed_known"),
        sa.func.sum(Request.elapsed_ms // unit).filter(done).label("elapsed_high"),
        sa.func.sum(Request.elapsed_ms % unit).filter(done).label("elapsed_low"),
        *(_count(done & (Request.finish_reason == reason)).label("finish_" + reason)
          for reason in known_reasons),
        *(sa.func.count(value).filter(done).label(name + "_known") for name, value in counters),
        *(sa.func.sum(value // unit).filter(done).label(name + "_high") for name, value in counters),
        *(sa.func.sum(value % unit).filter(done).label(name + "_low") for name, value in counters),
        sa.func.count(cost).filter(done).label("cost_known"),
        sa.func.sum(cost // unit).filter(done).label("dollars"),
        sa.func.sum(cost % unit).filter(done).label("fraction"),
    ]
    stmt = sa.select(*columns).select_from(Request).join(ChatSession, ChatSession.id == Request.session_id)
    other_columns = {}
    if is_coordinated(db):
        # Сначала выделяем уникальные UUID. Иначе повторный 429 мог бы умножить
        # как расход одного запроса, так и основные счётчики успешных ответов.
        dispatches = metadata_for(False).tables["op_dispatches"].c
        observed = sa.select(dispatches.request_id).where(
            dispatches.dispatch_at.is_not(None),
            dispatches.outcome.not_in(("prepared", "not_sent", "rate_limited")),
        ).distinct().subquery()
        stmt = stmt.outerjoin(observed, observed.c.request_id == Request.id)
        other = observed.c.request_id.is_not(None) & Request.status.in_(("FAILED", "INTERRUPTED", "CANCELLED"))
        other_columns = {"prompt": Request.prompt_tokens, "completion": Request.completion_tokens,
                         "total": Request.total_tokens, "elapsed": Request.elapsed_ms, "cost": cost}
        stmt = stmt.add_columns(_count(other).label("other_requests"))
        for name, column in other_columns.items():
            stmt = stmt.add_columns(
                sa.func.count(column).filter(other).label("other_" + name + "_known"),
                sa.func.sum(column // unit).filter(other).label("other_" + name + "_high"),
                sa.func.sum(column % unit).filter(other).label("other_" + name + "_low"))
    if filters.since is not None:
        stmt = stmt.where(Request.created_at >= filters.since)
    if filters.until is not None:
        stmt = stmt.where(Request.created_at < filters.until)
    for name, value in (("project", filters.project_id), ("session", filters.session_id),
                        ("provider", filters.provider), ("model", filters.model), ("profile", filters.profile)):
        if value is not None:
            stmt = stmt.where(dimensions[name] == value)
    if filters.group_by:
        key = dimensions[filters.group_by]
        stmt = stmt.add_columns(key.label("key")).group_by(key).order_by(key)

    rows = []
    for record in db.execute(stmt).mappings():
        values = dict(record)
        if other_columns:
            usage = {"requests": values.pop("other_requests")}
            for name, column in other_columns.items():
                prefix = "other_" + name + "_"
                high, low = values.pop(prefix + "high"), values.pop(prefix + "low")
                usage[column.key] = None if high is None else int(high) * unit + int(low)
                usage[name + "_known"] = values.pop(prefix + "known")
            values["other_usage"] = OtherUsage(**usage)
        reasons = {r: count for r in known_reasons if (count := values.pop("finish_" + r))}
        if other := values["completed"] - sum(reasons.values()):
            reasons["unknown"] = other
        values["finish_reasons"] = reasons
        high, low = values.pop("elapsed_high"), values.pop("elapsed_low")
        values["elapsed_ms"] = None if high is None else int(high) * unit + int(low)
        dollars, fraction = values.pop("dollars"), values.pop("fraction")
        values["cost_usd_nano"] = None if dollars is None else int(dollars) * unit + int(fraction)
        for name, _ in counters:
            high, low = values.pop(name + "_high"), values.pop(name + "_low")
            values[name + "_tokens"] = None if high is None else int(high) * unit + int(low)
        values["partial"] = values["completed"] - values["complete"] - values["missing"]
        if values.get("key") is not None:
            values["key"] = str(values["key"])
        rows.append(StatsRow(**values))
    if not filters.group_by:
        return StatsReport(None, rows[0])
    groups = tuple(rows)
    return StatsReport(filters.group_by, _total(groups), groups)
