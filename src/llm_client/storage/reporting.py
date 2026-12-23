"""Агрегирование статистики без загрузки текстов, файлов или объектов ORM."""
from __future__ import annotations

from dataclasses import fields

import sqlalchemy as sa
from sqlalchemy.orm import Session

from ..reports import StatsFilter, StatsReport, StatsRow
from .entities import RequestStatus
from .models import ChatSession, LLMRequest as Request


def _count(condition):
    return sa.func.count().filter(condition)


def _total(groups: tuple[StatsRow, ...]) -> StatsRow:
    # Не превращаем неизвестный расход в ноль и не усредняем проценты разных групп.
    totals = {}
    for field in fields(StatsRow):
        if field.name == "key":
            continue
        known = [value for row in groups if (value := getattr(row, field.name)) is not None]
        if known:
            totals[field.name] = sum(known)
    return StatsRow(**totals)


def query_stats(db: Session, filters: StatsFilter) -> StatsReport:
    provider = Request.plan_metadata[("tariff", "provider")].as_string()
    dimensions = {
        "project": ChatSession.project_id, "session": Request.session_id,
        "provider": provider, "model": Request.model_name, "profile": Request.profile_name,
    }
    done = Request.status == RequestStatus.COMPLETED.value
    required = (Request.prompt_tokens, Request.completion_tokens, Request.total_tokens)
    complete = sa.and_(*(col.is_not(None) for col in required))
    missing = sa.and_(*(col.is_(None) for col in (*required, Request.reasoning_tokens)))
    counters = (*required, Request.reasoning_tokens)
    cost = Request.cost_usd_nano
    unit = 1_000_000_000
    # Складываем целые доллары и остатки отдельно, чтобы избежать переполнения SUM в SQLite.
    columns = [
        *(_count(Request.status == status.value).label(status.value.lower()) for status in RequestStatus),
        _count(done & complete).label("complete"),
        _count(done & missing).label("missing"),
        *(sa.func.sum(col).filter(done).label(col.key) for col in counters),
        *(sa.func.count(col).filter(done).label(col.key.removesuffix("_tokens") + "_known") for col in counters),
        sa.func.count(cost).filter(done).label("cost_known"),
        sa.func.sum(cost // unit).filter(done).label("dollars"),
        sa.func.sum(cost % unit).filter(done).label("fraction"),
    ]
    stmt = sa.select(*columns).select_from(Request).join(ChatSession, ChatSession.id == Request.session_id)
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
        dollars, fraction = values.pop("dollars"), values.pop("fraction")
        values["cost_usd_nano"] = None if dollars is None else int(dollars) * unit + int(fraction)
        values["partial"] = values["completed"] - values["complete"] - values["missing"]
        if values.get("key") is not None:
            values["key"] = str(values["key"])
        rows.append(StatsRow(**values))
    if not filters.group_by:
        return StatsReport(None, rows[0])
    groups = tuple(rows)
    return StatsReport(filters.group_by, _total(groups), groups)
