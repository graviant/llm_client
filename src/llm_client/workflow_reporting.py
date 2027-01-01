"""Отчёты цепочки и независимой проверки по сохранённым попыткам."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from uuid import UUID

import sqlalchemy as sa

from .storage import models as m


def _finish_reason(reason):
    # Совместимый сервер может вернуть произвольный текст вместо кода.
    # В отчёте и CLI показываем только коды, не меняя запись провайдера.
    if reason in (None, "stop", "length", "content_filter", "function_call", "tool_calls", "blocked"):
        return reason
    return "other"


@dataclass(frozen=True)
class AttemptOutcome:
    step: str
    number: int
    request_id: UUID
    profile: str
    provider: str | None
    model: str
    sent: bool
    status: str
    elapsed_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost_usd_nano: int | None
    finish_reason: str | None
    error_code: str | None


@dataclass(frozen=True, kw_only=True)
class _Metrics:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    elapsed_ms: int | None = None
    known_cost_usd_nano: int = 0
    known_total_tokens: int = 0


@dataclass(frozen=True, kw_only=True)
class _Totals(_Metrics):
    sent_requests: int = 0
    total_tokens: int | None = None
    cost_usd_nano: int | None = None


@dataclass(frozen=True)
class ModelOutcome(_Totals):
    profile: str
    provider: str | None
    model: str


@dataclass(frozen=True)
class StepOutcome(_Totals):
    name: str
    status: str
    request_id: UUID | None
    answer: str | None = field(default=None, repr=False)
    error_code: str | None = None
    prompt: str = ""
    profile: str = ""
    provider: str | None = None
    model: str = ""
    attempts: tuple[AttemptOutcome, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ReportFields(_Metrics):
    attempts: tuple[AttemptOutcome, ...] = ()
    models: tuple[ModelOutcome, ...] = ()


@dataclass(frozen=True)
class WorkflowResult(ReportFields):
    id: UUID
    session_id: UUID
    status: str
    steps: tuple[StepOutcome, ...]
    sent_requests: int
    total_tokens: int | None
    cost_usd_nano: int | None
    error_code: str | None = None


def _totals(attempts):
    sent = [a for a in attempts if a.sent]

    def complete_sum(name):
        values = [getattr(a, name) for a in sent]
        return None if None in values else sum(values)

    return dict(sent_requests=len(sent), prompt_tokens=complete_sum("prompt_tokens"),
                completion_tokens=complete_sum("completion_tokens"),
                elapsed_ms=complete_sum("elapsed_ms"), total_tokens=complete_sum("total_tokens"),
                cost_usd_nano=complete_sum("cost_usd_nano"),
                known_total_tokens=sum(a.total_tokens for a in sent if a.total_tokens is not None),
                known_cost_usd_nano=sum(a.cost_usd_nano for a in sent if a.cost_usd_nano is not None))


def report_fields(steps, elapsed_ms):
    attempts = tuple(a for step in steps for a in step.attempts)
    groups = defaultdict(list)
    for attempt in attempts:
        if attempt.sent:
            groups[attempt.profile, attempt.provider, attempt.model].append(attempt)
    models = tuple(ModelOutcome(*key, **_totals(group)) for key, group in groups.items())
    totals = _totals(attempts)
    # Время цепочки включает подготовку и паузы, не только вызовы.
    totals.update(elapsed_ms=elapsed_ms, attempts=attempts, models=models)
    return totals


def workflow_result(db, run, steps, attempts, answer):
    definition = run.definition
    roles = {item["name"]: item["prompt"] for item in definition["spec"]["steps"]}
    by_step = defaultdict(list)
    for attempt in sorted(attempts, key=lambda row: row.position):
        by_step[attempt.step_id].append(attempt)
    requests = {r.id: r for r in db.scalars(sa.select(m.LLMRequest).where(
        m.LLMRequest.session_id == run.session_id))}
    outcomes = []
    for step in steps:
        route = definition.get("routes", {}).get(step.name, {})
        profile = route.get("profile", definition.get("profile"))
        model = route.get("model", definition.get("model_name"))
        provider = route.get("provider")
        rows = []
        for item in by_step[step.id]:
            req = requests.get(item.id)
            # В старых определениях провайдер известен только из самой заявки.
            if provider is None and req is not None:
                provider = req.provider
            rows.append(AttemptOutcome(
                step.name, item.position + 1, item.id, req.profile_name if req else profile,
                req.provider if req else provider, req.model_name if req else model,
                item.sent, item.status, req.elapsed_ms if req else None,
                req.prompt_tokens if req else None, req.completion_tokens if req else None,
                item.actual_tokens, item.actual_cost, _finish_reason(req.finish_reason) if req else None,
                item.error_code or (req.error_code if req else None)))
        last = rows[-1] if rows else None
        outcomes.append(StepOutcome(
            step.name, step.status, step.result_id or (last.request_id if last else None),
            answer(db, run, step.result_id) if step.result_id else None,
            last.error_code if last else None, roles[step.name], profile, provider, model,
            tuple(rows), **_totals(rows)))
    return WorkflowResult(run.id, run.session_id, run.status, tuple(outcomes),
                          error_code=run.error_code, **report_fields(outcomes, definition.get("elapsed_ms")))
