"""Независимая модельная проверка кандидата; код никогда не исполняется."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
import math
import re
from uuid import UUID, uuid4

from .catalog import InputError, parse_id
from .workflow import StepPreview, WorkflowLimits, WorkflowRunner
from .workflow_reporting import ReportFields, StepOutcome, report_fields
from .workflow_routing import require_allowed
from .workflow_spec import WorkflowSpec


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReviewVerdict:
    candidate_sha256: str
    verdict: str
    violations: tuple[str, ...]
    recommendations: tuple[str, ...]


def parse_verdict(text: str, expected_hash: str) -> ReviewVerdict:
    """Строгий JSON и привязка вердикта к конкретному кандидату."""
    def object_pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Повторяющийся ключ вердикта.")
        return result

    try:
        if not isinstance(text, str) or not text.strip() or len(text) > 250_000:
            raise ValueError
        data = json.loads(text, object_pairs_hook=object_pairs)
        if not isinstance(data, dict) or set(data) != {"candidate_sha256", "verdict", "violations", "recommendations"}:
            raise ValueError
        if data["candidate_sha256"] != expected_hash or data["verdict"] not in ("approved", "rejected"):
            raise ValueError
        violations, recommendations = data["violations"], data["recommendations"]
        if not all(isinstance(items, list) and all(isinstance(item, str) and item.strip() for item in items)
                   for items in (violations, recommendations)):
            raise ValueError
        if data["verdict"] == "approved" and violations or (
                data["verdict"] == "rejected" and (not violations or not recommendations)):
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise InputError("Некорректный или устаревший вердикт.") from None
    return ReviewVerdict(expected_hash, data["verdict"], tuple(violations), tuple(recommendations))


@dataclass(frozen=True)
class ToolCheck:
    """Переданный вызывающей стороной результат инструментальных проверок."""
    candidate_sha256: str
    status: str

    def __post_init__(self):
        if not isinstance(self.candidate_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.candidate_sha256):
            raise InputError("Для инструментальной проверки нужен SHA-256 кандидата.")
        if self.status not in {"PASSED", "FAILED", "UNAVAILABLE", "NOT_RUN"}:
            raise InputError("Некорректный статус инструментальной проверки.")


@dataclass(frozen=True)
class ReviewResult(ReportFields):
    candidate: str = field(repr=False)
    model_status: str
    tool_status: str
    corrections: int
    reviewed_sha256: str | None
    verdict: ReviewVerdict | None
    workflow_ids: tuple[UUID, ...]
    sent_requests: int
    total_tokens: int | None
    cost_usd_nano: int | None
    error_code: str | None
    steps: tuple[StepOutcome, ...] = ()
    review_id: UUID | None = None
    review_revision: int | None = None

    @property
    def verified(self):
        return (self.model_status == "APPROVED" and self.tool_status == "PASSED"
                and self.reviewed_sha256 == _digest(self.candidate))


_REVIEW_TASK = (
    "Проверь кандидат по задаче и критериям. Верни только JSON: "
    "candidate_sha256 (скопируй), verdict (approved или rejected), violations (список строк), "
    "recommendations (список строк). При rejected нужны нарушения и рекомендации. "
    "Не утверждай прохождение инструментальных тестов."
)
_FIX_TASK = "Исправь кандидат по замечаниям, верни только полный новый вариант решения, без утверждений о выполнении тестов."


def _spec(*actions):
    steps = {"check": {"name": "check", "prompt": "reviewer", "task": _REVIEW_TASK},
             "fix": {"name": "fix", "prompt": "analyst", "task": _FIX_TASK}}
    return WorkflowSpec.from_mapping({"name": f"review-{actions[0]}",
                                      "steps": [steps[action] for action in actions]})


def _content(task, criteria, candidate):
    return {"task": task, "criteria": list(criteria), "candidate": candidate,
            "candidate_sha256": _digest(candidate)}


class ReviewRunner:
    """Каждый этап — новый изолированный диалог с заранее выбранным получателем."""

    def __init__(self, workflow: WorkflowRunner):
        self.workflow = workflow

    def _prepare(self, project_id, task, criteria, candidate, files, model, context, preset,
                 max_corrections, limits, tool_check, role_profiles, step_profiles, allow_external_profiles, cli_inputs):
        if (not isinstance(task, str) or not task.strip()
                or not isinstance(candidate, str) or not candidate.strip()
                or not isinstance(criteria, (list, tuple)) or not criteria
                or any(not isinstance(c, str) or not c.strip() for c in criteria)):
            raise InputError("Нужны исходная задача, непустой кандидат и критерии проверки.")
        if type(max_corrections) is not int or not 0 <= max_corrections <= 20:
            raise InputError("Число исправлений должно быть от 0 до 20.")
        if not isinstance(limits, WorkflowLimits) or (tool_check is not None and not isinstance(tool_check, ToolCheck)):
            raise InputError("Некорректные лимиты или инструментальная проверка.")
        spec = _spec("check", "fix") if max_corrections else _spec("check")
        pid, definition, previews = self.workflow._prepare(
            spec, project_id, json.dumps(_content(task, criteria, candidate), ensure_ascii=False),
            files, model, context, preset, limits, role_profiles=role_profiles,
            step_profiles=step_profiles, allow_external_profiles=allow_external_profiles, cli_inputs=cli_inputs)
        check = replace(previews[0], data_types=(*previews[0].data_types, "criteria", "candidate"))
        sequence = [check]
        if max_corrections:
            fix = replace(previews[1], pending_inputs=("check",), conditional=True,
                          data_types=(*previews[1].data_types, "criteria", "candidate", "violations", "recommendations"))
            recheck = replace(check, pending_inputs=("fix",), conditional=True)
            sequence.extend((fix, recheck) * max_corrections)
        return pid, definition, tuple(sequence)

    def preview(self, project_id, task: str, criteria, candidate: str, *, files=(),
                model=None, context="default", preset=None, max_corrections=1,
                limits=WorkflowLimits(), tool_check: ToolCheck | None = None,
                role_profiles=None, step_profiles=None, allow_external_profiles=(), _cli_inputs=()) -> tuple[StepPreview, ...]:
        return self._prepare(project_id, task, criteria, candidate, files, model, context, preset,
                             max_corrections, limits, tool_check, role_profiles, step_profiles,
                             allow_external_profiles, _cli_inputs)[2]

    def run(self, project_id, task: str, criteria, candidate: str, *, files=(),
            model=None, context="default", preset=None, max_corrections=1,
            limits=WorkflowLimits(), tool_check: ToolCheck | None = None,
            role_profiles=None, step_profiles=None, allow_external_profiles=(), on_preview=None,
            _cli_inputs=(), review_id=None) -> ReviewResult:
        started = self.workflow.clock()
        files = tuple(files)
        if review_id is not None and not self.workflow.coordinated:
            raise InputError("Для долговечного ревью требуется схема координации.")
        if self.workflow.coordinated:
            from .workflow_coord import Coordinator, _hash, _review_result, start_sync
            rid = parse_id(review_id, "review_id") if review_id is not None else uuid4()
            pid = parse_id(project_id, "project_id")
            intent = _hash([pid, task, criteria, candidate, files, model, context, preset,
                            max_corrections, limits, tool_check, role_profiles, step_profiles,
                            allow_external_profiles, _cli_inputs])
            if review_id is not None and Coordinator(self.workflow.client).replay(
                    rid, intent, project_id=pid, session_id=None, kind="review") is not None:
                with self.workflow.factory() as db:
                    return _review_result(db, rid)
        pid, prepared, previews = self._prepare(
            project_id, task, criteria, candidate, files, model, context, preset, max_corrections,
            limits, tool_check, role_profiles, step_profiles, allow_external_profiles, _cli_inputs)
        criteria = tuple(criteria)
        if on_preview is not None:
            on_preview(previews)
        routes = prepared["routes"]
        require_allowed(routes)
        if self.workflow.coordinated:
            review = dict(max_corrections=max_corrections, tool=asdict(tool_check) if tool_check else None)
            return start_sync(self.workflow, rid, pid, prepared, started, review, intent)
        runs, steps = [], []
        totals = report_fields(steps, None)
        corrections = 0
        last: ReviewVerdict | None = None
        model_status, error = "UNVERIFIED", None

        def remaining():
            # Все дочерние запуски используют общее время начала и общий лимит времени.
            # Перед каждой отправкой пересчитываем остаток времени с учётом подготовки.
            def left(limit, name):
                return None if limit is None else max(0, limit - totals[name])
            return WorkflowLimits(left(limits.max_requests, "sent_requests"),
                                  left(limits.max_tokens, "total_tokens"), limits.max_seconds,
                                  left(limits.max_cost_usd_nano, "cost_usd_nano"))

        def call(action, content):
            nonlocal totals
            if (limits.max_tokens is not None and totals["total_tokens"] is None
                    or limits.max_cost_usd_nano is not None and totals["cost_usd_nano"] is None):
                return None, "missing_usage"
            spec = _spec(action)
            role = spec.steps[0].prompt
            route = routes[action]
            prompt_hash = prepared["prompt_hashes"][role]
            rid = uuid4()
            try:
                # После публикации плана могли отозвать и условного получателя.
                with self.workflow.factory() as db:
                    self.workflow._validate_prepared(prepared, self.workflow._project(db, pid))
                if not runs:
                    # Первый запрос уже подготовлен. Не записываем условное исправление
                    # как безусловное продолжение дочерней цепочки.
                    definition = dict(prepared, spec=spec.as_mapping(), routes={action: route},
                                      prompt_hashes={role: prompt_hash})
                else:
                    _, definition, _ = self.workflow._prepare(
                        spec, pid, json.dumps(content, ensure_ascii=False), files,
                        route["profile"], context, preset, remaining(), routes={action: route},
                        cli_inputs=prepared.get("cli_inputs", ()),
                        allow_external_profiles=prepared["requested_routes"]["allow_external_profiles"])
                    definition["requested_routes"] = prepared["requested_routes"]
                if definition["files"] != prepared["files"] or definition["routes"][action] != route:
                    return None, "inputs_changed"
                if definition["prompt_hashes"][role] != prompt_hash:
                    return None, "prompt_changed"
                result = self.workflow._start_prepared(rid, pid, definition, started_clock=started)
            except (ValueError, OSError):
                return None, "preflight_error"
            runs.append(rid)
            steps.extend(result.steps)
            totals = report_fields(steps, None)
            if result.status != "COMPLETED" or not result.steps[0].answer:
                return None, result.error_code or result.status.lower()
            return result.steps[0].answer, None

        while True:
            content = _content(task, criteria, candidate)
            # В проверку не передаются старые вердикты или история исправлений.
            answer, error = call("check", content)
            if error is not None:
                last, model_status = None, "UNVERIFIED"
                break
            try:
                last = parse_verdict(answer, content["candidate_sha256"])
            except ValueError:
                last, model_status, error = None, "UNVERIFIED", "invalid_verdict"
                break
            if last.verdict == "approved":
                model_status = "APPROVED"
                break
            model_status = "REJECTED"
            if corrections >= max_corrections:
                error = "correction_limit"
                break
            correction_content = {**content, "violations": list(last.violations),
                                  "recommendations": list(last.recommendations)}
            fixed, error = call("fix", correction_content)
            if error is not None:
                # Валидный отказ относится к неизменившемуся кандидату.
                break
            if fixed == candidate:
                error = "unchanged_candidate"
                break
            candidate = fixed
            corrections += 1
            last, model_status = None, "UNVERIFIED"
        tools = "NOT_RUN"
        if tool_check is not None and tool_check.candidate_sha256 == _digest(candidate):
            tools = tool_check.status
        elapsed = self.workflow.clock() - started
        totals["elapsed_ms"] = round(elapsed * 1000) if math.isfinite(elapsed) and elapsed >= 0 else None
        return ReviewResult(candidate, model_status, tools, corrections,
                            last.candidate_sha256 if last else None, last, tuple(runs),
                            error_code=error, steps=tuple(steps), **totals)

    def resume(self, review_id, *, command_id, expected_revision, candidate_sha256,
               retry_unknown=False, attempt_id=None):
        if not self.workflow.coordinated:
            raise InputError("Для продолжения ревью требуется схема координации.")
        from .workflow_coord import resume_sync
        return resume_sync(self.workflow, parse_id(review_id, "review_id"), "review",
                           parse_id(command_id, "command_id"), expected_revision,
                           retry_unknown, attempt_id, candidate_sha256)

    def cancel(self, review_id):
        if not self.workflow.coordinated:
            raise InputError("Для отмены ревью требуется схема координации.")
        from .workflow_coord import cancel_sync
        return cancel_sync(self.workflow, parse_id(review_id, "review_id"), "review")
