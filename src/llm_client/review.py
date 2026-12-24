"""Независимая модельная проверка кандидата; код никогда не исполняется."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from uuid import UUID, uuid4

from .catalog import InputError
from .file_policy import FilePolicy
from .workflow import WorkflowLimits, WorkflowRunner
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
class ReviewResult:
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


class ReviewRunner:
    """Каждый этап — новый изолированный диалог, один и тот же профиль модели."""

    def __init__(self, workflow: WorkflowRunner):
        self.workflow = workflow

    def run(self, project_id, task: str, criteria, candidate: str, *, files=(),
            model=None, context="default", preset=None, max_corrections=1,
            limits=WorkflowLimits(), tool_check: ToolCheck | None = None) -> ReviewResult:
        started = self.workflow.clock()
        if (not isinstance(task, str) or not task.strip()
                or not isinstance(candidate, str) or not candidate.strip()
                or not isinstance(criteria, (list, tuple)) or not criteria
                or any(not isinstance(c, str) or not c.strip() for c in criteria)):
            raise InputError("Нужны исходная задача, непустой кандидат и критерии проверки.")
        if type(max_corrections) is not int or not 0 <= max_corrections <= 20:
            raise InputError("Число исправлений должно быть от 0 до 20.")
        if not isinstance(limits, WorkflowLimits) or (tool_check is not None and not isinstance(tool_check, ToolCheck)):
            raise InputError("Некорректные лимиты или инструментальная проверка.")
        files = tuple(files)
        runs = []
        calls = 0
        tokens: int | None = 0
        cost: int | None = 0
        corrections = 0
        expected = None
        role_hashes = {}
        last: ReviewVerdict | None = None
        model_status, error = "UNVERIFIED", None

        def remaining():
            # Все дочерние запуски используют общее время начала и общий лимит времени.
            # Перед каждой отправкой пересчитываем остаток времени с учётом подготовки.
            return WorkflowLimits(None if limits.max_requests is None else max(0, limits.max_requests - calls),
                None if limits.max_tokens is None else max(0, limits.max_tokens - (tokens or 0)),
                limits.max_seconds, None if limits.max_cost_usd_nano is None else max(0, limits.max_cost_usd_nano - (cost or 0)))

        def call(role, action, step_task, content):
            nonlocal calls, tokens, cost, expected
            if (limits.max_tokens is not None and tokens is None
                    or limits.max_cost_usd_nano is not None and cost is None):
                return None, "missing_usage"
            spec = WorkflowSpec.from_mapping({"name": f"review-{action}", "steps": [
                {"name": action, "prompt": role, "task": step_task}]})
            try:
                pid, definition, _ = self.workflow._prepare(
                    spec, project_id, json.dumps(content, ensure_ascii=False), files,
                    model if expected is None else expected[0], context, preset, remaining())
            except (ValueError, OSError):
                return None, "preflight_error"
            identity = (definition["profile"], definition["model_name"], definition["endpoint"],
                        definition["context"], definition["preset"], definition["files"])
            if expected is None:
                expected = identity
            elif expected != identity:
                return None, "inputs_changed"
            prompt_hash = definition["prompt_hashes"][role]
            if role_hashes.setdefault(role, prompt_hash) != prompt_hash:
                return None, "prompt_changed"
            rid = uuid4()
            result = self.workflow._start_prepared(rid, pid, definition, started_clock=started)
            runs.append(rid)
            calls += result.sent_requests
            tokens = (None if tokens is None or result.total_tokens is None else tokens + result.total_tokens)
            cost = (None if cost is None or result.cost_usd_nano is None else cost + result.cost_usd_nano)
            if result.status != "COMPLETED" or not result.steps[0].answer:
                return None, result.error_code or result.status.lower()
            return result.steps[0].answer, None

        while True:
            candidate_hash = _digest(candidate)
            content = {"task": task, "criteria": list(criteria), "candidate": candidate,
                       "candidate_sha256": candidate_hash}
            # В проверку не передаются старые вердикты или история исправлений.
            answer, error = call("reviewer", "check", _REVIEW_TASK, content)
            if error is not None:
                last, model_status = None, "UNVERIFIED"
                break
            try:
                last = parse_verdict(answer, candidate_hash)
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
            fixed, error = call("analyst", "fix", _FIX_TASK, correction_content)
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
        return ReviewResult(candidate, model_status, tools, corrections,
                            last.candidate_sha256 if last else None, last, tuple(runs),
                            calls, tokens, cost, error)
