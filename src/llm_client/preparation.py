"""Общая сборка данных запроса без обращения к модели и хранилищу."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from .context.builder import build_messages
from .context.summary import HistorySummary, validate_summary
from .context.summary_sources import verify_revisions
from .file_policy import ContextChanged, FilePolicy
from .project_loader import common_root, file_label, read_source, render_materials, split_source
from .pricing import Tariff, calculate_cost_details, usage_for_tariff
from .usage import usage_record
from .providers.base import ChatResult
from .providers.registry import generation_parameters
from .settings.profiles import ModelProfile
from .storage.entities import (
    ContextFragment, PlanMetadata, PreparedRequest, RequestStats, SelectedFile, SessionState,
)

if TYPE_CHECKING:
    from .retrieval import SearchRequest
    from .search_index import SearchHit

BUILDER_VERSION = "3"

# В журнал передаются только известные параметры генерации. Произвольные поля
# extra_body, сетевые настройки и схемы с пользовательскими текстами туда не входят.
_NUMERIC = {
    "max_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty",
    "frequency_penalty", "repeat_penalty", "repetition_penalty", "stream", "include_usage",
    "top_logprobs", "logprobs", "n", "typical_p", "enable_thinking", "thinking_budget",
}


def _safe_parameters(params: dict, policy: FilePolicy) -> dict:
    safe = {}
    for key, value in params.items():
        if key in _NUMERIC and (value is None or type(value) in (float, int, bool)):
            safe[key] = value
        elif key in ("extra_body", "stream_options") and isinstance(value, dict):
            nested = _safe_parameters(value, policy)
            if nested:
                safe[key] = nested
        elif key == "reasoning_effort" and value in ("none", "minimal", "low", "medium", "high", "xhigh"):
            safe[key] = value
        elif key == "response_format" and isinstance(value, dict):
            if value.get("type") in ("text", "json_schema", "json_object"):
                safe[key] = {"type": value["type"]}
        elif key == "stop":
            stops = value if isinstance(value, list) else [value]
            if all(isinstance(item, str) for item in stops):
                for item in stops:
                    policy.check_text(item, "параметры генерации")
                safe[key] = stops.copy() if isinstance(value, list) else value
    return safe


@dataclass(frozen=True)
class RequestData:
    """Транспорт и временные байты отделены от данных для регистрации."""

    messages: list[dict] = field(repr=False)
    metadata: PlanMetadata
    parameters: dict = field(repr=False)
    fragments: tuple[ContextFragment, ...]
    selected_files: tuple[SelectedFile, ...] | None
    snapshots: dict[str, bytes] = field(repr=False)
    request: PreparedRequest | None
    search_hits: tuple[SearchHit, ...] = field(default=(), repr=False)
    verification_hits: tuple[SearchHit, ...] = field(default=(), repr=False)
    decision_hits: tuple[SearchHit, ...] = field(default=(), repr=False)
    manual_hashes: tuple[tuple[Path, str], ...] = ()

    @property
    def history_count(self) -> int:
        return 2 * self.metadata.history_pairs_included


def _with_profile_tokenizer(prepare):
    @wraps(prepare)
    def scoped(*, profile, **kwargs):
        from .context_manager import use_tokenizer
        with use_tokenizer(profile.tokenizer):
            return prepare(profile=profile, **kwargs)
    return scoped


@_with_profile_tokenizer
def prepare_request(*, profile: ModelProfile, instruction: str, task: str,
                    history: SessionState | list[dict], files: list[Path] | None,
                    root: Path | None, policy: FilePolicy, request_id: UUID | None = None,
                    snapshot_enabled: bool = False, stream: bool = False,
                    overrides: dict | None = None, tariff: Tariff | None = None, log=print,
                    prompt_name: str | None = None, include_history: bool = True,
                    search_request: SearchRequest | None = None,
                    history_summary: str | HistorySummary | None = None,
                    selected_ranges: dict[Path, SelectedFile] | None = None) -> RequestData:
    """None вместо списка файлов сохраняет выбор сессии. JSON-история не имеет UUID."""
    params = generation_parameters(profile, stream, {} if overrides is None else overrides)
    budget = profile.usable_context - params["max_tokens"]
    from .context_manager import TOKENIZER, estimate_tokens

    policy.check_text(instruction, "системная инструкция")
    policy.check_text(task, "задача")
    if isinstance(history, SessionState):
        transport = [{"role": m.role, "content": m.content} for m in history.messages]
    else:
        if request_id is not None:
            raise ValueError("Для регистрации требуется сессия с UUID")
        transport = history

    if not include_history:
        history_summary = None
    elif isinstance(history_summary, str):
        history_summary = HistorySummary(history_summary)
    if history_summary and history_summary.last_sequence_number:
        size = history_summary.last_sequence_number
        scope = {}
        if isinstance(history, SessionState):
            scope = dict(project_id=history.info.project_id, session_id=history.info.id,
                         revision=history.info.revision, message_ids=tuple(m.id for m in history.messages[:size]))
        else:
            scope = dict(revision=len(transport)//2)
        try:
            revisions = verify_revisions(history_summary.source_hashes, root, files is None, profile.api_key_env)
            if not validate_summary(history_summary, revisions, transport[:size], **scope):
                history_summary = None
            else:
                for message in transport[:size]:
                    policy.check_text(message["content"], "история")
        except (ValueError, OSError, TypeError):
            history_summary = None

    paths = list(dict.fromkeys(policy.require(path) for path in files or ()))
    root = root.resolve() if root is not None else common_root(paths)
    selected_ranges = selected_ranges or {}
    if not selected_ranges.keys() <= set(paths):
        raise ContextChanged("Путь фрагмента изменился")
    chunks, fragments, selected = [], [], []
    snapshots, manual = {}, {}
    for index, path in enumerate(paths, 1):
        if search_request is not None:
            from .retrieval import current_source
            source = current_source(path, profile.api_key_env, snapshot=snapshot_enabled)
        else:
            source = read_source(path, policy=policy, snapshot=snapshot_enabled)
        manual[path] = source
        name = file_label(path, root, index)
        policy.check_text(name, "метка файла")
        selection = selected_ranges.get(path)
        if selection is not None:
            if (root is None or not path.is_relative_to(root) or name != selection.relative_path
                    or source.path != path or source.sha256 != selection.sha256
                    or not selection.ranges or not selection.file_id):
                raise ContextChanged("Обновите выбор фрагментов")
            selected.append(selection)
        elif root is not None and path.is_relative_to(root):
            selected.append(SelectedFile(name, source.sha256))
        else:
            # Метка для модели не используется для повторного открытия файла.
            selected.append(SelectedFile(path.name, source.sha256, str(path.parent)))
        if source.snapshot is not None:
            snapshots.setdefault(source.sha256, source.snapshot)
        parts = (split_source(source, name, log=log, ranges=selection.ranges)
                 if selection else split_source(source, name, log=log))
        for chunk in parts:
            chunks.append(chunk)
            text = chunk["text"]
            fragments.append(ContextFragment(
                position=len(fragments), relative_path=name, sha256=source.sha256,
                encoding=source.encoding, start_line=chunk["start_line"] or None,
                end_line=chunk["end_line"] or None, start_column=chunk["start_column"] or None,
                char_count=len(text), estimated_tokens=estimate_tokens(text, profile.tokenizer_safety),
            ))

    materials = render_materials(chunks) if chunks else ""
    retrieval = None
    if search_request is not None:
        from .retrieval import prepare_retrieval
        # Без закреплений ранний отказ уже учитывает всё обязательное ядро.
        # С закреплениями окончательный сборщик должен получить их до оценки:
        # возможны покрытие ручным файлом или более дешёвой парой истории.
        if not search_request.pinned:
            build_messages(instruction=instruction, history=[], materials=materials, task=task,
                           budget=budget, safety=profile.tokenizer_safety,
                           merge_user_messages=profile.capabilities.merge_user_messages)
        retrieval = prepare_retrieval(search_request, root, manual, snapshot=snapshot_enabled,
                                      safety=profile.tokenizer_safety,
                                      manual_ranges={path: item.ranges for path, item in selected_ranges.items()})
    prepared = build_messages(
        instruction=instruction, history=transport if include_history else [], materials=materials,
        task=task, budget=budget, safety=profile.tokenizer_safety,
        merge_user_messages=profile.capabilities.merge_user_messages,
        search_materials=retrieval.materials if retrieval is not None else (),
        history_ids=tuple(msg.id for msg in history.messages)
        if isinstance(history, SessionState) and include_history else (),
        history_summary=history_summary if include_history else None,
    )
    search_plan, search_hits, verification_hits, decision_hits = None, (), (), ()
    if retrieval is not None:
        search_plan, search_hits = retrieval.finish(prepared.search_ids, prepared.search_reasons)
        # Покрытое ручным файлом или полной парой закрепление тоже должно
        # оставаться действительным на момент отправки.
        verification_ids = tuple(dict.fromkeys((*prepared.search_ids, *search_request.pinned)))
        verification_hits = tuple(retrieval.hits[uid] for uid in verification_ids)
        detailed_ids = search_plan.detailed_ids
        decision_hits = tuple(retrieval.hits[d.chunk_id] for d in search_plan.decisions
                              if d.chunk_id in detailed_ids)
        # В request_contexts остаются только действительно включённые исходники.
        # Исторические UUID и координаты записываются отдельно в метаданные.
        for hit in search_hits:
            source = retrieval.sources.get(hit.id)
            if source is None:
                continue
            if source.snapshot is not None:
                snapshots.setdefault(source.sha256, source.snapshot)
            fragments.append(ContextFragment(
                position=len(fragments), relative_path=hit.path, sha256=source.sha256,
                encoding=source.encoding, start_line=hit.start_line, end_line=hit.end_line,
                start_column=hit.start_column, char_count=len(hit.text),
                estimated_tokens=estimate_tokens(hit.text, profile.tokenizer_safety),
            ))
    for message in prepared.history:
        policy.check_text(message["content"], "история диалога")
    for message in prepared.messages:
        policy.check_text(message["content"], "контекст запроса")
    # Отбор сохраняет непрерывный хвост истории, даже если тексты пар совпадают.
    skipped = len(transport) - len(prepared.history)
    ids = ()
    if isinstance(history, SessionState):
        ids = tuple(item.id for item in history.messages[skipped:])
    summary = prepared.summary
    summary_info = None
    if summary is not None:
        summary_info = dict(
            version=summary.version, level=summary.level, sha256=sha256(summary.summary_text.encode()).hexdigest(),
            covered_ids=[str(mid) for mid in summary.covered_message_ids],
            pairs=summary.covered_pair_keys, source_hashes=summary.source_hashes,
            project_id=str(summary.project_id) if summary.project_id else None,
            session_id=str(summary.session_id) if summary.session_id else None,
            revision=summary.revision, covered_messages=summary.last_sequence_number,
        )
    metadata = PlanMetadata(
        history_summary=summary_info,
        builder_version=BUILDER_VERSION, instruction_sha256=sha256(instruction.encode()).hexdigest(),
        message_ids=ids, prompt_budget=budget, tokenizer=profile.tokenizer or TOKENIZER,
        tokenizer_safety=profile.tokenizer_safety,
        context=profile.context, preset=profile.preset, tariff=tariff,
        usable_context=profile.usable_context, max_output=params["max_tokens"],
        history_pairs_included=len(prepared.history) // 2, history_pairs_skipped=skipped // 2,
        tokens_by_section=prepared.tokens, merge_user_messages=profile.capabilities.merge_user_messages,
        prompt_name=prompt_name, search=search_plan,
    )
    parameters = _safe_parameters(params, policy)
    request = None
    if isinstance(history, SessionState) and request_id is not None:
        info = history.info
        request = PreparedRequest(request_id, info.project_id, info.id, info.revision, profile.name,
                                  profile.provider, profile.model, parameters, metadata, tuple(fragments))
    return RequestData(prepared.messages, metadata, parameters, tuple(fragments),
                       None if files is None else tuple(selected), snapshots, request,
                       search_hits, verification_hits, decision_hits,
                       tuple((path, source.sha256) for path, source in manual.items()))


def request_stats(result: ChatResult, tariff: Tariff | None = None) -> RequestStats:
    """Токены рассуждений уже могут входить в completion и total."""
    usage = usage_for_tariff(result.usage, tariff)
    cost = calculate_cost_details(usage, tariff)
    details = usage_record(usage, cost.reason)
    counts = details["counts"]
    return RequestStats(prompt_tokens=counts["prompt"], completion_tokens=counts["completion"],
                        reasoning_tokens=counts["reasoning"], total_tokens=counts["total"],
                        elapsed_ms=round(result.elapsed * 1000), cost_usd_nano=cost.nano,
                        usage_details=details)
