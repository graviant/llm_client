"""Общая сборка данных запроса без обращения к модели и хранилищу."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from .context.builder import build_messages
from .file_policy import FilePolicy
from .project_loader import common_root, file_label, read_source, render_materials, split_source
from .providers.base import ChatResult
from .providers.registry import generation_parameters
from .settings.profiles import ModelProfile
from .storage.entities import (
    ContextFragment, PlanMetadata, PreparedRequest, RequestStats, SelectedFile, SessionState,
)

BUILDER_VERSION = "1"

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
    history_count: int
    metadata: PlanMetadata
    parameters: dict = field(repr=False)
    fragments: tuple[ContextFragment, ...]
    selected_files: tuple[SelectedFile, ...] | None
    snapshots: dict[str, bytes] = field(repr=False)
    request: PreparedRequest | None


def prepare_request(*, profile: ModelProfile, instruction: str, task: str,
                    history: SessionState | list[dict], files: list[Path] | None,
                    root: Path | None, policy: FilePolicy, request_id: UUID | None = None,
                    snapshot_enabled: bool = False, stream: bool = False,
                    overrides: dict | None = None, log=print) -> RequestData:
    """None вместо списка файлов сохраняет выбор сессии. JSON-история не имеет UUID."""
    from .context_manager import TOKENIZER, estimate_tokens

    policy.check_text(instruction, "системная инструкция")
    policy.check_text(task, "задача")
    if isinstance(history, SessionState):
        transport = [{"role": m.role, "content": m.content} for m in history.messages]
    else:
        if request_id is not None:
            raise ValueError("Для регистрации требуется сессия с UUID")
        transport = history

    paths = list(dict.fromkeys(policy.require(path) for path in files or ()))
    root = root.resolve() if root is not None else common_root(paths)
    chunks, fragments, selected = [], [], []
    snapshots = {}
    for index, path in enumerate(paths, 1):
        source = read_source(path, policy=policy, snapshot=snapshot_enabled)
        name = file_label(path, root, index)
        if root is not None and path.is_relative_to(root):
            selected.append(SelectedFile(name, source.sha256))
        else:
            # Метка для модели не используется для повторного открытия файла.
            selected.append(SelectedFile(path.name, source.sha256, str(path.parent)))
        if source.snapshot is not None:
            snapshots.setdefault(source.sha256, source.snapshot)
        for chunk in split_source(source, name, log=log):
            chunks.append(chunk)
            text = chunk["text"]
            fragments.append(ContextFragment(
                position=len(fragments), relative_path=name, sha256=source.sha256,
                encoding=source.encoding, start_line=chunk["start_line"] or None,
                end_line=chunk["end_line"] or None, start_column=chunk["start_column"] or None,
                char_count=len(text), estimated_tokens=estimate_tokens(text, profile.tokenizer_safety),
            ))

    params = generation_parameters(profile, stream, overrides or {})
    budget = profile.usable_context - params["max_tokens"]
    prepared = build_messages(
        instruction=instruction, history=transport, materials=render_materials(chunks) if chunks else "",
        task=task, budget=budget, safety=profile.tokenizer_safety,
        merge_user_messages=profile.capabilities.merge_user_messages,
    )
    for message in prepared.history:
        policy.check_text(message["content"], "история диалога")
    # Сборщик сохраняет ссылки на отобранные сообщения. Повтор текста не меняет UUID.
    ids = ()
    if isinstance(history, SessionState):
        identity = {id(msg): item.id for msg, item in zip(transport, history.messages)}
        ids = tuple(identity[id(msg)] for msg in prepared.history)
    metadata = PlanMetadata(
        builder_version=BUILDER_VERSION, instruction_sha256=sha256(instruction.encode()).hexdigest(),
        message_ids=ids, prompt_budget=budget, tokenizer=TOKENIZER, tokenizer_safety=profile.tokenizer_safety,
        tokens_by_section=prepared.tokens, merge_user_messages=profile.capabilities.merge_user_messages,
    )
    parameters = _safe_parameters(params, policy)
    request = None
    if isinstance(history, SessionState) and request_id is not None:
        info = history.info
        request = PreparedRequest(request_id, info.project_id, info.id, info.revision, profile.name,
                                  profile.provider, profile.model, parameters, metadata, tuple(fragments))
    return RequestData(prepared.messages, len(prepared.history), metadata, parameters, tuple(fragments),
                       None if files is None else tuple(selected), snapshots, request)


def request_stats(result: ChatResult) -> RequestStats:
    """Токены рассуждений уже могут входить в completion и total."""
    usage = result.usage
    return RequestStats(prompt_tokens=usage.prompt, completion_tokens=usage.completion,
                        reasoning_tokens=usage.reasoning, total_tokens=usage.total,
                        elapsed_ms=round(result.elapsed * 1000))
