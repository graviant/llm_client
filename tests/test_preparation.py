"""Подготовка одного запроса без реальной БД, SDK и сетевых вызовов."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from llm_client.context.history import Session
from llm_client.file_policy import FileBlocked, FilePolicy
from llm_client.preparation import prepare_request, request_stats
from llm_client.providers import openai_compat, retry
from llm_client.providers.base import ChatResult, Usage
from llm_client.settings.profiles import Capabilities, load_profile
from llm_client.storage.entities import Message, SessionInfo, SessionState


@pytest.fixture
def options(context, config, tmp_path):
    now = datetime.now(timezone.utc)
    state = SessionState(SessionInfo(uuid4(), uuid4(), "Диалог", now, now, revision=7))
    return dict(profile=load_profile("cloud", config), instruction="Роль", task="Задача",
                history=state, files=[], root=tmp_path, policy=FilePolicy(), request_id=uuid4())


def test_read_once_during_real_run(run_client, tmp_path, monkeypatch):
    path = tmp_path / "source.py"
    raw = b"before\r\n"
    path.write_bytes(raw)
    read = Path.read_bytes
    calls = []

    def changing_file(self):
        data = read(self)
        if self == path:
            calls.append(self)
            path.write_bytes(b"after")
        return data

    monkeypatch.setattr(Path, "read_bytes", changing_file)
    result = run_client.client.ask(files=[path])
    assert calls == [path]
    assert "before" in result.plan.messages[-2]["content"]
    assert Session.load(result.session_path).hashes[str(path)] == sha256(raw).hexdigest()


@pytest.mark.parametrize("enabled", [True, False])
def test_version_and_fragments(options, tmp_path, enabled):
    path = tmp_path / "source.bas"
    raw = ("Я" * 60_001).encode("cp1251")
    path.write_bytes(raw)
    empty = tmp_path / "empty.py"
    empty.touch()
    options.update(files=[path, path, empty], snapshot_enabled=enabled,
                   profile=replace(options["profile"], usable_context=100_000, context_window=100_000))
    data = prepare_request(**options)
    digest = sha256(raw).hexdigest()
    a, b, c = data.request.fragments
    assert [a.position, b.position, c.position] == [0, 1, 2]
    assert a.sha256 == b.sha256 == data.selected_files[0].sha256 == digest
    assert a.encoding == "cp1251" and a.relative_path == "source.bas"
    assert (a.char_count, b.start_column, b.estimated_tokens) == (60_000, 60_001, 1)
    assert c.char_count == 0 and c.start_line is c.end_line is c.start_column is None
    assert data.snapshots == ({digest: raw, sha256(b"").hexdigest(): b""} if enabled else {})
    assert "ЯЯЯ" not in str(asdict(data.request))
    assert "ЯЯЯ" not in repr(data)


def test_external_binding(options, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    path = tmp_path / "notes.md"
    path.write_bytes(b"notes")
    options.update(root=root, files=[path])
    data = prepare_request(**options)
    assert data.selected_files[0].root_path == str(tmp_path)
    assert data.selected_files[0].relative_path == "notes.md"
    assert data.fragments[0].relative_path == "../notes.md"


def test_history_identifiers_after_trimming(options):
    info = options["history"].info
    messages = tuple(Message(uuid4(), i + 1, role, "x" * 300, info.created_at)
                     for i, role in enumerate(["user", "assistant"] * 2))
    options.update(history=SessionState(info, messages=messages), files=None)
    data = prepare_request(**options)
    req = data.request
    assert req.id == options["request_id"] and req.revision == 7
    assert req.project_id == info.project_id and req.session_id == info.id
    assert req.plan_metadata.message_ids == tuple(item.id for item in messages[2:])
    assert req.plan_metadata.instruction_sha256 == sha256("Роль".encode()).hexdigest()
    assert req.plan_metadata.tokens_by_section["history"] == 600
    assert req.plan_metadata.tokenizer == "cl100k_base"
    assert all(set(m) == {"role", "content"} for m in data.messages)
    assert data.selected_files is None and not data.fragments and not data.snapshots
    options["profile"] = replace(options["profile"], usable_context=220)
    assert prepare_request(**options).metadata.message_ids == ()


def test_shared_parameters_and_isolation(options, monkeypatch):
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    profile = replace(options["profile"], api_key_env=None, extra={"top_k": 12, "min_p": 0.1},
                      capabilities=Capabilities(merge_user_messages=True, stream_usage=True))
    options.update(profile=profile, overrides={"max_tokens": 70, "top_k": 23}, stream=True)
    data = prepare_request(**options)
    sdk.assert_not_called()
    assert data.metadata.merge_user_messages and data.metadata.prompt_budget == 1130
    assert data.metadata.max_output == 70
    assert data.metadata.prompt_budget + data.metadata.max_output == data.metadata.usable_context
    assert data.request.parameters["temperature"] == 0.1 and data.request.parameters["top_p"] == 0.9
    assert data.request.parameters["extra_body"] == {"top_k": 23, "min_p": 0.1}
    create = sdk.return_value.chat.completions.create
    create.return_value = []
    openai_compat.OpenAICompatProvider(profile).chat(data.messages, on_token=Mock(), **options["overrides"])
    assert create.call_args.kwargs == dict(data.parameters, model=profile.model, messages=data.messages)


def test_safe_metadata(options):
    marker = "private-test-value"
    options["profile"] = replace(options["profile"], capabilities=Capabilities(json_schema=True), extra={
        "headers": {"Authorization": marker}, "custom": [{"nested": marker}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "test", "schema": {"type": "object", "description": marker}}},
        "top_k": 42,
    })
    req = prepare_request(**options).request
    assert marker not in str(asdict(req))
    assert req.parameters["extra_body"]["top_k"] == 42
    assert "messages" not in req.parameters


def test_blocked_source_has_no_snapshot(options, tmp_path):
    path = tmp_path / "restricted.py"
    path.write_bytes(b"data")
    (tmp_path / ".llmignore").write_text("restricted.py", encoding="utf-8")
    options.update(files=[path], snapshot_enabled=True)
    with pytest.raises(FileBlocked):
        prepare_request(**options)


def test_usage_missing_partial_and_zero():
    assert Usage.from_api(None).total is None
    usage = Usage.from_api({"prompt_tokens": 0, "completion_tokens": 10,
                            "completion_tokens_details": {"reasoning_tokens": 4}})
    stats = request_stats(ChatResult("ok", "stop", usage, elapsed=0.125))
    assert stats.prompt_tokens == 0 and stats.total_tokens is None
    assert stats.completion_tokens == 10 and stats.reasoning_tokens == 4 and stats.elapsed_ms == 125
    assert Usage().legacy_json() == {"prompt": 0, "completion": 0, "total": 0}


def test_missing_usage_and_stream_details(options, monkeypatch):
    monkeypatch.setattr(openai_compat, "OpenAI", Mock())
    provider = openai_compat.OpenAICompatProvider(replace(options["profile"], api_key_env=None))
    choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
    assert provider._single(SimpleNamespace(choices=[choice])).usage.total is None
    assert provider._collect([], Mock()).usage.completion is None
    usage = SimpleNamespace(reasoning_tokens=0, total_tokens=12)
    result = provider._collect([
        SimpleNamespace(choices=[], usage={"prompt_tokens": 9, "reasoning_tokens": 2}),
        SimpleNamespace(choices=[], usage=usage),
    ], Mock())
    assert result.usage == Usage(9, None, 12, 0)


def test_no_fabricated_ids_for_json(options):
    options.update(history=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    with pytest.raises(ValueError, match="UUID"):
        prepare_request(**options)
    options["request_id"] = None
    data = prepare_request(**options)
    assert data.request is None and data.metadata.message_ids == () and data.history_count == 2


def test_parameters_not_conflated_with_prompt(options):
    options.update(overrides={"max_tokens": -1})
    with pytest.raises(ValueError, match="max_tokens"):
        prepare_request(**options)
    options.update(overrides={"messages": []})
    with pytest.raises(ValueError, match="служебные"):
        prepare_request(**options)


@pytest.mark.parametrize("failure", ["timeout", "connection", 408, 409, 429, 500, 502, 503, 504])
def test_retry_policy(failure, monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", Mock())
    request = SimpleNamespace(headers={})
    if failure == "timeout":
        error = APITimeoutError(request=request)
    elif failure == "connection":
        error = APIConnectionError(request=request)
    else:
        response = SimpleNamespace(status_code=failure, request=request, headers={}, history=[], next_request=None)
        error = APIStatusError("offline", response=response, body=None)
    send = Mock(side_effect=[error, "ok"])
    if failure == 429:
        assert retry.with_retry(send) == "ok" and send.call_count == 2
    else:
        with pytest.raises(type(error)):
            retry.with_retry(send)
        send.assert_called_once()
