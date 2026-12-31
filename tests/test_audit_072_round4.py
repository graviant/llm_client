"""Регрессии четвёртого аудита 0.7.2. Только временные данные."""
import json
import os
import sqlite3
from contextlib import closing
from unittest.mock import Mock
from uuid import uuid4

import pytest
from llm_client import LLMClient, TaskRequest, RequestStatus, application, retrieval
from llm_client.context.summary import extract_facts_and_constraints
from llm_client.file_policy import ContextChanged, FilePolicy
from llm_client.providers import retry
from llm_client.providers.base import ChatResult
from test_decomposition_materials_071 import setup_profile
from test_history_072 import dialog


def memory(*turns):
    return extract_facts_and_constraints(
        [dict(role=r, content=t) for q in turns for r, t in (("user", q), ("assistant", "Принял."))])


def current(text):
    return [s for s in text.splitlines() if s.startswith("Используется Python ")]


@pytest.mark.parametrize("line", [
    "Переходим на Python 3.14. Это только пример, решение не принято.",
    "Используется Python 3.14. Это пример из старой документации.",
    "Переходим на Python 3.14. Но только если пройдут тесты.",
    "В старой версии проекта:\nИспользуется Python 3.14.",
    "Пример:\n\nИспользуется Python 3.14.",
    "Переходим на Python 3.14, если пройдут тесты.",
], ids=["post_example", "post_document", "post_condition", "old_project", "header", "inline"])
def test_unconfirmed(line):
    result = memory("Используется Python 3.12.", line)
    assert current(result) == ["Используется Python 3.12"]


@pytest.mark.parametrize("line", [
    "Переходим на Python 3.12. Не меняй ABI. Всё понятно?",
    "Всё понятно? Переходим на Python 3.12.",
    "Пример:\nИспользуется Python 3.11.\nАктуальное решение:\nПереходим на Python 3.12.",
    "Пример:\nИспользуется Python 3.11.\n\nАктуальное решение:\nПереходим на Python 3.12.",
], ids=["question_after", "question_before", "two_headings", "two_paragraphs"])
def test_decision(line):
    result = memory("Используется Python 3.10.", line)
    assert current(result) == ["Используется Python 3.12"]


@pytest.mark.parametrize("body", [
    "Запрещено:\n- Выгрузка кода\n\n- Передача паролей",
    "Запрещено:\n\n- Выгрузка кода\n- Передача паролей",
    "Запрещено:\n\n- Выгрузка кода\n\n- Передача паролей",
    "Запрещено:\n1. Выгрузка кода\n\n2. Передача паролей",
], ids=["loose","tight","blank_header","numbered"])
def test_list(body):
    result = memory("Цель: ревизия.", body)
    assert "Выгрузка кода" in result and "Передача паролей" in result


def client_for(tmp_path):
    setup_profile(tmp_path, budget=8192)
    (tmp_path/"prompts").mkdir()
    (tmp_path/"prompts/analyst.md").write_text("роль", encoding="utf8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Принял.", "stop")
    return lambda: LLMClient(tmp_path, provider_factory=lambda _: provider), provider


@pytest.mark.parametrize("merge", [False, True])
def test_natural(tmp_path, merge):
    client, provider = client_for(tmp_path)
    setup_profile(tmp_path, budget=8192, merge=merge)
    turns = ["Цель: ревизия.", "Используется Python 3.10.", "Переходим на Python 3.12.",
             "Используется Python 3.14. Это пример из старой документации.",
             "Запрещено:\n- Выгрузка кода\n\n- Передача паролей"]
    turns += [f"Обсудим пункт {i}?" for i in range(25)]
    with client() as app:
        for i, q in enumerate(turns):
            app.ask(q, no_files=True)
            if i == 3:
                first = app.ask("Далее", no_files=True, history_summary=True, dry_run=True)
                assert "Используется Python 3.10" in str(first.messages)
    with client() as app:
        args = dict(no_files=True, history_summary=True)
        p = app.ask("Далее", dry_run=True, **args)
        app.ask("Далее", **args)
    assert p.messages == provider.chat.call_args.args[0]
    assert (p.summary_pairs, p.history_pairs_included) == (28, 2)
    wire = "\n".join(m["content"] for m in p.messages)
    assert current(wire) == ["Используется Python 3.12"] and "Передача паролей" in wire


@pytest.mark.parametrize("mode", ["valid", "stale", "generator_failure", "disabled"])
def test_guard_when_fallback(dialog, monkeypatch, mode):
    client, provider, opts, source = dialog
    other = source.with_name("allowed.py")
    other.write_bytes(b"current_marker = 45")
    if mode == "stale":
        source.write_bytes(b"a = 2")
    if mode == "generator_failure":
        monkeypatch.setattr("llm_client.context.summary.safe_summarize_history", lambda *a, **k: None)
    attempts, counts = [], []
    def deny(plan):
        counts.append(plan.summary_pairs)
        (other.parent/".llmignore").write_text(other.name+"\n", encoding="utf8")
    def chat(messages):
        def transport():
            attempts.append((FilePolicy().reason(other), "current_marker = 45" in str(messages)))
            return ChatResult("OK", "stop")
        return retry.with_retry(transport)
    provider.chat.side_effect = chat
    request = TaskRequest("Далее", files=[other], history_summary=mode != "disabled", request_id=uuid4(), **opts)
    with client() as app:
        try:
            app.run(request, before_send=deny)
        except ContextChanged:
            pass
        replay = app.run(request)
    assert counts == [int(mode == "valid")]
    assert not attempts and replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"


@pytest.mark.parametrize("preserve", [False, True])
def test_edit_in_last_read(dialog, monkeypatch, preserve):
    client, provider, opts, source = dialog
    other = source.with_name("current.py")
    other.write_bytes(b"x = 1")
    manual, historical = application.current_source, retrieval.current_source
    armed = seen = changed = False
    attempts = []
    def read_manual(path, *args, **kwargs):
        nonlocal seen
        value = manual(path, *args, **kwargs)
        if armed and path == other:
            seen = True
        return value
    def read_history(path, *args, **kwargs):
        nonlocal changed
        value = historical(path, *args, **kwargs)
        if seen and path == source and not changed:
            old = other.stat()
            other.write_bytes(b"x = 2")
            os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns + (0 if preserve else 2000000000)))
            changed = True
        return value
    def chat(messages):
        nonlocal armed
        armed = True
        def transport():
            attempts.append((other.read_bytes(), "x = 1" in str(messages)))
            return ChatResult("OK", "stop")
        return retry.with_retry(transport)
    monkeypatch.setattr(application, "current_source", read_manual)
    monkeypatch.setattr(retrieval, "current_source", read_history)
    provider.chat.side_effect = chat
    request = TaskRequest("Далее", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        try:
            app.run(request)
        except ContextChanged:
            pass
        replay = app.run(request)
    assert changed and not attempts and replay.error_code == "context_changed"


@pytest.mark.parametrize("loss", ["null", "strings", "owner", "empty_lists", "digest"])
def test_json_metadata(tmp_path, loss):
    client, _ = client_for(tmp_path)
    source = tmp_path/"module.py"
    source.write_bytes(b"x = 1")
    with client() as app:
        for i in range(4):
            app.ask(f"Факт: пункт {i}", files=[source] if i == 0 else [], no_files=i != 0)
    def count():
        with client() as app:
            return app.ask("Далее", files=[source], history_summary=True, dry_run=True).summary_pairs
    assert count() == 2
    source.write_bytes(b"x = 2")
    assert count() == 0
    path = tmp_path/"sessions/session.json"
    data = json.loads(path.read_text(encoding="utf8"))
    q, a = data["messages"][:2]
    if loss == "digest":
        a.pop("source_manifest_sha256")
        source.write_bytes(b"x = 1")
    elif loss == "owner":
        a.pop("project_root_sha256")
        source.write_bytes(b"x = 1")
    else:
        q["files"] = a["source_hashes"] = {"empty_lists": [], "strings": "", "null": None}[loss]
    path.write_text(json.dumps(data), encoding="utf8")
    assert count() == 0


@pytest.mark.parametrize("bad", [None, 4, "bad", "0", 0.0])
def test_revision(dialog, tmp_path, bad):
    client, _, opts, source = dialog
    with closing(sqlite3.connect(tmp_path/"test.sqlite3")) as db:
        assert db.execute("UPDATE llm_requests SET plan_metadata=json_set(plan_metadata, '$.revision', ?) WHERE id=(SELECT request_id FROM messages WHERE sequence_number=1)", (bad,)).rowcount == 1
        meta = db.execute("SELECT plan_metadata FROM llm_requests WHERE id=(SELECT request_id FROM messages WHERE sequence_number=1)").fetchone()[0]
        assert json.loads(meta)["revision"] == bad
        db.commit()
    with client() as app:
        assert app.ask("Далее", history_summary=True, dry_run=True, **opts).summary_pairs == 0


@pytest.mark.parametrize("target", ["prompt", "task", "manual"])
def test_last_permissions(dialog, tmp_path, monkeypatch, target):
    client, provider, opts, source = dialog
    other = source.with_name("current.py")
    other.write_bytes(b"manual_marker = 45")
    path = {"prompt": tmp_path/"prompts/analyst.md", "task": tmp_path/"task.md", "manual": other}[target]
    marker = "audit_marker_" + target
    path.write_text(marker, encoding="utf8")
    manual, historical = application.current_source, retrieval.current_source
    armed = seen = changed = False
    attempts = []
    def read_manual(p, *args, **kwargs):
        nonlocal seen
        value = manual(p, *args, **kwargs)
        if armed and p == other:
            seen = True
        return value
    def read_history(p, *args, **kwargs):
        nonlocal changed
        value = historical(p, *args, **kwargs)
        if seen and p == source and not changed:
            (path.parent/".llmignore").write_text(path.name+"\n", encoding="utf8")
            changed = True
        return value
    def chat(messages):
        nonlocal armed
        armed = True
        def transport():
            attempts.append((FilePolicy().reason(path), marker in str(messages)))
            return ChatResult("OK", "stop")
        return retry.with_retry(transport)
    monkeypatch.setattr(application, "current_source", read_manual)
    monkeypatch.setattr(retrieval, "current_source", read_history)
    provider.chat.side_effect = chat
    request = TaskRequest(None, files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        try:
            app.run(request)
        except ContextChanged:
            pass
        replay = app.run(request)
    assert changed and not attempts and replay.error_code == "context_changed"


def test_example_after_decision():
    result = memory("Используется Python 3.10.",
                    "Переходим на Python 3.12.\nПример:\nИспользуется Python 3.14.")
    assert current(result) == ["Используется Python 3.12"]


def test_qualification_on_next_line():
    result = memory("Используется Python 3.12.",
                    "Переходим на Python 3.14.\nЭто пример, решение не принято.")
    assert current(result) == ["Используется Python 3.12"]
