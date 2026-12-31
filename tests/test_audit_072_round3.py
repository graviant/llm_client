"""Регрессии третьей проверки сжатия истории на временной SQLite и JSON."""
import json
import sqlite3
from contextlib import closing
from uuid import uuid4
from unittest.mock import Mock
import pytest
from llm_client import LLMClient, TaskRequest, RequestStatus, application, retrieval
from llm_client.file_policy import ContextChanged, FilePolicy
from llm_client.providers import retry
from llm_client.providers.base import ChatResult
from llm_client.context.summary import extract_facts_and_constraints
from llm_client.context.summary import build_history_summary
from llm_client.context.builder import build_messages
from llm_client.context_manager import estimate_tokens
from test_decomposition_materials_071 import setup_profile
from test_history_072 import dialog


@pytest.mark.parametrize("target", ["historical", "current", "earlier_history"])
def test_last_read(dialog, monkeypatch, target):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"current_marker = 77")
    later = source.with_name("later.py")
    if target == "earlier_history":
        later.write_bytes(b"later = 2")
        with client() as app:
            app.ask("Факт: проверяем второй файл.", files=[later], **opts)
            for i in range(2):
                app.ask(f"Финал {i}", no_files=True, **opts)
        provider.chat.reset_mock()
    manual, historical = application.current_source, retrieval.current_source
    armed = seen = revoked = False
    attempts = []

    def deny(file):
        nonlocal revoked
        (file.parent / ".llmignore").write_text(file.name+"\n", encoding="utf8")
        revoked = True

    def read_manual(path, *args, **kwargs):
        nonlocal seen
        value = manual(path, *args, **kwargs)
        if armed and path == other:
            seen = True
            if target == "historical" and not revoked:
                deny(source)
        return value

    def read_history(path, *args, **kwargs):
        value = historical(path, *args, **kwargs)
        if armed and seen and path == source and target == "current" and not revoked:
            deny(other)
        if armed and seen and path == later and target == "earlier_history" and not revoked:
            deny(source)
        return value

    def chat(messages):
        nonlocal armed
        armed = True
        def transport():
            if target == "current":
                attempts.append((FilePolicy().reason(other), "current_marker = 77" in str(messages)))
            else:
                attempts.append((FilePolicy().reason(source), "Цель: сверить исходники." in str(messages)))
            return ChatResult("OK", "stop")
        return retry.with_retry(transport)

    monkeypatch.setattr(application, "current_source", read_manual)
    monkeypatch.setattr(retrieval, "current_source", read_history)
    provider.chat.side_effect = chat
    request = TaskRequest("Дальше", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        try:
            app.run(request)
        except ContextChanged:
            pass
        replay = app.run(request)
    assert revoked
    assert not attempts, attempts
    assert replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"


def extract(*questions):
    history = [dict(role=role, content=text) for question in questions
               for role, text in (("user", question), ("assistant", "Хорошо."))]
    return extract_facts_and_constraints(history)


@pytest.mark.parametrize("context", ["Пример для документации:", "В старой ветке:", "Если тесты пройдут:"])
def test_scope(context):
    result = extract("Используется Python 3.12.", context+"\nИспользуется Python 3.14.")
    assert "Используется Python 3.12" in result.splitlines(), result


@pytest.mark.parametrize("update", ["Переходим на Python 3.12. Не меняй ABI.",
                                    "Переходим на Python 3.12; не меняй ABI.",
                                    "Переходим на Python 3.12. Не меняй ABI. Всё понятно?",
                                    "Запрет:\nНе меняй ABI.\n\nПереходим на Python 3.12."])
def test_update(update):
    result = extract("Используется Python 3.10.", update)
    assert "3.10" not in result and "Используется Python 3.12" in result.splitlines() and "ABI" in result, result


@pytest.mark.parametrize("rule", ["Запрещено публиковать:\nключи и пароли.",
                                  "Запрещено публиковать\nключи и пароли.",
                                  "Никаких внешних API."])
def test_constraint(rule):
    result = extract("Цель: ревизия.", rule)
    assert rule in result, result


def make_client(tmp_path):
    setup_profile(tmp_path, budget=8192)
    (tmp_path/"prompts").mkdir()
    (tmp_path/"prompts/analyst.md").write_text("роль", encoding="utf8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Принял.", "stop")
    return lambda: LLMClient(tmp_path, provider_factory=lambda _: provider), provider


def test_full_dialog(tmp_path):
    client, provider = make_client(tmp_path)
    turns = ["Цель: ревизия.", "Используется Python 3.10.", "Переходим на Python 3.12.",
             "Пример для документации:\nИспользуется Python 3.14.",
             "Запрещено публиковать\nключи и пароли.", "Никаких внешних API."]
    turns.extend(f"Обсудим пункт {i}?" for i in range(24))
    with client() as app:
        for q in turns:
            app.ask(q, no_files=True)
            if q == turns[3]:
                first = app.ask("Дальше", no_files=True, history_summary=True, dry_run=True)
                assert "Используется Python 3.10" in first.messages[1]["content"]
    with client() as app:
        preview = app.ask("Дальше", no_files=True, history_summary=True, dry_run=True)
        app.ask("Дальше", no_files=True, history_summary=True)
    assert preview.messages == provider.chat.call_args.args[0]
    assert (preview.summary_pairs, preview.history_pairs_included) == (28, 2)
    content = preview.messages[1]["content"]
    assert "Используется Python 3.12" in content.splitlines()
    assert "ключи и пароли" in content and "Никаких внешних API" in content


@pytest.mark.parametrize("loss", ["files", "hashes", "both"])
def test_missing_metadata(tmp_path, loss):
    client, _ = make_client(tmp_path)
    source = tmp_path/"module.py"
    source.write_bytes(b"x = 1")
    with client() as app:
        for i in range(3):
            app.ask(f"Факт: пункт {i}", files=[source])
    def count():
        with client() as app:
            return app.ask("Далее", history_summary=True, dry_run=True).summary_pairs
    assert count() == 1
    source.write_bytes(b"x = 2")
    assert count() == 0
    path = tmp_path/"sessions/session.json"
    data = json.loads(path.read_text(encoding="utf8"))
    if loss != "hashes":
        data["messages"][0].pop("files")
    if loss != "files":
        data["messages"][1].pop("source_hashes")
    path.write_text(json.dumps(data), encoding="utf8")
    assert count() == 0


def test_bind_root(tmp_path):
    client, _ = make_client(tmp_path)
    source = tmp_path/"module.py"
    source.write_bytes(b"x = 1")
    with client() as app:
        for i in range(3):
            app.ask(f"Факт: пункт {i}", no_files=True)
        assert app.ask("Далее", history_summary=True, dry_run=True, no_files=True).summary_pairs == 1
        assert app.ask("Смотри", files=[source], dry_run=True, history_summary=True).summary_pairs == 1
        app.ask("Смотри", files=[source], history_summary=True)
    with client() as app:
        counts = []
        for i in range(4):
            counts.append(app.ask("Далее", history_summary=True, dry_run=True, files=[source]).summary_pairs)
            app.ask(f"Дополнение {i}", files=[source])
        assert counts == [2, 3, 4, 5]


@pytest.mark.parametrize("revoke", [False, True])
def test_metadata_after_reply(dialog, tmp_path, revoke):
    client, provider, opts, source = dialog
    def reply(messages):
        if revoke:
            (source.parent/".llmignore").write_text(source.name+"\n", encoding="utf8")
        return ChatResult("Готово", "stop")
    provider.chat.side_effect = reply
    request = TaskRequest("Дальше", history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        app.run(request)
        assert app.run(request).status == RequestStatus.COMPLETED
    assert provider.chat.call_count == 1
    with closing(sqlite3.connect(tmp_path/"test.sqlite3")) as db:
        raw = db.execute("SELECT plan_metadata FROM llm_requests WHERE id=?", (request.request_id.hex,)).fetchone()[0]
        assert bool(json.loads(raw).get("history_summary")) == (not revoke)
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 8


def test_swapped_linkage(tmp_path, dialog):
    client, _, opts, source = dialog
    def count():
        with client() as app:
            return app.ask("Дальше", dry_run=True, history_summary=True, **opts).summary_pairs
    assert count() == 1
    source.write_bytes(b"a = 2")
    assert count() == 0
    with closing(sqlite3.connect(tmp_path/"test.sqlite3")) as db:
        db.execute("PRAGMA foreign_keys=ON")
        a, b = [row[0] for row in db.execute("SELECT request_id FROM messages WHERE sequence_number IN (1,3) ORDER BY sequence_number")]
        assert a != b
        assert db.execute("UPDATE messages SET request_id=NULL WHERE request_id=?", (a,)).rowcount == 2
        assert db.execute("UPDATE messages SET request_id=? WHERE request_id=?", (a,b)).rowcount == 2
        assert db.execute("UPDATE messages SET request_id=? WHERE sequence_number IN (1,2)", (b,)).rowcount == 2
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        db.commit()
    assert count() == 0


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("safety", [1., 1.15, 1.45])
@pytest.mark.parametrize("materials", ["", "Код файла"])
def test_budget_boundaries(merge, safety, materials):
    history = [dict(role=role, content=f"{role} {i} " + ("обсудим " * 8 if i else "Цель: ревизия."))
               for i in range(50) for role in ("user", "assistant")]
    opts = dict(instruction="роль", task="что дальше?", history=history, materials=materials,
                safety=safety, merge_user_messages=merge)
    summary = build_history_summary(history[:-4])
    generous = build_messages(**opts, budget=8192, history_summary=summary)
    assert generous.summary
    needed = sum(estimate_tokens(m["content"], safety) for m in generous.messages)
    for delta in (-1, 0, 1):
        budget = needed + delta
        plan = build_messages(**opts, budget=budget, history_summary=summary)
        assert sum(plan.tokens.values()) == sum(estimate_tokens(m["content"], safety) for m in plan.messages) <= budget
        if delta < 0:
            assert plan == build_messages(**opts, budget=budget)
        else:
            assert plan.summary and plan.history == history[-4:]
            assert str(plan.messages).count("что дальше?") == 1


def test_markdown_blocks():
    result = extract("Используется Python 3.12.",
                     "Пример:\n\nИспользуется Python 3.15.",
                     "Запрещено:\n\n- Выгрузка кода\n- Передача паролей")
    assert "Используется Python 3.12" in result.splitlines()
    assert "Используется Python 3.15." not in result.splitlines()
    assert "- Выгрузка кода\n- Передача паролей" in result


def test_update_before_wrapped_rule():
    result = extract("Используется Python 3.10.", "Переходим на Python 3.12. Запрещено публиковать\nпароли.")
    assert "Используется Python 3.12" in result.splitlines()
    assert "3.10" not in result and "Запрещено публиковать\nпароли." in result


def test_changed_summary_count(dialog):
    client, provider, opts, _ = dialog
    request = TaskRequest("Дальше", request_id=uuid4(), **opts)
    with client() as app:
        with pytest.raises(ContextChanged):
            app.run(request, before_send=lambda plan: setattr(plan, "summary_pairs", 1))
        assert app.run(request).error_code == "context_changed"
    provider.chat.assert_not_called()
