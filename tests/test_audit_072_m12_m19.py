"""Воспроизведение M12–M19 на временных базах и подставном транспорте."""
from contextlib import closing
from hashlib import sha256
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from openai import APIStatusError

from llm_client import LLMClient, RequestStatus, TaskRequest, application
from llm_client.context.builder import build_messages
from llm_client.context.summary import build_history_summary, extract_facts_and_constraints
from llm_client.context_manager import estimate_tokens
from llm_client.file_policy import ContextChanged
from llm_client.providers import retry
from llm_client.providers.base import ChatResult
from test_decomposition_materials_071 import setup_profile
from test_history_072 import dialog


def _change(source, mode):
    if mode == "change":
        source.write_bytes(b"a = 2")
    elif mode == "delete":
        source.unlink()
    else:
        (source.parent / ".llmignore").write_text(source.name + "\n", encoding="utf-8")


@pytest.mark.parametrize("mode", ["change", "delete", "ignore", "retry"])
def test_m12_last_guard(dialog, monkeypatch, mode):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"b = 2")
    read = application.current_source
    armed, revoked, attempts = False, False, []

    def race(path, *args, **kwargs):
        nonlocal revoked
        result = read(path, *args, **kwargs)
        if armed and path == other and not revoked and mode != "retry":
            _change(source, mode)
            revoked = True
        return result

    def transport():
        attempts.append(1)
        if mode == "retry" and len(attempts) == 1:
            response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                                       headers={}, history=[], next_request=None)
            raise APIStatusError("limit", response=response, body={})
        return ChatResult("Ответ", "stop")

    def chat(messages):
        nonlocal armed
        armed = True
        return retry.with_retry(transport)

    monkeypatch.setattr(application, "current_source", race)
    monkeypatch.setattr(retry.time, "sleep", lambda _: _change(source, "change"))
    provider.chat.side_effect = chat
    request = TaskRequest("Дальше", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        with pytest.raises(ContextChanged):
            app.run(request)
        assert revoked or mode == "retry"
        assert len(attempts) == int(mode == "retry")
        replay = app.run(request)
        assert replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"


def _history(*turns):
    return [dict(role=role, content=text) for q, a in turns
            for role, text in (("user", q), ("assistant", a))]


def test_m13_update_with_limit():
    text = extract_facts_and_constraints(_history(
        ("Используется Python 3.10.", "Хорошо."), ("Переходим на Python 3.12. Не меняй ABI.", "Принял.")))
    assert "Используется Python 3.12" in text.splitlines()
    assert "3.10" not in text and "Не меняй ABI." in text


@pytest.mark.parametrize("phrase", [
    "Используем Python 3.14 в качестве примера.",
    "Используется Python 3.10 в старой ветке.",
    "Используем Python 3.14 для эксперимента.",
    "Переходим на Python 3.14, если пройдут тесты.",
    "Предлагаю Python 3.14.",
    "Переходим на Python 3.14?",
    "Python 3.14 не утверждён.",
    "Используем Python 3.14.",
])
def test_m14_assistant_cannot_override_user(phrase):
    text = extract_facts_and_constraints(_history(
        ("Переходим на Python 3.12.", "Хорошо."), ("Сравни варианты, решение не принято.", phrase)))
    assert [line for line in text.splitlines() if line.startswith("Используется Python ")] == [
        "Используется Python 3.12"]


@pytest.mark.parametrize("body", [
    "Запрет:\nПубликация ключей исключена.",
    "Ограничения:\n- Закрытая сеть\n- Ручная проверка",
    "Запрещено:\n1. Выгрузка кода\n2. Пересылка журналов",
])
def test_m15_multiline(body):
    text = extract_facts_and_constraints(_history((body, "Понял.")))
    assert body in text


def test_m16_missing_fragment(dialog, tmp_path):
    client, _, opts, source = dialog
    with client() as app:
        def preview():
            return app.ask("Дальше", history_summary=True, dry_run=True, **opts)
        assert preview().summary_pairs == 1
        source.write_bytes(b"a = 2")
        assert preview().summary_pairs == 0
        with closing(sqlite3.connect(tmp_path / "test.sqlite3")) as conn:
            assert conn.execute("DELETE FROM request_contexts").rowcount == 1
            conn.commit()
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert preview().summary_pairs == 0


@pytest.mark.parametrize("when", ["before_send", "send_guard"])
def test_m17_no_unverified_metadata(dialog, tmp_path, when):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"b = 1")
    digest = sha256(source.read_bytes()).hexdigest()
    request = TaskRequest("Дальше", history_summary=True, files=[other], request_id=uuid4(), **opts)
    with client() as app:
        with pytest.raises(ContextChanged):
            app.run(request, **{when: lambda *args: _change(source, "ignore")})
        replay = app.run(request)
        assert replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"
        provider.chat.assert_not_called()
    with closing(sqlite3.connect(tmp_path / "test.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 6
        meta = conn.execute("SELECT plan_metadata FROM llm_requests WHERE id=?",
                            (request.request_id.hex,)).fetchone()[0]
        assert source.name not in meta and digest not in meta


def test_m18_rootless_json(tmp_path):
    setup_profile(tmp_path)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf-8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Хорошо.", "stop")
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        for i in range(3):
            app.ask(f"Факт: пункт {i}", no_files=True)
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        plans = [app.ask("Дальше", history_summary=True, no_files=flag, dry_run=True)
                 for flag in (True, False)]
        assert [p.summary_pairs for p in plans] == [1, 1]
        assert plans[0].messages == plans[1].messages


@pytest.mark.parametrize("safety", [1., 1.2, 1.45])
def test_m19_only_one_task_label(safety):
    history = _history(("Цель: сборка.", "Да."), ("Вопрос", "Ответ"))
    plan = build_messages(instruction="роль", task="задача", materials="материалы",
                          history=history, history_summary=build_history_summary(history[:2]),
                          budget=4096, safety=safety, merge_user_messages=True)
    assert plan.messages[-1]["content"].count("ТЕКУЩАЯ ЗАДАЧА") == 1
    assert sum(plan.tokens.values()) == sum(estimate_tokens(m["content"], safety) for m in plan.messages)


def test_natural_dialog_60_messages(tmp_path):
    """Независимый корпус без использования генератора штатного эталона."""
    turns = [
        ("Используется Python 3.10.", "Зафиксировал."),
        ("Сравни подходы, решение не принято.", "Используем Python 3.14 в качестве примера."),
        ("Переходим на Python 3.12. Не меняй ABI.", "Принял."),
        ("Запрет:\nПубликация ключей исключена.", "Учту."),
        ("С чем раньше работали?", "Используется Python 3.10 в старой ветке."),
        ("Может быть, перейдём на Python 3.13?", "Если пройдут тесты, обсудим."),
        ("Переходим на Python 3.15, если будет разрешение.", "Пока нет."),
        ("Ограничения:\n- Локальная сеть\n- Ручная проверка", "Хорошо."),
        ("Не разрешаю передачу кода.", "Уточним позднее."),
    ]
    turns.extend((f"Обсудим вариант {i}?", f"Вернёмся к пункту {i} позднее.") for i in range(21))
    assert len(_history(*turns)) == 60
    setup_profile(tmp_path, budget=8192)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf-8")
    provider = Mock()
    provider.chat.side_effect = [ChatResult(a, "stop") for _, a in turns] + [ChatResult("Готово", "stop")]
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        for q, _ in turns:
            app.ask(q, no_files=True)
        args = dict(no_files=True, history_summary=True)
        preview = app.ask("Продолжим", dry_run=True, **args)
        app.ask("Продолжим", **args)
    assert provider.chat.call_args.args[0] == preview.messages
    assert preview.summary_pairs == 28 and preview.history_pairs_included == 2
    text = preview.messages[1]["content"]
    assert [s for s in text.splitlines() if s.startswith("Используется Python ")] == ["Используется Python 3.12"]
    for fact in ("Не меняй ABI.", "Публикация ключей исключена.", "Локальная сеть",
                 "Ручная проверка", "Не разрешаю передачу кода."):
        assert fact in text
