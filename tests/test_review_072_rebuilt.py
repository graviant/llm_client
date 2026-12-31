"""Замена утраченных внешних наборов test_review_072*.py (0.7.2).

Составлена заново по описаниям трёх проверок в docs/AUDIT_HISTORY.md. Это не прежние
86 проверок. Используются только временные SQLite и JSON с подставным провайдером.
"""
import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from openai import APIStatusError

import history_benchmark_072 as benchmark
from llm_client import LLMClient, RequestStatus, TaskRequest
from llm_client.context import summary as summary_module
from llm_client.context.builder import build_messages
from llm_client.context.summary import build_history_summary, extract_facts_and_constraints
from llm_client.context_manager import estimate_tokens
from llm_client.file_policy import ContextChanged
from llm_client.providers import retry
from llm_client.providers.base import ChatResult
from test_decomposition_materials_071 import setup_profile
from test_history_072 import dialog  # noqa: F401


def pairs(*turns):
    return [dict(role=role, content=text) for turn in turns
            for role, text in zip(("user", "assistant"), turn if isinstance(turn, tuple) else (turn, "Учту."))]


def memory(*turns):
    return extract_facts_and_constraints(pairs(*turns))


def current(text):
    return [s for s in text.splitlines() if s.startswith("Используется Python ")]


def json_client(base, *, merge=False):
    setup_profile(base, budget=8192, merge=merge)
    (base / "prompts").mkdir(exist_ok=True)
    (base / "prompts/analyst.md").write_text("роль", encoding="utf8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Учту.", "stop")
    return (lambda: LLMClient(base, provider_factory=lambda _: provider)), provider


def spoil(path, mode):
    if mode == "change":
        path.write_bytes(path.read_bytes() + b"\n# new")
    elif mode == "delete":
        path.unlink()
    else:
        (path.parent / ".llmignore").write_text(path.name + "\n", encoding="utf8")


def assert_stopped(app, request, **callbacks):
    with pytest.raises(ContextChanged):
        app.run(request, **callbacks)
    replay = app.run(request)
    assert replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"


# Первый и повторный аудиты: включение режима, происхождение, дубли, решения, роли.

def test_mode_is_opt_in_and_keeps_history(tmp_path):
    client, provider = json_client(tmp_path)
    questions = ["Цель: проверить архив.", "Факт: архив один.", "Обсудим А?", "Обсудим Б?"]
    with client() as app:
        for q in questions:
            app.ask(q, no_files=True)
    stored = (tmp_path / "sessions/session.json").read_bytes()
    with client() as app:
        plain = app.ask("Далее", no_files=True, dry_run=True)
        assert plain == app.ask("Далее", no_files=True, dry_run=True, history_summary=False)
        short = app.ask("Далее", no_files=True, dry_run=True, history_summary=True)
    assert (plain.summary_pairs, plain.history_pairs_included) == (0, 4)
    assert (short.summary_pairs, short.history_pairs_included) == (2, 2)
    contents = [m["content"] for m in short.messages]
    assert all(contents.count(q) == 1 for q in questions[2:])
    assert not any(q in contents for q in questions[:2])
    assert (tmp_path / "sessions/session.json").read_bytes() == stored


@pytest.mark.parametrize("count", [0, 1, 2])
def test_short_dialog_is_not_compressed(tmp_path, count):
    client, _ = json_client(tmp_path)
    with client() as app:
        for i in range(count):
            app.ask(f"Факт: пункт {i}.", no_files=True)
        plan = app.ask("Далее", no_files=True, history_summary=True, dry_run=True)
    assert plan.summary_pairs == 0 and plan.history_pairs_included == count


def test_history_off_removes_summary(tmp_path):
    client, _ = json_client(tmp_path)
    with client() as app:
        for i in range(4):
            app.ask(f"Факт: секретный пункт {i}.", no_files=True)
        plan = app.ask("Далее", no_files=True, history_summary=True, include_history=False, dry_run=True)
    assert not plan.summary_pairs and not plan.history_pairs_included
    assert "секретный пункт" not in str(plan.messages)


def test_growing_history_updates_version(tmp_path):
    client, _ = json_client(tmp_path)
    seen = []
    for q in ("Используется Python 3.10.", "Обсудим А?", "Переходим на Python 3.12.", "Обсудим Б?",
              "Обсудим В?", "Обсудим Г?"):
        with client() as app:
            app.ask(q, no_files=True)
            plan = app.ask("Далее", no_files=True, history_summary=True, dry_run=True)
            if plan.summary_pairs:
                seen.append(current("\n".join(m["content"] for m in plan.messages)))
    assert seen == [["Используется Python 3.10"]] * 2 + [["Используется Python 3.12"]] * 2


@pytest.mark.parametrize("answer", [
    "Используем Python 3.13.",
    "Переходим на Python 3.13, это лучше.",
    "Решение: переходим на Python 3.13.",
])
def test_model_does_not_make_first_decision(answer):
    assert not current(memory(("Какой вариант лучше?", answer), "Цель: выбрать версию."))


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("safety", [1.0, 1.2, 1.45])
def test_roles_heading_and_budget(merge, safety):
    history = pairs("Цель: проверить роли.", "Нельзя менять схему.", "Обсудим А?", "Обсудим Б?")
    plan = build_messages(instruction="роль", task="уникальная задача", materials="материал", history=history,
                          budget=4096, safety=safety, merge_user_messages=merge,
                          history_summary=build_history_summary(history[:4]))
    text = "\n".join(m["content"] for m in plan.messages)
    assert plan.summary and plan.history == history[4:]
    assert text.count("уникальная задача") == 1 and text.count("Нельзя менять схему.") == 1
    assert sum(plan.tokens.values()) == sum(estimate_tokens(m["content"], safety) for m in plan.messages)
    if merge:
        roles = [m["role"] for m in plan.messages]
        assert all(a != b for a, b in zip(roles, roles[1:])) and text.count("ТЕКУЩАЯ ЗАДАЧА") == 1


@pytest.mark.parametrize("spoiled", ["extra", "lost_rule"])
def test_benchmark_rejects_wrong_summary(monkeypatch, spoiled):
    extract = summary_module.extract_facts_and_constraints

    def wrong(history, *level):
        text = extract(history, *level)
        if spoiled == "extra":
            return text + "\nРазрешено: публиковать ключи API."
        return text.replace(benchmark.CRITICAL[0], "")

    monkeypatch.setattr(summary_module, "extract_facts_and_constraints", wrong)
    with pytest.raises(AssertionError, match="Критерии"):
        benchmark.benchmark_compression()


@pytest.mark.parametrize("mode", ["change", "delete", "ignore"])
def test_stale_source_falls_back_and_recovers(dialog, mode):
    client, provider, opts, source = dialog
    original = source.read_bytes()
    other = source.with_name("other.py")
    other.write_bytes(b"value = 7")

    def preview():
        with client() as app:
            # Недоступный файл текущего набора остановил бы сам запрос, поэтому набор другой.
            return app.ask("Далее", files=[other], history_summary=True, dry_run=True, **opts)

    assert preview().summary_pairs == 1
    spoil(source, mode)
    stale = preview()
    assert stale.summary_pairs == 0 and stale.history_pairs_included == 3
    source.write_bytes(original)
    (source.parent / ".llmignore").unlink(missing_ok=True)
    assert preview().summary_pairs == 1
    provider.chat.assert_not_called()


def test_no_files_keeps_plain_history(dialog):
    client, _, opts, _ = dialog
    with client() as app:
        plan = app.ask("Далее", no_files=True, history_summary=True, dry_run=True, **opts)
    # Файл первой пары в этом режиме не читается, поэтому резюме нельзя подтвердить.
    assert plan.summary_pairs == 0 and plan.history_pairs_included == 3


@pytest.mark.parametrize("damage", ["path", "hash", "digest", "revision_shift", "revision_negative", "revision_bool"])
def test_damaged_sqlite_provenance(dialog, tmp_path, damage):
    client, _, opts, source = dialog
    source.with_name("twin.py").write_bytes(source.read_bytes())
    first = "(SELECT request_id FROM messages WHERE sequence_number=1)"
    meta = f"UPDATE llm_requests SET plan_metadata={{}} WHERE id={first}"
    sql = {
        "path": f"UPDATE request_contexts SET relative_path='twin.py' WHERE request_id={first}",
        "hash": f"UPDATE request_contexts SET sha256='{'0' * 64}' WHERE request_id={first}",
        "digest": meta.format("json_remove(plan_metadata, '$.fragment_digest')"),
        "revision_shift": meta.format("json_set(plan_metadata, '$.revision', 1)"),
        "revision_negative": meta.format("json_set(plan_metadata, '$.revision', -1)"),
        "revision_bool": meta.format("json_set(plan_metadata, '$.revision', json('false'))"),
    }[damage]
    with closing(sqlite3.connect(tmp_path / "test.sqlite3")) as db:
        assert db.execute(sql).rowcount == 1
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
        db.commit()
    with client() as app:
        plan = app.ask("Далее", history_summary=True, dry_run=True, **opts)
    assert plan.summary_pairs == 0 and plan.history_pairs_included == 3


def test_sessions_are_isolated(dialog):
    client, provider, opts, _ = dialog
    with client() as app:
        other = dict(opts, session_id=app.create_session(opts["project_id"]).id)
        for q in ("Факт: соседний диалог 731.", "Обсудим А?", "Обсудим Б?"):
            app.ask(q, no_files=True, **other)
        own = app.ask("Далее", history_summary=True, dry_run=True, **opts)
        near = app.ask("Далее", history_summary=True, dry_run=True, **other)
    assert own.summary_pairs == near.summary_pairs == 1
    assert "731" not in str(own.messages) and "сверить исходники" not in str(near.messages)


def test_source_changed_during_answer(dialog, tmp_path):
    client, provider, opts, source = dialog

    def answer(_):
        spoil(source, "change")
        return ChatResult("Готово", "stop")

    provider.chat.side_effect = answer
    request = TaskRequest("Далее", history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        app.run(request)
        assert app.run(request).status == RequestStatus.COMPLETED
    assert provider.chat.call_count == 1
    with closing(sqlite3.connect(tmp_path / "test.sqlite3")) as db:
        raw = db.execute("SELECT plan_metadata FROM llm_requests WHERE id=?", (request.request_id.hex,)).fetchone()[0]
    assert not json.loads(raw).get("history_summary")


# Третий аудит: последняя проверка перед отправкой, область примера, запреты, состав JSON.

@pytest.mark.parametrize("stage", ["before_send", "send_guard"])
@pytest.mark.parametrize("target", ["historical", "current"])
@pytest.mark.parametrize("mode", ["change", "delete", "ignore"])
def test_late_change_stops_sending(dialog, stage, target, mode):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"value = 7")
    victim = source if target == "historical" else other
    done = []

    def callback(*_):
        if not done:
            done.append(1)
            spoil(victim, mode)

    request = TaskRequest("Далее", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        assert_stopped(app, request, **{stage: callback})
    assert done
    provider.chat.assert_not_called()


@pytest.mark.parametrize("target", ["historical", "current"])
def test_no_retry_after_source_removed(dialog, monkeypatch, target):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"value = 7")
    attempts = []

    def transport():
        attempts.append(1)
        response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                                   headers={}, history=[], next_request=None)
        raise APIStatusError("limit", response=response, body={})

    monkeypatch.setattr(retry.time, "sleep", lambda _: spoil(source if target == "historical" else other, "delete"))
    provider.chat.side_effect = lambda _: retry.with_retry(transport)
    request = TaskRequest("Далее", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        assert_stopped(app, request)
    assert len(attempts) == 1


@pytest.mark.parametrize("header", ["Пример из документации:", "В прежней ветке проекта:",
                                    "При условии успешных тестов:", "Для примера:"])
def test_header_limits_scope(header):
    text = memory("Используется Python 3.12.", f"{header}\nПереходим на Python 3.14.")
    assert current(text) == ["Используется Python 3.12"] and f"{header} Переходим на Python 3.14." in text


@pytest.mark.parametrize("rule", [
    "Нельзя отправлять наружу\nисходники и журналы.",
    "Никакой автоматической отправки.",
    "Обязательно:\n- ручная проверка\n- запись в журнал",
    "Запрет: не трогать\nрабочую базу",
    "Нельзя:\n\n* править схему\n\n* удалять записи",
    "Ограничения:\n\n1) закрытая сеть\n\n2) ручной запуск\n\n3) без выгрузки",
])
def test_whole_rule_is_kept(rule):
    text = memory("Цель: сборка.", rule)
    assert all(line.strip() in text for line in rule.splitlines())


@pytest.mark.parametrize("damage", ["swapped_hashes", "wrong_type", "forged_empty", "no_manifest"])
def test_damaged_json_provenance(tmp_path, damage):
    client, _ = json_client(tmp_path)
    files = [tmp_path / "a.py", tmp_path / "b.py"]
    for i, file in enumerate(files):
        file.write_text(f"x = {i}", encoding="utf8")
    with client() as app:
        for i in range(4):
            app.ask(f"Факт: пункт {i}.", files=files)

    def preview():
        with client() as app:
            return app.ask("Далее", files=files, history_summary=True, dry_run=True)

    assert preview().summary_pairs == 2
    path = tmp_path / "sessions/session.json"
    data = json.loads(path.read_text(encoding="utf8"))
    question, answer = data["messages"][:2]
    if damage == "swapped_hashes":
        answer["source_hashes"].reverse()
    elif damage == "wrong_type":
        answer["source_hashes"][0] = 5
    elif damage == "forged_empty":
        question["files"], answer["source_hashes"] = [], []
    else:
        answer.pop("source_manifest_sha256")
    path.write_text(json.dumps(data), encoding="utf8")
    plan = preview()
    assert plan.summary_pairs == 0 and plan.history_pairs_included == 4
    assert "Факт: пункт 0." in str(plan.messages)


def test_old_revision_of_same_file(tmp_path):
    client, _ = json_client(tmp_path)
    source = tmp_path / "a.py"
    with client() as app:
        for i in range(4):
            source.write_text(f"x = {min(i, 1)}", encoding="utf8")
            app.ask(f"Факт: пункт {i}.", files=[source])
        # Первая пара видела другую версию файла, поэтому её пересказ не подтверждён.
        assert app.ask("Далее", files=[source], history_summary=True, dry_run=True).summary_pairs == 0


# Четвёртый аудит: права без резюме, подмена с прежними атрибутами, оговорки, длинный диалог.

@pytest.mark.parametrize("target", ["prompt", "task", "manual"])
def test_permissions_in_plain_mode(dialog, tmp_path, target):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"value = 7")
    path = {"prompt": tmp_path / "prompts/analyst.md", "task": tmp_path / "task.md", "manual": other}[target]
    request = TaskRequest(None, files=[other], request_id=uuid4(), **opts)
    with client() as app:
        assert_stopped(app, request, before_send=lambda _: spoil(path, "ignore"))
    provider.chat.assert_not_called()


@pytest.mark.parametrize("target", ["historical", "current"])
def test_same_size_and_time_replacement(dialog, target):
    client, provider, opts, source = dialog
    other = source.with_name("other.py")
    other.write_bytes(b"b = 1")
    victim = source if target == "historical" else other

    def replace(_):
        old, data = victim.stat(), victim.read_bytes()
        victim.write_bytes(data[:-1] + b"9")
        os.utime(victim, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert victim.stat().st_size == old.st_size and victim.stat().st_mtime_ns == old.st_mtime_ns

    request = TaskRequest("Далее", files=[other], history_summary=True, request_id=uuid4(), **opts)
    with client() as app:
        assert_stopped(app, request, before_send=replace)
    provider.chat.assert_not_called()


@pytest.mark.parametrize("line", [
    "Используется Python 3.14. Это образец из руководства.",
    "Переходим на Python 3.14. Решение ещё не утверждено.",
    "Переходим на Python 3.14. Но только после согласования.",
    "В другом проекте:\nПереходим на Python 3.14.",
    "Гипотетически. Переходим на Python 3.14.",
])
def test_reservation_blocks_version(line):
    assert current(memory("Используется Python 3.12.", line)) == ["Используется Python 3.12"]


@pytest.mark.parametrize("line", [
    "Вопросов нет? Тогда к делу. Переходим на Python 3.12.",
    "Образец:\nИспользуется Python 3.9.\nИтог:\nПереходим на Python 3.12.",
    "Переходим на Python 3.12; схему не меняй. Готов?",
])
def test_decision_near_question_or_example(line):
    assert current(memory("Используется Python 3.10.", line)) == ["Используется Python 3.12"]


@pytest.mark.parametrize("merge", [False, True])
def test_sixty_messages_after_restart(tmp_path, merge):
    client, provider = json_client(tmp_path, merge=merge)
    questions = ["Цель: подготовить выпуск.", "Сейчас используется Python 3.10.", "Журнал хранится в SQLite.",
                 "Нельзя:\n\n- менять схему\n\n- удалять журнал", "Решили перейти на Python 3.12.",
                 "Образец:\nИспользуется Python 3.14.", "Переходим на Python 3.15. Решение не принято."]
    questions += [f"Обсудим раздел {i}?" for i in range(30 - len(questions))]
    with client() as app:
        for q in questions:
            app.ask(q, no_files=True)
    with client() as app:
        plan = app.ask("Далее", no_files=True, history_summary=True, dry_run=True)
        app.ask("Далее", no_files=True, history_summary=True)
    assert plan.messages == provider.chat.call_args.args[0]
    assert (plan.summary_pairs, plan.history_pairs_included) == (28, 2)
    text = "\n".join(m["content"] for m in plan.messages)
    assert current(text) == ["Используется Python 3.12"]
    assert all(s in text for s in ("Цель: подготовить выпуск.", "Журнал хранится в SQLite.",
                                   "менять схему", "удалять журнал"))
