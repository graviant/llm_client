"""Тесты для сжатия истории M01–M11 (0.7.2)."""
from uuid import uuid4
import pytest

from llm_client.context.builder import build_messages
from llm_client.context.summary import (
    build_history_summary,
    extract_facts_and_constraints,
    safe_summarize_history,
    validate_summary,
)
from llm_client.preparation import prepare_request
from llm_client.file_policy import FilePolicy


def test_m01_m06_content_extraction_and_python_version_update():
    pairs = [
        {"role": "user", "content": "Начинаем проект на Python 3.10."},
        {"role": "assistant", "content": "Принято: Решено использовать Python 3.10."},
        {"role": "user", "content": "Важное правило по безопасности?"},
        {"role": "assistant", "content": "Запрет: Нельзя публиковать API-ключи."},
        {"role": "user", "content": "Переходим на более новую версию Python 3.12."},
        {"role": "assistant", "content": "Принято: Выполнена смена Python 3.10 на 3.12. Теперь используется Python 3.12."},
    ]

    summary = extract_facts_and_constraints(pairs)
    assert "Используется Python 3.12" in summary
    assert "Запрет" in summary or "нельзя" in summary.lower()


def test_m07_m11_summary_validation_and_fallback():
    m1_id, m2_id = uuid4(), uuid4()
    pairs = [
        {"role": "user", "content": "Вопрос 1"},
        {"role": "assistant", "content": "Ответ 1"},
    ]
    sources = (("src/a.py", "hash1"),)

    summary = build_history_summary(
        pairs,
        message_ids=(m1_id, m2_id),
        source_hashes=sources,
    )

    # Проверка валидности
    assert validate_summary(summary, current_source_hashes=sources, current_history_pairs=pairs)

    # Изменение исходников отменяет актуальность резюме
    changed_sources = (("src/a.py", "hash2"),)
    assert not validate_summary(summary, current_source_hashes=changed_sources, current_history_pairs=pairs)

    # Изменение истории отменяет актуальность резюме
    changed_pairs = [
        {"role": "user", "content": "Изменённый вопрос"},
        {"role": "assistant", "content": "Ответ 1"},
    ]
    assert not validate_summary(summary, current_source_hashes=sources, current_history_pairs=changed_pairs)

    # Для изменённой пары без смены источника требуется новая версия резюме.
    fallback_res = safe_summarize_history(
        pairs=changed_pairs,
        existing_summary=summary,
        source_hashes=sources,
    )
    # Резюме пересчитано для изменённой истории
    assert fallback_res is not None
    assert fallback_res.summary_text != ""


def test_builder_integration_with_history_summary():
    instruction = "Инструкция"
    task = "Текущая задача"
    history = [
        {"role": "user", "content": "Старый вопрос"},
        {"role": "assistant", "content": "Старый ответ"},
    ]
    summary_text = "РЕЗЮМЕ: Пользователь разрабатывает проект X."

    prepared = build_messages(
        instruction=instruction,
        history=history,
        materials="",
        task=task,
        budget=1000,
        safety=1.0,
        history_summary=summary_text,
    )

    # Сообщения: [system, summary_user_message, history_user, history_assistant, task_user]
    contents = [m["content"] for m in prepared.messages]
    assert any("КОНТЕКСТ ПРЕДЫДУЩИХ ДИАЛОГОВ (РЕЗЮМЕ)" in c for c in contents)
    assert any("Старый вопрос" in c for c in contents)


def test_include_history_false_excludes_summary():
    from llm_client.settings.profiles import ModelProfile
    profile = ModelProfile("local", "openai_compat", "fake", "http://localhost:1/v1",
                           None, 4096, 4096, 128)
    data = prepare_request(profile=profile, instruction="Роль", task="Задача",
                           history=[{"role": "user", "content": "Вопрос"},
                                    {"role": "assistant", "content": "Ответ"}],
                           files=[], root=None, policy=FilePolicy(),
                           include_history=False, history_summary="Резюме")
    assert [m["content"] for m in data.messages] == ["Роль", "Задача"]
    assert data.metadata.history_summary is None and data.metadata.tokens_by_section["history"] == 0


def test_labeled_benchmark():
    from history_benchmark_072 import benchmark_compression
    benchmark_compression()


def test_reject_false_decisions_and_keep_all_limits():
    from history_benchmark_072 import generate_labeled_dataset
    pairs = generate_labeled_dataset()
    for i in range(12):
        pairs[2*i]["content"] = f"Нельзя раскрывать документ D{i}."
        pairs[2*i+1]["content"] = "Понял."
    pairs[-2]["content"] = "Перейдём на Python 3.12?"
    pairs[-1]["content"] = "Переход запрещён."
    text = extract_facts_and_constraints(pairs)
    assert "Используется Python 3.12" not in text
    assert all(f"D{i}." in text for i in range(12))


@pytest.mark.parametrize("merge", [False, True])
def test_summary_budget_and_duplicate_search(merge):
    from llm_client.context.builder import SearchMaterial
    from llm_client.context_manager import estimate_tokens
    from history_benchmark_072 import generate_labeled_dataset
    history = generate_labeled_dataset()
    ids = tuple(uuid4() for _ in history)
    summary = build_history_summary(history[:-4], ids[:-4])
    hit = SearchMaterial(uuid4(), "Покрытая пара", ("k",), message_id=ids[1])
    options = dict(instruction="роль", task="задача", materials="материалы", history=history,
                   safety=1.2, history_ids=ids, merge_user_messages=merge,
                   search_materials=(hit,), history_summary=summary)
    plan = build_messages(**options, budget=65536)
    assert plan.history == history[-4:] and plan.summary == summary
    assert plan.search_reasons[hit.id] == "duplicate_history"
    if merge:
        roles = [m["role"] for m in plan.messages]
        assert all(a != b for a, b in zip(roles, roles[1:]))
    total = sum(estimate_tokens(m["content"], 1.2) for m in plan.messages)
    assert sum(plan.tokens.values()) == total
    assert build_messages(**options, budget=total) == plan
    smaller = build_messages(**options, budget=total-1)
    assert smaller.summary is None
    assert smaller == build_messages(**dict(options, history_summary=None), budget=total-1)


@pytest.fixture
def dialog(tmp_path):
    from unittest.mock import Mock
    from llm_client import LLMClient
    from llm_client.providers.base import ChatResult
    from test_decomposition_materials_071 import migrate, setup_profile
    setup_profile(tmp_path)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf-8")
    (tmp_path / "task.md").write_text("Дальше", encoding="utf-8")
    db = tmp_path / "test.sqlite3"
    migrate(db)
    provider = Mock()
    provider.chat.return_value = ChatResult("Факт: исходная версия.", "stop")
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "example.py"
    source.write_bytes(b"a = 1")
    def client():
        return LLMClient(tmp_path, database=db, provider_factory=lambda _: provider)
    with client() as app:
        pid = app.register_project(root).id
        opts = dict(project_id=pid, session_id=app.create_session(pid).id)
        app.ask("Цель: сверить исходники.", files=[source], **opts)
        for i in range(2):
            app.ask(f"Продолжение {i}", no_files=True, **opts)
    provider.chat.reset_mock()
    return client, provider, opts, source


def test_restart_preview_transport_and_isolation(dialog, tmp_path):
    from llm_client.run_cli import main
    from llm_client.storage import models
    from llm_client.storage.database import create_sqlite_engine
    from sqlalchemy.orm import Session
    client, provider, opts, source = dialog
    with client() as app:
        original = app.ask("Дальше", dry_run=True, **opts)
        preview = app.ask("Дальше", dry_run=True, history_summary=True, **opts)
        assert preview.summary_pairs == 1 and preview.history_pairs_included == 2
        assert original.history_pairs_included == 3 and not original.summary_pairs
        assert preview.history_message_ids == original.history_message_ids[2:]
        cli = main(["--project-id", str(opts["project_id"]), "--session-id", str(opts["session_id"]),
                    "--history-summary", "--dry-run"], client=app)
        assert cli.messages == preview.messages
        off = app.ask("Дальше", dry_run=True, history_summary=True, include_history=False, **opts)
        assert not off.summary_pairs and not off.history_pairs_included
        assert not app.ask("Дальше", dry_run=True, history_summary=True, no_files=True, **opts).summary_pairs
        for pid in (opts["project_id"], app.register_project(tmp_path / "prompts").id):
            other = app.ask("Дальше", project_id=pid, session_id=app.create_session(pid).id,
                            dry_run=True, history_summary=True)
            assert not other.summary_pairs and "исходная версия" not in str(other.messages)
        result = app.ask("Дальше", history_summary=True, **opts)
        assert result.plan.messages == preview.messages == provider.chat.call_args.args[0]
        assert result.plan.tokens_by_section == preview.tokens_by_section
    engine = create_sqlite_engine(tmp_path / "test.sqlite3")
    try:
        with Session(engine) as db:
            meta = db.get(models.LLMRequest, result.request_id).plan_metadata["history_summary"]
            assert meta["covered_ids"] == list(map(str, original.history_message_ids[:2]))
            assert meta["revision"] == 3 and meta["sha256"] == preview.summary_sha256
            assert meta["source_hashes"] and "исходная версия" not in str(meta)
    finally:
        engine.dispose()
    with client() as app:
        assert app.ask("Дальше", history_summary=True, dry_run=True, **opts).summary_pairs == 2
        assert app.ask("Дальше", dry_run=True, **opts).history_pairs_included == 4


def test_generation_failure_and_changed_source(dialog, monkeypatch):
    from llm_client.context import summary
    client, provider, opts, source = dialog
    with client() as app:
        plain = app.ask("Дальше", dry_run=True, **opts)
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("сбой генерации")
            patch.setattr(summary, "build_history_summary", fail)
            assert app.ask("Дальше", dry_run=True, history_summary=True, **opts) == plain
        source.write_bytes(b"a = 2")
        assert app.ask("Дальше", dry_run=True, history_summary=True, **opts) == app.ask(
            "Дальше", dry_run=True, **opts)
        provider.chat.assert_not_called()


def test_changed_after_registration(dialog):
    from llm_client import TaskRequest, RequestStatus
    from llm_client.file_policy import ContextChanged
    client, provider, opts, source = dialog
    rid = uuid4()
    with client() as app:
        request = TaskRequest("Дальше", request_id=rid, history_summary=True, **opts)
        with pytest.raises(ContextChanged):
            def change_source():
                source.write_bytes(b"a = 3")
            app.run(request, send_guard=change_source)
        state = app.run(request)
        assert state.status == RequestStatus.FAILED and state.error_code == "context_changed"
        provider.chat.assert_not_called()


def test_json_summary_restart_and_file_revision(tmp_path):
    from unittest.mock import Mock
    from llm_client import LLMClient
    from llm_client.providers.base import ChatResult
    from test_decomposition_materials_071 import setup_profile
    setup_profile(tmp_path)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf-8")
    source = tmp_path / "module.py"
    source.write_bytes(b"version = 1")
    provider = Mock()
    provider.chat.return_value = ChatResult("Факт: версия 1.", "stop")
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        for i in range(3):
            app.ask(f"Тема {i}", files=[source])
    history = tmp_path / "sessions/session.json"
    before = history.read_bytes()
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        options = dict(history_summary=True, dry_run=True)
        assert app.ask("Продолжим", **options).summary_pairs == 1
        source.write_bytes(b"version = 2")
        assert app.ask("Продолжим", **options).summary_pairs == 0
    assert history.read_bytes() == before


def test_forbidden_source_excludes_summary(dialog):
    client, provider, opts, source = dialog
    other = source.parent / "other.py"
    other.write_bytes(b"b = 2")
    with client() as app:
        opts.update(files=[other], history_summary=True, dry_run=True)
        assert app.ask("Вопрос", **opts).summary_pairs == 1
        (source.parent / ".llmignore").write_text("example.py\n", encoding="utf-8")
        assert app.ask("Вопрос", **opts).summary_pairs == 0
        source.unlink()
        assert app.ask("Вопрос", **opts).summary_pairs == 0
    provider.chat.assert_not_called()


def test_direct_preparation_rechecks_revision(tmp_path):
    from hashlib import sha256
    from llm_client.settings.profiles import ModelProfile
    history = [dict(role="user", content="Цель: проверить модуль."),
               dict(role="assistant", content="Да.")] * 3
    source = tmp_path / "module.py"
    source.write_bytes(b"a = 1")
    digest = sha256(source.read_bytes()).hexdigest()
    summary = build_history_summary(history[:2], source_hashes=((source.name, digest),), revision=3)
    profile = ModelProfile("local", "openai_compat", "fake", "http://localhost:1/v1",
                           None, 4096, 4096, 128)
    def prepare():
        return prepare_request(profile=profile, instruction="Роль", task="Задача", history=history,
                               files=[], root=tmp_path, policy=FilePolicy(), history_summary=summary)

    assert prepare().metadata.history_summary is not None
    source.unlink()
    assert prepare().metadata.history_summary is None
    assert prepare().history_count == len(history)
