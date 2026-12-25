"""Независимые воспроизведения B01–B07 (этап 2 версии 0.7.0).
Запуск в копии проекта: python -B -m pytest -q -p no:cacheprovider -W error --tb=short tests/storage/test_stage2_audit_b.py
Тесты используют временную БД, подставного провайдера и синтетические данные.
Регрессии B01–B06 проверяют исправленные инварианты. B07 проверяет неизменный контракт лимита кандидатов.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa
import yaml
from alembic import command
from alembic.config import Config
from typer.testing import CliRunner

from llm_client import LLMClient, RequestStatus, SearchIndex, TaskRequest, cli
from llm_client import retrieval
from llm_client.file_policy import FilePolicy
from llm_client.providers.base import ChatResult, Usage
from llm_client.run_cli import main as run_task
from llm_client.storage import models as m


@pytest.fixture
def lab(tmp_path, config, context):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    database = tmp_path / "synthetic.sqlite3"
    cfg.attributes["database_path"] = database
    command.upgrade(cfg, "head")
    # Достаточный запас бюджета, чтобы различать дедупликацию и исключение по бюджету.
    model_config = yaml.safe_load(config.read_text(encoding="utf-8"))
    model_config["profiles"]["cloud"].update(context_window=6000, usable_context=6000)
    config.write_text(yaml.safe_dump(model_config), encoding="utf-8")
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("Роль", encoding="utf-8")
    root = tmp_path / "synthetic_project"
    root.mkdir()
    provider = Mock()
    provider.chat.return_value = ChatResult("Синтетический ответ", "stop", Usage(10, 4, 14))
    factory = Mock(return_value=provider)
    # Не печатаем содержимое плана либо журнала, особенно в проверке B06.
    logs = []
    with LLMClient(tmp_path, database=database, provider_factory=factory, log=logs.append) as client:
        project = client.register_project(root)
        active = client.create_session(project.id)
        yield SimpleNamespace(root=root, base=tmp_path, db=database, config=config, pid=project.id,
                              sid=active.id, client=client, provider=provider, factory=factory, logs=logs)


def source(lab, name, text, *, raw=False):
    path = lab.root / name
    if raw:
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def refresh(lab, all_sessions=False):
    with SearchIndex(lab.db, base_dir=lab.base) as index:
        return index.refresh(lab.pid, session_id=lab.sid, all_sessions=all_sessions)


def find(lab, query, path=None):
    with SearchIndex(lab.db, base_dir=lab.base) as index:
        hits = index.search(lab.pid, query, session_id=lab.sid).hits
    return next(hit for hit in hits if path is None or hit.path == path)


def preview(lab, task="needle", **kwargs):
    return lab.client.ask(task, project_id=lab.pid, session_id=lab.sid, dry_run=True, search=True, **kwargs)


def sent_paths(plan):
    return [d.path for d in plan.search.decisions if d.included and d.path is not None]


def count_text(plan, value):
    return sum(message["content"].count(value) for message in plan.messages)


def test_b01_pinned_source_revoked_during_later_candidate_read(lab, monkeypatch):
    a = source(lab, "a.py", "def needle(): return 'firstcontent'\n")
    b = source(lab, "b.py", "def needle(): return 'secondcontent'\n")
    refresh(lab)
    pin = find(lab, "needle", "a.py")
    reads = []
    original = retrieval.read_source

    def revoke_when_reading_later(path, **kwargs):
        value = original(path, **kwargs)
        reads.append(path.name)
        if path == b:
            # Правила изменяются после чтения a.py, но b.py остаётся доступен.
            source(lab, ".llmignore", "a.py\n")
        return value

    monkeypatch.setattr(retrieval, "read_source", revoke_when_reading_later)
    try:
        plan = preview(lab, search_pin=[pin.id])
    except ValueError:
        assert "a.py" in reads and "b.py" in reads
        assert FilePolicy().reason(a) is not None
        return
    assert reads[:2] == ["a.py", "b.py"]
    assert FilePolicy().reason(a) == "исключён по .llmignore"
    included = "a.py" in sent_paths(plan)
    contains = count_text(plan, "firstcontent") > 0
    lab.factory.assert_not_called()
    pytest.fail(f"Preview вернул план после отзыва обязательного закрепления: included={included}, текст={contains}; ожидается отказ")


def test_b01_control_stable_pinned_sources(lab):
    source(lab, "a.py", "def needle(): return 'firstcontent'\n")
    source(lab, "b.py", "def needle(): return 'secondcontent'\n")
    refresh(lab)
    pin = find(lab, "needle", "a.py")
    plan = preview(lab, search_pin=[pin.id])
    assert sent_paths(plan) == ["a.py", "b.py"]
    assert count_text(plan, "firstcontent") == count_text(plan, "secondcontent") == 1
    lab.factory.assert_not_called()


def _decision(req, uid):
    return next((d for d in req.plan_metadata["search"]["decisions"] if d["chunk_id"] == str(uid)), None)


_PRIVATE_META = ("path", "file_version_id", "source_sha256", "text_sha256", "start_char", "end_char",
                 "start_line", "end_line", "start_column", "split_version")


def test_b02_failed_request_keeps_metadata_after_revocation(lab):
    source(lab, "one.py", "def needle(): return 'revokedcontent'\n")
    refresh(lab)
    hit = find(lab, "needle", "one.py")
    request_id = uuid4()

    def before(plan):
        assert "one.py" in sent_paths(plan)
        source(lab, ".llmignore", "one.py\n")

    with pytest.raises(ValueError):
        lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                   search=True, request_id=request_id), before_send=before)
    lab.factory.assert_not_called()
    with SearchIndex(lab.db) as index, index.factory() as db:
        req = db.get(m.LLMRequest, request_id)
        assert req.status == "FAILED" and req.error_code == "context_changed"
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)) == 0
        decision = _decision(req, hit.id)
        fields = [k for k in _PRIVATE_META if decision is not None and decision.get(k) is not None]
        included = bool(decision and decision.get("included"))
    assert not fields and not included, (
        f"FAILED/context_changed: included={included}; сохранённые закрытые поля={fields}"
    )


def test_b02_excluded_candidate_revoked_before_successful_dispatch(lab):
    source(lab, "revoked.py", "def needle(): return 'never_send_marker'\n")
    source(lab, "allowed.py", "def needle(): return 'allowed_marker'\n")
    refresh(lab)
    excluded = find(lab, "needle", "revoked.py")
    request_id = uuid4()

    def before(plan):
        assert "revoked.py" not in sent_paths(plan)
        source(lab, ".llmignore", "revoked.py\n")

    result = lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                      search=True, search_exclude=[excluded.id], request_id=request_id),
                            before_send=before)
    lab.provider.chat.assert_called_once()
    assert count_text(result.plan, "never_send_marker") == 0
    with SearchIndex(lab.db) as index, index.factory() as db:
        req = db.get(m.LLMRequest, request_id)
        assert req.status == "COMPLETED"
        decision = _decision(req, excluded.id)
        assert not decision or not decision.get("included")
        fields = [k for k in _PRIVATE_META if decision is not None and decision.get(k) is not None]
    assert not fields, f"COMPLETED: у исключённого отозванного кандидата сохранены закрытые поля={fields}"


def test_b03_duplicate_function_slice_inside_larger_manual_file(lab):
    function = "def needle():\n    return 'same_function_marker'\n"
    manual = source(lab, "manual.py", function + "\ndef extra():\n    return 17\n")
    source(lab, "auto.py", function)
    refresh(lab)
    with SearchIndex(lab.db) as index:
        hits = index.search(lab.pid, "needle", session_id=lab.sid).hits
        a = next(h for h in hits if h.path == "auto.py")
        m_hit = next(h for h in hits if h.path == "manual.py" and "same_function_marker" in h.text)
        assert a.text_sha256 == m_hit.text_sha256 and a.source_sha256 != m_hit.source_sha256
    plan = preview(lab, files=[manual])
    occurrences = count_text(plan, "same_function_marker")
    assert occurrences == 1, f"Одинаковый срез передан {occurrences} раз; автопути={sent_paths(plan)}"


def test_b03_duplicate_rendered_lf_and_crlf(lab):
    raw = b"def needle():\n    return 'line_ending_marker'\n"
    source(lab, "lf.py", raw, raw=True)
    source(lab, "crlf.py", raw.replace(b"\n", b"\r\n"), raw=True)
    refresh(lab)
    with SearchIndex(lab.db) as index:
        hits = index.search(lab.pid, "needle", session_id=lab.sid).hits
        by_path = {h.path: h for h in hits}
        a,b = by_path["lf.py"],by_path["crlf.py"]
        assert a.text_sha256 != b.text_sha256
        assert a.text == b.text.replace("\r\n","\n")
    plan = preview(lab)
    occurrences = count_text(plan, "line_ending_marker")
    assert occurrences == 1, f"Текст с разными переводами строк передан {occurrences} раз; автопути={sent_paths(plan)}"


def test_b03_control_identical_raw_whole_file_deduplicates(lab):
    raw = b"def needle(): return 'same_raw_marker'\n"
    a = source(lab, "a.py", raw, raw=True)
    source(lab, "b.py", raw, raw=True)
    refresh(lab)
    plan = preview(lab, files=[a])
    assert count_text(plan, "same_raw_marker") == 1 and not sent_paths(plan)
    assert any(d.reason == "duplicate_manual" for d in plan.search.decisions)


def _import_pair(lab, question, answer):
    date = "2026-01-02T03:04:05Z"
    path = lab.base / "other-history.json"
    path.write_text(json.dumps({"version": 2, "created": date, "files": [], "messages": [
        {"role": "user", "content": question, "time": date},
        {"role": "assistant", "content": answer, "time": date, "model": "offline-only", "finish_reason": "stop"}
    ]}), encoding="utf-8")
    return lab.client.import_session(path, project_id=lab.pid).session.id


def test_b04_identical_pair_in_another_session_duplicates_current_pair(lab):
    question, answer = "pairneedle exactquestionmarker", "exactanswermarker"
    lab.provider.chat.return_value = ChatResult(answer, "stop", Usage(10, 4, 14))
    lab.client.ask(question, project_id=lab.pid, session_id=lab.sid, no_files=True)
    sibling = _import_pair(lab, question, answer)
    refresh(lab, all_sessions=True)
    plan = preview(lab, "pairneedle", search_all_sessions=True, no_files=True)
    assert plan.history_pairs_included == 1
    if not plan.search.fts_available:
        pytest.skip("Требуется FTS5")
    assert any(d.session_id == lab.sid and d.reason == "duplicate_history" for d in plan.search.decisions)
    repeated = any(d.session_id == sibling and d.included for d in plan.search.decisions)
    q_count = count_text(plan, "exactquestionmarker")
    a_count = count_text(plan, "exactanswermarker")
    assert q_count == a_count == 1 and not repeated, (
        f"Соседняя копия пары включена={repeated}, вопрос={q_count}, ответ={a_count}"
    )


def test_b04_control_distinct_prior_answer_is_not_lost(lab):
    question = "pairneedle currentquestion"
    lab.provider.chat.return_value = ChatResult("activeanswer", "stop", Usage(10, 4, 14))
    lab.client.ask(question, project_id=lab.pid, session_id=lab.sid, no_files=True)
    sibling = _import_pair(lab, "pairneedle differentquestion", "differentanswer")
    refresh(lab, all_sessions=True)
    plan = preview(lab, "pairneedle", search_all_sessions=True, no_files=True)
    if not plan.search.fts_available:
        pytest.skip("Требуется FTS5")
    assert count_text(plan, "activeanswer") == 1 and count_text(plan, "differentanswer") == 1
    assert any(d.session_id == sibling and d.included for d in plan.search.decisions)


def test_b05_mutating_plan_parameters_corrupts_saved_generation_metadata(lab, monkeypatch):
    from llm_client.providers import openai_compat

    source(lab, "needle.py", "def needle(): return 42\n")
    refresh(lab)
    monkeypatch.setenv("LLMC_TEST_KEY", "synthetic-sdk-audit")
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    create = sdk.return_value.chat.completions.create
    create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Синтетический ответ"), finish_reason="stop")],
        usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})
    lab.factory.side_effect = openai_compat.OpenAICompatProvider
    request_id = uuid4()
    def before(plan):
        assert plan.max_output == 200 and plan.parameters["max_tokens"] == 200
        plan.parameters["max_tokens"] = 99999

    try:
        result = lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                            search=True, request_id=request_id), before_send=before)
    except ValueError:
        create.assert_not_called()
        return
    create.assert_called_once()
    assert result.plan.max_output == 200
    actual = create.call_args.kwargs["max_tokens"]
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, request_id)
        assert row.status == "COMPLETED"
        persisted = row.parameters["max_tokens"]
        reserve = row.plan_metadata["max_output"]
    assert actual == reserve == persisted, (
        f"Фактические параметры={actual}, резерв плана={reserve}, записанные параметры={persisted}"
    )


def _set_tariff(lab):
    lab.config.with_name("pricing.yaml").write_text(
        "rates:\n"
        "  - provider: example\n"
        "    base_url: https://example.invalid/v1\n"
        "    model: test-cloud\n"
        "    effective_from: 2025-01-01\n"
        "    source: https://example.invalid/prices\n"
        "    input: 1.00\n"
        "    output: 2.00\n", encoding="utf-8")


def test_b05_mutating_tariff_disagrees_with_saved_cost(lab):
    _set_tariff(lab)
    source(lab, "needle.py", "def needle(): pass\n")
    refresh(lab)
    rid = uuid4()
    def before(plan):
        assert plan.tariff is not None
        plan.tariff = None
    try:
        result = lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                           search=True, request_id=rid), before_send=before)
    except ValueError:
        lab.provider.chat.assert_not_called()
        return
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        persisted = row.cost_usd_nano
        assert row.status == "COMPLETED"
    assert persisted == result.cost_usd_nano, (
        f"История SQLite содержит {persisted} nanoUSD, результат содержит {result.cost_usd_nano}"
    )


def test_b05_control_unmodified_tariff_and_parameters_consistent(lab):
    _set_tariff(lab)
    source(lab, "needle.py", "def needle(): pass\n")
    refresh(lab)
    rid = uuid4()
    result = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True, request_id=rid)
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        assert row.cost_usd_nano == result.cost_usd_nano == 18000
        assert row.parameters["max_tokens"] == result.plan.max_output == 200


@pytest.mark.parametrize("channel", ["preview", "log"])
def test_b06_synthetic_profile_key_in_manual_filename_not_disclosed(lab, monkeypatch, channel):
    # Значение маркера никогда не включаем в вывод теста, исключение или отчёт.
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    path = source(lab, marker + ".py", "def sample(): pass\n")
    leaked_log = []
    lab.client._log = lambda line: leaked_log.append(marker in line)
    try:
        plan = preview(lab, "sample", files=[path])
    except ValueError:
        assert not any(leaked_log), "Маркер появился в журнале до отказа"
        return
    in_preview = any(marker in message["content"] for message in plan.messages)
    in_log = any(leaked_log)
    observed = in_preview if channel == "preview" else in_log
    assert not observed, f"Синтетический маркер обнаружен в канале {channel}; текст не выводится"
    lab.factory.assert_not_called()


def test_b06_control_profile_key_in_file_content_is_blocked(lab, monkeypatch):
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    path = source(lab, "normal.py", "value = '" + marker + "'\n")
    with pytest.raises(ValueError):
        preview(lab, files=[path])
    lab.factory.assert_not_called()


def test_b07_observed_candidate_limit_applies_before_exclusions(lab):
    source(lab, "a.py", "def needle(): return 'first_rank'\n")
    source(lab, "b.py", "def needle(): return 'second_rank'\n")
    refresh(lab)
    one = preview(lab, search_limit=1)
    first = next(d for d in one.search.decisions if d.included)
    two = preview(lab, search_limit=2)
    other = next(d for d in two.search.decisions if d.included and d.chunk_id != first.chunk_id)
    excluded = preview(lab, search_limit=1, search_exclude=[first.chunk_id])
    expanded = preview(lab, search_limit=2, search_exclude=[first.chunk_id])
    # Это проверка наблюдаемой семантики лимита кандидатов, не новая норма.
    assert not sent_paths(excluded)
    assert excluded.search.decisions[0].reason == "excluded"
    assert [d.chunk_id for d in expanded.search.decisions if d.included] == [other.chunk_id]

def test_b01_control_send_rechecks_revoked_pinned_result(lab, monkeypatch):
    a = source(lab, "a.py", "def needle(): return 'firstcontent'\n")
    b = source(lab, "b.py", "def needle(): return 'secondcontent'\n")
    refresh(lab)
    pin = find(lab, "needle", "a.py")
    original = retrieval.read_source

    def revoke_when_reading_later(path, **kwargs):
        loaded = original(path, **kwargs)
        if path == b:
            source(lab, ".llmignore", "a.py\n")
        return loaded

    monkeypatch.setattr(retrieval, "read_source", revoke_when_reading_later)
    with pytest.raises(ValueError):
        lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True, search_pin=[pin.id])
    assert FilePolicy().reason(a) is not None
    lab.factory.assert_not_called()


def test_b06_control_search_dispatch_blocks_synthetic_marker(lab, monkeypatch):
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    path = source(lab, marker + ".py", "def sample(): pass\n")
    lab.client._log = lambda line: None
    with pytest.raises(ValueError):
        lab.client.ask("sample", project_id=lab.pid, session_id=lab.sid, search=True, files=[path])
    lab.factory.assert_not_called()


def test_b06_legacy_manual_mode_blocks_secret_filename_before_provider(lab, monkeypatch):
    """Общая ручная защита также действует без поискового режима."""
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    path = source(lab, marker + ".py", "def sample(): pass\n")
    flags = []
    lab.client._log = lambda line: flags.append(marker in line)
    transported = []
    def sink(messages):
        transported.append(any(marker in m["content"] for m in messages))
        return ChatResult("Синтетический ответ", "stop", Usage(10, 4, 14))
    lab.provider.chat.side_effect = sink
    with pytest.raises(ValueError) as caught:
        lab.client.ask("sample", project_id=lab.pid, session_id=lab.sid, files=[path])
    leaked_error = marker in str(caught.value)
    assert not transported and not any(flags) and not leaked_error, "Маркер раскрыт; содержимое не выводится"
    lab.factory.assert_not_called()


def test_b07_control_shared_cli_accepts_excluded_ids_and_expanded_limit(lab):
    source(lab, "a.py", "def needle(): return 'first_rank'\n")
    source(lab, "b.py", "def needle(): return 'second_rank'\n")
    refresh(lab)
    first = next(d for d in preview(lab, search_limit=1).search.decisions if d.included)
    args = ["--project-id", str(lab.pid), "--session-id", str(lab.sid), "--database", str(lab.db)]
    standalone = CliRunner().invoke(cli.app, ["search", "needle", *args])
    assert standalone.exit_code == 0 and str(first.chunk_id) in standalone.output
    task_file = lab.base / "task.md"
    task_file.write_text("needle", encoding="utf-8")
    run_args = ["--project-id", str(lab.pid), "--session-id", str(lab.sid),
                "--task", str(task_file), "--search", "--dry-run",
                "--search-exclude", str(first.chunk_id)]
    narrow = run_task([*run_args, "--search-limit", "1"], client=lab.client)
    wide = run_task([*run_args, "--search-limit", "2"], client=lab.client)
    assert not sent_paths(narrow) and len(sent_paths(wide)) == 1
    lab.factory.assert_not_called()


def test_b01_b02_preview_redacts_excluded_candidate_revoked_during_read(lab, monkeypatch):
    excluded_path = source(lab, "hidden.py", "def needle(): return 'hiddentext'\n")
    allowed = source(lab, "allowed.py", "def needle(): return 'allowedtext'\n")
    refresh(lab)
    hit = find(lab, "needle", "hidden.py")
    original = retrieval.read_source

    def revoke(path, **kwargs):
        loaded = original(path, **kwargs)
        if path == allowed:
            source(lab, ".llmignore", "hidden.py\n")
        return loaded

    monkeypatch.setattr(retrieval, "read_source", revoke)
    plan = preview(lab, search_exclude=[hit.id])
    decision = next(d for d in plan.search.decisions if d.chunk_id == hit.id)
    assert decision.reason == "unavailable" and not decision.included
    assert all(getattr(decision, key) is None for key in _PRIVATE_META)
    assert FilePolicy().reason(excluded_path) is not None
    assert count_text(plan, "allowedtext") == 1 and count_text(plan, "hiddentext") == 0
    assert "hidden.py" not in "\n".join(lab.logs) and hit.source_sha256 not in "\n".join(lab.logs)
    lab.factory.assert_not_called()


def test_b02_pending_reservation_has_no_unverified_candidate_details(lab, monkeypatch):
    from llm_client.storage.repositories import SQLRequestRepository

    source(lab, "one.py", "def needle(): return 'selected'\n")
    source(lab, "other.py", "def needle(): return 'excluded'\n")
    refresh(lab)
    excluded = find(lab, "needle", "other.py")
    rid = uuid4()
    saved = []
    reserve = SQLRequestRepository.reserve

    def check_pending(self, request, created_at):
        saved.append(request.plan_metadata.search)
        for decision in request.plan_metadata.search.decisions:
            assert not decision.included and not decision.source_kind
            assert all(getattr(decision, key) is None for key in _PRIVATE_META)
        return reserve(self, request, created_at)

    monkeypatch.setattr(SQLRequestRepository, "reserve", check_pending)
    result = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True,
                            search_exclude=[excluded.id], request_id=rid)
    assert saved and "one.py" in sent_paths(result.plan)
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        assert row.status == "COMPLETED"
        assert _decision(row, excluded.id)["reason"] == "excluded"
        assert any(d["included"] and d["path"] == "one.py" for d in row.plan_metadata["search"]["decisions"])


def test_b02_excluded_revoked_during_provider_creation_redacted_before_chat(lab):
    source(lab, "allowed.py", "def needle(): return 'selected'\n")
    source(lab, "excluded.py", "def needle(): return 'never_send'\n")
    refresh(lab)
    excluded = find(lab, "needle", "excluded.py")
    rid = uuid4()

    def create(profile):
        source(lab, ".llmignore", "excluded.py\n")
        return lab.provider

    def receive(messages):
        # На границе подставного провайдера уже не должно быть закрытых полей.
        with SearchIndex(lab.db) as index, index.factory() as db:
            row = db.get(m.LLMRequest, rid)
            assert row.status == "RUNNING"
            decision = _decision(row, excluded.id)
            assert decision["reason"] == "unavailable"
            assert all(decision.get(key) is None for key in _PRIVATE_META)
        assert all("never_send" not in msg["content"] for msg in messages)
        return ChatResult("Синтетический ответ", "stop", Usage(10, 4, 14))

    lab.factory.side_effect = create
    lab.provider.chat.side_effect = receive
    result = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid,
                            search=True, search_exclude=[excluded.id], request_id=rid)
    assert next(d for d in result.plan.search.decisions if d.chunk_id == excluded.id).reason == "unavailable"


def test_b02_excluded_revoked_during_fake_response_redacted_on_completion(lab):
    source(lab, "allowed.py", "def needle(): return 'selected'\n")
    source(lab, "excluded.py", "def needle(): return 'never_send'\n")
    refresh(lab)
    excluded = find(lab, "needle", "excluded.py")
    rid = uuid4()

    def receive(messages):
        assert all("never_send" not in msg["content"] for msg in messages)
        source(lab, ".llmignore", "excluded.py\n")
        return ChatResult("Синтетический ответ", "stop", Usage(10, 4, 14))

    lab.provider.chat.side_effect = receive
    result = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True,
                            search_exclude=[excluded.id], request_id=rid)
    assert result.answer == "Синтетический ответ"
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        assert row.status == "COMPLETED"
        decision = _decision(row, excluded.id)
        assert decision["reason"] == "unavailable"
        assert all(decision.get(key) is None for key in _PRIVATE_META)


def test_b02_revoked_budget_candidate_redacted_without_discarding_selected_result(lab):
    profile = yaml.safe_load(lab.config.read_text(encoding="utf-8"))
    profile["profiles"]["cloud"].update(context_window=950, usable_context=950)
    lab.config.write_text(yaml.safe_dump(profile), encoding="utf-8")
    source(lab, "large.py", "def needle(): return '" + "z" * 2700 + "'\n")
    source(lab, "small.md", "# needle\nallowedmarker\n")
    refresh(lab)
    big = find(lab, "needle", "large.py")
    rid = uuid4()

    def before(plan):
        assert next(d for d in plan.search.decisions if d.chunk_id == big.id).reason == "budget"
        assert "small.md" in sent_paths(plan)
        source(lab, ".llmignore", "large.py\n")

    result = lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                       search=True, request_id=rid), before_send=before)
    assert "small.md" in sent_paths(result.plan)
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        decision = _decision(row, big.id)
        assert row.status == "COMPLETED" and decision["reason"] == "unavailable"
        assert all(decision.get(key) is None for key in _PRIVATE_META)


def test_b02_revoked_selected_candidate_preserves_uuid_without_snapshot_or_provider(lab):
    lab.client.set_snapshots(lab.pid, True)
    source(lab, "one.py", "def needle(): return 'oldcontent'\n")
    refresh(lab)
    hit = find(lab, "needle")
    rid = uuid4()

    def before(plan):
        source(lab, ".llmignore", "one.py\n")

    with pytest.raises(ValueError):
        lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                   search=True, search_pin=[hit.id], request_id=rid), before_send=before)
    replay = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True,
                            search_pin=[hit.id], request_id=rid)
    assert replay.status == RequestStatus.FAILED and replay.error_code == "context_changed"
    lab.factory.assert_not_called()
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        decision = _decision(row, hit.id)
        assert decision["reason"] == "unavailable" and not decision["included"]
        assert all(decision.get(key) is None for key in _PRIVATE_META)
        assert db.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob)) == 0
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)) == 0


def test_b03_pin_different_source_keeps_explicit_provenance(lab):
    function = "def needle():\n    return 'same_function_marker'\n"
    manual = source(lab, "manual.py", function + "\ndef extra():\n    return 17\n")
    source(lab, "auto.py", function)
    refresh(lab)
    pin = find(lab, "needle", "auto.py")
    plan = preview(lab, files=[manual], search_pin=[pin.id])
    assert sent_paths(plan) == ["auto.py"] and count_text(plan, "same_function_marker") == 2


def test_b03_explicit_manual_files_are_not_dropped(lab):
    raw = b"def needle(): return 'same_raw_marker'\n"
    a = source(lab, "a.py", raw, raw=True)
    b = source(lab, "b.py", raw, raw=True)
    refresh(lab)
    plan = preview(lab, files=[a, b])
    assert plan.files == [a, b]
    assert count_text(plan, "same_raw_marker") == 2 and not sent_paths(plan)


def test_b04_pinned_exact_cross_session_pair_covered_by_current_history(lab):
    question, answer = "pairneedle exactquestion", "exactanswer"
    lab.provider.chat.return_value = ChatResult(answer, "stop", Usage(10, 4, 14))
    lab.client.ask(question, project_id=lab.pid, session_id=lab.sid, no_files=True)
    sibling = _import_pair(lab, question, answer)
    refresh(lab, all_sessions=True)
    with SearchIndex(lab.db) as index:
        result = index.search(lab.pid, "pairneedle", session_id=lab.sid, all_sessions=True)
        if not result.fts_available:
            pytest.skip("Требуется FTS5")
        pin = next(h for h in result.hits if h.session_id == sibling and h.role == "assistant")
    plan = preview(lab, "pairneedle", search_all_sessions=True, no_files=True, search_pin=[pin.id])
    assert plan.history_pairs_included == 1
    assert count_text(plan, "exactquestion") == count_text(plan, "exactanswer") == 1
    decision = next(d for d in plan.search.decisions if d.chunk_id == pin.id)
    assert decision.pinned and not decision.included and decision.reason == "duplicate_history"


@pytest.mark.parametrize("mutate", ["max_tokens", "nested", "tariff", "max_output", "profile", "source_hashes"])
def test_b05_mutation_fails_before_snapshot_provider_and_preserves_uuid(lab, mutate):
    profile = yaml.safe_load(lab.config.read_text(encoding="utf-8"))
    profile["profiles"]["cloud"]["extra"] = {"top_k": 12}
    lab.config.write_text(yaml.safe_dump(profile), encoding="utf-8")
    _set_tariff(lab)
    lab.client.set_snapshots(lab.pid, True)
    source(lab, "needle.py", "def needle(): pass\n")
    refresh(lab)
    rid = uuid4()

    def before(plan):
        if mutate == "max_tokens":
            plan.parameters["max_tokens"] = 99999
        elif mutate == "nested":
            plan.parameters["extra_body"]["top_k"] = 99
        elif mutate == "tariff":
            plan.tariff = None
        elif mutate == "max_output":
            plan.max_output = 99999
        elif mutate == "profile":
            plan.profile = "different"
        else:
            plan.source_hashes = ("invalid",)

    with pytest.raises(ValueError):
        lab.client.run(TaskRequest(task="needle", project_id=lab.pid, session_id=lab.sid,
                                   search=True, request_id=rid), before_send=before)
    lab.factory.assert_not_called()
    prior = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True, request_id=rid)
    assert prior.status == RequestStatus.FAILED and prior.error_code == "context_changed"
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        assert row.parameters["max_tokens"] == 200 and row.parameters["extra_body"]["top_k"] == 12
        assert row.profile_name == "cloud" and row.plan_metadata["tariff"]["input"] == "1.00"
        assert row.plan_metadata["max_output"] == 200
        assert db.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob)) == 0
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)) == 0


def test_b06_scan_skips_secret_filename_without_losing_allowed_file(lab, monkeypatch):
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    source(lab, marker + ".py", "def restricted(): pass\n")
    allowed = source(lab, "allowed.py", "def safe(): return 'safemarker'\n")
    flags = []
    lab.client._log = lambda line: flags.append(marker in line)
    plan = lab.client.ask("safe", project_id=lab.pid, session_id=lab.sid, project=lab.root, dry_run=True)
    leaked = any(marker in message["content"] for message in plan.messages) or any(flags)
    assert not leaked, "Синтетический маркер обнаружен; содержимое не выводится"
    assert plan.files == [allowed] and count_text(plan, "safemarker") == 1


def test_b06_json_manual_secret_directory_is_blocked_without_leak(lab, monkeypatch):
    marker = "audit-only-" + uuid4().hex
    monkeypatch.setenv("LLMC_TEST_KEY", marker)
    folder = lab.root / marker
    folder.mkdir()
    path = folder / "safe.py"
    path.write_text("pass", encoding="utf-8")
    flags = []
    with LLMClient(lab.base, provider_factory=lab.factory, log=lambda line: flags.append(marker in line)) as client:
        with pytest.raises(ValueError) as caught:
            client.ask("sample", files=[path])
    leaked = marker in str(caught.value) or any(flags)
    assert not leaked, "Синтетический маркер обнаружен; содержимое не выводится"
    lab.factory.assert_not_called()


def test_b02_late_revocation_after_actual_fake_send_keeps_answer_and_count(lab):
    source(lab, "one.py", "def needle(): return 'selectedmarker'\n")
    refresh(lab)
    hit = find(lab, "needle")
    rid = uuid4()

    def receive(messages):
        assert any("selectedmarker" in msg["content"] for msg in messages)
        # Источник был доступен в момент фактической подставной отправки,
        # но правила отозваны до записи итогового журнала.
        source(lab, ".llmignore", "one.py\n")
        return ChatResult("Синтетический ответ", "stop", Usage(10, 4, 14))

    lab.provider.chat.side_effect = receive
    result = lab.client.ask("needle", project_id=lab.pid, session_id=lab.sid, search=True, request_id=rid)
    decision = next(d for d in result.plan.search.decisions if d.chunk_id == hit.id)
    assert result.answer == "Синтетический ответ" and result.plan.material_file_count == 1
    assert decision.reason == "unavailable" and not decision.included
    assert all(getattr(decision, key) is None for key in _PRIVATE_META)
    with SearchIndex(lab.db) as index, index.factory() as db:
        row = db.get(m.LLMRequest, rid)
        saved = _decision(row, hit.id)
        assert row.status == "COMPLETED" and saved["reason"] == "unavailable"
        assert all(saved.get(key) is None for key in _PRIVATE_META)
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)
                         .where(m.RequestContext.request_id == rid)) == 1
