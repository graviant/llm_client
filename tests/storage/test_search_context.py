"""Автономные проверки отбора контекста этапа 2 версии 0.7.0."""
from dataclasses import replace
from hashlib import sha256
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

from llm_client import LLMClient, SearchIndex, TaskRequest, RequestStatus, cli
from llm_client import search_index as search_module
from llm_client.code_index import CodeIndex
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.run_cli import main


@pytest.fixture
def env(tmp_path, config, context):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    db = tmp_path / "test.sqlite3"
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    root, other = tmp_path / "project", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("Роль", encoding="utf-8")
    (tmp_path / "task.md").write_text("needle", encoding="utf-8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Ответ", "stop", Usage(10, 4, 14))
    factory = Mock(return_value=provider)
    logs = []
    with LLMClient(tmp_path, database=db, provider_factory=factory, log=logs.append) as client:
        project, second = client.register_project(root), client.register_project(other)
        a, b = client.create_session(project.id), client.create_session(project.id)
        c = client.create_session(second.id)
        client.select_session(project.id, a.id)
        yield SimpleNamespace(client=client, provider=provider, factory=factory, logs=logs,
                              root=root, other=other, pid=project.id, second=second.id, a=a.id, b=b.id, c=c.id,
                              cfg=cfg, db=db, base=tmp_path, config=config)


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def budget(env, amount, *, merge=False):
    data = yaml.safe_load(env.config.read_text(encoding="utf-8"))
    data["profiles"]["cloud"].update(context_window=amount+200, usable_context=amount+200,
                                       capabilities={"merge_user_messages": merge})
    env.config.write_text(yaml.safe_dump(data), encoding="utf-8")


def refresh(env, *, all_sessions=False):
    with SearchIndex(env.db, base_dir=env.base) as index:
        return index.refresh(env.pid, session_id=env.a, all_sessions=all_sessions)


def find(env, query, *, path=None, sid=None):
    with SearchIndex(env.db, base_dir=env.base) as index:
        hits = index.search(env.pid, query, session_id=sid or env.a).hits
    return next(h for h in hits if (path is None or h.path == path))


def preview(env, task="needle", **kwargs):
    return env.client.ask(task, project_id=env.pid, session_id=env.a, dry_run=True, **kwargs)


def included(plan):
    return [d for d in plan.search.decisions if d.included]


def imported(env, question, answer, *, project=None):
    date = "2026-01-03T03:04:05Z"
    path = env.base / f"import-{uuid4()}.json"
    path.write_text(json.dumps({"version": 2, "created": date, "files": [], "messages": [
        {"role": "user", "content": question, "time": date},
        {"role": "assistant", "content": answer, "time": date, "model": "synthetic-model", "finish_reason": "stop"}
    ]}), encoding="utf-8")
    return env.client.import_session(path, project_id=project or env.pid).session.id


def test_search_opt_in_preview_send_storage_and_uuid(env):
    put(env.root, "helper.py", "def needle(): return 'materialmarker'\n")
    refresh(env)
    legacy = preview(env)
    assert legacy.search is None
    assert "materialmarker" not in str(legacy.messages)
    before = len(env.client.list_sessions(env.pid))
    plan = preview(env, search=True)
    assert len(env.client.list_sessions(env.pid)) == before
    assert "materialmarker" in str(plan.messages) and plan.search.status == "ready"
    assert len(included(plan)) == 1 and included(plan)[0].path == "helper.py"
    assert plan.files == []
    assert plan.estimated_tokens <= plan.prompt_budget
    assert sum(plan.tokens_by_section.values()) == sum(len(m["content"]) for m in plan.messages)
    env.factory.assert_not_called()
    rid = uuid4()
    result = env.client.ask("needle", project_id=env.pid, session_id=env.a, search=True, request_id=rid)
    assert result.plan.messages == plan.messages and result.plan.search == plan.search
    env.provider.chat.assert_called_once_with(plan.messages)
    with SearchIndex(env.db) as index, index.factory() as db:
        req = db.get(m.LLMRequest, rid)
        saved = req.plan_metadata["search"]
        assert saved["decisions"][0]["chunk_id"] == str(included(plan)[0].chunk_id)
        assert saved["decisions"][0]["included"] is True
        assert "materialmarker" not in str(saved)
        fragments = db.scalars(sa.select(m.RequestContext).where(m.RequestContext.request_id == rid)).all()
        assert len(fragments) == 1 and fragments[0].relative_path == "helper.py"
        assert fragments[0].sha256 == sha256((env.root/"helper.py").read_bytes()).hexdigest()
    prior = env.client.ask("anything", project_id=env.pid, session_id=env.a, search=True, request_id=rid)
    assert prior.status == RequestStatus.COMPLETED
    env.provider.chat.assert_called_once()


def test_manual_priority_and_duplicate_material(env):
    path = put(env.root, "manual.py", "def needle(): return 'onlyonce'\n")
    refresh(env)
    plan = preview(env, search=True, files=[path])
    assert len(included(plan)) == 0
    assert any(d.reason == "duplicate_manual" for d in plan.search.decisions)
    assert str(plan.messages).count("onlyonce") == 1
    assert plan.files == [path]


def test_auto_duplicate_text_keeps_one_source(env):
    put(env.root, "a.py", "def needle(): return 'exactduplicate'\n")
    put(env.root, "b.py", "def needle(): return 'exactduplicate'\n")
    refresh(env)
    plan = preview(env, search=True)
    assert len(included(plan)) == 1
    assert any(d.reason == "duplicate_text" for d in plan.search.decisions)
    assert str(plan.messages).count("exactduplicate") == 1


@pytest.mark.parametrize("merge", [False, True])
def test_pinned_fragment_exact_budget_and_overflow(env, merge):
    budget(env, 2400, merge=merge)
    put(env.root, "pinned.py", "def needle(): return 'pinnedmarker'\n")
    refresh(env)
    pin = find(env, "needle", path="pinned.py")
    plan = preview(env, "unrelated query", search=True, search_pin=[pin.id])
    assert included(plan)[0].pinned is True
    assert "pinnedmarker" in str(plan.messages)
    required = plan.estimated_tokens
    budget(env, required, merge=merge)
    exact = preview(env, "unrelated query", search=True, search_pin=[pin.id])
    assert exact.remaining_tokens == 0
    assert exact.estimated_tokens == sum(len(m["content"]) for m in exact.messages)
    budget(env, required-1, merge=merge)
    with pytest.raises(ValueError, match="Превышение ≈1 токенов"):
        env.client.ask("unrelated query", project_id=env.pid, session_id=env.a, search=True, search_pin=[pin.id])
    env.factory.assert_not_called()


def test_ranked_optional_skips_large_and_keeps_small(env):
    budget(env, 750)
    put(env.root, "big.py", "def needle(): return '" + "z"*2400 + "'\n")
    put(env.root, "small.md", "# needle\nsmallmarker\n")
    refresh(env)
    plan = preview(env, search=True)
    assert any(d.path == "big.py" and d.reason == "budget" for d in plan.search.decisions)
    assert any(d.path == "small.md" for d in included(plan))
    assert "smallmarker" in str(plan.messages) and "zzzzzz" not in str(plan.messages)
    assert plan.remaining_tokens >= 0


def test_user_exclusion_and_pin_conflict(env):
    put(env.root, "one.py", "def needle(): return 'excludedmarker'\n")
    refresh(env)
    hit = find(env, "needle")
    plan = preview(env, search=True, search_exclude=[str(hit.id)])
    assert plan.search.decisions[0].reason == "excluded"
    assert "excludedmarker" not in str(plan.messages)
    with pytest.raises(ValueError):
        preview(env, search=True, search_pin=[hit.id], search_exclude=[hit.id])
    with pytest.raises(ValueError):
        preview(env, search_pin=[hit.id])


def test_reject_stale_or_cross_project_pin(env):
    source = put(env.root, "one.py", "def needle(): return 'old'\n")
    put(env.other, "foreign.py", "def needle(): return 'foreignmarker'\n")
    refresh(env)
    old = find(env, "needle")
    with SearchIndex(env.db) as index:
        index.refresh(env.second, session_id=env.c)
        foreign = index.search(env.second, "needle", session_id=env.c).hits[0]
    with pytest.raises(ValueError, match="Закрепл"):
        preview(env, search=True, search_pin=[foreign.id])
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Закрепл"):
        preview(env, search=True, search_pin=[old.id])
    env.factory.assert_not_called()


def test_dialog_scope_and_new_session_does_not_inherit_active_history(env):
    same = imported(env, "historyneedle question", "siblingmarker")
    foreign = imported(env, "historyneedle question", "foreignmarker", project=env.second)
    env.client.select_session(env.pid, same)
    with SearchIndex(env.db, base_dir=env.base) as index:
        index.refresh(env.pid, all_sessions=True)
        index.refresh(env.second, all_sessions=True)
        if not index.search(env.pid, "historyneedle", session_id=same).fts_available:
            pytest.skip("Требуется FTS5")
    default = preview(env, "historyneedle", search=True)
    assert "siblingmarker" not in str(default.messages)
    wide = preview(env, "historyneedle", search=True, search_all_sessions=True)
    assert "siblingmarker" in str(wide.messages) and "foreignmarker" not in str(wide.messages)
    assert {d.session_id for d in included(wide)} == {same}
    new = env.client.ask("historyneedle", project_id=env.pid, new_session=True, search=True, dry_run=True)
    assert new.session_id is None and "siblingmarker" not in str(new.messages)
    new_wide = env.client.ask("historyneedle", project_id=env.pid, new_session=True, search=True,
                              search_all_sessions=True, dry_run=True)
    assert "siblingmarker" in str(new_wide.messages) and "foreignmarker" not in str(new_wide.messages)


def test_current_history_dedup_and_pinned_covered_by_pair(env):
    env.client.ask("historyneedle current", project_id=env.pid, session_id=env.a, no_files=True)
    refresh(env)
    with SearchIndex(env.db) as index:
        result = index.search(env.pid, "historyneedle", session_id=env.a)
        if not result.fts_available:
            pytest.skip("Требуется FTS5")
        hit = next(h for h in result.hits if h.role == "assistant")
    plan = preview(env, "historyneedle", search=True, search_pin=[hit.id])
    assert plan.history_pairs_included == 1
    assert included(plan) == []
    assert any(d.chunk_id == hit.id and d.reason == "duplicate_history" for d in plan.search.decisions)
    assert sum(m["content"] == "Ответ" for m in plan.messages) == 1


def test_history_retrieval_question_once_and_not_system(env):
    budget(env, 13000)
    sid = imported(env, "uniquequestion historyneedle", "old answer " + "x"*4100 + " secondpart")
    refresh(env, all_sessions=True)
    plan = preview(env, "historyneedle", search=True, search_all_sessions=True)
    if not plan.search.fts_available:
        pytest.skip("Требуется FTS5")
    hits = [d for d in included(plan) if d.session_id == sid]
    assert len(hits) >= 2
    assert sum(m["content"].count("uniquequestion") for m in plan.messages) == 1
    assert sum(m["role"] == "system" for m in plan.messages) == 1
    assert "истор" in str(plan.messages).lower()
    assert all(d.question_id and d.message_id and d.question_sha256 and d.answer_sha256 for d in hits)


def test_no_files_does_not_read_code_and_history_independent(env, monkeypatch):
    file = put(env.root, "secretcode.py", "def needle(): return 'codemarker'\n")
    env.client.ask("initial", project_id=env.pid, session_id=env.a, files=[file])
    sid = imported(env, "needle query", "historymarker")
    refresh(env, all_sessions=True)
    def forbid(*args, **kwargs):
        raise AssertionError("Файлы не должны читаться при no_files")
    monkeypatch.setattr(CodeIndex, "_current", staticmethod(forbid))
    plan = preview(env, search=True, search_all_sessions=True, no_files=True)
    assert "codemarker" not in str(plan.messages)
    if plan.search.fts_available:
        assert "historymarker" in str(plan.messages)
    assert all(d.source_kind == "message" for d in included(plan))
    assert plan.files == []
    isolated = preview(env, search=True, no_files=True, include_history=False)
    assert not included(isolated) and isolated.history_pairs_included == 0


def test_history_false_disables_retrieval_from_history(env):
    imported(env, "needle query", "historymarker")
    put(env.root, "one.py", "def needle(): return 'codemarker'\n")
    refresh(env, all_sessions=True)
    plan = preview(env, search=True, include_history=False)
    assert "codemarker" in str(plan.messages) and "historymarker" not in str(plan.messages)
    with pytest.raises(ValueError):
        preview(env, search=True, include_history=False, search_all_sessions=True)


def test_search_fallback_without_fts(env, monkeypatch):
    put(env.root, "one.py", "def needle(): return 'bodyonlymarker'\n")
    refresh(env)
    monkeypatch.setattr(search_module, "_fts", lambda chunks, terms: (False, {}))
    exact = preview(env, search=True)
    assert exact.search.fts_available is False and "bodyonlymarker" in str(exact.messages)
    lexical = preview(env, "bodyonlymarker", search=True)
    assert not included(lexical)


def test_old_schema_and_json_fall_back_to_manual(env):
    path = put(env.root, "one.py", "def needle(): return 'manualmarker'\n")
    command.downgrade(env.cfg, "0004")
    plan = preview(env, search=True, files=[path])
    assert plan.search.status == "unavailable"
    assert "manualmarker" in str(plan.messages)
    with LLMClient(env.base, provider_factory=env.factory) as client:
        local = client.ask("needle", files=[path], search=True, dry_run=True)
        assert local.search.status == "unavailable"
        assert "manualmarker" in str(local.messages)
        with pytest.raises(ValueError):
            client.ask("needle", search=True, search_pin=[uuid4()], dry_run=True)
    env.factory.assert_not_called()


@pytest.mark.parametrize("change", ["edit", "revoke", "delete"])
def test_dispatch_checks_selected_source_before_provider(env, change):
    path = put(env.root, "one.py", "def needle(): return 'stalemarker'\n")
    refresh(env)
    rid = uuid4()
    def before_send(plan):
        assert included(plan)
        if change == "edit":
            path.write_text("changed", encoding="utf-8")
        elif change == "revoke":
            put(env.root, ".llmignore", "one.py\n")
        else:
            path.unlink()
    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="needle", project_id=env.pid, session_id=env.a, search=True,
                                   request_id=rid), before_send=before_send)
    env.factory.assert_not_called()
    prior = env.client.ask("needle", project_id=env.pid, session_id=env.a, search=True, request_id=rid)
    assert prior.status == RequestStatus.FAILED


def test_dispatch_checks_after_provider_creation(env):
    path = put(env.root, "one.py", "def needle(): return 'current'\n")
    refresh(env)
    def create(profile):
        path.write_text("changed", encoding="utf-8")
        return env.provider
    env.factory.side_effect = create
    with pytest.raises(ValueError):
        env.client.ask("needle", project_id=env.pid, session_id=env.a, search=True)
    env.provider.chat.assert_not_called()


def test_dispatch_related_origin_changed(env):
    put(env.root, "lib.py", "def target(): return 1\n")
    caller = put(env.root, "caller.py", "from lib import target\ndef old_lookup(): return target()\n")
    refresh(env)
    def before(plan):
        assert any(d.path == "lib.py" for d in included(plan))
        caller.write_text("def renamed(): return 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="old_lookup", project_id=env.pid, session_id=env.a, search=True),
                       before_send=before)
    env.factory.assert_not_called()


def test_dispatch_history_pair_changed(env):
    sid = imported(env, "historyneedle question", "pastmarker")
    refresh(env, all_sessions=True)
    def before(plan):
        if not plan.search.fts_available:
            pytest.skip("Требуется FTS5")
        assert any(d.session_id == sid for d in included(plan))
        with SearchIndex(env.db) as index, index.factory.begin() as db:
            q = db.scalar(sa.select(m.Message).where(m.Message.session_id == sid, m.Message.role == "user"))
            q.content = "edited question"
    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="historyneedle", project_id=env.pid, session_id=env.a, search=True,
                                   search_all_sessions=True), before_send=before)
    env.factory.assert_not_called()


def test_shared_cli_flags_and_preview_no_text_log(env, capsys):
    put(env.root, "one.py", "def needle(): return 'private_marker_phrase'\n")
    refresh(env)
    hit = find(env, "needle")
    args = ["--project-id", str(env.pid), "--session-id", str(env.a), "--search", "--search-pin",
            str(hit.id), "--dry-run"]
    plan = main(args, client=env.client)
    assert any(d.chunk_id == hit.id for d in included(plan))
    assert any("search" in log and str(hit.id) in log for log in env.logs)
    assert "private_marker_phrase" not in "\n".join(env.logs)
    env.factory.assert_not_called()


def test_pinned_current_pair_exact_budget_uses_cheaper_history_representation(env):
    env.client.ask("historyneedle current", project_id=env.pid, session_id=env.a, no_files=True)
    refresh(env)
    with SearchIndex(env.db) as index:
        result = index.search(env.pid, "historyneedle", session_id=env.a)
        if not result.fts_available:
            pytest.skip("Требуется FTS5")
        hit = next(h for h in result.hits if h.role == "assistant")
    task = "historyneedle"
    first = preview(env, task, search=True, search_pin=[hit.id])
    assert first.history_pairs_included == 1
    assert len(included(first)) == 0
    budget(env, first.estimated_tokens)
    exact = preview(env, task, search=True, search_pin=[hit.id])
    assert exact.remaining_tokens == 0 and exact.history_pairs_included == 1
    budget(env, first.estimated_tokens - 1)
    with pytest.raises(ValueError, match="Превышение ≈1 токенов"):
        preview(env, task, search=True, search_pin=[hit.id])


def test_search_snapshots_and_manual_set_not_extended(env):
    budget(env, 2500)
    manual = put(env.root, "manual.py", "def manual(): return 'manualmarker'\n")
    auto = put(env.root, "auto.py", "def needle(): return 'automarker'\n")
    refresh(env)
    env.client.set_snapshots(env.pid, True)
    rid = uuid4()
    result = env.client.ask("needle", project_id=env.pid, session_id=env.a, files=[manual],
                            search=True, request_id=rid)
    assert result.plan.material_file_count == 2 and result.plan.files == [manual]
    assert [d.order for d in included(result.plan)] == [0]
    with SearchIndex(env.db) as index, index.factory() as db:
        fragments = db.scalars(sa.select(m.RequestContext).where(m.RequestContext.request_id == rid)
                               .order_by(m.RequestContext.position)).all()
        assert [f.relative_path for f in fragments] == ["manual.py", "auto.py"]
        assert len({f.blob_id for f in fragments}) == 2 and all(f.blob_id for f in fragments)
        assert [f.position for f in fragments] == [0, 1]
    assert env.client.read_snapshot(rid, 0, project_id=env.pid) == manual.read_bytes()
    assert env.client.read_snapshot(rid, 1, project_id=env.pid) == auto.read_bytes()
    later = preview(env, "another task")
    assert later.files == [manual] and "automarker" not in str(later.messages)


def test_no_files_history_retrieval_no_context_rows_or_selection_change(env):
    budget(env, 2500)
    source = put(env.root, "manual.py", "def manual(): return 'manualmarker'\n")
    env.client.ask("initial", project_id=env.pid, session_id=env.a, files=[source])
    sid = imported(env, "needle question", "oldhistorymarker")
    refresh(env, all_sessions=True)
    result = env.client.ask("needle", project_id=env.pid, session_id=env.a, no_files=True,
                            search=True, search_all_sessions=True)
    if not result.plan.search.fts_available:
        pytest.skip("Требуется FTS5")
    assert {d.session_id for d in included(result.plan)} == {sid}
    with SearchIndex(env.db) as index, index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)
                         .where(m.RequestContext.request_id == result.request_id)) == 0
    assert preview(env, "another task").files == [source]


def test_preview_is_read_only_even_with_search_and_new_session(env):
    put(env.root, "one.py", "def needle(): return 'marker'\n")
    refresh(env)
    def state():
        with SearchIndex(env.db) as index, index.factory() as db:
            return [(str(table.__tablename__), db.scalar(sa.select(sa.func.count()).select_from(table)))
                    for table in (m.ChatSession, m.Message, m.LLMRequest, m.RequestContext, m.SearchChunk,
                                  m.FileVersion, m.ContextBlob)]
    before = state()
    old = env.client.ask("needle", project_id=env.pid, new_session=True, search=True, dry_run=True)
    assert old.session_id is None and included(old)
    assert state() == before
    env.factory.assert_not_called()


def test_selected_profile_key_not_ranked_or_sent(env, monkeypatch):
    # Синтетический ключ без общего регулярного маркера секрета.
    key = "test-data-for-one-specific-profile"
    monkeypatch.delenv("LLMC_TEST_KEY", raising=False)
    put(env.root, "lib.py", "def target(): return 1\n")
    put(env.root, "caller.py", f"from lib import target\ndef old_lookup(): return target() # {key}\n")
    refresh(env)
    hit = find(env, "old_lookup", path="caller.py")
    # Уже построенный индекс: значение стало защищённым после обновления.
    monkeypatch.setenv("LLMC_TEST_KEY", key)
    p = preview(env, "old_lookup", search=True)
    assert not included(p) and key not in str(p.messages)
    with pytest.raises(ValueError, match="Закрепл"):
        preview(env, search=True, search_pin=[hit.id])
    assert key not in "\n".join(env.logs)
    env.factory.assert_not_called()


def test_dispatch_context_changed_does_not_store_revoked_snapshot(env):
    env.client.set_snapshots(env.pid, True)
    put(env.root, "one.py", "def needle(): return 'secretafterrevoke'\n")
    refresh(env)
    rid = uuid4()
    def before(plan):
        assert included(plan)
        put(env.root, ".llmignore", "one.py\n")
    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="needle", project_id=env.pid, session_id=env.a, search=True,
                                   request_id=rid), before_send=before)
    with SearchIndex(env.db) as index, index.factory() as db:
        req = db.get(m.LLMRequest, rid)
        assert req.status == "FAILED" and req.error_code == "context_changed"
        assert db.scalar(sa.select(sa.func.count()).select_from(m.RequestContext)) == 0
        assert db.scalar(sa.select(sa.func.count()).select_from(m.ContextBlob)) == 0
    env.factory.assert_not_called()


@pytest.mark.parametrize("change", ["manual", "messages", "budget", "instruction"])
def test_dispatch_checks_manual_and_prepared_plan(env, change):
    budget(env, 2000)
    path = put(env.root, "manual.py", "def manual(): pass\n")
    put(env.root, "auto.py", "def needle(): return 'marker'\n")
    refresh(env)
    def before(plan):
        if change == "manual":
            path.write_text("changed", encoding="utf-8")
        elif change == "messages":
            plan.messages[-1]["content"] = "Другой запрос"
        elif change == "budget":
            plan.tokens_by_section["materials"] = 0
        else:
            (env.base/"prompts/analyst.md").write_text("Другая роль", encoding="utf-8")
    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="needle", project_id=env.pid, session_id=env.a, search=True,
                                   files=[path]), before_send=before)
    env.factory.assert_not_called()


def test_429_repeat_rechecks_context_before_next_physical_call(env, monkeypatch):
    from openai import APIStatusError
    from llm_client.providers import openai_compat, retry

    path = put(env.root, "one.py", "def needle(): return 'marker'\n")
    refresh(env)
    monkeypatch.setenv("LLMC_TEST_KEY", "synthetic-only")
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    monkeypatch.setattr(retry.time, "sleep", lambda _: None)
    env.factory.side_effect = lambda profile: openai_compat.OpenAICompatProvider(profile)
    create = sdk.return_value.chat.completions.create
    def refusal(**kwargs):
        path.write_text("changed after explicit refusal", encoding="utf-8")
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "0"},
                                   request=SimpleNamespace(headers={}), history=[], next_request=None)
        raise APIStatusError("refusal", response=response, body={"error": {"message": "request rate limit exceeded"}})
    create.side_effect = refusal
    rid = uuid4()
    with pytest.raises(ValueError):
        env.client.ask("needle", search=True, project_id=env.pid, session_id=env.a, request_id=rid)
    create.assert_called_once()
    state = env.client.ask("needle", search=True, project_id=env.pid, session_id=env.a, request_id=rid)
    assert state.status == RequestStatus.FAILED and state.error_code == "context_changed"
    assert len(state.rate_limits) == 1


@pytest.mark.parametrize("value", [0, -1, 1001, True, "2"])
def test_invalid_search_limit_rejected(env, value):
    with pytest.raises(ValueError):
        preview(env, search=True, search_limit=value)
    env.factory.assert_not_called()


def test_rank_limit_counts_automatic_candidates_not_pins(env):
    budget(env, 3000)
    for name in ("a.py", "b.py", "c.py"):
        put(env.root, name, f"def needle(): return '{name}'\n")
    refresh(env)
    a = find(env, "needle", path="a.py")
    b = find(env, "needle", path="b.py")
    plan = preview(env, search=True, search_pin=[b.id, a.id], search_limit=1)
    assert [d.chunk_id for d in included(plan)[:2]] == [b.id, a.id]
    assert len(included(plan)) == 3



def test_pinned_covered_history_must_remain_valid_at_dispatch(env):
    env.client.ask("historyneedle current", project_id=env.pid, session_id=env.a, no_files=True)
    refresh(env)
    with SearchIndex(env.db) as index:
        result = index.search(env.pid, "historyneedle", session_id=env.a)
        if not result.fts_available:
            pytest.skip("Требуется FTS5")
        hit = next(h for h in result.hits if h.role == "assistant")
    env.factory.reset_mock()
    env.provider.chat.reset_mock()

    def before(plan):
        assert any(d.reason == "duplicate_history" for d in plan.search.decisions)
        with SearchIndex(env.db) as index, index.factory.begin() as db:
            answer = db.get(m.Message, hit.message_id)
            db.get(m.LLMRequest, answer.request_id).finish_reason = "length"

    with pytest.raises(ValueError):
        env.client.run(TaskRequest(task="historyneedle", project_id=env.pid, session_id=env.a,
                                   search=True, search_pin=[hit.id]), before_send=before)
    env.factory.assert_not_called()
    env.provider.chat.assert_not_called()

def test_cli_standalone_returns_fragment_id_for_pinning(env):
    put(env.root, "one.py", "def needle(): return 'private_marker_phrase'\n")
    refresh(env)
    hit = find(env, "needle")
    result = CliRunner().invoke(cli.app, ["search", "needle", "--project-id", str(env.pid),
                                        "--session-id", str(env.a), "--database", str(env.db)])
    assert result.exit_code == 0, result.output
    assert str(hit.id) in result.output and "private_marker_phrase" not in result.output

@pytest.mark.parametrize("merge", [False, True])
def test_mandatory_overflow_before_search(env, monkeypatch, merge):
    budget(env, 1000, merge=merge)
    put(env.root, "one.py", "def needle(): return 1\n")
    refresh(env)
    def forbid(*args, **kwargs):
        raise AssertionError("Поиск не нужен, обязательная часть уже превышает бюджет")
    monkeypatch.setattr(SearchIndex, "search", forbid)
    with pytest.raises(ValueError, match="Превышение ≈1 токенов"):
        preview(env, "x" * 997, search=True)
    env.factory.assert_not_called()
