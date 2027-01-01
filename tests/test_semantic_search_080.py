"""Семантический и гибридный поиск: временные БД, без сети и реальных моделей."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from typing import get_type_hints
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
import yaml
from typer.testing import CliRunner

from llm_client import InputError, LLMClient, SearchIndex, TaskRequest, cli, embeddings, retrieval
from llm_client import search_index
from llm_client.embeddings import EmbeddingProfile
from llm_client.providers.base import ChatResult, Usage
from llm_client.semantic import SemanticQuery
from llm_client.storage import models as m
from llm_client.storage.vector_schema import vectors

PROFILE = EmbeddingProfile("offline", "openai_compat", "fake", "http://127.0.0.1:1/v1", 2)
QUERY = "автомобиль"


class Offline:
    def __init__(self, profile=PROFILE):
        self.profile = profile
        self.docs, self.queries = [], []

    def embed_documents(self, texts):
        self.docs.extend(texts)
        return [[1., 0.] if "машина" in text else [0., 1.] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1., 0.]


def sq(text=QUERY, profile=PROFILE, **kwargs):
    return SemanticQuery.from_vector(profile, text, [1., 0.], **kwargs)


@pytest.fixture
def env(tmp_path, config, context):
    db = tmp_path / "080.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"), ini_section="semantic")
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    root, other = tmp_path / "repo", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("Роль", encoding="utf-8")
    config.write_text(config.read_text("utf-8") + """
embedding_profiles:
  offline:
    provider: openai_compat
    model: fake
    dimension: 2
    base_url: http://127.0.0.1:1/v1
""", encoding="utf-8")
    llm = Mock()
    llm.chat.return_value = ChatResult("Ответ", "stop", Usage(10, 4, 14))
    with LLMClient(tmp_path, database=db, provider_factory=lambda *a, **kw: llm) as client, \
            SearchIndex(db, base_dir=tmp_path) as index:
        pid = client.register_project(root).id
        second = client.register_project(other).id
        sid, past = client.create_session(pid).id, client.create_session(pid).id
        foreign = client.create_session(second).id
        client.select_session(pid, sid)
        yield SimpleNamespace(**locals(), provider=Offline())


def put(env, name="guide.md", text="машина"):
    path = env.root / name
    path.write_text(text, encoding="utf-8")
    return path


def build(env):
    env.index.refresh(env.pid, all_sessions=True)
    return env.index.refresh_embeddings(env.pid, env.provider, all_sessions=True)


def search(env, **kwargs):
    return env.index.search(env.pid, QUERY, semantic=kwargs.pop("semantic", sq()), **kwargs).hits


def count(env):
    with env.index.factory() as db:
        return db.scalar(sa.select(sa.func.count()).select_from(vectors))


def pair(env, sid, text):
    with env.index.factory.begin() as db:
        for number, (role, body) in enumerate((("user", "вопрос"), ("assistant", text)), 1):
            db.add(m.Message(session_id=sid, role=role, sequence_number=number, content=body))


def test_migration_populated_check_rollback(env):
    command.downgrade(env.cfg, "0005")
    put(env)
    env.index.refresh(env.pid)
    with pytest.raises(InputError, match="0006"):
        search(env)
    with pytest.raises(InputError, match="0006"):
        env.index.refresh_embeddings(env.pid, env.provider)
    assert not env.provider.docs
    command.upgrade(env.cfg, "head")
    command.check(env.cfg)
    assert env.index.refresh_embeddings(env.pid, env.provider).added == 1
    assert count(env) == 1
    command.downgrade(env.cfg, "0005")
    assert env.index.search(env.pid, "guide").hits
    command.upgrade(env.cfg, "head")
    with env.index.factory() as db:
        assert not db.execute(sa.text("PRAGMA foreign_key_check")).all()
        assert db.scalar(sa.select(sa.func.count()).select_from(m.ChatSession)) == 3
    assert not count(env)


def test_dedup_and_revision(env):
    put(env)
    put(env, "same.md")
    update = build(env)
    assert (update.added, update.reused, count(env)) == (1, 1, 2)
    assert build(env).unchanged == 2 and len(env.provider.docs) == 1
    new = replace(PROFILE, name="other-revision", revision="2")
    with pytest.raises(InputError, match="индекса"):
        search(env, semantic=sq(profile=new))
    env.provider.profile = new
    assert build(env).added == 1 and count(env) == 4
    assert len(search(env)) == len(search(env, semantic=sq(profile=new))) == 2
    with env.index.factory() as db:
        row = db.execute(sa.select(vectors)).first()
        assert row.dimension == 2 and len(row.vector_blob) == 8
        assert "машина" not in str(row)


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
@pytest.mark.parametrize("rerank", [False, True])
@pytest.mark.parametrize("fts", [False, True])
def test_rank_before_limit_scope_and_pins(env, monkeypatch, mode, rerank, fts):
    put(env, "a.md", "животное")
    put(env, "z.py", "def vehicle(): return 'машина'")
    build(env)
    if not fts:
        monkeypatch.setattr(search_index, "_fts", lambda *args: (False, {}))
    query = sq(mode=mode, rerank=rerank)
    top = search(env, semantic=query, limit=1)
    assert len(top) == 1 and top[0].path == "z.py"
    assert "Семантическое сходство" in top[0].reasons
    assert ("Дополнительное ранжирование" in top[0].reasons) == rerank
    scoped = search(env, semantic=query, _allowed_paths=frozenset({"a.md"}))
    assert [h.path for h in scoped] == ["a.md"]
    pinned = search(env, semantic=query, pinned=[top[0].id], limit=1)
    assert [h.path for h in pinned] == ["z.py", "a.md"]


@pytest.mark.parametrize("change", ["delete", "edit", "ignore"])
def test_source_change_before_refresh_and_cascade(env, change):
    path = put(env)
    build(env)
    uid = search(env)[0].id
    if change == "delete":
        path.unlink()
    elif change == "ignore":
        put(env, ".llmignore", "guide.md")
    else:
        put(env, text="другая машина")
    assert not search(env)
    with pytest.raises(InputError):
        search(env, pinned=[uid])
    env.index.refresh(env.pid)
    assert not count(env)


def test_history_project_and_session(env):
    pair(env, env.sid, "машина")
    pair(env, env.past, "старый ответ")
    pair(env, env.foreign, "чужой ответ")
    (env.other / "secret.md").write_text("чужой проект", encoding="utf-8")
    env.index.refresh(env.second, all_sessions=True)
    env.index.refresh_embeddings(env.second, Offline(), all_sessions=True)
    build(env)
    assert not any("чужой" in text for text in env.provider.docs)
    hits = search(env, assistant_only=True)
    assert len(hits) == 1 and hits[0].session_id == env.sid and hits[0].question == "вопрос"
    assert {h.session_id for h in search(env, all_sessions=True)} == {env.sid, env.past}
    assert not search(env, include_history=False)
    with pytest.raises(InputError):
        search(env, session_id=env.foreign)
    with env.index.factory.begin() as db:
        db.execute(sa.update(m.Message).where(m.Message.id == hits[0].question_id).values(content="правка"))
    assert not search(env, assistant_only=True)


@pytest.mark.parametrize("vector", [[0, 0], [1], [1, 2, 3], [True, 0], ["1", 0],
                                    [float("inf"), 0], [float("nan"), 0], [1e100, 0], [1e-100, 0]])
def test_invalid_query_vector(vector):
    with pytest.raises(InputError):
        SemanticQuery.from_vector(PROFILE, QUERY, vector)


def test_corrupt_vector_refused_and_repaired(env):
    put(env)
    build(env)
    with env.index.factory.begin() as db:
        db.execute(vectors.update().values(vector_blob=bytes(8)))
    with pytest.raises(InputError, match="индекса"):
        search(env)
    assert build(env).added == 1
    assert search(env)
    with pytest.raises(InputError, match="другого"):
        search(env, semantic=sq("несовпадение"))


@pytest.mark.parametrize("fault", ["changed", "failure", "size", "invalid"])
def test_atomic_no_partial_publication(env, fault):
    put(env)
    put(env, "second.md", "другой текст")
    env.provider.profile = replace(PROFILE, name="single", batch_size=1)
    calls = []

    def callback(texts):
        assert env.index.engine.pool.checkedout() == 0
        calls.extend(texts)
        if fault == "changed":
            put(env, ".llmignore", "second.md")
        elif fault == "failure":
            raise RuntimeError("не показывать подробности")
        elif fault == "size":
            return []
        elif fault == "invalid":
            return [[0, 0]]
        return [[1, 0]]

    env.provider.embed_documents = callback
    with pytest.raises(InputError) as error:
        build(env)
    assert "не показывать" not in str(error.value)
    assert not count(env) and len(calls) == 1


def test_no_numpy_no_calls(env, monkeypatch):
    put(env)
    env.index.refresh(env.pid)
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert env.index.search(env.pid, "guide").hits
    with pytest.raises(InputError, match="NumPy"):
        env.index.refresh_embeddings(env.pid, env.provider)
    assert not env.provider.docs


def test_warning_once_automatic_only(env, monkeypatch, caplog):
    put(env)
    build(env)
    monkeypatch.setattr(retrieval, "_warned_fts", False)
    monkeypatch.setattr(search_index, "_fts", lambda *args: (False, {}))
    search(env)
    assert not retrieval._warned_fts
    retrieval.SearchRequest(env.db, env.tmp_path, env.pid, env.sid, QUERY,
                            semantic=sq(mode="semantic")).lookup()
    assert not retrieval._warned_fts
    request = retrieval.SearchRequest(env.db, env.tmp_path, env.pid, env.sid, "guide")
    with ThreadPoolExecutor(max_workers=3) as pool:
        plans = list(pool.map(lambda _: request.lookup(), range(3)))
    assert plans[0] == plans[1] == plans[2]
    assert sum("FTS5 недоступен" in r.message for r in caplog.records) == 1


def test_dry_run_send_and_uuid(env, monkeypatch):
    put(env)
    build(env)
    factory = Mock(return_value=env.provider)
    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    opts = dict(task=QUERY, search=True, project_id=env.pid, session_id=env.sid)
    with pytest.raises(InputError, match="dry-run"):
        env.client.ask(**opts, dry_run=True, embedding_profile="offline")
    plan = env.client.ask(**opts, dry_run=True, semantic=sq())
    factory.assert_not_called()
    env.llm.chat.assert_not_called()
    assert "машина" in str(plan.messages) and plan.search.decisions[0].included
    assert not env.client.ask(**opts, dry_run=True, semantic=sq(), no_files=True).search.decisions
    uid = plan.search.decisions[0].chunk_id
    excluded = env.client.ask(**opts, dry_run=True, semantic=sq(), search_exclude=[uid])
    assert excluded.search.decisions[0].reason == "excluded"
    request = TaskRequest(**opts, embedding_profile="offline", request_id=uuid4())
    sent = env.client.run(request)
    assert sent.plan.messages == plan.messages and sent.plan.search == plan.search
    env.client.run(request)
    assert env.provider.queries == [QUERY] and len(env.provider.docs) == 1
    env.llm.chat.assert_called_once_with(plan.messages)


def test_policy_before_query_and_documents(env, monkeypatch):
    secret = "SYNTHETIC_PRIVATE_TEST_VALUE"
    monkeypatch.setenv("LLMC_TEST_KEY", secret)
    monkeypatch.setattr(embeddings, "create_embedding_provider", lambda _: env.provider)
    put(env, text=secret)
    build(env)
    with pytest.raises(ValueError):
        env.index.prepare_semantic(env.pid, secret, "offline")
    assert not env.provider.docs and not env.provider.queries


def test_cli_search_and_refresh(env, monkeypatch):
    put(env)
    monkeypatch.setattr(embeddings, "create_embedding_provider", lambda _: env.provider)
    monkeypatch.setattr(embeddings, "load_embedding_profile", lambda *args: PROFILE)
    class TestIndex(SearchIndex):
        def __init__(self, path):
            super().__init__(path, base_dir=env.tmp_path)

    monkeypatch.setattr(search_index, "SearchIndex", TestIndex)
    args = ["--database", str(env.db), "--project-id", str(env.pid), "--embedding-profile", "offline"]
    result = CliRunner().invoke(cli.app, ["search-index", *args])
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(cli.app, ["search", QUERY, "--search-mode", "semantic", *args])
    assert result.exit_code == 0 and "guide.md" in result.output, result.output
    assert env.provider.queries == [QUERY] and env.provider.docs == ["машина"]


def configure(env, **changes):
    data = yaml.safe_load(env.config.read_text("utf-8"))
    data["embedding_profiles"]["offline"].update(changes)
    env.config.write_text(yaml.safe_dump(data), encoding="utf-8")


def remote(env):
    configure(env, base_url="https://embedding.example.invalid/v1",
              allow_external_embeddings=True, batch_size=1)
    env.provider.profile = embeddings.load_embedding_profile("offline", env.config)
    return env.provider


@pytest.mark.parametrize("stage", ["first", "between", "after", "commit"])
def test_external_revoked_no_key_change(env, monkeypatch, stage):
    from llm_client.semantic import SQLiteVectorStore
    provider = remote(env)
    put(env)
    if stage == "between":
        put(env, "a.md", "второй документ")

    def revoke():
        configure(env, allow_external_embeddings=False)

    if stage == "first":
        revoke()
    elif stage == "commit":
        write = SQLiteVectorStore.write

        def wrapped(*args):
            write(*args)
            revoke()

        monkeypatch.setattr(SQLiteVectorStore, "write", wrapped)
    else:
        encode = provider.embed_documents

        def wrap(texts):
            result = encode(texts)
            revoke()
            return result

        provider.embed_documents = wrap
    with pytest.raises(InputError, match="профиль"):
        build(env)
    assert len(provider.docs) == (0 if stage == "first" else 1) and count(env) == 0


@pytest.mark.parametrize("change", ["url", "deleted", "revision"])
def test_local_profile_changed_before_refresh(env, change):
    put(env)
    env.provider.profile = embeddings.load_embedding_profile("offline", env.config)
    if change == "url":
        configure(env, base_url="http://127.0.0.1:2/v1")
    elif change == "deleted":
        env.config.write_text(env.config.read_text("utf-8").split("embedding_profiles:")[0], encoding="utf-8")
    else:
        configure(env, revision="2")
    with pytest.raises(InputError, match="профиль"):
        build(env)
    assert not env.provider.docs


@pytest.mark.parametrize("when", ["before", "after"])
def test_profile_checked_before_and_after_query(env, monkeypatch, when):
    provider = remote(env)

    def factory(profile):
        if when == "before":
            configure(env, allow_external_embeddings=False)
        return provider

    def query(text):
        provider.queries.append(text)
        configure(env, allow_external_embeddings=False)
        return [1, 0]

    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    provider.embed_query = query
    with pytest.raises(InputError, match="профиль"):
        env.index.prepare_semantic(env.pid, QUERY, "offline")
    assert len(provider.queries) == int(when == "after")


def test_external_with_uuid_requires_prepared_vector(env, monkeypatch):
    provider = remote(env)
    put(env)
    build(env)
    factory = Mock(return_value=provider)
    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    opts = dict(search=True, request_id=uuid4(), project_id=env.pid, session_id=env.sid)
    with pytest.raises(InputError, match="UUID"):
        env.client.ask(QUERY, embedding_profile="offline", **opts)
    factory.assert_not_called()
    env.llm.chat.assert_not_called()
    query = env.index.prepare_semantic(env.pid, QUERY, "offline")
    env.client.ask(QUERY, semantic=query, **opts)
    env.client.ask(QUERY, semantic=query, **opts)
    assert provider.queries == [QUERY]
    env.llm.chat.assert_called_once()


@pytest.mark.parametrize("change", ["content", "deny", "remove"])
def test_task_file_rechecked_before_query(env, monkeypatch, change):
    path = put(env, "task.md", QUERY)

    def factory(profile):
        if change == "content":
            path.write_text("изменение", encoding="utf-8")
        elif change == "remove":
            path.unlink()
        else:
            put(env, ".llmignore", "task.md")
        return env.provider

    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    with pytest.raises(InputError, match="Файл задачи"):
        env.client.ask(task_file=path, search=True, embedding_profile="offline",
                       project_id=env.pid, session_id=env.sid)
    assert not env.provider.queries
    env.llm.chat.assert_not_called()


def test_budget_precedes_query(env, monkeypatch):
    factory = Mock(return_value=env.provider)
    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    with pytest.raises(ValueError):
        env.client.ask("слово " * 3000, search=True, embedding_profile="offline",
                       project_id=env.pid, session_id=env.sid)
    factory.assert_not_called()


@pytest.mark.parametrize("role", ["file", "history", "task"])
@pytest.mark.parametrize("semantic", [False, True])
def test_embedding_key_in_full_wire(env, monkeypatch, role, semantic):
    secret = "SYNTHETIC_PRIVATE_VALUE_WITHOUT_PATTERN"
    configure(env, api_key_env="TEST_VEC_080")
    monkeypatch.setenv("TEST_VEC_080", secret)
    options = {}
    if role == "file":
        options["files"] = [put(env, text=secret)]
    elif role == "history":
        pair(env, env.sid, secret)
    text = secret if role == "task" else QUERY
    if semantic:
        options.update(search=True, semantic=sq(text, profile=replace(PROFILE, name="injected")))
    with pytest.raises(ValueError) as exc:
        env.client.ask(text, project_id=env.pid, session_id=env.sid, **options)
    assert secret not in str(exc.value)
    env.llm.chat.assert_not_called()


@pytest.mark.parametrize("command_name", ["search-index", "search"])
@pytest.mark.parametrize("selected", [False, True])
def test_cli_freezes_active_selection(env, monkeypatch, command_name, selected):
    pair(env, env.sid, "первая машина")
    pair(env, env.past, "другая машина")
    build(env)
    env.provider.docs.clear()
    calls = []

    class TestIndex(SearchIndex):
        def __init__(self, path):
            super().__init__(path, base_dir=env.tmp_path)

        def _active(self, *args):
            calls.append(None)
            return (env.sid if selected else None) if len(calls) == 1 else env.past

    monkeypatch.setattr(search_index, "SearchIndex", TestIndex)
    monkeypatch.setattr(embeddings, "create_embedding_provider", lambda _: env.provider)
    args = ["--database", str(env.db), "--project-id", str(env.pid), "--embedding-profile", "offline"]
    if command_name == "search":
        args.extend([QUERY, "--show-text"])
    result = CliRunner().invoke(cli.app, [command_name, *args])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1 and "другая машина" not in result.output
    if command_name == "search":
        assert ("первая машина" in result.output) == selected


def test_semantic_rerank_prioritizes_exact_names(env):
    put(env)
    put(env, "match.py", "def target(): return 42")
    build(env)
    def first(rerank):
        return env.index.search(env.pid, "target", limit=1,
            semantic=sq("target", mode="semantic", rerank=rerank)).hits[0].path
    assert first(False) == "guide.md"
    assert first(True) == "match.py"


def test_public_type_hints():
    for obj in (TaskRequest, retrieval.SearchRequest):
        assert get_type_hints(obj)["semantic"] == SemanticQuery | None


@pytest.mark.parametrize("change", ["empty", "order", "excluded"])
def test_semantic_revalidation(env, monkeypatch, change):
    if change != "empty":
        put(env)
        put(env, "other.md", "тест")
        build(env)
    excluded = (search(env)[0].id,) if change == "excluded" else ()
    req = retrieval.SearchRequest(env.db, env.tmp_path, env.pid, env.sid, QUERY,
                                  semantic=sq(), excluded=excluded)
    _, hits = req.lookup()
    if change == "order":
        original = SearchIndex.search

        def reverse(*args, **kw):
            result = original(*args, **kw)
            return replace(result, hits=result.hits[::-1])

        monkeypatch.setattr(SearchIndex, "search", reverse)
    elif change == "empty":
        put(env)
        build(env)
    else:
        (env.root / "guide.md").unlink()
    validation = req.validate(tuple(h for h in hits if h.id not in excluded), hits)
    assert validation.selected_ok == (change == "excluded")
    if excluded:
        assert validation.invalid == frozenset(excluded)


def test_profile_change_before_dispatch_records_failure(env):
    put(env)
    build(env)
    uid = uuid4()
    request = TaskRequest(task=QUERY, search=True, semantic=sq(), request_id=uid,
                          project_id=env.pid, session_id=env.sid)
    with pytest.raises(ValueError):
        env.client.run(request, before_send=lambda plan: configure(env, revision="2"))
    env.llm.chat.assert_not_called()
    with env.index.factory() as db:
        row = db.get(m.LLMRequest, uid)
        assert row.status == "FAILED" and row.error_code == "context_changed"


@pytest.mark.parametrize("role", ["file", "history", "task"])
def test_injected_key_in_wire_without_yaml_section(env, monkeypatch, role):
    env.config.write_text(env.config.read_text("utf-8").split("embedding_profiles:")[0], encoding="utf-8")
    marker = "PRIVATE_UNMARKED_SYNTHETIC_080"
    monkeypatch.setenv("TEST_INJECTED_080", marker)
    profile = replace(PROFILE, name="injected", api_key_env="TEST_INJECTED_080")
    text = marker if role == "task" else QUERY
    options = dict(project_id=env.pid, session_id=env.sid, search=True)
    if role == "file":
        options["files"] = [put(env, text=marker)]
    elif role == "history":
        pair(env, env.sid, marker)
    with pytest.raises(ValueError) as error:
        env.client.ask(text, semantic=sq(text, profile=profile), **options)
    assert marker not in str(error.value)
    env.llm.chat.assert_not_called()


def test_wrong_semantic_type(env):
    with pytest.raises(InputError, match="SemanticQuery"):
        env.client.ask(QUERY, search=True, semantic=object(), project_id=env.pid, session_id=env.sid)


def test_excluded_removed_with_refill_through_dispatch(env):
    removed = put(env, "first.md", "машина")
    put(env, "next.md", "сохраняется")
    put(env, "last.md", "резерв")
    build(env)
    first, second, third = search(env)
    assert first.path == removed.name
    uid = uuid4()
    request = TaskRequest(task=QUERY, search=True, semantic=sq(), request_id=uid,
                          project_id=env.pid, session_id=env.sid,
                          search_exclude=[first.id], search_limit=2)
    result = env.client.run(request, before_send=lambda plan: removed.unlink())
    decisions = result.plan.search.decisions
    assert [d.chunk_id for d in decisions] == [first.id, second.id]
    assert decisions[0].path is None and not decisions[0].included
    assert decisions[1].included and decisions[1].path == second.path
    assert third.text not in str(result.plan.messages)
    env.llm.chat.assert_called_once()
    with env.index.factory() as db:
        row = db.get(m.LLMRequest, uid)
        assert row.status == "COMPLETED"
        assert removed.name not in str(row.plan_metadata["search"])
