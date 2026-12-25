"""Автономные проверки первого этапа 0.7.0."""
from hashlib import sha256
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from llm_client import LLMClient, SearchIndex, cli
from llm_client import search_index as search_module
from llm_client.storage import models as m
from llm_client.storage.database import create_sqlite_engine


@pytest.fixture
def env(tmp_path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    path = tmp_path / "test.sqlite3"
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    root, other = tmp_path / "project", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    with LLMClient(database=path) as client:
        project, second = client.register_project(root), client.register_project(other)
        a, b = client.create_session(project.id), client.create_session(project.id)
        c = client.create_session(second.id)
    with SearchIndex(path) as index:
        yield SimpleNamespace(index=index, root=root, other=other, pid=project.id, second=second.id,
                              a=a.id, b=b.id, c=c.id, cfg=cfg, path=path)


def _add_pair(env, sid, question, answer, *, status=None, number=1):
    with env.index.factory.begin() as db:
        rid = None
        if status is not None:
            req = m.LLMRequest(session_id=sid, status=status, profile_name="offline", provider="fake",
                               model_name="test", parameters={}, plan_metadata={}, finish_reason="stop")
            db.add(req)
            db.flush()
            rid = req.id
        messages = [m.Message(session_id=sid, request_id=rid, sequence_number=number+i, role=role, content=text)
                    for i, (role, text) in enumerate((("user", question), ("assistant", answer)))]
        db.add_all(messages)
        db.flush()
        return [msg.id for msg in messages]


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def test_search_names_dependencies_fts_and_coordinates(env):
    text = "def needle(value):\r\n    return value # raretext\r\n"
    _write(env.root, "helper.py", text)
    _write(env.root, "caller.py", "from helper import needle\nclass C:\n    @staticmethod\n    def run(x):\n        return needle(x)\n")
    _write(env.root, "note.md", "# Heading\n```\n# notheading\n```\ntextkeyword\n# Next\nother\n")
    _write(env.root, "bad.py", "def unfinished(:\nsyntaxword\n")
    assert env.index.refresh(env.pid).added > 0
    exact = env.index.search(env.pid, "helper.needle")
    assert exact.hits[0].path == "helper.py" and exact.hits[0].symbols[0].name == "needle"
    hit = exact.hits[0]
    assert (hit.start_line, hit.end_line, hit.start_column) == (1, 2, 1)
    assert hit.text == text[hit.start_char:hit.end_char]
    assert hit.text_sha256 == sha256(hit.text.encode()).hexdigest()
    assert hit.source_sha256 == sha256(text.encode()).hexdigest()
    assert any(h.path == "caller.py" and any("связ" in s.lower() for s in h.reasons) for h in exact.hits)
    linked = env.index.search(env.pid, "C.run")
    assert linked.hits[0].path == "caller.py"
    assert any(h.path == "helper.py" for h in linked.hits)
    if exact.fts_available:
        fts = env.index.search(env.pid, "textkeyword")
        assert fts.hits[0].heading == "Heading" and fts.hits[0].bm25 is not None
        assert env.index.search(env.pid, "syntaxword").hits[0].warning
        assert env.index.search(env.pid, '"NEAR(" OR *)').fts_available


def test_long_lines_and_non_persisted_text(env):
    raw = "# Topic\n" + "BODYPHRASE " * 1200 + "\r\n"
    path = _write(env.root, "notes.md", raw)
    env.index.refresh(env.pid)
    with env.index.factory() as db:
        rows = db.scalars(sa.select(m.SearchChunk).order_by(m.SearchChunk.position)).all()
        assert len(rows) > 2
        assert "".join(raw[r.start_char:r.end_char] for r in rows) == raw
        assert max(r.end_char-r.start_char for r in rows) <= 4000
        assert any(r.start_column > 1 for r in rows)
        assert all(r.chunk_metadata == {"kind": "documentation"} for r in rows)
    # Исходный текст и таблицы FTS не сохраняются в файле базы.
    assert b"BODYPHRASE" not in env.path.read_bytes()
    assert not any("fts" in name for name in sa.inspect(env.index.engine).get_table_names())
    initial = env.index.search(env.pid, "notes.md")
    assert env.index.refresh(env.pid).added == 0
    assert env.index.search(env.pid, "notes.md") == initial
    path.write_text("changed phrase", encoding="utf-8")
    assert not env.index.search(env.pid, "notes.md").hits
    env.index.refresh(env.pid)
    assert all("changed" in h.text for h in env.index.search(env.pid, "notes.md").hits)


def test_scopes_and_history_pairs(env):
    _write(env.root, "same.py", "def shared(): return 'here'")
    _write(env.other, "same.py", "def shared(): return 'other'")
    question, answer = _add_pair(env, env.a, "dialogone marker", "sharedanswer first", status="COMPLETED")
    _add_pair(env, env.b, "dialogtwo marker", "sharedanswer second")
    _add_pair(env, env.c, "dialogthree marker", "sharedanswer third")
    _add_pair(env, env.a, "pending question", "pendinganswer", status="FAILED", number=3)
    _add_pair(env, env.a, "private question", "api_key = synthetic_secret_123456", number=5)
    env.index.refresh(env.pid, all_sessions=True)
    env.index.refresh(env.second, all_sessions=True)
    search = env.index.search(env.pid, "sharedanswer", session_id=env.a)
    if search.fts_available:
        assert {h.message_id for h in search.hits} == {answer}
        hit = search.hits[0]
        assert hit.question_id == question and hit.question == "dialogone marker"
        assert hit.model == "test" and hit.finish_reason == "stop" and hit.historical
        assert not env.index.search(env.pid, "sharedanswer").hits
        assert {h.session_id for h in env.index.search(env.pid, "sharedanswer", all_sessions=True).hits} == {env.a, env.b}
        assert not env.index.search(env.pid, "pendinganswer", all_sessions=True).hits
        assert not env.index.search(env.pid, "private question", all_sessions=True).hits
        with env.index.factory.begin() as db:
            db.get(m.Message, question).content = "updated question"
        assert not env.index.search(env.pid, "sharedanswer", session_id=env.a).hits
        env.index.refresh(env.pid, session_id=env.a)
        assert env.index.search(env.pid, "sharedanswer", session_id=env.a).hits[0].question == "updated question"
    assert {h.path for h in env.index.search(env.pid, "shared").hits} == {"same.py"}
    assert all("'other'" not in h.text for h in env.index.search(env.pid, "shared").hits)
    with pytest.raises(ValueError):
        env.index.search(env.pid, "shared", session_id=env.c, all_sessions=True)
    with pytest.raises(ValueError):
        env.index.refresh(env.pid, session_id=env.c)


def test_deleted_blocked_and_mid_search_hash_change(env, monkeypatch):
    file = _write(env.root, "allowed.py", "def needle(): return 'private text'")
    closed = _write(env.root, "closed.py", "def needle(): return 'another text'")
    _write(env.root, ".env.demo", "should not be read")
    env.index.refresh(env.pid)
    _write(env.root, ".llmignore", "closed.py\n")
    assert all(h.path != "closed.py" for h in env.index.search(env.pid, "needle").hits)
    original = search_module._fts
    def race(chunks, terms):
        result = original(chunks, terms)
        file.write_text("def changed(): pass", encoding="utf-8")
        return result
    monkeypatch.setattr(search_module, "_fts", race)
    assert not env.index.search(env.pid, "needle").hits
    monkeypatch.setattr(search_module, "_fts", original)
    env.index.refresh(env.pid)
    with env.index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 1
    file.unlink()
    assert not env.index.search(env.pid, "changed").hits
    env.index.refresh(env.pid)
    with env.index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0


def test_no_fts_fallback_and_cli(env, monkeypatch):
    _write(env.root, "one.py", "def exact_target(): return 'body'")
    _write(env.root, "two.py", "from one import exact_target\ndef run(): return exact_target()")
    env.index.refresh(env.pid)
    original = sqlite3.connect
    class NoFTS:
        def __init__(self):
            self.connection = original(":memory:")
        def execute(self, sql, *args):
            if sql.startswith("CREATE VIRTUAL"):
                raise sqlite3.OperationalError("no such module: fts5")
            return self.connection.execute(sql, *args)
        def close(self):
            self.connection.close()
    monkeypatch.setattr(search_module, "sqlite3", SimpleNamespace(connect=lambda _: NoFTS(),
                                                                 OperationalError=sqlite3.OperationalError))
    hits = env.index.search(env.pid, "exact_target")
    assert not hits.fts_available and hits.hits[0].path == "one.py"
    assert any(h.path == "two.py" for h in hits.hits)
    assert not env.index.search(env.pid, "body").hits
    args = ["--project-id", str(env.pid), "--database", str(env.path)]
    runner = CliRunner()
    update = runner.invoke(cli.app, ["search-index", *args])
    assert update.exit_code == 0, update.output
    listing = runner.invoke(cli.app, ["search", "exact_target", *args])
    assert listing.exit_code == 0 and "one.py" in listing.output and "return 'body'" not in listing.output
    shown = runner.invoke(cli.app, ["search", "exact_target", "--show-text", *args])
    assert shown.exit_code == 0 and "return 'body'" in shown.output


def test_search_constraint_and_migration_from_0004(env):
    q, a = _add_pair(env, env.a, "pair", "answer", status="COMPLETED")
    _write(env.root, "one.py", "def foo(): pass")
    env.index.refresh(env.pid, session_id=env.a)
    with env.index.factory() as db:
        row = db.scalars(sa.select(m.SearchChunk).where(m.SearchChunk.file_version_id.is_not(None))).first()
        attrs = {col.name: getattr(row, col.name) for col in m.SearchChunk.__table__.columns
                 if col.name not in {"id", "created_at"}}
    def reject(**kwargs):
        with pytest.raises(IntegrityError), env.index.factory.begin() as db:
            db.add(m.SearchChunk(**(attrs | {"position": 99} | kwargs)))
    reject(project_id=env.second)
    reject(message_id=a)
    reject(file_version_id=None)
    reject(file_version_id=None, message_id=a, project_id=env.second,
           start_line=None, end_line=None, start_column=None)
    command.downgrade(env.cfg, "0004")
    with env.index.factory() as db:
        assert db.get(m.Message, a).content == "answer"
    command.upgrade(env.cfg, "head")
    command.check(env.cfg)
    with env.index.engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    assert env.index.refresh(env.pid, session_id=env.a).added >= 3


def test_active_session_and_truncated_answer(env, tmp_path):
    _add_pair(env, env.a, "scopeword active", "activeanswer", status="COMPLETED")
    _add_pair(env, env.b, "scopeword sibling", "siblinganswer")
    _, truncated = _add_pair(env, env.a, "scopeword cut", "truncatedanswer", status="COMPLETED", number=3)
    with env.index.factory.begin() as db:
        message = db.get(m.Message, truncated)
        db.get(m.LLMRequest, message.request_id).finish_reason = "length"
    with LLMClient(tmp_path, database=env.path) as client:
        client.select_session(env.pid, env.a)
    with SearchIndex(env.path, base_dir=tmp_path) as index:
        index.refresh(env.pid)
        if index.search(env.pid, "scopeword").fts_available:
            assert {h.session_id for h in index.search(env.pid, "scopeword").hits} == {env.a}
            assert not index.search(env.pid, "truncatedanswer").hits
            index.refresh(env.pid, all_sessions=True)
            assert {h.session_id for h in index.search(env.pid, "scopeword", all_sessions=True).hits} == {env.a, env.b}
            assert {h.session_id for h in index.search(env.pid, "scopeword", session_id=env.b).hits} == {env.b}


def test_rank_and_split_version(env, monkeypatch):
    _write(env.root, "source.py", "def find_it(): return 'word'")
    _write(env.root, "mentions.md", "# Topic\n" + "find_it word " * 20)
    _write(env.root, "short.md", "# Short\nword")
    env.index.refresh(env.pid)
    results = env.index.search(env.pid, "find_it")
    assert results.hits[0].path == "source.py"
    if results.fts_available:
        lexical = env.index.search(env.pid, "word")
        scores = [h.bm25 for h in lexical.hits]
        assert len(scores) >= 3 and scores == sorted(scores)
    monkeypatch.setattr(search_module, "SPLIT_VERSION", "search-test")
    assert not env.index.search(env.pid, "find_it").hits
    assert env.index.refresh(env.pid).added > 0
    assert env.index.search(env.pid, "find_it").hits[0].split_version == "search-test"


def test_revoke_permission_during_ranking(env, monkeypatch):
    _write(env.root, "one.py", "def matching(): pass")
    _write(env.root, "two.py", "def matching(): pass")
    env.index.refresh(env.pid)
    original = search_module._rank
    def race(chunks, query, scores):
        result = original(chunks, query, scores)
        _write(env.root, ".llmignore", "one.py\n")
        return result
    monkeypatch.setattr(search_module, "_rank", race)
    assert [h.path for h in env.index.search(env.pid, "matching").hits] == ["two.py"]
    env.index.refresh(env.pid)
    with env.index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 1
