"""S03. Все переходы выполняются только над восстановленными временными SQLite."""
from argparse import Namespace
from contextlib import closing
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa

from llm_client import InputError, LLMClient, SearchIndex
from llm_client.embeddings import EmbeddingProfile
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage.models import Base, WorkflowRun
from llm_client.workflow import WorkflowRunner
from llm_client.workflow_spec import WorkflowSpec


INI = Path(__file__).resolve().parents[2] / "alembic.ini"
TABLES = set(Base.metadata.tables)
OLD_FIELDS = ("spec", "task", "files", "profile", "context", "preset", "limits",
              "requested_model", "requested_preset", "requested_files", "prompt_hashes",
              "model_name", "endpoint")
SPEC = WorkflowSpec.from_mapping({"name": "test", "steps": [
    {"name": "one", "prompt": "analyst", "task": "first"},
    {"name": "two", "prompt": "analyst", "task": "second", "depends_on": ["one"]},
]})


def cfg(path, section="semantic"):
    assert path.is_absolute() and path.is_file() and path.resolve() == path
    return Config(str(INI), ini_section=section, stdout=StringIO(),
                  cmd_opts=Namespace(x=[f"database={path}"]))


def rows(path, sql):
    assert path.is_absolute() and path.is_file()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(sql).fetchall()


def verify(path, revision):
    assert rows(path, "SELECT version_num FROM alembic_version") == [(revision,)]
    names = {name for name, in rows(path, "SELECT name FROM sqlite_master WHERE type='table'")}
    if not TABLES <= names or ("chunk_embeddings" in names) != (revision == "0006"):
        raise ValueError("Таблицы не соответствуют ревизии")
    assert rows(path, "PRAGMA integrity_check") == [("ok",)]
    assert not rows(path, "PRAGMA foreign_key_check")
    current = cfg(path)
    command.current(current)
    assert current.stdout.getvalue().split()[0] == revision
    command.check(cfg(path, "semantic" if revision == "0006" else "alembic"))


def fingerprint(path):
    # Контроль всех полей по каждому UUID, в том числе текстов, статусов, расхода и хешей.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return {table: {row[0]: sha256(repr(row).encode()).hexdigest()
                        for row in db.execute(f'SELECT id, * FROM "{table}"')}
                for table in TABLES}


def backup(source, name, revision):
    target = source.with_name(name + ".sqlite3")
    assert source.is_absolute() and source.is_file() and not target.exists()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, \
            closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
    verify(target, revision)
    assert fingerprint(target) == fingerprint(source)
    return target


def check_switch(current, restored):
    """Восстановление старой копии не отменяет уже зарегистрированные попытки."""
    live = rows(current, "SELECT id, status, sent FROM workflow_attempts")
    snapshot = rows(restored, "SELECT id, status, sent FROM workflow_attempts")
    if set(live) != set(snapshot):
        raise ValueError("Есть расхождения попыток, переключение запрещено")


def migrate(path, before, after):
    verify(path, before)
    data = fingerprint(path)
    action = command.upgrade if after == "0006" else command.downgrade
    action(cfg(path), after)
    verify(path, after)
    assert fingerprint(path) == data


def vectors(path):
    values = rows(path, """SELECT chunk_id, embedding_space_id, embedding_model, revision,
        dimension, preprocessing_version, content_hash, vector_hash, vector_blob
        FROM chunk_embeddings ORDER BY chunk_id, embedding_space_id""")
    for *_, digest, blob in values:
        assert sha256(blob).hexdigest() == digest
    return values


def embedding(name):
    return EmbeddingProfile(name, "openai_compat", name, "http://127.0.0.1:1/v1", 2)


def answer():
    return ChatResult("synthetic", "stop", Usage(10, 4, 14))


@pytest.fixture
def lab(tmp_path, config, run_client, controlled_clock):
    source = tmp_path / "source.sqlite3"
    source.touch(exist_ok=False)
    command.upgrade(cfg(source), "0005")
    verify(source, "0005")
    root = tmp_path / "first"
    other = tmp_path / "second"
    root.mkdir()
    other.mkdir()
    (root / "guide.py").write_text("guide = 1", encoding="utf-8")
    config.write_text("""default: first
profiles:
  first: &profile
    provider: openai_compat
    api_key_env: null
    model: one
    base_url: http://127.0.0.1:1/v1
    context_window: 4096
    max_output: 100
  second:
    <<: *profile
    model: two
""", encoding="utf-8")
    rates = ["rates:"]
    for model, rate in (("one", "0.001"), ("two", "0.002")):
        rates.append(f"""  - provider: test
    model: {model}
    base_url: http://127.0.0.1:1/v1
    effective_from: 2025-01-01
    source: local
    input: {rate}
    output: {rate}""")
    config.with_name("pricing.yaml").write_text("\n".join(rates), encoding="utf-8")
    with LLMClient(tmp_path, database=source) as client:
        pid = client.register_project(root).id
        client.create_session(client.register_project(other).id)
    calls = []
    stop = {}

    def factory(profile):
        def chat(messages, **kwargs):
            calls.append((profile.model, messages[-1]["content"]))
            if stop:
                stop.pop("action")()
            return answer()
        return SimpleNamespace(chat=chat)

    def runner(path):
        return WorkflowRunner(path, base_dir=tmp_path, provider_factory=factory, clock=controlled_clock)

    args = (SPEC, pid, "original")
    with runner(source) as workflow:
        done = workflow.start(*args)
        assert (done.status, done.sent_requests, done.total_tokens, done.cost_usd_nano) == (
            "COMPLETED", 2, 28, 28)
        old, new = uuid4(), uuid4()
        for rid, options in ((old, {}), (new, {"model": "first", "step_profiles": {"two": "second"}})):
            stop["action"] = lambda: workflow.cancel(rid)
            stopped = workflow.start(*args, run_id=rid, **options)
            assert (stopped.status, stopped.sent_requests, stopped.total_tokens) == ("CANCELLED", 1, 14)
        # Форма определения из fd393c3, без данных маршрутизации 0.8.1.
        with workflow.factory.begin() as db:
            for rid in (done.id, old):
                run = db.get(WorkflowRun, rid)
                run.definition = {key: run.definition[key] for key in OLD_FIELDS}
    assert [model for model, _ in calls] == ["one"] * 4
    calls.clear()
    config.write_text(config.read_text("utf-8").replace("default: first", "default: second"),
                      encoding="utf-8")
    with SearchIndex(source, base_dir=tmp_path) as index:
        index.refresh(pid)
    verify(source, "0005")
    initial = fingerprint(source)
    assert len(initial["projects"]) == 2 and len(initial["sessions"]) >= 4
    assert initial["messages"] and initial["search_chunks"] and len(initial["workflow_attempts"]) == 4
    snapshot = backup(source, "snapshot5", "0005")
    restored = backup(snapshot, "restored5", "0005")
    check_switch(source, restored)
    yield SimpleNamespace(db=restored, runner=runner, calls=calls, pid=pid, args=args,
                          done=done.id, old=old, new=new, base=tmp_path, snapshot=snapshot, stop=stop)
    assert fingerprint(source) == fingerprint(snapshot) == initial
    assert rows(source, "SELECT version_num FROM alembic_version") == [("0005",)]


def resume(lab):
    before = fingerprint(lab.db)
    completed = {}
    with lab.runner(lab.db) as workflow:
        for rid, status in ((lab.done, "COMPLETED"), (lab.old, "CANCELLED")):
            result = workflow.status(rid)
            assert result.status == status
            assert workflow.start(*lab.args, run_id=rid) == result
        assert not lab.calls and fingerprint(lab.db) == before
        for rid, model, cost in ((lab.old, "one", 28), (lab.new, "two", 42)):
            first = workflow.status(rid).steps[0].request_id
            result = workflow.resume(rid)
            assert result.steps[0].request_id == first
            assert (result.status, result.sent_requests, result.total_tokens,
                    result.cost_usd_nano) == ("COMPLETED", 2, 28, cost)
            assert lab.calls[-1][0] == model and "synthetic" in lab.calls[-1][1]
            assert workflow.resume(rid) == result
            completed[rid] = result
    # Тарифы при чтении уже недоступны. Сверяем назначения и расходы после перезапуска.
    (lab.base / "config/pricing.yaml").rename(lab.base / "config/previous-pricing.yaml")
    with lab.runner(lab.db) as workflow:
        for rid, previous in completed.items():
            result = workflow.status(rid)
            assert result == previous
            expected = [("first", "one", 14, 14), ("first", "one", 14, 14)]
            if rid == lab.new:
                expected[1] = ("second", "two", 14, 28)
            for items in (result.steps, result.attempts):
                assert [(item.profile, item.model, item.total_tokens, item.cost_usd_nano)
                        for item in items] == expected
                assert all(item.status == "COMPLETED" for item in items)
    assert [model for model, _ in lab.calls] == ["one", "two"]
    after = fingerprint(lab.db)
    for table in ("messages", "llm_requests", "workflow_attempts"):
        assert before[table].items() <= after[table].items()


def test_s03_1_backup_restore_and_resume_0005(lab):
    resume(lab)
    verify(lab.db, "0005")


def test_s03_2_3_upgrade_resume_downgrade_restore_vectors(lab):
    migrate(lab.db, "0005", "0006")
    assert not vectors(lab.db)
    profiles = [embedding(name) for name in ("alpha", "beta")]
    with SearchIndex(lab.db, base_dir=lab.base) as index:
        for profile, vector in zip(profiles, ([1., 0.], [0., 1.])):
            provider = Mock(profile=profile)
            provider.embed_documents.side_effect = lambda texts: [vector for _ in texts]
            assert index.refresh_embeddings(lab.pid, provider).added > 0
            assert provider.embed_documents.called
    saved = vectors(lab.db)
    assert {row[1] for row in saved} == {p.space_id for p in profiles}
    assert len({row[-2] for row in saved}) == 2
    snapshot = backup(lab.db, "snapshot6", "0006")
    assert vectors(snapshot) == saved
    resume(lab)
    assert vectors(lab.db) == saved
    copy = backup(lab.db, "rollback", "0006")
    assert vectors(copy) == saved
    migrate(copy, "0006", "0005")
    with SearchIndex(copy, base_dir=lab.base) as index:
        assert index.search(lab.pid, "guide").hits
        provider = Mock(profile=profiles[0])
        with pytest.raises(InputError, match="0006"):
            index.refresh_embeddings(lab.pid, provider)
        provider.embed_documents.assert_not_called()
        provider.embed_query.assert_not_called()
    migrate(copy, "0005", "0006")
    assert not vectors(copy)
    restored = backup(snapshot, "restored6", "0006")
    assert vectors(restored) == saved == vectors(lab.db)
    assert len(lab.calls) == 2


def test_s03_4_failed_migration_and_later_attempt(lab):
    damaged = backup(lab.snapshot, "failure", "0005")
    # Реальная ошибка внутри транзакции миграции после CREATE TABLE, до смены версии.
    with closing(sqlite3.connect(damaged)) as db:
        db.execute("""CREATE TRIGGER interrupt BEFORE UPDATE ON alembic_version
                      BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END""")
    with pytest.raises(sa.exc.IntegrityError, match="synthetic failure"):
        command.upgrade(cfg(damaged), "0006")
    verify(damaged, "0005")
    assert fingerprint(damaged) == fingerprint(lab.snapshot)
    mismatch = backup(lab.snapshot, "mismatch", "0005")
    migrate(mismatch, "0005", "0006")
    with closing(sqlite3.connect(mismatch)) as db:
        db.execute("DROP TABLE chunk_embeddings")
    with pytest.raises(ValueError, match="ревизии"):
        verify(mismatch, "0006")
    lab.stop["action"] = Mock(side_effect=TimeoutError())
    with lab.runner(lab.db) as workflow:
        # Единственная согласованная попытка на подставном провайдере после снимка.
        latest = workflow.resume(lab.new)
        assert latest.status == "UNKNOWN"
    with lab.runner(lab.db) as workflow:
        assert workflow.resume(lab.new).status == "UNKNOWN"
    restored = backup(lab.snapshot, "recovery", "0005")
    with pytest.raises(ValueError, match="переключение запрещено"):
        check_switch(lab.db, restored)
    new_ids = fingerprint(lab.db)["workflow_attempts"].keys() - fingerprint(restored)["workflow_attempts"].keys()
    assert new_ids == {latest.steps[-1].request_id.hex}
    with lab.runner(restored) as workflow:
        assert workflow.status(lab.new).status == "CANCELLED"
    assert [model for model, _ in lab.calls] == ["two"]
