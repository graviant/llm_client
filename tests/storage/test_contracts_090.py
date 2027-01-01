"""Этап A. Проверка ограничений SQLite, не миграция и не исполнитель операций."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import sqlite3
from threading import Barrier
from unittest.mock import Mock
from uuid import uuid4

import pytest

from llm_client import LLMClient, SearchIndex
from test_compatibility_081 import (
    backup, embedding, fingerprint, lab, migrate, rows, vectors, verify,
)


# Только на восстановленной синтетической БД. Таблицы моделируют отдельные
# ограничения, а не целевую схему, полный набор полей или статусы ядра.
PROBE = """
CREATE TABLE probe_binding(
    draft TEXT NOT NULL, rev INTEGER NOT NULL, sid TEXT NOT NULL REFERENCES sessions(id),
    intent TEXT UNIQUE, cancelled INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(draft, rev)
);
CREATE TABLE probe_root(
    id TEXT PRIMARY KEY NOT NULL REFERENCES probe_binding(intent),
    sid TEXT NOT NULL REFERENCES sessions(id), generation INTEGER NOT NULL,
    holder TEXT, active INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX probe_slot ON probe_root(sid) WHERE active=1;
CREATE TABLE probe_command(
    id TEXT PRIMARY KEY NOT NULL, root TEXT NOT NULL REFERENCES probe_root(id),
    rev INTEGER NOT NULL, UNIQUE(root, rev)
);
CREATE TABLE probe_child(
    root TEXT NOT NULL REFERENCES probe_root(id), iteration INTEGER NOT NULL,
    action TEXT NOT NULL, child TEXT NOT NULL UNIQUE,
    PRIMARY KEY(root, iteration, action)
);
CREATE TABLE probe_physical(
    id TEXT PRIMARY KEY NOT NULL, root TEXT NOT NULL REFERENCES probe_root(id),
    ordinal INTEGER NOT NULL, reserved INTEGER, actual INTEGER, UNIQUE(root, ordinal)
);
"""


@contextmanager
def connection(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            yield db


@pytest.fixture(params=["0005", "0006"])
def store(lab, request):
    revision = request.param
    if revision == "0006":
        migrate(lab.db, "0005", revision)
        provider = Mock(profile=embedding("synthetic"))
        provider.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
        with SearchIndex(lab.db, base_dir=lab.base) as index:
            assert index.refresh_embeddings(lab.pid, provider).added > 0
        saved = vectors(lab.db)
        assert saved
    with LLMClient(lab.base, database=lab.db) as client:
        sid = client.create_session(lab.pid).id.hex
    original = fingerprint(lab.db)
    path = backup(lab.db, "probe", revision)
    index_sql = "SELECT sql FROM sqlite_master WHERE name='uq_requests_active'"
    index = rows(path, index_sql)
    assert index and "UNIQUE" in index[0][0].upper()
    yield path, sid
    # Повторное открытие и восстановление с экспериментальными данными.
    restored = path.with_name("check.sqlite3")
    with connection(path) as src, closing(sqlite3.connect(restored)) as dst:
        src.backup(dst)
        for name, in src.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'probe_%'"):
            sql = f'SELECT * FROM "{name}" ORDER BY rowid'
            assert src.execute(sql).fetchall() == dst.execute(sql).fetchall()
    for copy in (path, restored):
        assert rows(copy, "PRAGMA integrity_check") == [("ok",)]
        assert not rows(copy, "PRAGMA foreign_key_check")
        assert rows(copy, index_sql) == index
        assert rows(copy, "SELECT version_num FROM alembic_version") == [(revision,)]
        assert fingerprint(copy) == original
        if revision == "0006":
            assert vectors(copy) == saved
        with lab.runner(copy) as runner:
            assert runner.status(lab.done).status == "COMPLETED"
            assert runner.status(lab.new).status == "CANCELLED"
    assert not lab.calls
    verify(lab.db, revision)
    assert fingerprint(lab.db) == original


def test_metadata_without_parent_and_without_unique_key(store):
    path, sid = store
    with connection(path) as db:
        db.execute("BEGIN IMMEDIATE")
        # До первого запроса в новом диалоге нет подходящего объекта.
        for table, field in (("llm_requests", "plan_metadata"), ("workflow_runs", "definition")):
            assert db.execute(f"UPDATE {table} SET {field}=json_set({field},'$.probe',1) "
                              "WHERE session_id=?", (sid,)).rowcount == 0
            # Вложенный ключ сам по себе не уникален даже в пределах одной таблицы.
            count = db.execute(f"UPDATE {table} SET {field}=json_set({field},'$.probe','same') "
                               f"WHERE id IN (SELECT id FROM {table} LIMIT 2)").rowcount
            assert count == 2
            assert db.execute(f"SELECT count(*) FROM {table} WHERE "
                              f"json_extract({field},'$.probe')='same'").fetchone() == (2,)
        db.rollback()


def race(path, first, second):
    """Первая запись удерживает блокировку до готовности второго соединения."""
    ready = Barrier(2, timeout=10)

    def run(action, leader):
        with connection(path) as db:
            if leader:
                db.execute("BEGIN IMMEDIATE")
            ready.wait()
            if not leader:
                db.execute("BEGIN IMMEDIATE")
            return action(db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(run, first, True)
        b = pool.submit(run, second, False)
        return a.result(timeout=15), b.result(timeout=15)


@pytest.mark.parametrize("cancel_first", [True, False])
def test_binding_and_root(store, cancel_first):
    path, sid = store
    rid, other = uuid4().hex, uuid4().hex
    with connection(path) as db:
        db.executescript(PROBE)
        db.executemany("INSERT INTO probe_binding(draft,rev,sid) VALUES (?,1,?)",
                       [("one", sid), ("two", sid)])

    def accept(db):
        won = db.execute("UPDATE probe_binding SET intent=? WHERE draft='one' AND rev=1 "
                         "AND sid=? AND intent IS NULL AND cancelled=0", (rid, sid)).rowcount
        if won:
            db.execute("INSERT INTO probe_root(id,sid,generation,active) VALUES (?,?,1,1)", (rid, sid))
        return won

    def cancel(db):
        return db.execute("UPDATE probe_binding SET intent=?, cancelled=1 WHERE draft='one' "
                          "AND rev=1 AND sid=? AND (intent IS NULL OR intent=?)", (rid, sid, rid)).rowcount

    if cancel_first:
        assert race(path, cancel, accept) == (1, 0)
    else:
        assert race(path, accept, cancel) == (1, 1)
    with connection(path) as db:
        assert cancel(db) == 1 and accept(db) == 0
        assert db.execute("SELECT intent,cancelled FROM probe_binding WHERE draft='one'").fetchone() == (rid, 1)
        assert db.execute("SELECT id FROM probe_root").fetchall() == ([] if cancel_first else [(rid,)])
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            db.execute("UPDATE probe_binding SET intent=? WHERE draft='two'", (rid,))
        if not cancel_first:
            db.execute("UPDATE probe_binding SET intent=? WHERE draft='two'", (other,))
            with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
                db.execute("INSERT INTO probe_root(id,sid,generation,active) VALUES (?,?,1,1)", (other, sid))
            assert db.execute("UPDATE probe_root SET holder='late' WHERE id=? AND active=1 "
                              "AND EXISTS (SELECT 1 FROM probe_binding WHERE intent=? AND cancelled=0)",
                              (rid, rid)).rowcount == 0


def test_recovery_commands_and_budget(store, lab):
    path, sid = store
    rid, command, attempt = (uuid4().hex for _ in range(3))
    with connection(path) as db:
        db.executescript(PROBE)
        db.execute("INSERT INTO probe_binding VALUES ('one',1,?,?,0)", (sid, rid))
        db.execute("INSERT INTO probe_root VALUES (?,?,1,NULL,1,0)", (rid, sid))
        db.execute("INSERT INTO probe_child VALUES (?,0,'review',?)", (rid, lab.done.hex))
        db.execute("INSERT INTO probe_physical VALUES (?,?,1,60,NULL)", (attempt, rid))
    assert rows(path, "SELECT id FROM probe_root WHERE active=1 AND holder IS NULL") == [(rid,)]
    assert rows(path, "SELECT w.id,w.status FROM probe_child c JOIN workflow_runs w ON w.id=c.child"
                " WHERE c.iteration=0 AND c.action='review'") == [(lab.done.hex, "COMPLETED")]

    def claim(db):
        return db.execute("UPDATE probe_root SET holder=? WHERE id=? AND generation=1 "
                          "AND active=1 AND holder IS NULL", (uuid4().hex, rid)).rowcount

    assert race(path, claim, claim) == (1, 0)
    with connection(path) as db:
        assert db.execute("UPDATE probe_root SET active=0 WHERE id=? AND generation=0", (rid,)).rowcount == 0
        owner, = db.execute("SELECT holder FROM probe_root WHERE id=?", (rid,)).fetchone()
        release = "UPDATE probe_root SET active=0,holder=NULL WHERE id=? AND generation=1 AND holder=?"
        assert db.execute(release, (rid, uuid4().hex)).rowcount == 0
        assert db.execute(release, (rid, owner)).rowcount == 1
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            db.execute("INSERT INTO probe_child VALUES (?,0,'review',?)", (rid, uuid4().hex))
    remaining = """SELECT CASE WHEN count(*)=count(coalesce(actual,reserved))
                   THEN 100-sum(coalesce(actual,reserved)) END AS balance FROM probe_physical"""
    assert rows(path, remaining) == [(40,)]
    with connection(path) as db:
        assert db.execute(f"SELECT (? <= balance), (? <= balance) FROM ({remaining})",
                          (40, 41)).fetchone() == (1, 0)

    def resume(db, cid):
        won = db.execute("UPDATE probe_root SET revision=1,active=1,generation=2 "
                         "WHERE id=? AND revision=0 AND active=0 AND holder IS NULL", (rid,)).rowcount
        if won:
            db.execute("INSERT INTO probe_command VALUES (?,?,0)", (cid, rid))
        return won

    assert race(path, lambda db: resume(db, command), lambda db: resume(db, uuid4().hex)) == (1, 0)
    with connection(path) as db:
        assert db.execute("SELECT id FROM probe_command WHERE root=?", (rid,)).fetchall() == [(command,)]
        assert not resume(db, command)
        assert not claim(db)
        for expected in (1, 0):
            assert db.execute("UPDATE probe_physical SET actual=35 WHERE id=? AND actual IS NULL",
                              (attempt,)).rowcount == expected
        assert db.execute(remaining).fetchall() == [(65,)]
        db.execute("INSERT INTO probe_physical VALUES (?,?,2,NULL,NULL)", (uuid4().hex, rid))
        assert db.execute(remaining).fetchone() == (None,)
