"""WEB31. Обе линии координации на заполненных синтетических базах S03."""
from contextlib import closing
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sqlite3
from struct import pack
import subprocess
import sys
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util import CommandError
import pytest

from llm_client import LLMClient
from llm_client.storage.models import Base
from test_compatibility_081 import INI, TABLES, lab, migrate, rows, vectors, verify


COORD = {"op_ids", "op_drafts", "op_bindings", "op_roots", "op_intervals", "op_reviews",
         "op_review_actions", "op_dispatches", "op_retry_grants", "op_model_slots"}
SECTIONS = {"0005": "coord", "0006": "coord_semantic"}
TARGETS = {old: "coord_" + old for old in SECTIONS}
REJECTED = (ValueError, CommandError)


def settings(path, old, **options):
    config = Config(str(INI), ini_section=SECTIONS[old], stdout=StringIO())
    config.attributes.update(database_path=path, maintenance=True)
    config.attributes.update(options)
    return config


def tables(path):
    return {name for name, in rows(path, "SELECT name FROM sqlite_master "
                                  "WHERE type='table' AND name NOT LIKE 'sqlite_%'")}


def manifest(path):
    """Ведомость по всем полям всех строк, в том числе для составных PK."""
    names = tables(path)
    result = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        assert db.execute("PRAGMA foreign_keys").fetchone() == (1,)
        for name in sorted(names):
            key = [row[1] for row in sorted(db.execute(f'PRAGMA table_info("{name}")'),
                                            key=lambda row: row[5]) if row[5]]
            assert key, name
            order = ", ".join(f'"{column}"' for column in key)
            records = db.execute(f'SELECT * FROM "{name}" ORDER BY {order}')
            result[name] = tuple(sha256(repr(record).encode()).digest() for record in records)
        result["schema"] = db.execute("SELECT type, name, tbl_name, sql FROM sqlite_master "
                                      "ORDER BY type, name").fetchall()
        result["journal"] = db.execute("PRAGMA journal_mode").fetchone()
    return result


def stage_copy(source, target):
    """Независимое создание разрушаемой копии для точек отказа."""
    assert source.is_absolute() and source.is_file() and not target.exists()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, \
            closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
    return target


@pytest.fixture(params=["0005", "0006"])
def populated(lab, request):
    old = request.param
    if old == "0006":
        migrate(lab.db, "0005", old)
        # Два пространства одного фрагмента без зависимости от NumPy и провайдера.
        with closing(sqlite3.connect(lab.db)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            chunk, digest = db.execute("SELECT id,text_sha256 FROM search_chunks ORDER BY id LIMIT 1").fetchone()
            for name, blob in [("alpha", pack("<ff", 0., 1.)), ("beta", pack("<ff", 1., 0.))]:
                db.execute("""INSERT INTO chunk_embeddings
                    (chunk_id, embedding_space_id, embedding_model, revision, dimension,
                     preprocessing_version, content_hash, vector_blob, vector_hash)
                     VALUES (?,?,?,?,?,?,?,?,?)""", (chunk, sha256(name.encode()).hexdigest(),
                                                       name, "1", 2, "test", digest, blob, sha256(blob).hexdigest()))
        assert len(vectors(lab.db)) == 2
    verify(lab.db, old)
    lab.old_revision = old
    lab.target = TARGETS[old]
    lab.initial = manifest(lab.db)
    yield lab
    assert manifest(lab.db) == lab.initial
    assert not lab.calls


def verify_target(path, sample):
    old, new = sample.old_revision, sample.target
    assert rows(path, "SELECT version_num FROM alembic_version") == [(new,)]
    assert rows(path, "PRAGMA integrity_check") == [("ok",)]
    assert not rows(path, "PRAGMA foreign_key_check")
    current = settings(path, old)
    command.current(current)
    assert current.stdout.getvalue().split()[0] == new
    command.check(settings(path, old))
    assert tables(path) == tables(sample.db) | COORD
    actual = manifest(path)
    for table in tables(sample.db) - {"alembic_version"}:
        assert actual[table] == sample.initial[table], table
    assert set(sample.initial["schema"]) <= set(actual["schema"])
    assert rows(path, "SELECT name FROM sqlite_master WHERE name='uq_requests_active'")
    assert len(rows(path, "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='search_chunks'")) >= 2
    if old == "0006":
        assert vectors(path) == vectors(sample.db)
    else:
        assert "chunk_embeddings" not in actual
    occupied = rows(sample.db, """SELECT id FROM llm_requests UNION SELECT id FROM workflow_runs
                                  UNION SELECT id FROM workflow_attempts ORDER BY id""")
    assert occupied and rows(path, "SELECT id, role, created_at FROM op_ids ORDER BY id") == [
        (uid, "legacy", None) for uid, in occupied]
    assert not any(actual[t] for t in COORD - {"op_ids"})
    return actual


def test_four_linear_histories_independent_metadata():
    from llm_client.storage.coord_schema import metadata_for
    from llm_client.storage.vector_schema import metadata

    before = set(Base.metadata.tables)
    assert before == TABLES and not before & COORD
    for old, section in SECTIONS.items():
        vector = old == "0006"
        expected = before | ({"chunk_embeddings"} if vector else set())
        assert set(metadata_for(vector).tables) == expected | COORD
        ancestors = [f"{i:04d}" for i in range(int(old), 0, -1)]
        previous = "semantic" if vector else "alembic"
        for name, ids in ((previous, ancestors), (section, [TARGETS[old], *ancestors])):
            graph = ScriptDirectory.from_config(Config(str(INI), ini_section=name))
            assert graph.get_heads() == [ids[0]]
            assert [r.revision for r in graph.walk_revisions()] == ids
            assert graph.get_revision(ids[0]).down_revision == ids[1]
    assert set(Base.metadata.tables) == before
    assert set(metadata.tables) == before | {"chunk_embeddings"}


def test_web31_backup_upgrade_reopen_repeat_and_reverse(populated):
    from llm_client.storage.maintenance import backup_database

    s = populated
    folder = s.base / "Проверка перехода"
    folder.mkdir()
    snapshot, rehearsal, updated, returned = [folder / f"{name}.sqlite3" for name in
                                              ("снимок", "репетиция", "обновление", "возврат")]
    backup_database(s.db, snapshot)
    digest = sha256(snapshot.read_bytes()).digest()
    backup_database(snapshot, rehearsal)
    verify(rehearsal, s.old_revision)
    assert manifest(snapshot) == manifest(rehearsal) == s.initial
    command.upgrade(settings(rehearsal, s.old_revision), s.target)
    migrated = verify_target(rehearsal, s)
    command.upgrade(settings(rehearsal, s.old_revision), s.target)
    assert manifest(rehearsal) == migrated
    with s.runner(rehearsal) as runner:
        assert runner.status(s.done).status == "COMPLETED"
    with LLMClient(s.base, database=rehearsal) as client:
        sid, rid = rows(s.db, "SELECT session_id,id FROM llm_requests WHERE status='COMPLETED' LIMIT 1")[0]
        assert client.get_status(s.pid, UUID(sid), UUID(rid)).answer == "synthetic"
    backup_database(rehearsal, updated)
    backup_database(updated, returned)
    assert verify_target(returned, s) == migrated
    with pytest.raises(REJECTED):
        command.downgrade(settings(returned, s.old_revision), s.old_revision)
    assert manifest(returned) == migrated
    command.downgrade(settings(returned, s.old_revision, allow_downgrade=True), s.old_revision)
    verify(returned, s.old_revision)
    assert manifest(returned) == s.initial
    assert sha256(snapshot.read_bytes()).digest() == digest


def test_reject_implicit_cross_and_skipped_steps(populated):
    s = populated
    old = s.old_revision
    other = "0006" if old == "0005" else "0005"
    db = stage_copy(s.db, s.base / "boundaries.sqlite3")
    original = manifest(db)
    for section, destination, options in ((old, s.target, {"maintenance": False}),
                                          (old, "head", {}), (old, TARGETS[other], {}),
                                          (other, TARGETS[other], {})):
        with pytest.raises(REJECTED):
            command.upgrade(settings(db, section, **options), destination)
        assert manifest(db) == original
    with pytest.raises(REJECTED):
        command.stamp(settings(db, old), s.target)
    assert manifest(db) == original
    command.upgrade(settings(db, old), s.target)
    after = manifest(db)
    with pytest.raises(REJECTED):
        command.upgrade(settings(db, other), TARGETS[other])
    for target in ("base", "0005" if old == "0006" else "0004"):
        with pytest.raises(REJECTED):
            command.downgrade(settings(db, old, allow_downgrade=True), target)
    assert manifest(db) == after


def test_reject_new_id_on_reverse(populated):
    s = populated
    path = stage_copy(s.db, s.base / "no-reverse.sqlite3")
    command.upgrade(settings(path, s.old_revision), s.target)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("INSERT INTO op_ids(id,role,created_at) VALUES (?,?,CURRENT_TIMESTAMP)",
                   (uuid4().hex, "cancelled_intent"))
    saved = manifest(path)
    with pytest.raises(REJECTED):
        command.downgrade(settings(path, s.old_revision, allow_downgrade=True), s.old_revision)
    assert manifest(path) == saved


def test_invalid_sources_unchanged_no_wal_or_creation(populated):
    s = populated
    absent = s.base / "absent.sqlite3"
    with pytest.raises(REJECTED):
        command.upgrade(settings(absent, s.old_revision), s.target)
    assert not absent.exists()
    faults = ["DROP INDEX uq_requests_active", "DROP TRIGGER search_chunks_project_update",
              "INSERT INTO alembic_version VALUES ('wrong')", "UPDATE alembic_version SET version_num='bad'",
              "CREATE TABLE op_ids(id TEXT PRIMARY KEY)",
              "DROP TABLE chunk_embeddings" if s.old_revision == "0006"
              else "CREATE TABLE chunk_embeddings(id TEXT PRIMARY KEY)"]
    for n, corrupt in enumerate(faults):
        path = stage_copy(s.db, s.base / f"invalid{n}.sqlite3")
        with closing(sqlite3.connect(path)) as db, db:
            assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
            db.execute(corrupt)
        original = manifest(path)
        with pytest.raises(REJECTED):
            command.upgrade(settings(path, s.old_revision), s.target)
        assert manifest(path) == original, corrupt


def test_exception_rolls_back_before_commit(populated):
    s = populated
    path = stage_copy(s.db, s.base / "rollback.sqlite3")
    original = manifest(path)

    class Interrupted(Exception):
        pass

    def interrupt(point):
        if point == "after_version":
            raise Interrupted

    with pytest.raises(Interrupted):
        command.upgrade(settings(path, s.old_revision, checkpoint=interrupt), s.target)
    assert manifest(path) == original


# Здесь исключения недостаточно: процесс должен исчезнуть без finally, rollback
# или dispose. Код 73 доказывает достижение именно проверяемой точки останова.
CRASH = """
import os, sys
from pathlib import Path
from alembic import command
from alembic.config import Config
ini, section, database, target, crash = sys.argv[1:]
sys.path.insert(0, str(Path(ini).parent / 'src'))
def checkpoint(stage):
    if stage == crash:
        os._exit(73)
config = Config(ini, ini_section=section)
config.attributes.update(database_path=Path(database), maintenance=True, checkpoint=checkpoint)
command.upgrade(config, target)
"""


def test_process_crash_atomic_at_each_checkpoint(populated):
    s = populated
    for checkpoint in ("before_ddl", "after_first_table", "after_legacy", "after_version",
                       "before_commit", "after_commit"):
        path = stage_copy(s.db, s.base / f"{checkpoint}.sqlite3")
        initial = manifest(path)
        result = subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-c", CRASH,
                                 str(INI), SECTIONS[s.old_revision], str(path), s.target, checkpoint],
                                cwd=s.base, timeout=45)
        assert result.returncode == 73, checkpoint
        # SQLite может потребоваться восстановление горячего журнала.
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
            assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        if checkpoint == "after_commit":
            verify_target(path, s)
        else:
            assert manifest(path) == initial, checkpoint
            verify(path, s.old_revision)
