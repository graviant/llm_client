"""Приёмка SQLite на заполненной базе, восстановленной из резервной копии."""
import sqlite3
from contextlib import closing
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from llm_client import LLMClient, RequestStatus
from llm_client.storage.database import create_sqlite_engine


def migration(path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = path
    return cfg


def dump(path):
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        return list(db.iterdump())


def test_restore_upgrade_and_replay(tmp_path, run_client):
    original = tmp_path / "original.sqlite3"
    restored = tmp_path / "restored.sqlite3"
    command.upgrade(migration(original), "0001")
    results = []
    with LLMClient(tmp_path, database=original, provider_factory=run_client.factory) as client:
        for name, enabled in (("alpha", True), ("beta", False)):
            root = tmp_path / name
            root.mkdir()
            (root / "same.py").write_bytes(name.encode())
            project = client.register_project(root)
            if enabled:
                client.set_snapshots(project.id, True)
            result = client.ask(name, project_id=project.id, new_session=True, files=["same.py"])
            results.append(result)
    before = dump(original)
    with closing(sqlite3.connect(original)) as src, closing(sqlite3.connect(restored)) as dst:
        src.backup(dst)
    assert dump(restored) == before
    cfg = migration(restored)
    command.upgrade(cfg, "head")
    command.check(cfg)
    upgraded = dump(restored)
    with LLMClient(tmp_path, database=restored, provider_factory=run_client.factory) as client:
        for i, result in enumerate(results):
            pid, sid, rid = result.project_id, result.session_id, result.request_id
            name, other = ("alpha", "beta") if i == 0 else ("beta", "alpha")
            plan = client.ask("Далее", session_id=sid, dry_run=True, model="local")
            assert plan.project_id == pid and plan.files == [tmp_path / name / "same.py"]
            assert plan.messages[1]["content"] == name and other not in str(plan.messages)
            expected = name.encode() if i == 0 else None
            assert client.read_snapshot(rid, 0, project_id=pid) == expected
            replay = client.ask(session_id=sid, request_id=rid)
            assert replay.status == RequestStatus.COMPLETED
            content = result.output_path.read_bytes()
            result.output_path.unlink()
            assert client.export_answer(rid, project_id=pid).read_bytes() == content
    assert run_client.chat.call_count == 2
    assert dump(restored) == upgraded and dump(original) == before


def test_foreign_key_index_coverage(tmp_path):
    path = tmp_path / "schema.sqlite3"
    command.upgrade(migration(path), "head")
    engine = create_sqlite_engine(path)
    try:
        schema = sa.inspect(engine)
        for table in schema.get_table_names():
            indexes = schema.get_indexes(table) + schema.get_unique_constraints(table)
            for fk in schema.get_foreign_keys(table):
                columns = fk["constrained_columns"]
                assert any(idx["column_names"][:len(columns)] == columns for idx in indexes), (table, columns)
    finally:
        engine.dispose()
