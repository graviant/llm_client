"""D05: открытый индексатор читает действующие правила доверенного клиента."""
from datetime import datetime, timezone
import json
import os
from uuid import uuid4

import pytest
import sqlalchemy as sa

from llm_client import CodeIndex, SearchIndex
from llm_client.file_policy import FileBlocked, FilePolicy
from llm_client.storage import models as m
from rag_benchmark import offline
from test_audit_070_d01_d02 import small


FIRST = "LLMC_TEST_D05_GROUP_A"
SECOND = "LLMC_TEST_D05_GROUP_B"
EXPLICIT = "LLMC_TEST_D05_EXPLICIT"
PLAIN = "учебный класс записей"
FIELDS = {"исходный файл", "вопрос из истории", "ответ из истории", "метаданные символа"}


@pytest.fixture(autouse=True)
def policy_stub(monkeypatch):
    # Ни действующих ключей, ни их имитаций. Обычный текст относится к
    # условному классу, закрываемому только объявлением имени FIRST в профиле.
    from llm_client import code_index, search_index

    class ClassPolicy(FilePolicy):
        def __init__(self, names=None):
            super().__init__(None)
            self.deny = FIRST in ((names,) if isinstance(names, str) else names or ())

        def check_text(self, text, source):
            if self.deny and source in FIELDS and PLAIN in text:
                raise FileBlocked("Запрещён тестовый класс.")
            super().check_text(text, source)

    monkeypatch.setattr(code_index, "FilePolicy", ClassPolicy)
    monkeypatch.setattr(search_index, "FilePolicy", ClassPolicy)
    with offline():
        yield


def config(s):
    return s.base / "config" / "models.yaml"


def configure(s, *names):
    config(s).write_text(json.dumps({"profiles": {f"p{i}": {"api_key_env": name}
                                                 for i, name in enumerate(names)}}), encoding="utf-8")


def declared(index):
    snapshot = index.api_key_env
    return set((snapshot,) if isinstance(snapshot, str) else snapshot)


def files(s):
    (s.root / "allowed.py").write_text("def anchor(): return 1\n", encoding="utf-8")
    (s.root / "other.py").write_text(f"def anchor(): return '{PLAIN}'\n", encoding="utf-8")


def turn(idx, s):
    with idx.factory.begin() as db:
        for i, (role, text) in enumerate((("user", "anchor"), ("assistant", PLAIN)), 1):
            db.add(m.Message(id=uuid4(), session_id=s.sid, sequence_number=i, role=role,
                             content=text, created_at=datetime.now(timezone.utc)))


def counts(idx):
    def n(d, table):
        return d.scalar(sa.select(sa.func.count()).select_from(table))
    with idx.factory() as db:
        return n(db, m.SearchChunk), n(db, m.Message), n(db, m.CodeSymbol)


@pytest.mark.parametrize("cls", [CodeIndex, SearchIndex])
def test_add_rename_remove_and_explicit_names(small, cls):
    configure(small, SECOND)
    with cls(small.db, base_dir=small.base, api_key_env=(EXPLICIT,)) as index:
        assert declared(index) == {SECOND, EXPLICIT}
        configure(small, SECOND, FIRST)
        assert declared(index) == {SECOND, FIRST, EXPLICIT}
        configure(small, FIRST)
        assert declared(index) == {FIRST, EXPLICIT}
        configure(small)
        assert declared(index) == {EXPLICIT}
        # Прямое изменение ранее доступного атрибута заменяет только явные имена.
        configure(small, FIRST)
        index.api_key_env = (SECOND,)
        assert declared(index) == {FIRST, SECOND}
        index.api_key_env = None
        assert declared(index) == {FIRST}


@pytest.mark.parametrize("cls", [CodeIndex, SearchIndex])
def test_policy_is_not_cached_by_timestamp_or_size(small, cls):
    configure(small, SECOND)
    with cls(small.db, base_dir=small.base) as index:
        path = config(small)
        old = path.stat()
        configure(small, FIRST)
        assert path.stat().st_size == old.st_size
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        assert declared(index) == {FIRST}


@pytest.mark.parametrize("cls", [CodeIndex, SearchIndex])
def test_optional_config_appears_and_unrelated_project_is_ignored(small, cls):
    config(small).unlink()
    sub = small.root / "config"
    sub.mkdir()
    (sub / "models.yaml").write_text("profiles: {wrong: {api_key_env: OTHER}}", encoding="utf-8")
    with cls(small.db, base_dir=small.base, api_key_env=EXPLICIT) as index:
        assert declared(index) == {EXPLICIT}
        configure(small, FIRST)
        assert declared(index) == {FIRST, EXPLICIT}


@pytest.mark.parametrize("force", [False, True])
def test_long_lived_refresh_uses_new_pair_policy(small, force):
    configure(small)
    with SearchIndex(small.db, base_dir=small.base) as idx:
        turn(idx, small)
        idx.refresh(small.pid, session_id=small.sid)
        assert counts(idx)[:2] == (2, 2)
        configure(small, FIRST)
        idx.refresh(small.pid, session_id=small.sid, force=force)
        # Только счётчики метаданных. Исходная история не удаляется.
        assert counts(idx)[:2] == (0, 2)


@pytest.mark.parametrize("view", ["hits", "inspected", "pin"])
def test_query_on_open_instance_obeys_new_history_policy(small, view):
    configure(small)
    with SearchIndex(small.db, base_dir=small.base) as idx:
        turn(idx, small)
        idx.refresh(small.pid, session_id=small.sid)
        ids = tuple(h.id for h in idx.search(small.pid, "anchor", session_id=small.sid).hits)
        assert ids
        configure(small, FIRST)
        args = dict(session_id=small.sid, include_files=False)
        if view == "pin":
            with pytest.raises(ValueError, match="Закрепл"):
                idx.search(small.pid, "anchor", pinned=ids, **args)
        elif view == "inspected":
            assert len(idx.search(small.pid, "anchor", _inspect_ids=ids, **args).inspected) == 0
        else:
            assert len(idx.search(small.pid, "anchor", **args).hits) == 0


def test_new_instance_control(small):
    configure(small, FIRST)
    with SearchIndex(small.db, base_dir=small.base) as idx:
        turn(idx, small)
        idx.refresh(small.pid, session_id=small.sid, force=True)
        assert counts(idx)[:2] == (0, 2)
        assert not idx.search(small.pid, "anchor", session_id=small.sid).hits


@pytest.mark.parametrize("operation", ["entries", "code_refresh", "search", "search_refresh"])
def test_current_file_policy_on_each_public_operation(small, operation):
    files(small)
    configure(small)
    with CodeIndex(small.db, base_dir=small.base) as code, SearchIndex(small.db, base_dir=small.base) as idx:
        idx.refresh(small.pid)
        assert len(code.entries(small.pid)) == 2
        configure(small, FIRST)
        if operation == "entries":
            assert [entry.path for entry in code.entries(small.pid)] == ["allowed.py"]
        elif operation == "code_refresh":
            code.refresh(small.pid, force=True)
            assert counts(idx)[2] == 1
        elif operation == "search":
            assert [h.path for h in idx.search(small.pid, "anchor").hits] == ["allowed.py"]
        else:
            idx.refresh(small.pid, force=True)
            assert counts(idx) == (1, 0, 1)


@pytest.mark.parametrize("cls,method", [(CodeIndex, "entries"), (CodeIndex, "refresh"),
                                         (SearchIndex, "search"), (SearchIndex, "refresh")])
@pytest.mark.parametrize("bad", ["syntax", "structure", "missing", "encoding"])
def test_broken_known_config_fails_closed_and_recovers(small, cls, method, bad):
    configure(small, FIRST)
    with cls(small.db, base_dir=small.base) as idx:
        p = config(small)
        if bad == "missing":
            p.unlink()
        else:
            p.write_bytes({"syntax": b"profiles: {bad", "structure": b"profiles: []",
                           "encoding": b"\xff\n"}[bad])
        args = (small.pid, "anchor") if method == "search" else (small.pid,)
        before = counts(idx)
        with pytest.raises(ValueError, match="политик"):
            getattr(idx, method)(*args)
        assert counts(idx) == before
        configure(small, SECOND)
        getattr(idx, method)(*args)
        assert declared(idx) == {SECOND}


@pytest.mark.parametrize("when", ["code_refresh", "entries", "search", "search_refresh"])
def test_change_during_operation_refuses_stale_publication(small, monkeypatch, when):
    from llm_client import code_index, search_index
    configure(small)
    files(small)
    with CodeIndex(small.db, base_dir=small.base) as code, SearchIndex(small.db, base_dir=small.base) as idx:
        if when not in {"code_refresh", "search_refresh"}:
            idx.refresh(small.pid)
        if when == "search_refresh":
            turn(idx, small)
        old = counts(idx)
        owner, attr = {"code_refresh": (code_index, "parse_source"), "entries": (CodeIndex, "_inventory"),
                       "search": (search_index, "_rank"), "search_refresh": (SearchIndex, "_verified")}[when]
        original = getattr(owner, attr)

        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            configure(small, FIRST)
            return result
        monkeypatch.setattr(owner, attr, staticmethod(changed) if isinstance(owner, type) else changed)
        with pytest.raises(ValueError, match="олитик"):
            if when == "code_refresh":
                code.refresh(small.pid)
            elif when == "entries":
                code.entries(small.pid)
            elif when == "search":
                idx.search(small.pid, "anchor")
            else:
                idx.refresh(small.pid, session_id=small.sid)
        if when == "code_refresh":
            assert counts(idx) == old
        elif when == "search_refresh":
            # Обновление кода — отдельная транзакция, поисковые записи не должны появиться.
            assert counts(idx)[:2] == old[:2]


def test_profile_removal_does_not_turn_discovered_name_into_an_explicit_one(small):
    files(small)
    configure(small, FIRST)
    with SearchIndex(small.db, base_dir=small.base, api_key_env=EXPLICIT) as idx:
        idx.refresh(small.pid)
        assert counts(idx) == (1, 0, 1)
        configure(small)
        idx.refresh(small.pid)
        assert counts(idx) == (2, 0, 2)
        assert declared(idx) == {EXPLICIT}


def test_missing_known_config_between_nested_indexes_rolls_back(small, monkeypatch):
    files(small)
    configure(small, FIRST)
    original = SearchIndex._rows
    removed = []

    def interrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if not removed:
            config(small).unlink()
            removed.append(True)
        return result

    with SearchIndex(small.db, base_dir=small.base) as idx:
        monkeypatch.setattr(SearchIndex, "_rows", staticmethod(interrupted))
        with pytest.raises(ValueError, match="политик"):
            idx.refresh(small.pid)
        assert removed and counts(idx) == (0, 0, 0)


def test_added_profile_between_preview_and_dispatch_blocks_pin(small):
    from llm_client import TaskRequest
    from llm_client.file_policy import ContextChanged
    files(small)
    with SearchIndex(small.db, base_dir=small.base) as idx:
        idx.refresh(small.pid, session_id=small.sid)
        uid = next(hit.id for hit in idx.search(small.pid, "anchor").hits if hit.path == "other.py")
        rid = uuid4()

        def restrict(plan):
            assert any(d.chunk_id == uid and d.included for d in plan.search.decisions)
            p = config(small)
            data = json.loads(p.read_text(encoding="utf-8"))
            data["profiles"]["second"] = dict(data["profiles"]["bench"], api_key_env=FIRST)
            p.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(ContextChanged):
            small.client.run(TaskRequest(task="anchor", project_id=small.pid, session_id=small.sid,
                                         search=True, search_pin=[uid], request_id=rid), before_send=restrict)
        small.factory.assert_not_called()
        with idx.factory() as db:
            row = db.get(m.LLMRequest, rid)
            assert row.status == "FAILED" and row.error_code == "context_changed"
            decision = next(d for d in row.plan_metadata["search"]["decisions"] if d["chunk_id"] == str(uid))
            assert not decision["included"] and not decision.get("path")


@pytest.mark.parametrize("cls", [CodeIndex, SearchIndex])
def test_config_change_without_change_in_key_set_is_allowed(small, cls, monkeypatch):
    files(small)
    configure(small, SECOND, EXPLICIT)
    with cls(small.db, base_dir=small.base) as idx:
        idx.refresh(small.pid)
        if cls is CodeIndex:
            obj, name = CodeIndex, "_inventory"
        else:
            from llm_client import search_index
            obj, name = search_index, "_rank"
        old = getattr(obj, name)
        def reorder(*args, **kwargs):
            result = old(*args, **kwargs)
            configure(small, EXPLICIT, SECOND)
            return result
        monkeypatch.setattr(obj, name, staticmethod(reorder) if cls is CodeIndex else reorder)
        if cls is CodeIndex:
            assert len(idx.entries(small.pid)) == 2
        else:
            assert len(idx.search(small.pid, "anchor").hits) == 2
