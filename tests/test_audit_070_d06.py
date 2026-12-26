"""D06: обновление доверенного .env при неизменных профилях открытого индекса.

Все значения здесь — названия цветов учебного корпуса. Настоящие настройки
пользователя не читаются. Проверяем решения политики и счётчики, а не значения
из БД или ответы какого-либо провайдера.
"""
import json
import os
from datetime import datetime, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa

from llm_client import CodeIndex, SearchIndex
from llm_client.settings import profiles
from llm_client.storage import models as m
from rag_benchmark import offline
from test_audit_070_d01_d02 import small


NAMES = ("LLMC_TEST_D06_A", "LLMC_TEST_D06_B", "LLMC_TEST_D06_C")
WORDS = ("garden_carnation", "garden_tulip", "garden_violet")


@pytest.fixture
def lab(small, monkeypatch):
    cfg = small.base / "config" / "models.yaml"
    data = json.loads(cfg.read_text("utf-8"))
    data["profiles"].update({str(i): dict(data["profiles"]["bench"], api_key_env=n)
                             for i, n in enumerate(NAMES)})
    cfg.write_text(json.dumps(data), encoding="utf-8")
    # Регистрируем восстановление даже для изначально отсутствующих имён.
    for name in NAMES:
        monkeypatch.setenv(name, "temporary")
        monkeypatch.delenv(name)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    loader = profiles.load_dotenv

    def trusted(path, **kw):
        assert path == small.base / ".env" and kw == {"override": False}
        return loader(path, **kw)

    monkeypatch.setattr(profiles, "load_dotenv", trusted)
    with offline():
        yield small


def dotenv(lab, pairs):
    (lab.base / ".env").write_text("".join(f"{n}={v}\n" for n, v in pairs), encoding="utf-8")


def example(lab, idx, i):
    word = WORDS[i]
    (lab.root / f"plant{i}.py").write_text(f"def {word}(): return 1\n", encoding="utf-8")
    with idx.factory.begin() as db:
        for j, (role, body) in enumerate((("user", "garden"), ("assistant", word)), 1):
            db.add(m.Message(id=uuid4(), session_id=lab.sid, role=role,
                             sequence_number=2*i+j, content=body, created_at=datetime.now(timezone.utc)))


def counts(idx):
    with idx.factory() as db:
        return tuple(db.scalar(sa.select(sa.func.count()).select_from(model))
                     for model in (m.CodeSymbol, m.SearchChunk, m.Message))


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("first", ["code", "search"])
def test_repeated_new_values_on_same_instances(lab, force, first):
    # Один и тот же YAML и одни и те же два объекта на все три цикла.
    config = lab.base / "config" / "models.yaml"
    original = config.read_bytes()
    (lab.root / "safe.py").write_text("def open_garden(): return 1\n", encoding="utf-8")
    with CodeIndex(lab.db, base_dir=lab.base) as code, SearchIndex(lab.db, base_dir=lab.base) as idx:
        for i in range(len(NAMES)):
            dotenv(lab, zip(NAMES[:i+1], WORDS[:i+1]))
            example(lab, idx, i)
            if first == "code":
                code.refresh(lab.pid, force=force)
                assert counts(code)[0] == 1
            idx.refresh(lab.pid, session_id=lab.sid, force=force)
            assert counts(idx) == (1, 1, 2*(i+1))
            assert [e.path for e in code.entries(lab.pid)] == ["safe.py"]
            result = idx.search(lab.pid, "garden", session_id=lab.sid)
            assert not any(hit.path != "safe.py" for hit in result.hits)
            allowed = idx.search(lab.pid, "open_garden", session_id=lab.sid)
            assert [hit.path for hit in allowed.hits] == ["safe.py"]
        assert config.read_bytes() == original


@pytest.mark.parametrize("op", ["entries", "hits", "inspected", "pin"])
def test_old_index_hidden_before_any_refresh(lab, op):
    with CodeIndex(lab.db, base_dir=lab.base) as code, SearchIndex(lab.db, base_dir=lab.base) as idx:
        example(lab, idx, 0)
        idx.refresh(lab.pid, session_id=lab.sid)
        old = idx.search(lab.pid, "garden", session_id=lab.sid)
        ids = tuple(h.id for h in old.hits)
        assert ids and len(code.entries(lab.pid)) == 1
        dotenv(lab, [(NAMES[0], WORDS[0])])
        if op == "entries":
            assert not code.entries(lab.pid)
        elif op == "pin":
            with pytest.raises(ValueError, match="Закрепл"):
                idx.search(lab.pid, "garden", session_id=lab.sid, pinned=ids)
        else:
            now = idx.search(lab.pid, "garden", session_id=lab.sid, _inspect_ids=ids)
            assert not getattr(now, op)
        assert counts(idx)[2] == 2


@pytest.mark.parametrize("when", ["code_refresh", "entries", "search", "search_refresh"])
def test_dotenv_change_during_operation_stops_old_snapshot(lab, monkeypatch, when):
    from llm_client import code_index, search_index

    with CodeIndex(lab.db, base_dir=lab.base) as code, SearchIndex(lab.db, base_dir=lab.base) as idx:
        example(lab, idx, 0)
        if when in {"entries", "search"}:
            idx.refresh(lab.pid, session_id=lab.sid)
        before = counts(idx)
        obj, name = {"code_refresh": (code_index, "parse_source"), "entries": (CodeIndex, "_inventory"),
                     "search": (search_index, "_rank"), "search_refresh": (SearchIndex, "_verified")}[when]
        original = getattr(obj, name)

        def changed(*args, **kw):
            result = original(*args, **kw)
            dotenv(lab, [(NAMES[0], WORDS[0])])
            return result
        monkeypatch.setattr(obj, name, staticmethod(changed) if isinstance(obj, type) else changed)
        with pytest.raises(ValueError, match="олитик"):
            if when == "code_refresh":
                code.refresh(lab.pid)
            elif when == "entries":
                code.entries(lab.pid)
            elif when == "search":
                idx.search(lab.pid, "garden", session_id=lab.sid)
            else:
                idx.refresh(lab.pid, session_id=lab.sid)
        if when != "search_refresh":
            assert counts(idx) == before
        else:
            # Вложенный индекс кода уже мог завершить собственную транзакцию.
            assert counts(idx)[1:] == before[1:]
        idx.refresh(lab.pid, session_id=lab.sid)
        assert counts(idx) == (0, 0, 2)


@pytest.mark.parametrize("cls", [CodeIndex, SearchIndex])
def test_yaml_parse_cached_but_trusted_dotenv_is_revisited(lab, cls, monkeypatch):
    parser = Mock(wraps=profiles._parse_profiles)
    monkeypatch.setattr(profiles, "_parse_profiles", parser)
    other = lab.root / ".env"
    other.write_text(f"{NAMES[0]}={WORDS[0]}\n", encoding="utf-8")
    monkeypatch.chdir(lab.root)
    with cls(lab.db, base_dir=lab.base) as index:
        assert index.api_key_env and NAMES[0] not in os.environ
        dotenv(lab, [(NAMES[0], WORDS[0])])
        assert index.api_key_env and os.getenv(NAMES[0]) == WORDS[0]
        assert parser.call_count == 1


@pytest.mark.parametrize("initial", ["absent", "system", "empty"])
def test_process_precedence_and_no_implicit_revocation(lab, monkeypatch, initial):
    n = NAMES[0]
    if initial != "absent":
        monkeypatch.setenv(n, WORDS[2] if initial == "system" else "")
    policy = profiles.IndexKeyPolicy(lab.base)
    assert n in policy.names()
    dotenv(lab, [(n, WORDS[0])])
    policy.names()
    expected = {"absent": WORDS[0], "system": WORDS[2], "empty": ""}[initial]
    assert os.getenv(n) == expected
    # Как в load_profile: даже загруженное ранее значение стало частью
    # окружения процесса. Ни перезапись, ни удаление файла его не отменяют.
    dotenv(lab, [(n, WORDS[1])])
    policy.names()
    assert os.getenv(n) == expected
    (lab.base / ".env").unlink()
    policy.names()
    assert os.getenv(n) == expected
    monkeypatch.delenv(n)
    dotenv(lab, [(n, WORDS[1])])
    policy.names()
    assert os.getenv(n) == WORDS[1]


def test_dotenv_disabled_then_enabled(lab, monkeypatch):
    policy = profiles.IndexKeyPolicy(lab.base)
    policy.names()
    dotenv(lab, [(NAMES[0], WORDS[0])])
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    policy.names()
    assert NAMES[0] not in os.environ
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED")
    policy.names()
    assert os.getenv(NAMES[0]) == WORDS[0]


@pytest.mark.parametrize("issue", ["encoding", "read_error"])
def test_read_error_no_partial_publication_and_recovery(lab, monkeypatch, issue):
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        example(lab, idx, 0)
        before = counts(idx)
        if issue == "encoding":
            (lab.base / ".env").write_bytes(b"\xff")
        with monkeypatch.context() as mp:
            if issue == "read_error":
                mp.setattr(profiles, "load_dotenv", Mock(side_effect=OSError("internal details")))
            with pytest.raises(ValueError, match="политик") as err:
                idx.refresh(lab.pid, session_id=lab.sid)
            assert "internal details" not in str(err.value)
        assert counts(idx) == before
        dotenv(lab, [(NAMES[0], WORDS[0])])
        idx.refresh(lab.pid, session_id=lab.sid)
        assert counts(idx) == (0, 0, 2)


def test_no_profile_names_no_dotenv_load(lab, monkeypatch):
    (lab.base / "config" / "models.yaml").write_text("profiles: {}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "load_dotenv", Mock(side_effect=AssertionError))
    policy = profiles.IndexKeyPolicy(lab.base)
    assert policy.names() == policy.names() == ()


def test_explicit_name_without_yaml_loads_new_dotenv(lab):
    (lab.base / "config" / "models.yaml").unlink()
    policy = profiles.IndexKeyPolicy(lab.base, NAMES[0])
    assert policy.names() == NAMES[0]
    dotenv(lab, [(NAMES[0], WORDS[0])])
    assert policy.names() == NAMES[0]
    assert os.getenv(NAMES[0]) == WORDS[0]


def test_late_value_blocks_dispatch(lab):
    from llm_client import TaskRequest
    from llm_client.file_policy import ContextChanged
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        example(lab, idx, 0)
        idx.refresh(lab.pid, session_id=lab.sid)
        uid = next(hit.id for hit in idx.search(lab.pid, "garden", session_id=lab.sid).hits
                   if hit.path is not None)
        rid = uuid4()

        def restrict(plan):
            assert any(d.chunk_id == uid and d.included for d in plan.search.decisions)
            dotenv(lab, [(NAMES[0], WORDS[0])])

        with pytest.raises(ContextChanged):
            lab.client.run(TaskRequest(task="garden", project_id=lab.pid, session_id=lab.sid,
                                       search=True, search_pin=[uid], request_id=rid), before_send=restrict)
        lab.factory.assert_not_called()
        with idx.factory() as db:
            row = db.get(m.LLMRequest, rid)
            assert row.status == "FAILED" and row.error_code == "context_changed"
