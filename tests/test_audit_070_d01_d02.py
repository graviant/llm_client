"""Независимые проверки D01–D02 на временной SQLite и открытых данных.
Регрессии D01–D02 (этапы 1 и 2). Только локальные образцы и временная БД.
"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
import sqlalchemy as sa
import tiktoken
from alembic import command
from alembic.config import Config

import rag_benchmark as rb
from llm_client import LLMClient, SearchIndex
from llm_client.code_index import CodeIndex
from llm_client.storage import models as m


@pytest.fixture(autouse=True)
def offline_only():
    with rb.offline():
        yield


def initialise(base):
    root, db = base / "project", base / "sample.sqlite3"
    root.mkdir()
    (base / "config").mkdir()
    (base / "prompts").mkdir()
    (base / "prompts" / "analyst.md").write_text("role", encoding="utf-8")
    spec = {"output_reserve": 256, "safety": 1.0, "prompt_budget": 4096}
    rb.set_budget(base, spec, 4096)
    cfg = Config(str(rb.ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(rb.ROOT / "migrations"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    return root, db, spec


@pytest.fixture
def small(tmp_path):
    root, db, spec = initialise(tmp_path)
    factory = Mock(side_effect=AssertionError("Живой провайдер не предусмотрен"))
    with LLMClient(tmp_path, database=db, provider_factory=factory, log=lambda _: None) as cli:
        pid = cli.register_project(root).id
        sid = cli.create_session(pid).id
        state = SimpleNamespace(base=tmp_path, root=root, db=db, spec=spec, client=cli,
                                pid=pid, sid=sid, factory=factory)
        yield state
        factory.assert_not_called()


def asks(s, text, *, dry=True, **kwargs):
    return s.client.ask(text, project_id=s.pid, session_id=s.sid, include_history=False,
                        dry_run=dry, **kwargs)


def counted(plan):
    enc = tiktoken.get_encoding("cl100k_base")
    return sum(len(enc.encode_ordinary(msg["content"])) for msg in plan.messages)


@pytest.fixture(scope="module")
def forwarding(tmp_path_factory):
    # Проверяется имя настройки, а не значения переменных. Все тексты открытые.
    base = tmp_path_factory.mktemp("d01_scope")
    root, db, _ = initialise(base)
    (root / "plain.py").write_text("def harmless():\n    return 17\n", encoding="utf-8")
    label = "LLMC_AUDIT_NONEXISTENT_POLICY_NAME"
    seen = {"code": [], "collect": [], "collect_read": [], "search": []}
    inside = []
    mode = ["refresh"]
    read, collect = CodeIndex._read, SearchIndex._collect

    def observed_read(*args, **kw):
        bucket = "search" if mode[0] == "search" else ("collect_read" if inside else "code")
        seen[bucket].append(kw.get("api_key_env") == label)
        return read(*args, **kw)

    def observed_collect(*args, **kw):
        if mode[0] == "refresh":
            seen["collect"].append(kw.get("api_key_env") == label)
        inside.append(None)
        try:
            return collect(*args, **kw)
        finally:
            inside.pop()

    with rb.offline(), LLMClient(base, database=db, provider_factory=rb.forbid_provider) as cli:
        project = cli.register_project(root).id
        session = cli.create_session(project).id
        with SearchIndex(db, base_dir=base, api_key_env=label) as index, \
                patch.object(CodeIndex, "_read", staticmethod(observed_read)), \
                patch.object(SearchIndex, "_collect", staticmethod(observed_collect)):
            index.refresh(project, session_id=session)
            mode[0] = "search"
            result = index.search(project, "harmless", session_id=session)
            assert result.hits
    return seen


@pytest.mark.parametrize("stage", ["code", "collect", "collect_read"])
def test_d01_refresh_passes_policy(forwarding, stage):
    flags = forwarding[stage]
    assert flags
    assert sum(flags) == len(flags), f"{stage}: имя политики получено {sum(flags)} из {len(flags)} раз"


def test_d01_query_passes_policy(forwarding):
    assert forwarding["search"] and all(forwarding["search"])


@pytest.fixture(scope="module")
def sized(tmp_path_factory):
    base = tmp_path_factory.mktemp("d02_budget")
    root, db, spec = initialise(base)
    factory = Mock(side_effect=AssertionError("Провайдер вызываться не должен"))
    with rb.offline(), LLMClient(base, database=db, provider_factory=factory, log=lambda _: None) as cli:
        pid = cli.register_project(root).id
        sid = cli.create_session(pid).id
        s = SimpleNamespace(base=base, root=root, db=db, spec=spec, client=cli, pid=pid, sid=sid)
        query = "pad" + " pad" * 1100
        # Сначала измеряем два реально собранных сообщения, не доверяем plan.estimated_tokens.
        base_count = counted(asks(s, query))
        assert base_count == 1102
        n = 20
        for _ in range(3):
            (root / "anchor.txt").write_bytes(("QuartzAnchor" + " alpha" * n + "\n").encode())
            with SearchIndex(db, base_dir=base) as idx:
                idx.refresh(pid, session_id=sid)
                pin = idx.search(pid, "QuartzAnchor", session_id=sid).hits[0]
            args = dict(search=True, search_limit=1, search_pin=[pin.id])
            plan = asks(s, query, **args)
            assert [d.chunk_id for d in plan.search.decisions if d.included] == [pin.id]
            total = counted(plan)
            if total == 1288:
                break
            # Только размер безвредного текста подбирается для тех же чисел, что в документе.
            n += 1288-total
            assert 0 < n < 400
        assert total == 1288
        yield s, query, args, base_count, total
        factory.assert_not_called()


def deficit(error):
    import re
    match = re.search(r"Превышение ≈([\d,]+) токенов", str(error))
    assert match, str(error)
    return int(match.group(1).replace(",", ""))


def probe_budget(sized, budget, *, pinned, dry):
    s, query, args, base_count, total = sized
    rb.set_budget(s.base, s.spec, budget)
    uid = uuid4()
    with pytest.raises(ValueError) as err:
        asks(s, query, dry=dry, request_id=uid, **(args if pinned else {"search": True}))
    with SearchIndex(s.db, base_dir=s.base) as idx, idx.factory() as db:
        assert db.get(m.LLMRequest, uid) is None
    return deficit(err.value)


@pytest.mark.parametrize("dry", [True, False], ids=["preview", "run"])
def test_d02_report_all_mandatory(sized, dry):
    s, query, args, base_count, total = sized
    budget = base_count-1
    assert probe_budget(sized, budget, pinned=True, dry=dry) == total-budget


def test_d02_without_pin(sized):
    assert probe_budget(sized, 1101, pinned=False, dry=False) == 1


def test_d02_when_base_already_fits(sized):
    assert probe_budget(sized, 1102, pinned=True, dry=False) == 186


def test_d02_exact_pin_budget(sized):
    s, query, args, _, total = sized
    rb.set_budget(s.base, s.spec, total)
    plan = asks(s, query, **args)
    assert counted(plan) == total and plan.remaining_tokens == 0


def test_d01_no_metadata_write_under_scoped_denial(small, monkeypatch):
    """Проверка контракта до записи: в образце нет ключей или других закрытых данных."""
    from llm_client import code_index, search_index
    from llm_client.file_policy import FilePolicy, FileBlocked
    from sqlalchemy.orm import Session

    name = "LLMC_AUDIT_NONEXISTENT_POLICY_NAME"
    (small.root / "plain.py").write_text("def harmless():\n    return 17\n", encoding="utf-8")

    class DenyCode(FilePolicy):
        def __init__(self, api_key_env=None):
            # Никаких значений из окружения: тестовая политика запрещает класс данных,
            # а не конкретную строку, распознать или извлечь секрет здесь невозможно.
            super().__init__(None)
            self.deny_code = api_key_env == name

        def check_text(self, text, source):
            if self.deny_code and source == "исходный файл":
                raise FileBlocked("Тестовая политика не разрешает исходники.")
            return super().check_text(text, source)

    with pytest.raises(FileBlocked):
        DenyCode(name).check_text("публичный пример", "исходный файл")
    monkeypatch.setattr(code_index, "FilePolicy", DenyCode)
    monkeypatch.setattr(search_index, "FilePolicy", DenyCode)

    class BeforeTestWrite(Exception):
        pass

    def stop_before_sql(session, *_):
        # Типы, а не значения: запретить запись символов и проверить контракт.
        if any(isinstance(row, m.CodeSymbol) for row in session.new):
            raise BeforeTestWrite

    sa.event.listen(Session, "before_flush", stop_before_sql)
    attempted = False
    try:
        with SearchIndex(small.db, base_dir=small.base, api_key_env=name) as idx:
            try:
                idx.refresh(small.pid, session_id=small.sid)
            except BeforeTestWrite:
                attempted = True
    finally:
        sa.event.remove(Session, "before_flush", stop_before_sql)
    assert not attempted, "При запрете класса исходников индекс попытался записать метаданные"



def test_d01_all_configured_names_cli_and_refresh(small, monkeypatch):
    """Индекс не зависит от того, какой из профилей выбран для генерации."""
    from llm_client import cli, code_index, search_index
    from llm_client.settings import profiles
    from typer.testing import CliRunner

    # Это открытые строки тестового корпуса, не ключи доступа.
    first, second = "orchid_marker_for_profile_one", "orchid_marker_for_profile_two"
    names = ("LLMC_TEST_POLICY_ONE", "LLMC_TEST_POLICY_TWO")
    monkeypatch.setenv(names[0], first)
    monkeypatch.setenv(names[1], second)
    (small.base / "config" / "models.yaml").write_text(
        "profiles:\n  a: {api_key_env: LLMC_TEST_POLICY_ONE}\n"
        "  b: {api_key_env: LLMC_TEST_POLICY_TWO}\n  local: {api_key_env: null}\n",
        encoding="utf-8")
    loader = Mock()
    monkeypatch.setattr(profiles, "load_dotenv", loader)
    real = profiles.IndexKeyPolicy
    monkeypatch.setattr(code_index, "IndexKeyPolicy", lambda _, value: real(small.base, value))
    monkeypatch.setattr(search_index, "IndexKeyPolicy", lambda _, value: real(small.base, value))
    # Не выбираем профиль для локальных команд.
    (small.root / "a.py").write_text(f"def {first}(): return 1\n", encoding="utf-8")
    (small.root / "b.py").write_text(f"def {second}(): return 2\n", encoding="utf-8")
    (small.root / "good.py").write_text("def orchard(): return 3\n", encoding="utf-8")
    runner = CliRunner()
    args = ["--project-id", str(small.pid), "--database", str(small.db)]
    for cmd in ("index", "search-index"):
        result = runner.invoke(cli.app, [cmd, *args])
        assert result.exit_code == 0
    listing = runner.invoke(cli.app, ["index-files", *args])
    found = runner.invoke(cli.app, ["search", "orchard", *args, "--show-text"])
    assert listing.exit_code == found.exit_code == 0
    assert "good.py" in listing.output and "good.py" in found.output
    assert not any(v in listing.output or v in found.output for v in (first, second))
    with CodeIndex(small.db, base_dir=small.base) as idx, idx.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.CodeSymbol)) == 1
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 1
    assert loader.call_count > 0
    assert all(call.args[0] == small.base / ".env" and call.kwargs == {"override": False}
               for call in loader.call_args_list)


@pytest.mark.parametrize("force", [False, True])
def test_d01_prior_index_after_policy_change(small, monkeypatch, force):
    """До переиндексации скрываются старые сведения, а при обновлении удаляется производный индекс."""
    name, sample = "LLMC_AUDIT_CHANGING_POLICY", "sample_not_a_credential"
    monkeypatch.delenv(name, raising=False)
    (small.root / "old.py").write_text(f"def anchor(): return '{sample}'\n", encoding="utf-8")
    (small.root / "safe.py").write_text("def anchor(): return 1\n", encoding="utf-8")
    with SearchIndex(small.db, base_dir=small.base, api_key_env=name) as idx:
        idx.refresh(small.pid, session_id=small.sid)
        old = idx.search(small.pid, "anchor", session_id=small.sid)
        assert len(old.hits) == 2
        monkeypatch.setenv(name, sample)
        with CodeIndex(small.db, base_dir=small.base, api_key_env=name) as code:
            assert [entry.path for entry in code.entries(small.pid)] == ["safe.py"]
        assert [hit.path for hit in idx.search(small.pid, "anchor", session_id=small.sid).hits] == ["safe.py"]
        idx.refresh(small.pid, session_id=small.sid, force=force)
        with idx.factory() as db:
            assert db.scalars(sa.select(m.ProjectFile.relative_path)).all() == ["safe.py"]
            assert db.scalar(sa.select(sa.func.count()).select_from(m.CodeSymbol)) == 1
            assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 1


def test_d01_policy_rechecked_for_history_pair(small, monkeypatch):
    """Запрещённая пара не индексируется; исходные сообщения пользователя остаются."""
    from datetime import datetime, timezone
    name, sample = "LLMC_AUDIT_HISTORY_POLICY", "synthetic history phrase"
    monkeypatch.setenv(name, sample)
    with SearchIndex(small.db, base_dir=small.base, api_key_env=name) as idx:
        with idx.factory.begin() as db:
            for n, (role, text) in enumerate((("user", "question"), ("assistant", sample)), 1):
                db.add(m.Message(id=uuid4(), session_id=small.sid, role=role, content=text,
                                 sequence_number=n, created_at=datetime.now(timezone.utc)))
        idx.refresh(small.pid, session_id=small.sid)
        assert idx.search(small.pid, "question", session_id=small.sid).hits == ()
        with idx.factory() as db:
            assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0
            assert db.scalar(sa.select(sa.func.count()).select_from(m.Message)) == 2


def test_d01_ast_metadata_checked_before_write_and_while_reading(small, monkeypatch):
    from llm_client import code_index
    name = "LLMC_AUDIT_AST_POLICY"
    sample = "public fixture label"
    monkeypatch.delenv(name, raising=False)
    (small.root / "safe.py").write_text("def plain(): return 1\n", encoding="utf-8")
    parse = code_index.parse_source

    def transformed(source, rel):
        item = parse(source, rel)
        return replace(item, symbols=(replace(item.symbols[0], signature=sample),))

    monkeypatch.setattr(code_index, "parse_source", transformed)
    with SearchIndex(small.db, base_dir=small.base, api_key_env=name) as idx:
        idx.refresh(small.pid)
        assert idx.search(small.pid, "plain").hits
        monkeypatch.setenv(name, sample)
        # Защита старого индекса даже если текст файла сам по себе разрешён.
        assert idx.search(small.pid, "plain").hits == ()
        with CodeIndex(small.db, base_dir=small.base, api_key_env=name) as code:
            assert code.entries(small.pid) == ()
        idx.refresh(small.pid, force=True)
        with idx.factory() as db:
            assert db.scalar(sa.select(sa.func.count()).select_from(m.CodeSymbol)) == 0
            assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("manual", [False, True])
def test_d02_overflow_with_pins_excludes_optional_candidates(small, merge, manual):
    import json
    query = "anchor" + " pad" * 250
    common = small.root / "pin.py"
    common.write_text("def anchor(): return 2\n", encoding="utf-8")
    (small.root / "optional.py").write_text("def anchor(): return 3\n", encoding="utf-8")
    cfg = small.base / "config" / "models.yaml"

    def set_amount(budget):
        rb.set_budget(small.base, small.spec, budget)
        data = json.loads(cfg.read_text(encoding="utf-8"))
        data["profiles"]["bench"]["capabilities"] = {"merge_user_messages": merge}
        cfg.write_text(json.dumps(data), encoding="utf-8")

    set_amount(4096)
    with SearchIndex(small.db, base_dir=small.base) as idx:
        idx.refresh(small.pid, session_id=small.sid)
        hits = idx.search(small.pid, "anchor", session_id=small.sid).hits
    pin = next(h for h in hits if h.path == "pin.py")
    extra = next(h for h in hits if h.path == "optional.py")
    files = [common] if manual else []
    core = counted(asks(small, query, files=files))
    kwargs = dict(search=True, search_pin=[pin.id], files=files)
    mandatory = counted(asks(small, query, search_exclude=[extra.id], **kwargs))
    full = asks(small, query, **kwargs)
    assert any(d.chunk_id == extra.id and d.included for d in full.search.decisions)
    assert counted(full) > mandatory
    assert mandatory >= core
    set_amount(core-1)
    uid = uuid4()
    with pytest.raises(ValueError) as err:
        asks(small, query, dry=False, request_id=uid, **kwargs)
    assert deficit(err.value) == mandatory-(core-1)
    with SearchIndex(small.db, base_dir=small.base) as idx, idx.factory() as db:
        assert db.get(m.LLMRequest, uid) is None


def test_d02_unavailable_pin_rejected_before_provider(small):
    rb.set_budget(small.base, small.spec, 32)
    uid = uuid4()
    with pytest.raises(ValueError, match="Закрепл"):
        asks(small, "pad " * 100, dry=False, search=True, search_pin=[uuid4()], request_id=uid)
    with SearchIndex(small.db, base_dir=small.base) as idx, idx.factory() as db:
        assert db.get(m.LLMRequest, uid) is None
