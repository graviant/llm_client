from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from llm_client import LLMClient
from llm_client.code_index import CodeIndex
from llm_client.storage import models as m


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "test.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    root = tmp_path / "project"
    root.mkdir()
    with LLMClient(database=db) as client:
        project = client.register_project(root)
    with CodeIndex(db) as index:
        yield index, project.id, root


def test_ast_versions_and_full_equivalence(env):
    index, pid, root = env
    (root / "helper.py").write_text("def helper(x):\n    return x\n", encoding="utf-8")
    (root / "main.py").write_text("from helper import helper\nclass C:\n    @staticmethod\n    def run(x: int):\n        return helper(x)\n", encoding="utf-8")
    (root / "readme.md").write_text("# Header\nText", encoding="utf-8")
    first = index.refresh(pid)
    assert first.parsed == 3
    rows = index.entries(pid)
    assert {r.path for r in rows} == {"helper.py", "main.py", "readme.md"}
    main = next(r for r in rows if r.path == "main.py")
    sym = next(s for s in main.symbols if s.name == "C.run")
    assert (sym.start_line, sym.end_line) == (3, 5)
    assert "x: int" in sym.signature and sym.decorators == ("staticmethod",)
    assert any(d.target == "helper.helper" and not d.uncertain for d in main.dependencies)
    assert index.refresh(pid).parsed == 0
    (root / "helper.py").rename(root / "renamed.py")
    (root / "main.py").write_text("def changed(): pass", encoding="utf-8")
    (root / "readme.md").unlink()
    assert index.refresh(pid).parsed == 2
    changed = index.entries(pid)
    index.refresh(pid, force=True)
    assert index.entries(pid) == changed


def test_access_and_bad_syntax(env):
    index, pid, root = env
    (root / "good.py").write_text("def good(): pass", encoding="utf-8")
    (root / "bad.py").write_text("def broken(:", encoding="utf-8")
    (root / "secret.py").write_text("api_key = synthetic_secret_123456", encoding="utf-8")
    index.refresh(pid)
    assert {r.path for r in index.entries(pid)} == {"bad.py", "good.py"}
    assert next(r for r in index.entries(pid) if r.path == "bad.py").status == "syntax_error"
    (root / ".llmignore").write_text("good.py", encoding="utf-8")
    assert {r.path for r in index.entries(pid)} == {"bad.py"}
    index.refresh(pid)
    with index.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.ProjectFile)) == 1
    with pytest.raises(ValueError):
        index.entries(uuid4())


def test_versions_parser_change_and_cli(env, monkeypatch):
    from typer.testing import CliRunner
    from llm_client import cli
    from llm_client import code_index
    index, pid, root = env
    source = root / "example.py"
    source.write_text("def example(): pass", encoding="utf-8")
    index.refresh(pid)
    source.write_text("def example(x): return x", encoding="utf-8")
    assert not index.entries(pid)
    index.refresh(pid)
    with index.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.FileVersion)) == 2
    monkeypatch.setattr(code_index, "PARSER_VERSION", "test-bump")
    assert not index.entries(pid)
    assert index.refresh(pid).parsed == 1
    assert index.refresh(pid).unchanged == 1
    db = str(index.engine.url.database)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["index", "--project-id", str(pid), "--database", db])
    assert result.exit_code == 0 and "unchanged=1" in result.output
    listing = runner.invoke(cli.app, ["index-files", "--project-id", str(pid), "--database", db])
    assert listing.exit_code == 0 and "example.py" in listing.output
    assert "return x" not in listing.output


def test_cross_project_and_link_exclusion(env, tmp_path):
    index, pid, root = env
    other = tmp_path / "other"
    other.mkdir()
    with LLMClient(database=index.engine.url.database) as client:
        second = client.register_project(other)
    (other / "other.py").write_text("def another(): pass", encoding="utf-8")
    (root / "inside.py").write_text("def inside(): pass", encoding="utf-8")
    try:
        (root / "link.py").symlink_to(other / "other.py")
    except OSError:
        pass
    index.refresh(pid)
    index.refresh(second.id)
    assert [r.path for r in index.entries(pid)] == ["inside.py"]
    assert [r.path for r in index.entries(second.id)] == ["other.py"]
    # Искажённый путь в БД не должен даже передаваться на чтение.
    with index.factory.begin() as db:
        db.execute(sa.update(m.ProjectFile).where(m.ProjectFile.project_id == pid).values(relative_path="../other/other.py"))
    assert not index.entries(pid)


def test_scan_read_race_and_transaction_rollback(env, monkeypatch):
    from llm_client import code_index
    index, pid, root = env
    one, two = root / "one.py", root / "two.py"
    one.write_text("def one(): pass", encoding="utf-8")
    two.write_text("def two(): pass", encoding="utf-8")
    index.refresh(pid)
    original = code_index.read_source
    calls = []
    def race(path, **kw):
        value = original(path, **kw)
        if path == one and not calls:
            calls.append(1)
            one.write_text("def changed(): pass", encoding="utf-8")
        return value
    monkeypatch.setattr(code_index, "read_source", race)
    index.refresh(pid)
    assert [r.path for r in index.entries(pid)] == ["two.py"]
    monkeypatch.setattr(code_index, "read_source", original)
    index.refresh(pid)
    assert next(r for r in index.entries(pid) if r.path == "one.py").symbols[0].name == "changed"
    two.write_text("def changed_two(): pass", encoding="utf-8")
    one.write_text("def again(): pass", encoding="utf-8")
    previous = code_index.parse_source
    def fail(source, rel):
        if rel == "two.py":
            raise RuntimeError("simulated transaction error")
        return previous(source, rel)
    monkeypatch.setattr(code_index, "parse_source", fail)
    with pytest.raises(RuntimeError):
        index.refresh(pid)
    with index.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.FileVersion)) == 3
    assert not index.entries(pid)
    monkeypatch.setattr(code_index, "parse_source", previous)
    assert index.refresh(pid).parsed == 2
    assert index.refresh(pid).parsed == 0


def test_read_error_and_privacy_purge(env, monkeypatch):
    from llm_client import code_index
    index, pid, root = env
    file = root / "blocked.py"
    file.write_text("def blocked(): pass", encoding="utf-8")
    index.refresh(pid)
    original = code_index.read_source
    def deny(path, **kwargs):
        if path == file:
            raise PermissionError
        return original(path, **kwargs)
    monkeypatch.setattr(code_index, "read_source", deny)
    assert not index.entries(pid)
    assert index.refresh(pid).removed == 1
    with index.engine.connect() as conn:
        for table in (m.ProjectFile, m.FileVersion, m.CodeSymbol, m.Dependency):
            assert conn.scalar(sa.select(sa.func.count()).select_from(table)) == 0

def test_rule_changes_after_scan_and_during_read(env, monkeypatch):
    from llm_client import code_index
    index, pid, root = env
    one, two = root / "a.py", root / "b.py"
    one.write_text("def one(): pass", encoding="utf-8")
    two.write_text("def two(): pass", encoding="utf-8")
    original_scan = code_index.scan_project
    rules = root / ".llmignore"
    def revoke_after_scan(*args, **kwargs):
        paths = original_scan(*args, **kwargs)
        rules.write_text("a.py", encoding="utf-8")
        return paths
    monkeypatch.setattr(code_index, "scan_project", revoke_after_scan)
    index.refresh(pid)
    assert [r.path for r in index.entries(pid)] == ["b.py"]
    with index.engine.connect() as conn:
        assert conn.scalars(sa.select(m.ProjectFile.relative_path)).all() == ["b.py"]
    monkeypatch.setattr(code_index, "scan_project", original_scan)
    rules.unlink()
    index.refresh(pid)
    original_read = code_index.read_source
    def revoke_during_read(path, **kwargs):
        result = original_read(path, **kwargs)
        if path == two:
            rules.write_text("a.py\nb.py", encoding="utf-8")
        return result
    monkeypatch.setattr(code_index, "read_source", revoke_during_read)
    # Правило изменено после чтения a.py; результат уже не содержит оба файла.
    assert not index.entries(pid)
    index.refresh(pid)
    with index.engine.connect() as conn:
        for table in (m.ProjectFile, m.FileVersion, m.CodeSymbol, m.Dependency):
            assert conn.scalar(sa.select(sa.func.count()).select_from(table)) == 0


def test_revoke_first_file_while_parsing_second(env, monkeypatch):
    from llm_client import code_index
    index, pid, root = env
    for name in ("a.py", "b.py"):
        (root / name).write_text("def symbol(): pass", encoding="utf-8")
    original = code_index.parse_source
    def parse(source, rel):
        result = original(source, rel)
        if rel == "b.py":
            (root / ".llmignore").write_text("a.py", encoding="utf-8")
        return result
    monkeypatch.setattr(code_index, "parse_source", parse)
    index.refresh(pid)
    assert [r.path for r in index.entries(pid)] == ["b.py"]
    with index.engine.connect() as conn:
        assert conn.scalars(sa.select(m.ProjectFile.relative_path)).all() == ["b.py"]


def test_non_python_formats_keep_text_ranges(env):
    index, pid, root = env
    for name in ("schema.sql", "module.bas", "module.vba", "notes.md"):
        (root / name).write_text("first\nsecond", encoding="utf-8")
    index.refresh(pid)
    entries = index.entries(pid)
    assert len(entries) == 4
    assert all(e.status == "text" and e.ranges == ((1, 2, 1),) and not e.symbols for e in entries)


@pytest.mark.parametrize("source,expected", [
    ("from a import f\ndef first():\n    from b import f\n    f()\ndef second():\n    f()\n",
     {"first": "b.py", "second": "a.py"}),
    ("def first():\n    from a import f\n    f()\ndef second():\n    from b import f\n    f()\ndef third():\n    f()\n",
     {"first": "a.py", "second": "b.py", "third": None}),
    ("def outer():\n    from a import f\n    def inner():\n        from b import f\n        f()\n    f()\n    def closure():\n        f()\n",
     {"outer.inner": "b.py", "outer": "a.py", "outer.closure": "a.py"}),
    ("from a import f\nclass C:\n    from b import f\n    f()\n    def first(self):\n        from c import f\n        f()\n    def second(self):\n        f()\n",
     {"C": "b.py", "C.first": "c.py", "C.second": "a.py"}),
], ids=["FIX07", "FIX08", "FIX09", "FIX10"])
def test_import_scopes(env, source, expected):
    index, pid, root = env
    for module in ("a", "b", "c"):
        (root / f"{module}.py").write_text("def f(): pass\n", encoding="utf-8")
    (root / "main.py").write_text(source, encoding="utf-8")
    index.refresh(pid)
    row = next(r for r in index.entries(pid) if r.path == "main.py")
    assert {d.source: d.target_path for d in row.dependencies if d.kind == "call"} == expected


def test_scope_parser_upgrade_and_incremental_equivalence(env, monkeypatch):
    from llm_client import code_index
    index, pid, root = env
    current_version = code_index.PARSER_VERSION
    assert current_version.startswith("ast-2.")  # FIX11: invalidate old persisted dependency metadata.
    old_version = current_version.replace("ast-2.", "ast-1.", 1)
    monkeypatch.setattr(code_index, "PARSER_VERSION", old_version)
    (root / "a.py").write_text("def f(): pass\n", encoding="utf-8")
    (root / "b.py").write_text("def f(): pass\n", encoding="utf-8")
    source = root / "main.py"
    source.write_text("from a import f\ndef use(): f()\n", encoding="utf-8")
    assert index.refresh(pid).parsed == 3
    monkeypatch.setattr(code_index, "PARSER_VERSION", current_version)
    assert not index.entries(pid)
    assert index.refresh(pid).parsed == 3
    assert index.refresh(pid).unchanged == 3
    # FIX12: changed lexical bindings and renamed/deleted dependency targets.
    source.write_text("from a import f\ndef local():\n    from b import f\n    f()\ndef use(): f()\n", encoding="utf-8")
    (root / "a.py").rename(root / "renamed.py")
    index.refresh(pid)
    incremental = index.entries(pid)
    row = next(r for r in incremental if r.path == "main.py")
    assert {d.source: d.target_path for d in row.dependencies if d.kind == "call"} == {"local": "b.py", "use": None}
    index.refresh(pid, force=True)
    assert index.entries(pid) == incremental


@pytest.mark.parametrize("source,expected", [
    ("from a import f\ndef shadow(f):\n    f()\ndef later():\n    f()\n    f = 1\n", {"shadow": None, "later": None}),
    ("from a import f\ndef explicit():\n    global f\n    f()\n", {"explicit": "a.py"}),
    ("def outer():\n    from a import f\n    def explicit():\n        nonlocal f\n        f()\n", {"outer.explicit": "a.py"}),
    ("from a import f\ndef change():\n    global f\n    from b import f\ndef use(): f()\n", {"use": None}),
    ("def outer():\n    from a import f\n    def change():\n        nonlocal f\n        f = 1\n    f()\n", {"outer": None}),
    ("from a import f\nif condition:\n    from b import f\nf()\n", {"": None}),
], ids=["local-shadow", "global-read", "nonlocal-read", "global-write", "nonlocal-write", "ambiguous"])
def test_ambiguous_binding_not_resolved(env, source, expected):
    index, pid, root = env
    for module in ("a", "b"):
        (root / f"{module}.py").write_text("def f(): pass\n", encoding="utf-8")
    (root / "main.py").write_text(source, encoding="utf-8")
    index.refresh(pid)
    row = next(r for r in index.entries(pid) if r.path == "main.py")
    assert {d.source: d.target_path for d in row.dependencies if d.kind == "call"} == expected


def test_lambda_comprehension_and_class_header_scopes(env):
    index, pid, root = env
    for module in ("a", "b"):
        (root / f"{module}.py").write_text("def f(): pass\n", encoding="utf-8")
    (root / "main.py").write_text("from a import f\n"
        "lambda f: f()\n"
        "[f() for f in f()]\n"
        "f()\n"
        "class C:\n"
        "    from b import f\n"
        "    def method(self, default=f()):\n"
        "        f()\n"
        "    [f() for x in f()]\n", encoding="utf-8")
    index.refresh(pid)
    row = next(r for r in index.entries(pid) if r.path == "main.py")
    calls = [(d.line, d.target_path) for d in row.dependencies if d.kind == "call"]
    assert sorted(calls, key=lambda x: (x[0], x[1] or "")) == [
        (2, None), (3, None), (3, "a.py"), (4, "a.py"), (7, "b.py"),
        (8, "a.py"), (9, "a.py"), (9, "b.py")]


@pytest.mark.parametrize("source,expected", [
    ("def use(): f(); from b import f\n", {"use": None}),
    ("f(); from b import f\n", {"": None}),
    ("from a import f\nclass C:\n    if flag:\n        from b import f\n    f()\n    def method(self): f()\n", {"C": None, "C.method": "a.py"}),
], ids=["same-line-local-before-import", "same-line-global-before-import", "class-conditional-import"])
def test_binding_order_and_conditional_scope(env, source, expected):
    index, pid, root = env
    for module in ("a", "b"):
        (root / f"{module}.py").write_text("def f(): pass\n", encoding="utf-8")
    (root / "main.py").write_text(source, encoding="utf-8")
    index.refresh(pid)
    row = next(r for r in index.entries(pid) if r.path == "main.py")
    assert {d.source: d.target_path for d in row.dependencies if d.kind == "call"} == expected
