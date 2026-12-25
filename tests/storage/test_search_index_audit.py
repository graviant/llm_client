"""Регрессии независимого аудита A01–A08 первого этапа 0.7.0 (без сети)."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import re
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from typer.testing import CliRunner
from llm_client import LLMClient, SearchIndex, cli
from llm_client import search_index as search_module
from llm_client.storage import models as m


@pytest.fixture
def case(tmp_path):
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    path = tmp_path / "synthetic.sqlite3"
    cfg.attributes["database_path"] = path
    command.upgrade(cfg, "head")
    root = tmp_path / "project"
    root.mkdir()
    with LLMClient(tmp_path, database=path) as client:
        project = client.register_project(root)
    with SearchIndex(path, base_dir=tmp_path) as index:
        yield SimpleNamespace(index=index, root=root, base=tmp_path, pid=project.id, db=path, cfg=cfg)


def need_fts(result):
    if not result.fts_available:
        pytest.skip("Для этого сценария нужен настоящий FTS5")
    return result


def put(case, name, text):
    path = case.root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def imported(case, reason=None, *, model="offline-demo-model", omit=False):
    date = "2026-01-02T03:04:05Z"
    path = case.base / "example.json"
    answer = {"role": "assistant", "content": "Historymarker answer", "time": date}
    if not omit:
        answer.update(model=model, finish_reason=reason)
    path.write_text(json.dumps({
        "version": 2, "created": date, "files": [], "messages": [
            {"role": "user", "content": "Question about the guide", "time": date},
            answer,
        ]}), encoding="utf-8")
    with LLMClient(case.base, database=case.db) as client:
        sid = client.import_session(path, project_id=case.pid).session.id
    case.index.refresh(case.pid, session_id=sid)
    with case.index.factory() as db:
        meta = db.get(m.ChatSession, sid).import_metadata["messages"]["2"]
        assert meta == {k: v for k, v in answer.items() if k in {"model", "finish_reason"} and v is not None}
    return sid


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
def test_a01_incomplete_imported_answer_is_not_searchable(case, reason):
    sid = imported(case, reason)
    result = case.index.search(case.pid, "Historymarker", session_id=sid)
    need_fts(result)
    assert result.hits == ()
    assert case.index.search(case.pid, "Question", session_id=sid).hits == ()
    with case.index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0


def test_a01b_completed_import_keeps_known_model_and_finish(case):
    sid = imported(case, "stop")
    result = case.index.search(case.pid, "Historymarker", session_id=sid)
    need_fts(result)
    assert [(h.model, h.finish_reason) for h in result.hits] == [("offline-demo-model", "stop")]


def test_a02_no_stale_reverse_relation_after_ordinary_edit(case, monkeypatch):
    put(case, "lib.py", "def target(): return 1\n")
    caller = put(case, "caller.py", "from lib import target\ndef old_lookup(): return target()\n")
    case.index.refresh(case.pid)
    baseline = case.index.search(case.pid, "old_lookup")
    assert any(h.path == "lib.py" and any("Связанный источник" in r for r in h.reasons) for h in baseline.hits)
    original = search_module._rank
    def normal_edit(*args):
        ranked = original(*args)
        caller.write_text("def new_name(): return 0\n", encoding="utf-8")
        return ranked
    with monkeypatch.context() as patch:
        patch.setattr(search_module, "_rank", normal_edit)
        raced = case.index.search(case.pid, "old_lookup")
    immediately_repeated = case.index.search(case.pid, "old_lookup")
    assert immediately_repeated.hits == ()
    assert [h.path for h in raced.hits] == [h.path for h in immediately_repeated.hits]


def test_a03_deleted_file_report_matches_number_removed(case):
    p = put(case, "alpha.md", "# Topic\nbody\n")
    assert case.index.refresh(case.pid).added == 1
    args = ["search-index", "--project-id", str(case.pid), "--database", str(case.db)]
    p.unlink()
    out = CliRunner().invoke(cli.app, args)
    assert out.exit_code == 0
    with case.index.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0
    assert "удалено 1" in out.output, out.output


def test_a04_exact_fts_text_with_unicode_casefold(case):
    put(case, "manual.md", "# Guide\nDie Straße endet hier.\n")
    case.index.refresh(case.pid)
    result = case.index.search(case.pid, "Straße")
    need_fts(result)
    assert [h.path for h in result.hits] == ["manual.md"]


def test_a05_atx_preserves_non_closing_hash(case):
    put(case, "guide.md", "# C#\nframeworkreference\n")
    case.index.refresh(case.pid)
    hits = need_fts(case.index.search(case.pid, "frameworkreference")).hits
    assert [h.heading for h in hits] == ["C#"]


def test_a06_multiline_import_result_contains_imported_name(case):
    put(case, "lib.py", "def needle(): return 1\n")
    put(case, "client.py", "from lib import (\n    needle,\n)\n\ndef use(): return 0\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "lib.needle").hits
    import_hits = [h for h in hits if h.path == "client.py" and "Статическая связь" in h.reasons]
    assert len(import_hits) == 1
    assert "needle" in import_hits[0].text and import_hits[0].end_line >= 3, (
        import_hits[0].text, import_hits[0].start_line, import_hits[0].end_line)


def test_a07_only_chunk_at_definition_gets_definition_reason(case):
    put(case, "core.py", "def helper(): return '" + "x" * 9200 + "'\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "core.helper").hits
    definitions = [h.start_column for h in hits if "Определение символа" in h.reasons]
    assert definitions == [1]
    assert len(hits) == 3 and all("Область символа" in h.reasons for h in hits[1:])
    first = case.index.search(case.pid, "core.helper", limit=1).hits[0]
    assert first.start_column == 1 and first.text.startswith("def helper(")


def test_a08_readme_states_current_schema_revision(case):
    text = (Path(__file__).resolve().parents[2] / "readme.md").read_text("utf-8")
    match = re.search(r"Актуальная ревизия Alembic\s*—\s*`(\d+)`", text)
    assert match, "Проверьте формулировку текущей ревизии в README вручную"
    revision = match.group(1)
    assert revision == ScriptDirectory.from_config(case.cfg).get_current_head()


def test_control_fts_current_unicode_and_markdown_heading(case):
    put(case, "manual.md", "# Язык ###\nстрока Straße здесь\n")
    case.index.refresh(case.pid)
    hits = need_fts(case.index.search(case.pid, "строка")).hits
    assert [(h.path, h.heading, h.start_line) for h in hits] == [("manual.md", "Язык", 1)]


def test_control_unchanged_refresh_counts(case):
    put(case, "current.py", "def current(): return 42\n")
    first = case.index.refresh(case.pid)
    second = case.index.refresh(case.pid)
    assert (first.added, first.removed) == (1, 0)
    assert (second.added, second.unchanged, second.removed) == (0, 1, 0)


def test_control_short_definition_and_single_line_import(case):
    put(case, "lib.py", "def needle(): return 1\n")
    put(case, "client.py", "from lib import needle\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "lib.needle").hits
    assert hits[0].path == "lib.py" and hits[0].text.startswith("def needle(")
    assert any(h.path == "client.py" and "Статическая связь" in h.reasons and "needle" in h.text for h in hits)


def test_control_downgrade_and_restore_current_head(case):
    command.downgrade(case.cfg, "0004")
    with pytest.raises(ValueError, match="0005"):
        SearchIndex(case.db).close()
    command.upgrade(case.cfg, "head")
    command.check(case.cfg)
    with case.index.engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []


@pytest.mark.parametrize(("model", "reason", "omit", "expected"), [
    (None, None, True, (None, None)),
    (None, None, False, (None, None)),
    ("model-only", None, False, ("model-only", None)),
    (None, "stop", False, (None, "stop")),
    ("", " ", False, (None, None)),
])
def test_a01_unknown_import_provenance_is_not_invented(case, model, reason, omit, expected):
    sid = imported(case, reason, model=model, omit=omit)
    result = need_fts(case.index.search(case.pid, "Historymarker", session_id=sid))
    assert [(h.model, h.finish_reason) for h in result.hits] == [expected]
    assert all(h.historical for h in result.hits)


def test_a01_updated_import_status_excludes_whole_pair(case):
    sid = imported(case, "stop")
    assert need_fts(case.index.search(case.pid, "Historymarker", session_id=sid)).hits
    with case.index.factory.begin() as db:
        session = db.get(m.ChatSession, sid)
        metadata = json.loads(json.dumps(session.import_metadata))
        metadata["messages"]["2"]["finish_reason"] = "length"
        # Независимая копия позволяет ORM зафиксировать изменение JSON.
        session.import_metadata = metadata
    assert case.index.search(case.pid, "Question", session_id=sid).hits == ()
    assert case.index.search(case.pid, "Historymarker", session_id=sid).hits == ()
    assert case.index.refresh(case.pid, session_id=sid).removed == 2


@pytest.mark.parametrize("fallback", [False, True])
def test_a02_revoke_relation_source_during_rank(case, monkeypatch, fallback):
    put(case, "lib.py", "def target(): return 1\n")
    put(case, "caller.py", "from lib import target\ndef old_lookup(): return target()\n")
    put(case, "independent.py", "def old_lookup(): return 2\n")
    if fallback:
        monkeypatch.setattr(search_module, "_fts", lambda chunks, terms: (False, {}))
    case.index.refresh(case.pid)
    baseline = case.index.search(case.pid, "old_lookup")
    assert any(h.path == "lib.py" and any("Связанный источник" in r for r in h.reasons) for h in baseline.hits)
    original = search_module._rank

    def revoke(chunks, query, scores):
        result = original(chunks, query, scores)
        put(case, ".llmignore", "caller.py\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(search_module, "_rank", revoke)
        actual = case.index.search(case.pid, "old_lookup")
    assert [h.path for h in actual.hits] == ["independent.py"]
    assert actual == case.index.search(case.pid, "old_lookup")
    if fallback:
        assert not actual.fts_available


def test_a02_keep_direct_match_remove_invalid_reason(case, monkeypatch):
    put(case, "lib.py", "def target(): return 1\n")
    caller = put(case, "caller.py", "from lib import target\ndef old_lookup(): return target()\n")
    case.index.refresh(case.pid)
    query = "old_lookup target"
    old = case.index.search(case.pid, query)
    assert any(h.path == "lib.py" and any("Связанный источник" in r for r in h.reasons) for h in old.hits)
    original = search_module._rank

    def edit(chunks, query, scores):
        result = original(chunks, query, scores)
        caller.write_text("def renamed(): return 0\n", encoding="utf-8")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(search_module, "_rank", edit)
        actual = case.index.search(case.pid, query)
    assert len(actual.hits) == 1 and actual.hits[0].path == "lib.py"
    assert "Определение символа" in actual.hits[0].reasons
    assert not any("Связанный источник" in r for r in actual.hits[0].reasons)
    assert actual == case.index.search(case.pid, query)


def test_a02_relation_remains_with_other_verified_origin(case, monkeypatch):
    put(case, "lib.py", "def target(): return 1\n")
    for name in ("caller1.py", "caller2.py"):
        put(case, name, "from lib import target\ndef old_lookup(): return target()\n")
    case.index.refresh(case.pid)
    original = search_module._rank

    def revoke_one(chunks, query, scores):
        result = original(chunks, query, scores)
        put(case, ".llmignore", "caller1.py\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(search_module, "_rank", revoke_one)
        actual = case.index.search(case.pid, "old_lookup")
    assert all(h.path != "caller1.py" for h in actual.hits)
    assert any(h.path == "lib.py" and any("Связанный источник" in r for r in h.reasons) for h in actual.hits)
    assert actual == case.index.search(case.pid, "old_lookup")


def test_a03_refresh_counts_cascades_and_file_version_replacement(case):
    deleted = put(case, "deleted.md", "# First\n" + "longtext " * 900 + "\n# Second\nshort\n")
    put(case, "closed.py", "def inaccessible(): pass\n")
    modified = put(case, "changed.py", "def original(): pass\n")
    put(case, "unchanged.py", "def same(): pass\n")
    sid = imported(case, "stop")
    with case.index.factory() as db:
        before = {r.id for r in db.scalars(sa.select(m.SearchChunk)).all()}
        history = {r.id for r in db.scalars(sa.select(m.SearchChunk).where(m.SearchChunk.message_id.is_not(None)))}
    deleted.unlink()
    put(case, ".llmignore", "closed.py\n")
    modified.write_text("def replacement(): return 2", encoding="utf-8")
    update = case.index.refresh(case.pid)
    with case.index.factory() as db:
        after = {r.id for r in db.scalars(sa.select(m.SearchChunk)).all()}
    assert update.removed == len(before - after) >= 4
    assert update.added == len(after - before) == 1
    assert update.unchanged == 1
    assert history <= after and len(history) == 2
    assert case.index.refresh(case.pid, session_id=sid).removed == 0


@pytest.mark.parametrize("query", ["Straße", "STRASSE", "STRAẞE", "strasse"])
def test_a04_casefold_preserves_original_text_and_hash(case, query):
    saved = put(case, "manual.md", "# Guide\nDie Straße endet hier.\n")
    case.index.refresh(case.pid)
    hit = need_fts(case.index.search(case.pid, query)).hits[0]
    original = saved.read_bytes().decode("utf-8")
    assert hit.text == original[hit.start_char:hit.end_char]
    assert "Straße" in hit.text
    assert hit.text_sha256 == sha256(hit.text.encode("utf-8")).hexdigest()
    assert hit.source_sha256 == sha256(saved.read_bytes()).hexdigest()


@pytest.mark.parametrize(("title", "expected"), [
    ("# C#", "C#"),
    ("## C# ###  ", "C#"),
    ("# suffix###", "suffix###"),
    ("# literal ### suffix", "literal ### suffix"),
    ("# C#\t###", "C#"),
    ("# ###", ""),
])
def test_a05_atx_closing_marker_requires_separator(case, title, expected):
    put(case, "guide.md", title + "\nmarker\n")
    case.index.refresh(case.pid)
    hit = need_fts(case.index.search(case.pid, "marker")).hits[0]
    assert hit.heading == expected


def test_a06_long_relative_import_points_to_alias_not_opening(case):
    put(case, "pkg/__init__.py", "")
    put(case, "pkg/lib.py", "def needle(): return 1\n")
    put(case, "pkg/client.py", "from .lib import (\n" + "    # " + "x" * 8100 + "\n    needle as item,\n)\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "pkg.lib.needle").hits
    candidates = [h for h in hits if h.path == "pkg/client.py" and "Статическая связь" in h.reasons]
    assert len(candidates) == 1 and "needle as item" in candidates[0].text
    assert candidates[0].start_line == 3 and 3 <= candidates[0].end_line <= 4
    assert max(len(h.text) for h in hits) <= 4000


def test_a06_multiline_backslash_and_multiple_aliases(case):
    put(case, "lib.py", "def first(): pass\ndef second(): pass\n")
    put(case, "client.py", "from lib import " + chr(92) + "\n    first, second\n")
    case.index.refresh(case.pid)
    for symbol in ("lib.first", "lib.second"):
        hits = case.index.search(case.pid, symbol).hits
        related = [h for h in hits if h.path == "client.py" and "Статическая связь" in h.reasons]
        assert len(related) == 1 and related[0].start_line == 1 and related[0].end_line == 2
        assert "first, second" in related[0].text


def test_a07_long_decorator_does_not_replace_actual_definition(case):
    put(case, "core.py", "@decorator('" + "ж" * 8100 + "')\ndef helper(): return 1\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "core.helper").hits
    definitions = [h for h in hits if "Определение символа" in h.reasons]
    assert len(definitions) == 1
    assert definitions[0].text.startswith("def helper") and definitions[0].start_line == 2
    assert case.index.search(case.pid, "core.helper", limit=1).hits[0] == definitions[0]

def test_a06_utf8_byte_columns_are_decoded_coordinates(case):
    put(case, "lib.py", "def valid(): pass\n")
    # Длинное имя специально увеличивает колонку AST в байтах UTF-8.
    put(case, "client.py", "import " + "ж" * 4100 + ", lib\n")
    case.index.refresh(case.pid)
    hits = case.index.search(case.pid, "lib").hits
    related = [h for h in hits if h.path == "client.py" and "Статическая связь" in h.reasons]
    assert len(related) == 1
    assert related[0].start_column == 4001 and related[0].text.rstrip("\r\n").endswith(", lib")


def test_a02_consecutive_changes_do_not_emit_stale_results(case, monkeypatch):
    first = put(case, "first.py", "def match(): pass\n")
    second = put(case, "second.py", "def match(): pass\n")
    case.index.refresh(case.pid)
    original = search_module._rank
    paths = iter((first, second))

    def edit_again(chunks, query, scores):
        result = original(chunks, query, scores)
        next(paths).write_text("def changed(): pass\n", encoding="utf-8")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(search_module, "_rank", edit_again)
        actual = case.index.search(case.pid, "match")
    assert actual.hits == ()
    assert case.index.search(case.pid, "match").hits == ()
