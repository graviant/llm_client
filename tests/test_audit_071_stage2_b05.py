"""B05 этапа 2 версии 0.7.1: снимок всей актуальной области поиска."""
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import pytest
import sqlalchemy as sa

from llm_client import CodeIndex, MaterialPlanner, PlanError, SearchIndex
from llm_client import search_index
from llm_client.retrieval import SearchRequest, prepare_retrieval
from llm_client.search_index import SearchUnavailable
from llm_client.storage import models as m
from test_decomposition_materials_071 import lab, fragment, setup_profile


def one(lab, *, required=None, optional=(), task="Сопоставить результаты"):
    lab.req = {"requirements": [{"id": "R", "text": "Сверить числовой результат"}]}
    lab.plan = {"subtasks": [{"id": "S", "task": task, "requirements": ["R"], "depends_on": []}]}
    row = {"id": "S", "required": required or [{"path": "validator.py"}],
           "optional": [{"path": path} for path in optional], "include_related": False}
    lab.spec = {"steps": [row]}
    return row


def selected(step):
    return [d.path for d in step.search.decisions if d.included and not d.pinned]


def prepare(lab, interface="mapping", **options):
    if interface == "files":
        return MaterialPlanner(lab.db, base_dir=lab.base).prepare_files(
            *lab.documents(), project_id=lab.pid, session_id=lab.sid, **options)
    return lab.prepare(**options)


def delayed(lab, name="manual_note.txt", value="Учебный материал: соответствие.\n"):
    # AST уже актуален до начала операции, а поисковых строк этого файла
    # пока нет. Обновление SearchIndex потом меняет только поисковую часть.
    path = lab.root / name
    path.write_text(value, encoding="utf-8")
    with CodeIndex(lab.db, base_dir=lab.base) as idx:
        idx.refresh(lab.pid)
    return path


def after_step(monkeypatch, fn):
    actual = MaterialPlanner._prepare_step
    applied = []
    def changed(*args, **kwargs):
        result = actual(*args, **kwargs)
        if not applied:
            applied.append(True)
            fn()
        return result
    monkeypatch.setattr(MaterialPlanner, "_prepare_step", changed)


def ast_snapshot(lab):
    with CodeIndex(lab.db, base_dir=lab.base) as idx:
        return idx.entries(lab.pid)


def options(lab, names):
    return dict(session_id=lab.sid, use_active=False, include_history=False,
                _allowed_paths=frozenset(names))


def row_ids(lab, path):
    with SearchIndex(lab.db, base_dir=lab.base) as idx, idx.factory() as db:
        return tuple(db.scalars(sa.select(m.SearchChunk.id)
            .join(m.FileVersion, m.SearchChunk.file_version_id == m.FileVersion.id)
            .join(m.ProjectFile, m.FileVersion.file_id == m.ProjectFile.id)
            .where(m.ProjectFile.project_id == lab.pid, m.ProjectFile.relative_path == path,
                   m.FileVersion.is_current)).all())


def delete_chunk(lab, uid):
    with SearchIndex(lab.db, base_dir=lab.base) as idx, idx.factory.begin() as db:
        db.execute(sa.delete(m.SearchChunk).where(m.SearchChunk.id == uid))


@pytest.mark.parametrize("interface", ["mapping", "files"])
@pytest.mark.parametrize("disable_fts", [False, True])
def test_b05_scope_empty_to_nonempty_detected_before_publication(lab, monkeypatch, interface, disable_fts):
    delayed(lab)
    if disable_fts:
        monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))
    one(lab, optional=("manual_note.txt",))
    old = prepare(lab, interface).steps[0]
    assert old.status == "ready" and not selected(old)
    original = ast_snapshot(lab)
    after_step(monkeypatch, lab.index)
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"
    assert ast_snapshot(lab) == original
    current = prepare(lab, interface).steps[0]
    assert selected(current) == ["manual_note.txt"] and current.status == "ready"


def test_b05_addition_below_limit_invalidates_even_unchanged_top_hit(lab, monkeypatch):
    (lab.root / "alpha.txt").write_text("alpha zinnia\n", encoding="utf-8")
    lab.index()
    delayed(lab, "bravo.txt", "bravo iris\n")
    one(lab, optional=("alpha.txt", "bravo.txt"))
    monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))
    old = lab.prepare(search_limit=1).steps[0]
    assert selected(old) == ["alpha.txt"]
    original = ast_snapshot(lab)
    after_step(monkeypatch, lab.index)
    with pytest.raises(PlanError) as err:
        lab.prepare(search_limit=1)
    assert err.value.code == "material_changed" and ast_snapshot(lab) == original
    new = lab.prepare(search_limit=1).steps[0]
    assert selected(new) == ["alpha.txt"] and old.messages == new.messages
    assert old.search.decisions == new.search.decisions


@pytest.mark.parametrize("mode", ["removed", "hash_mismatch"])
def test_b05_changes_below_limit_detected_even_if_same_visible_selection(lab, monkeypatch, mode):
    for name in ("alpha.txt", "bravo.txt"):
        (lab.root / name).write_text(name + "\n", encoding="utf-8")
    lab.index()
    one(lab, optional=("alpha.txt", "bravo.txt"))
    monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))
    bravo = row_ids(lab, "bravo.txt")[0]
    previous = lab.prepare(search_limit=1).steps[0]
    assert selected(previous) == ["alpha.txt"]
    original = ast_snapshot(lab)
    def change():
        if mode == "removed":
            delete_chunk(lab, bravo)
        else:
            with SearchIndex(lab.db, base_dir=lab.base) as index, index.factory.begin() as db:
                db.get(m.SearchChunk, bravo).text_sha256 = "0" * 64
    after_step(monkeypatch, change)
    with pytest.raises(PlanError) as err:
        lab.prepare(search_limit=1)
    assert err.value.code == "material_changed" and ast_snapshot(lab) == original
    current = lab.prepare(search_limit=1).steps[0]
    assert current.messages == previous.messages and selected(current) == ["alpha.txt"]


def test_b05_noop_refresh_same_rows_and_snapshot_is_not_a_change(lab, monkeypatch):
    one(lab, optional=("calculator.py",))
    original = lab.prepare()
    rows = row_ids(lab, "calculator.py")
    after_step(monkeypatch, lab.index)
    assert lab.prepare() == original and row_ids(lab, "calculator.py") == rows


@pytest.mark.parametrize("mode", ["outside_path", "other_project", "other_history"])
def test_b05_independent_index_updates_do_not_invalidate_scope(lab, monkeypatch, mode):
    one(lab, optional=("calculator.py",))
    if mode == "outside_path":
        delayed(lab, "outside.txt", "outside scope\n")
        callback = lab.index
    elif mode == "other_project":
        foreign_root = lab.root.parent / "other_project"
        (foreign_root / "outside.txt").write_text("other project\n", encoding="utf-8")
        with CodeIndex(lab.db, base_dir=lab.base) as idx:
            idx.refresh(lab.other_pid)
        def callback():
            with SearchIndex(lab.db, base_dir=lab.base) as idx:
                idx.refresh(lab.other_pid, session_id=lab.other_sid)
    else:
        with SearchIndex(lab.db, base_dir=lab.base) as idx, idx.factory.begin() as db:
            for n,role,body in ((3,"user","Другой вопрос"),(4,"assistant","Учебный ответ")):
                db.add(m.Message(id=uuid4(),session_id=lab.foreign_session,sequence_number=n,
                                 role=role,content=body,created_at=datetime.now(timezone.utc)))
        def callback():
            with SearchIndex(lab.db, base_dir=lab.base) as idx:
                idx.refresh(lab.pid, session_id=lab.foreign_session)
    original = lab.prepare()
    original_sha = sha256(lab.db.read_bytes()).digest()
    after_step(monkeypatch, callback)
    assert lab.prepare() == original
    assert sha256(lab.db.read_bytes()).digest() != original_sha


def test_b05_outside_pin_other_chunks_not_in_optional_scope(lab, monkeypatch):
    (lab.root / "pinbox.py").write_text("def one(): return 1\n\ndef two(): return 2\n", encoding="utf-8")
    lab.index()
    pin = fragment(lab, lab.pid, lab.sid, "pinbox.one", "pinbox.py")
    other = next(uid for uid in row_ids(lab, "pinbox.py") if uid != pin.id)
    delete_chunk(lab, other)
    one(lab, required=[{"chunk_id": str(pin.id)}], optional=("calculator.py",))
    old = lab.prepare()
    assert old.ready
    after_step(monkeypatch, lab.index)
    assert lab.prepare() == old
    assert pin.id in row_ids(lab, "pinbox.py") and len(row_ids(lab, "pinbox.py")) > 1


def test_b05_unranked_valid_corpus_changes_even_when_both_hit_lists_empty(lab):
    delayed(lab, "note.txt", "iris zinnia\n")
    request = SearchRequest(lab.db, lab.base, lab.pid, lab.sid, "unrelated_token_ydp",
                            include_history=False, allowed_paths=frozenset({"note.txt"}))
    first = prepare_retrieval(request, lab.root, {}, snapshot=False, safety=1.0)
    assert not first.hits and not first.decisions
    lab.index()
    second = prepare_retrieval(request, lab.root, {}, snapshot=False, safety=1.0)
    assert not second.hits and not second.decisions
    assert first.scope_signature is not None and second.scope_signature is not None
    state = request.validate((), (), scope_signature=first.scope_signature)
    assert not state.selected_ok
    assert request.validate((), (), scope_signature=second.scope_signature).selected_ok


def test_b05_scoped_search_observes_insertions_during_first_ranking(lab, monkeypatch):
    delayed(lab)
    real = search_index._fts
    applied = []
    def changed(*args):
        result = real(*args)
        if not applied:
            applied.append(True)
            lab.index()
        return result
    monkeypatch.setattr(search_index, "_fts", changed)
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        result = idx.search(lab.pid, "manual_note.txt", **options(lab, {"manual_note.txt"}))
    assert applied and [h.path for h in result.hits] == ["manual_note.txt"]


def test_b05_addition_during_final_validation_not_accepted_as_old_snapshot(lab, monkeypatch):
    delayed(lab)
    one(lab, optional=("manual_note.txt",))
    actual = search_index._fts
    calls = []
    def changed(*args):
        calls.append(True)
        result = actual(*args)
        # Первое ранжирование — построение; второе — итоговая проверка.
        if len(calls) == 2:
            lab.index()
        return result
    monkeypatch.setattr(search_index, "_fts", changed)
    with pytest.raises(PlanError) as err:
        lab.prepare()
    assert len(calls) >= 2 and err.value.code == "material_changed"


def test_b05_unstable_scoped_corpus_after_two_attempts_fails_closed(lab, monkeypatch):
    delayed(lab)
    actual = search_index._fts
    calls = []
    def changed(*args):
        result = actual(*args)
        calls.append(True)
        if len(calls) == 1:
            lab.index()
        else:
            delete_chunk(lab, row_ids(lab, "manual_note.txt")[0])
        return result
    monkeypatch.setattr(search_index, "_fts", changed)
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        with pytest.raises(SearchUnavailable):
            idx.search(lab.pid, "manual_note.txt", **options(lab, {"manual_note.txt"}))
    assert len(calls) == 2


@pytest.mark.parametrize("merge", [False, True])
def test_b05_recomputed_initial_search_still_respects_exact_budget(lab, monkeypatch, merge):
    delayed(lab, "note.txt", "Учебный материал\n" * 1000)
    one(lab, optional=("note.txt",))
    setup_profile(lab.base, 4000, merge=merge)
    control = lab.prepare().steps[0]
    assert control.status == "ready"
    setup_profile(lab.base, control.required_tokens, merge=merge)
    actual = search_index._fts
    calls = []
    def changed(*args):
        result = actual(*args)
        if not calls:
            calls.append(True)
            lab.index()
        return result
    monkeypatch.setattr(search_index, "_fts", changed)
    current = lab.prepare().steps[0]
    assert current.status == "ready" and current.estimated_tokens == current.required_tokens == current.prompt_budget
    assert sum(len(msg.content) for msg in current.messages) == current.estimated_tokens
    assert not selected(current)
    assert current.search.decisions and all(d.reason == "budget" for d in current.search.decisions)
