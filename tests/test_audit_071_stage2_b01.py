"""B01 этапа 2 версии 0.7.1: закрепления отдельно от рейтинга необязательной области."""
from dataclasses import replace
from hashlib import sha256

import pytest

from llm_client import MaterialPlanner, PlanError, SearchIndex
from llm_client.catalog import InputError
from llm_client import search_index
from test_decomposition_materials_071 import lab, fragment, setup_profile


def prepare_one(lab, *, task="dahlia linden", required=None, optional=()):
    lab.req = {"requirements": [{"id": "R", "text": "Сопоставить результаты"}]}
    lab.plan = {"subtasks": [{"id": "S", "task": task, "requirements": ["R"], "depends_on": []}]}
    row = {"id": "S", "required": required or [{"path": "anchor.txt"}],
           "optional": [{"path": p} for p in optional], "include_related": False}
    lab.spec = {"steps": [row]}
    return row


def add_texts(lab):
    # Редкое слово dahlia меняет BM25 у alpha, если закрепление
    # с ним ошибочно включить в корпус из alpha и bravo.
    for name, value in (("alpha.txt", "dahlia zinnia"), ("bravo.txt", "linden zinnia"),
                        ("anchor.txt", "dahlia iris"), ("padding.txt", "linden maple")):
        (lab.root / name).write_text(value + "\n", encoding="utf-8")
    lab.index()


def get_pin(lab, path="anchor.txt"):
    return fragment(lab, lab.pid, lab.sid, path, path)


def auto_hits(result, pins=()):
    return tuple(hit for hit in result.hits if hit.id not in pins)


def automatic_decisions(step):
    return tuple(d for d in step.search.decisions if not d.pinned)


def no_fts(monkeypatch, disable):
    if disable:
        monkeypatch.setattr(search_index, "_fts", lambda chunks, terms: (False, {}))


@pytest.mark.parametrize("disable_fts", [False, True])
@pytest.mark.parametrize("limit", [1, 2])
def test_b01_covered_pin_leaves_real_step_messages_and_optional_decisions_unchanged(lab, monkeypatch, disable_fts, limit):
    add_texts(lab)
    no_fts(monkeypatch, disable_fts)
    row = prepare_one(lab, optional=("alpha.txt", "bravo.txt"))
    before = lab.prepare(search_limit=limit).steps[0]
    pin = get_pin(lab)
    row["required"].append({"chunk_id": str(pin.id)})
    old_db = sha256(lab.db.read_bytes()).digest()
    after = lab.prepare(search_limit=limit).steps[0]
    assert before.status == after.status == "ready"
    assert before.search.fts_available is after.search.fts_available is (not disable_fts)
    assert before.optional_scope == after.optional_scope and before.required_files == after.required_files
    assert before.required_tokens == after.required_tokens and before.estimated_tokens == after.estimated_tokens
    assert before.messages == after.messages
    assert automatic_decisions(before) == automatic_decisions(after)
    assert [d.path for d in after.search.decisions if d.included] == ["alpha.txt", "bravo.txt"][:limit]
    assert any(d.chunk_id == pin.id and d.pinned and not d.included and d.reason == "duplicate_manual"
               for d in after.search.decisions)
    assert sha256(lab.db.read_bytes()).digest() == old_db


@pytest.mark.parametrize("disable_fts", [False, True])
@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.parametrize("count", [1, 2])
def test_b01_raw_automatic_ranking_scores_and_inspected_metadata_are_invariant(lab, monkeypatch, disable_fts, limit, count):
    add_texts(lab)
    no_fts(monkeypatch, disable_fts)
    pins = (get_pin(lab).id, get_pin(lab, "padding.txt").id)[:count]
    scope = frozenset({"alpha.txt", "bravo.txt"})
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        options = dict(session_id=lab.sid, use_active=False, include_history=False, _allowed_paths=scope)
        all_auto = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", limit=2, **options)
        inspect = tuple(hit.id for hit in all_auto.hits)
        a = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", limit=limit, _inspect_ids=inspect, **options)
        b = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", limit=limit, pinned=pins, _inspect_ids=inspect, **options)
    assert a.fts_available is b.fts_available is (not disable_fts)
    assert auto_hits(a) == auto_hits(b, pins)
    assert a.inspected == b.inspected
    assert [hit.id for hit in b.hits[:count]] == list(pins)
    for hit in b.hits[:count]:
        assert hit.path not in scope and hit.project_id == lab.pid and hit.is_current
        assert hit.reasons == ("Закреплён пользователем",) and hit.bm25 is None


@pytest.mark.parametrize("disable_fts", [False, True])
def test_b01_pin_outside_scope_does_not_introduce_a_related_source(lab, monkeypatch, disable_fts):
    (lab.root / "driver.py").write_text(
        "def dispatch():\n    from helper import target\n    return target(0)\n", encoding="utf-8")
    (lab.root / "helper.py").write_text("def target(n): return n\n", encoding="utf-8")
    lab.index()
    no_fts(monkeypatch, disable_fts)
    pin = fragment(lab, lab.pid, lab.sid, "driver.dispatch", "driver.py")
    target = fragment(lab, lab.pid, lab.sid, "helper.target", "helper.py")
    options = dict(session_id=lab.sid, use_active=False, include_history=False,
                   _allowed_paths=frozenset({"helper.py"}), _inspect_ids=(target.id,))
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        a = idx.search(lab.pid, "dispatch", **options)
        b = idx.search(lab.pid, "dispatch", pinned=(pin.id,), **options)
    assert not a.hits
    assert len(a.inspected) == 1 and not a.inspected[0].reasons
    assert b.inspected == a.inspected
    assert [h.id for h in b.hits] == [pin.id]


@pytest.mark.parametrize("disable_fts", [False, True])
def test_b01_scope_member_still_contributes_to_corpus_when_pinned(lab, monkeypatch, disable_fts):
    add_texts(lab)
    no_fts(monkeypatch, disable_fts)
    options = dict(session_id=lab.sid, use_active=False, include_history=False,
                   _allowed_paths=frozenset({"alpha.txt", "bravo.txt"}))
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        before = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", limit=2, **options)
        pin = before.hits[0]
        after = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", limit=1, pinned=(pin.id,), **options)
    assert len(before.hits) == len(after.hits) == 2
    assert before.hits[1] == after.hits[1]
    assert after.hits[0] == replace(pin, reasons=("Закреплён пользователем", *pin.reasons))
    assert before.fts_available == after.fts_available


@pytest.mark.parametrize("disable_fts", [False, True])
def test_b01_empty_optional_scope_preserves_independent_pin(lab, monkeypatch, disable_fts):
    add_texts(lab)
    no_fts(monkeypatch, disable_fts)
    pin = get_pin(lab)
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        answer = idx.search(lab.pid, "anchor.txt dahlia", session_id=lab.sid, use_active=False, include_history=False,
                            limit=1, pinned=(pin.id,), _allowed_paths=frozenset(), _inspect_ids=(pin.id,))
    assert len(answer.hits) == len(answer.inspected) == 1
    assert answer.hits == answer.inspected
    found = answer.hits[0]
    assert found.id == pin.id and found.path == pin.path and found.text == pin.text
    assert found.source_sha256 == pin.source_sha256 and found.text_sha256 == pin.text_sha256
    assert found.reasons == ("Закреплён пользователем",) and found.bm25 is None
    assert answer.fts_available is (not disable_fts)


@pytest.mark.parametrize("case", ["changed", "closed", "removed", "foreign", "history"])
def test_b01_unavailable_outside_pin_cannot_become_ready(lab, case):
    add_texts(lab)
    if case == "foreign":
        pin = fragment(lab, lab.other_pid, lab.other_sid, "total", "calculator.py")
    elif case == "history":
        pin = fragment(lab, lab.pid, lab.sid, "OWN_HISTORY_BODY", history=True)
    else:
        pin = get_pin(lab)
    prepare_one(lab, required=[{"path": "validator.py"}, {"chunk_id": str(pin.id)}],
                optional=("alpha.txt", "bravo.txt"))
    if case == "changed":
        (lab.root / "anchor.txt").write_text("new iris\n", encoding="utf-8")
    elif case == "closed":
        (lab.root / ".llmignore").write_text("anchor.txt\n", encoding="utf-8")
    elif case == "removed":
        (lab.root / "anchor.txt").unlink()
    state = lab.prepare().steps[0]
    assert state.status == "missing" and not state.messages and state.search is None
    assert [(i.position, i.required, i.reason) for i in state.issues] == [(2, True, "unavailable")]
    options = dict(session_id=lab.sid, use_active=False, include_history=False, limit=1,
                   _allowed_paths=frozenset({"alpha.txt", "bravo.txt"}))
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        with pytest.raises(InputError):
            idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", pinned=(pin.id,), **options)
        baseline = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", **options)
        permissive = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", pinned=(pin.id,), _require_pins=False,
                                _inspect_ids=(pin.id,), **options)
    assert permissive.hits == baseline.hits and not permissive.inspected


@pytest.mark.parametrize("case", ["changed", "closed"])
@pytest.mark.parametrize("require_pin", [False, True])
def test_b01_stale_pin_during_scoped_ranking_is_rechecked(lab, monkeypatch, case, require_pin):
    add_texts(lab)
    pin = get_pin(lab)
    options = dict(session_id=lab.sid, use_active=False, include_history=False, limit=1,
                   _allowed_paths=frozenset({"alpha.txt", "bravo.txt"}))
    with SearchIndex(lab.db, base_dir=lab.base) as idx:
        baseline = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", **options)
        actual = search_index._fts
        marker = []
        def change(*args):
            answer = actual(*args)
            if not marker:
                marker.append(True)
                if case == "changed":
                    (lab.root / "anchor.txt").write_text("new dahlia\n", encoding="utf-8")
                else:
                    (lab.root / ".llmignore").write_text("anchor.txt\n", encoding="utf-8")
            return answer
        monkeypatch.setattr(search_index, "_fts", change)
        if require_pin:
            with pytest.raises(InputError):
                idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", pinned=(pin.id,), **options)
        else:
            result = idx.search(lab.pid, "alpha.txt bravo.txt dahlia linden", pinned=(pin.id,), _require_pins=False,
                                _inspect_ids=(pin.id,), **options)
            assert result.hits == baseline.hits and not result.inspected
        assert marker


@pytest.mark.parametrize("merge", [False, True])
def test_b01_pin_outside_scope_is_mandatory_in_transport_and_budget(lab, merge):
    add_texts(lab)
    pin = get_pin(lab)
    row = prepare_one(lab, required=[{"path": "validator.py"}, {"chunk_id": str(pin.id)}],
                      optional=("alpha.txt", "bravo.txt"))
    setup_profile(lab.base, 4000, merge=merge)
    ready = lab.prepare(search_limit=1).steps[0]
    assert ready.status == "ready"
    assert next(d.path for d in ready.search.decisions if d.included and not d.pinned) == "alpha.txt"
    assert any(d.chunk_id == pin.id and d.pinned and d.included for d in ready.search.decisions)
    text = "\n".join(m.content for m in ready.messages)
    assert "dahlia iris" in text and "VALIDATOR_BODY" in text
    assert ready.estimated_tokens == sum(len(m.content) for m in ready.messages)
    cost = ready.required_tokens
    for budget, status in ((cost, "ready"), (cost - 1, "budget")):
        setup_profile(lab.base, budget, merge=merge)
        step = lab.prepare(search_limit=1).steps[0]
        assert step.status == status and step.deficit == max(0, cost - budget)
        assert bool(step.messages) == (status == "ready")
        if status == "ready":
            assert step.estimated_tokens == cost == sum(len(m.content) for m in step.messages)
            assert not any(d.included and not d.pinned for d in step.search.decisions)
