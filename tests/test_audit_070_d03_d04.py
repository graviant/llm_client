"""Независимые проверки D03–D04 на временной SQLite и открытых данных.
Регрессии D03–D04 проверяющего стенда (этап 3).
"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import sqlalchemy as sa
import tiktoken
from alembic import command
from alembic.config import Config

import rag_benchmark as rb
import rag_oracle as oracle
from llm_client import LLMClient, SearchIndex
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


PAIRS = {
    "crlf": ("QuasarUnit row\r\nTail", "QuasarUnit row\nTail", True),
    "terminal": ("QuasarUnit row\nTail\n", "QuasarUnit row\nTail", True),
    "literal": (r"QuasarUnit row\r\nTail", r"QuasarUnit row\nTail", False),
    "identical": ("QuasarUnit value", "QuasarUnit value", True),
    "different": ("QuasarUnit first", "QuasarUnit second", False),
    "cr": ("QuasarUnit row\rTail", "QuasarUnit row\nTail", True),
    "terminal_crlf": ("QuasarUnit row\r\nTail\r\n", "QuasarUnit row\nTail", True),
    "terminal_cr": ("QuasarUnit row\rTail\r", "QuasarUnit row\nTail", True),
    "mixed": ("QuasarUnit row\r\nMiddle\rTail", "QuasarUnit row\nMiddle\nTail", True),
    "multi_terminal": ("QuasarUnit row\r\n\r\n", "QuasarUnit row\n\n", True),
    "literal_cr": (r"QuasarUnit row\rTail", r"QuasarUnit row\nTail", False),
    "literal_vs_real": (r"QuasarUnit row\nTail", "QuasarUnit row\nTail", False),
    "blank_line_extra": ("QuasarUnit row\n\n", "QuasarUnit row\n", False),
    "form_feed": ("QuasarUnit row\fTail", "QuasarUnit row\nTail", False),
    "unicode_sep": ("QuasarUnit row\u2028Tail", "QuasarUnit row\nTail", False),
    "whitespace": ("QuasarUnit row ", "QuasarUnit row", False),

}


def pair_result(s, name):
    left, right, same = PAIRS[name]
    for path, data in [("a.txt", left), ("b.txt", right)]:
        (s.root/path).write_bytes(data.encode("utf-8"))
    with SearchIndex(s.db, base_dir=s.base) as idx:
        idx.refresh(s.pid, session_id=s.sid)
        found = idx.search(s.pid, "QuasarUnit", session_id=s.sid, include_history=False,
                           assistant_only=True, limit=2)
    assert {h.path for h in found.hits} == {"a.txt", "b.txt"}
    assert {h.path: h.text for h in found.hits} == {"a.txt": left, "b.txt": right}
    plan = asks(s, "QuasarUnit", search=True, search_limit=2)
    assert sorted(d.reason for d in plan.search.decisions) == (
        ["duplicate_text", "selected"] if same else ["selected", "selected"])
    return plan, found.hits


@pytest.mark.parametrize("case", list(PAIRS))
def test_d03_client_dedup(small, case):
    pair_result(small, case)


@pytest.mark.parametrize("case", [k for k, pair in PAIRS.items() if pair[2]])
def test_d03_oracle_accepts_render_equivalent(small, case):
    plan, hits = pair_result(small, case)
    oracle.verified_blocks(plan, hits, {}, (), set(), set(), [])


@pytest.mark.parametrize("case", [k for k, pair in PAIRS.items() if not pair[2]])
def test_d03_oracle_rejects_false_duplicate(small, case):
    plan, hits = pair_result(small, case)
    # Подменяем только проверяемое решение во временном объекте, не код клиента.
    ds = list(plan.search.decisions)
    index = next(i for i, d in enumerate(ds) if d.order == 1)
    ds[index] = replace(ds[index], included=False, order=None, reason="duplicate_text")
    fake = SimpleNamespace(search=replace(plan.search, decisions=tuple(ds)))
    with pytest.raises(ValueError, match="дубликата"):
        oracle.verified_blocks(fake, hits, {}, (), set(), set(), [])


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    base = tmp_path_factory.mktemp("d04_frozen")
    spec = rb.read_fixture()
    with rb.offline():
        corpus = rb.setup(base, spec)
        assert corpus["files"] == 32 and corpus["indexed_chunks"] == 426
        assert corpus["all_manual_material_tokens"] == 45719
        with SearchIndex(base / "bench.sqlite3", base_dir=base) as idx:
            res = rb.raw(idx, "select_history_pairs", 20)
            h = next(h for h in res.hits if h.file_version_id is not None)
            old = replace(res, hits=(h,), inspected=())
            oracle.verify_hits(idx, spec, old)
            with idx.factory.begin() as db:
                v = db.get(m.FileVersion, h.file_version_id)
                assert v.is_current
                v.is_current = False
            with idx.factory() as db:
                assert db.get(m.FileVersion, h.file_version_id).is_current is False
            yield idx, spec, old, h


def test_d04_fresh_query_filters_inactive(frozen):
    idx, _, _, h = frozen
    current = rb.raw(idx, "select_history_pairs", 1000)
    assert current.hits
    assert all(v.file_version_id != h.file_version_id for v in current.hits)


def test_d04_stale_flag_on_returned_hit_rejected(frozen):
    idx, spec, res, h = frozen
    with pytest.raises(ValueError, match="актуальность"):
        oracle.verify_hits(idx, spec, replace(res, hits=(replace(h, is_current=False),)))


@pytest.mark.parametrize("where", ["hits", "inspected"])
def test_d04_oracle_requires_current_version_in_db(frozen, where):
    idx, spec, res, h = frozen
    candidate = replace(res, hits=(h,) if where == "hits" else (), inspected=(h,) if where == "inspected" else ())
    with pytest.raises(ValueError):
        oracle.verify_hits(idx, spec, candidate)


@pytest.fixture
def oracle_scope(tmp_path):
    root, db, spec = initialise(tmp_path)
    (tmp_path/"prompts"/"analyst.md").write_text(rb.INSTRUCTION, encoding="utf-8")
    spec["active_history"] = []
    with SearchIndex(db, base_dir=tmp_path) as idx, idx.factory.begin() as store:
        store.add(m.Project(id=rb.PID, name="Эталон", root_path=str(root), root_key=str(root), created_at=rb.STAMP))
        store.flush()
        store.add(m.ChatSession(id=rb.ACTIVE, project_id=rb.PID, title="Проверка",
                                created_at=rb.STAMP, updated_at=rb.STAMP))
    with LLMClient(tmp_path, database=db, provider_factory=rb.forbid_provider, log=lambda _: None) as cli:
        yield SimpleNamespace(base=tmp_path, root=root, db=db, spec=spec, client=cli, pid=rb.PID, sid=rb.ACTIVE)


@pytest.mark.parametrize("case", list(PAIRS))
def test_d03_full_oracle_on_real_preview(oracle_scope, case):
    s = oracle_scope
    plan, hits = pair_result(s, case)
    assert oracle.audit_plan(plan, hits, s.spec, "QuasarUnit", limit=2, include_history=False,
                             all_sessions=False) == counted(plan)


def test_d03_full_oracle_rejects_literal_false_duplicate(oracle_scope):
    s = oracle_scope
    plan, hits = pair_result(s, "literal")
    second = next(d.chunk_id for d in plan.search.decisions if d.order == 1)
    # Настоящий предпросмотр с одним блоком и правильно уменьшенным бюджетом.
    one = asks(s, "QuasarUnit", search=True, search_limit=2, search_exclude=[second])
    kwargs = dict(limit=2, include_history=False, all_sessions=False)
    assert oracle.audit_plan(one, hits, s.spec, "QuasarUnit", excluded=[second], **kwargs) == counted(one)
    # Убираем лишь законное объяснение отсутствия блока и подставляем ложное:
    # исключения не заказывали, а видимые тексты различны.
    decisions = tuple(replace(d, reason="duplicate_text") if d.chunk_id == second else d
                      for d in one.search.decisions)
    incorrect = replace(one, search=replace(one.search, decisions=decisions))
    with pytest.raises(ValueError, match="дубликата"):
        oracle.audit_plan(incorrect, hits, s.spec, "QuasarUnit", **kwargs)




@pytest.mark.parametrize("case", ["crlf", "cr", "terminal", "terminal_crlf", "terminal_cr",
                                  "mixed", "multi_terminal"])
def test_d03_manual_whole_lines_use_same_display_equivalence(oracle_scope, case):
    s = oracle_scope
    left, right, same = PAIRS[case]
    assert same
    a, b = s.root/"a.txt", s.root/"b.txt"
    a.write_bytes(left.encode("utf-8"))
    b.write_bytes(right.encode("utf-8"))
    s.spec["files"] = {"a.txt": left, "b.txt": right}
    with SearchIndex(s.db, base_dir=s.base) as idx:
        idx.refresh(s.pid, session_id=s.sid)
        hits = idx.search(s.pid, "QuasarUnit", session_id=s.sid, include_history=False,
                          assistant_only=True, limit=2).hits
    plan = asks(s, "QuasarUnit", search=True, search_limit=2, files=[a])
    assert len(hits) == 2 and all(d.reason == "duplicate_manual" for d in plan.search.decisions)
    assert oracle.audit_plan(plan, hits, s.spec, "QuasarUnit", limit=2, manual=["a.txt"],
                             include_history=False, all_sessions=False) == counted(plan)


@pytest.mark.parametrize("case", ["literal", "literal_cr", "literal_vs_real", "form_feed",
                                  "unicode_sep", "blank_line_extra", "whitespace", "different"])
def test_d03_whole_transport_rejects_false_display_duplicate(oracle_scope, case):
    s = oracle_scope
    plan, hits = pair_result(s, case)
    second = next(d.chunk_id for d in plan.search.decisions if d.order == 1)
    one = asks(s, "QuasarUnit", search=True, search_limit=2, search_exclude=[second])
    kwargs = dict(limit=2, include_history=False, all_sessions=False)
    assert oracle.audit_plan(one, hits, s.spec, "QuasarUnit", excluded=[second], **kwargs) == counted(one)
    decisions = tuple(replace(d, reason="duplicate_text") if d.chunk_id == second else d
                      for d in one.search.decisions)
    incorrect = replace(one, search=replace(one.search, decisions=decisions))
    with pytest.raises(ValueError, match="дубликата"):
        oracle.audit_plan(incorrect, hits, s.spec, "QuasarUnit", **kwargs)


def test_d03_manual_partial_line_is_not_coverage(oracle_scope):
    s = oracle_scope
    a, b = s.root/"a.txt", s.root/"b.txt"
    first, second = "prefix QuasarUnit tail suffix", "QuasarUnit tail"
    a.write_bytes(first.encode())
    b.write_bytes(second.encode())
    s.spec["files"] = {"a.txt": first, "b.txt": second}
    with SearchIndex(s.db, base_dir=s.base) as idx:
        idx.refresh(s.pid, session_id=s.sid)
        hits = idx.search(s.pid, "QuasarUnit", session_id=s.sid, include_history=False,
                          assistant_only=True, limit=2).hits
    plan = asks(s, "QuasarUnit", search=True, search_limit=2, files=[a])
    uid = next(h.id for h in hits if h.path == "b.txt")
    assert any(d.chunk_id == uid and d.included for d in plan.search.decisions)
    one = asks(s, "QuasarUnit", search=True, search_limit=2, files=[a], search_exclude=[uid])
    kwargs = dict(limit=2, manual=["a.txt"], include_history=False, all_sessions=False)
    assert oracle.audit_plan(one, hits, s.spec, "QuasarUnit", excluded=[uid], **kwargs) == counted(one)
    incorrect = replace(one, search=replace(one.search, decisions=tuple(
        replace(d, reason="duplicate_manual") if d.chunk_id == uid else d for d in one.search.decisions)))
    with pytest.raises(ValueError, match="ручного файла"):
        oracle.audit_plan(incorrect, hits, s.spec, "QuasarUnit", **kwargs)


def test_d04_mixed_current_and_archived_version_rejected(frozen):
    idx, spec, res, h = frozen
    fresh = rb.raw(idx, "select_history_pairs", 1000)
    current = next(x for x in fresh.hits if x.file_version_id is not None)
    oracle.verify_hits(idx, spec, replace(res, hits=(current,), inspected=(current,)))
    with pytest.raises(ValueError, match="актуальност"):
        oracle.verify_hits(idx, spec, replace(res, hits=(current,), inspected=(h,)))


def test_d04_historical_message_does_not_require_file_version(frozen):
    idx, spec, res, _ = frozen
    with idx.factory() as db:
        uid = db.scalar(sa.select(m.SearchChunk.id).where(
            m.SearchChunk.message_id == rb.message_id(rb.PAST, 0, True)))
    assert uid is not None
    result = idx.search(rb.PID, "report_resume_marker", session_id=rb.ACTIVE, pinned=[uid],
                        all_sessions=True, assistant_only=True, include_files=False, limit=1000)
    assert result.hits and all(h.message_id is not None and h.file_version_id is None for h in result.hits)
    oracle.verify_hits(idx, spec, result)


@pytest.mark.parametrize("same_path", [False, True])
def test_d03_explicit_pin_is_not_dropped_as_other_manual_file(oracle_scope, same_path):
    s = oracle_scope
    text = "QuasarUnit row\r\nTail"
    a, b = s.root/"a.txt", s.root/"b.txt"
    a.write_bytes(text.encode())
    b.write_bytes(text.encode())
    s.spec["files"] = {"a.txt": text, "b.txt": text}
    with SearchIndex(s.db, base_dir=s.base) as idx:
        idx.refresh(s.pid, session_id=s.sid)
        hits = idx.search(s.pid, "QuasarUnit", session_id=s.sid, include_history=False,
                          assistant_only=True, limit=2).hits
    uid = next(hit.id for hit in hits if hit.path == ("a.txt" if same_path else "b.txt"))
    with SearchIndex(s.db, base_dir=s.base) as idx:
        hits = idx.search(s.pid, "QuasarUnit", session_id=s.sid, include_history=False,
                          assistant_only=True, limit=2, pinned=[uid]).hits
    pin_reasons = next(h.reasons for h in hits if h.id == uid)
    kwargs = dict(limit=2, manual=["a.txt"], pins=[uid], include_history=False, all_sessions=False)
    plan = asks(s, "QuasarUnit", search=True, search_limit=2, files=[a], search_pin=[uid])
    decision = next(d for d in plan.search.decisions if d.chunk_id == uid)
    assert decision.pinned and decision.included is (not same_path)
    assert oracle.audit_plan(plan, hits, s.spec, "QuasarUnit", **kwargs) == counted(plan)
    if not same_path:
        # Реальный транспорт без закрепления покрыт другим ручным файлом.
        # После назначения явного закрепления это покрытие уже недостаточно.
        optional = asks(s, "QuasarUnit", search=True, search_limit=2, files=[a])
        incorrect = replace(optional, search=replace(optional.search, decisions=tuple(
            replace(d, pinned=True, reasons=pin_reasons) if d.chunk_id == uid else d for d in optional.search.decisions)))
        with pytest.raises(ValueError, match="ручного файла"):
            oracle.audit_plan(incorrect, hits, s.spec, "QuasarUnit", **kwargs)
