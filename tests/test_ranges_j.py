"""J07: ручные строки доходят до подставного транспорта как материалы, не как задача."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pytest

from llm_client import InputError, LLMClient, SearchIndex
from llm_client.context.builder import RequiredBudgetExceeded
from llm_client.coordination import Coordinator, CoordinationError
from llm_client.file_policy import ContextChanged, FileBlocked
from llm_client.project_loader import Source, split_source
from test_application_090 import index_sources, rows, workspace


def indexed(w):
    w.source.write_bytes(b"omitted_a = 42\r\n@decorator\r\ndef sample():\r\n    return 10\r\n"
                         b"omitted_b = 55\r\nclass Visible:\r\n    pass\r\nomitted_c = 66\r\n")
    index_sources(w)
    return w.client.list_files(w.pid)[0]


def span(item, first, last):
    return dict(file_id=item.file_id, sha256=item.sha256, start_line=first, end_line=last)


def selection(w, *ranges):
    return replace(w.task, files=(), model="cloud", file_ranges=ranges, include_history=False)


def test_ranges_coordinates_columns_and_no_truncation():
    source = Source(Path("a.txt"), "0" * 64, "utf-8", "x\r\nabcdef\r\n\f\rz\nq")
    parts = list(split_source(source, "a.txt", 4, ranges=((5, 5), (2, 3))))
    assert [(c["start_line"], c["end_line"], c["start_column"], c["text"]) for c in parts] == [
        (2, 2, 1, "abcd"), (2, 2, 5, "ef\r\n"), (3, 3, 1, "\f\r"), (5, 5, 1, "q")]
    for ranges in (((True, 1),), ((1, 6),), ((3, 2),), ((0, 1),)):
        with pytest.raises(ValueError):
            list(split_source(source, "a.txt", ranges=ranges))


@pytest.mark.parametrize("workspace", ["0005", "coord_0006"], indirect=True)
def test_ranges_symbols_wire_history_and_reload(workspace):
    w = workspace
    item = indexed(w)
    function, cls = w.client.list_symbols(w.pid, item.file_id)
    task = selection(w, span(item, cls.start_line, cls.end_line), span(item, 3, 4),
                     span(item, function.start_line, function.end_line))
    expected = (("sample.py", 2, 4), ("sample.py", 6, 7))
    preview = w.client.prepare(task)
    assert preview.plan.file_ranges == expected
    assert preview.plan.source_hashes == (sha256(w.source.read_bytes()).hexdigest(),)
    assert preview.plan.files == [Path("sample.py")]
    assert preview.plan.messages[-1]["content"] == task.task
    assert not rows(w.db, "SELECT id FROM llm_requests")
    w.client.run(task)
    sent = w.chat.call_args.args[0]
    assert sent == preview.plan.messages
    body = str(sent)
    assert "omitted" not in body and body.count("def sample()") == 1
    assert "2 | @decorator" in body and "6 | class Visible:" in body
    assert rows(w.db, "SELECT content FROM messages WHERE role='user'") == [(task.task,)]
    assert rows(w.db, "SELECT start_line,end_line,start_column,sha256,blob_id "
                      "FROM request_contexts ORDER BY position") == [
        (2, 4, 1, item.sha256, None), (6, 7, 1, item.sha256, None)]
    assert not rows(w.db, "SELECT id FROM context_blobs")
    with LLMClient(w.db.parent, database=w.db, provider_factory=w.factory) as reopened:
        inherited = selection(w)
        assert reopened.prepare(inherited).plan.file_ranges == expected
        assert reopened.prepare(inherited).adaptive_fingerprint == preview.adaptive_fingerprint
        with pytest.raises(InputError):
            reopened.prepare(replace(inherited, add=(w.source,)))
        reopened.run(replace(inherited, no_files=True))
        assert reopened.prepare(inherited).plan.file_ranges == expected
        cleared = reopened.run(replace(inherited, explicit_selection=True))
        assert not cleared.plan.files and not reopened.prepare(inherited).plan.files
        reopened.run(w.task)
        [saved] = json.loads(rows(w.db, "SELECT selected_files FROM sessions WHERE id=?", (w.sid.hex,))[0][0])
        assert set(saved) == {"relative_path", "sha256", "root_path"}
        assert "omitted_a" in str(reopened.prepare(inherited).plan.messages)


def test_ranges_invalid_or_ambiguous_and_changed_scope(workspace):
    w = workspace
    item = indexed(w)
    valid = span(item, 3, 4)
    other = w.client.list_files(w.foreign)[0]
    for patch in ({"file_id": other.file_id}, {"sha256": "0" * 64}, {"start_line": False},
                  {"end_line": 9}, {"start_line": 0}, {"start_line": 5}, {"text": "не доверяем"}):
        with pytest.raises(ValueError):
            w.client.prepare(selection(w, {**valid, **patch}))
    with pytest.raises(InputError):
        w.client.prepare(selection(w, {"file_id": item.file_id, "start_line": 1, "end_line": 2}))
    request = selection(w, valid)
    for change in (dict(files=(w.source,)), dict(no_files=True), dict(project=w.source.parent)):
        with pytest.raises(InputError):
            w.client.prepare(replace(request, **change))
    narrow = w.client.prepare(request)
    wider = w.client.prepare(selection(w, span(item, 2, 4)))
    whole = w.client.prepare(replace(request, files=(w.source,), file_ranges=()))
    for field in ("adaptive_fingerprint", "plan_fingerprint", "intent_fingerprint"):
        assert len({getattr(plan, field) for plan in (narrow, wider, whole)}) == 3
    w.factory.assert_not_called()


def test_ranges_budget_uses_only_selected_lines_and_never_drops_them(workspace):
    w = workspace
    w.source.write_bytes(b"# " + b"X" * 3000 + b"\ndef sample(): return 4\n")
    index_sources(w)
    [item] = w.client.list_files(w.pid)
    request = selection(w, span(item, 2, 2))
    preview = w.client.prepare(request).plan
    assert preview.remaining_tokens > 0 and "XXXX" not in str(preview.messages)
    for oversized in (selection(w, span(item, 1, 1)), w.task):
        with pytest.raises(RequiredBudgetExceeded):
            w.client.run(oversized)
    w.factory.assert_not_called()
    assert not rows(w.db, "SELECT id FROM llm_requests")


@pytest.mark.parametrize("revoke", ["ignore", "unselected_line", "version"])
def test_ranges_recheck_before_send_and_register_failure(workspace, revoke):
    w = workspace
    item = indexed(w)
    request = selection(w, span(item, 3, 4))
    preview = w.client.prepare(request)

    def change(_):
        if revoke == "ignore":
            (w.source.parent / ".llmignore").write_text(w.source.name, encoding="utf-8")
        else:
            original = w.source.read_bytes()
            w.source.write_bytes(original.replace(b"42", b"43"))
            if revoke == "version":
                index_sources(w)
                w.source.write_bytes(original)

    with pytest.raises(ContextChanged):
        w.client.run(request, before_send=change)
    with pytest.raises(ContextChanged):
        w.client.verify_plan(request, preview)
    w.chat.assert_not_called()
    assert rows(w.db, "SELECT status,error_code FROM llm_requests") == [("FAILED", "context_changed")]
    assert not rows(w.db, "SELECT id FROM messages")


def test_ranges_stale_choice_not_reinterpreted(workspace):
    w = workspace
    item = indexed(w)
    task = selection(w, span(item, 3, 4))
    w.client.run(task)
    w.source.write_bytes(b"private = 1\n" + w.source.read_bytes())
    index_sources(w)
    for request in (task, selection(w)):
        with pytest.raises(InputError):
            w.client.prepare(request)
    assert not w.client.prepare(replace(task, file_ranges=(), explicit_selection=True)).plan.files
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_ranges_late_revocation_keeps_only_usage(workspace):
    w = workspace
    item = indexed(w)

    def revoke(*args, **kwargs):
        (w.source.parent / ".llmignore").write_text(item.path, encoding="utf-8")
        return replace(w.chat.return_value, content="Фрагмент: def sample(): return 10")

    w.chat.side_effect = revoke
    with pytest.raises(FileBlocked):
        w.client.run(selection(w, span(item, 3, 4)))
    w.chat.assert_called_once()
    assert not rows(w.db, "SELECT id FROM messages")
    assert rows(w.db, "SELECT status,error_code FROM llm_requests") == [("FAILED", "blocked_response")]
    assert rows(w.db, "SELECT outcome,actual_tokens FROM op_dispatches") == [("failed", 14)]


def test_ranges_search_cannot_expand_and_explicit_empty_allows_search(workspace):
    w = workspace
    item = indexed(w)
    with SearchIndex(w.db, base_dir=w.db.parent) as index:
        index.refresh(w.pid, all_sessions=True)
        hits = index.search(w.pid, "sample", session_id=w.sid, use_active=False).hits
    pin = next(hit.id for hit in hits if hit.path == item.path and hit.start_line < 4)
    request = replace(selection(w, span(item, 4, 4)), task="sample", search=True)
    result = w.client.run(request)
    assert "omitted" not in str(w.chat.call_args.args[0])
    decision = next(d for d in result.plan.search.decisions if d.chunk_id == pin)
    assert decision.reason == "outside_manual" and not decision.included and decision.explanation
    with pytest.raises(InputError):
        w.client.prepare(replace(request, search_pin=(pin,)))
    cleared = w.client.prepare(replace(request, explicit_selection=True, file_ranges=(), search_pin=(pin,)))
    assert not cleared.plan.files and any(d.included and d.pinned for d in cleared.plan.search.decisions)
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_ranges_accepted_uuid_replay_and_conflict(workspace):
    w = workspace
    item = indexed(w)
    core = Coordinator(w.client)
    draft = core.create_draft(project_id=w.pid, session_id=w.sid)
    request = replace(selection(w, span(item, 3, 4)), request_id=uuid4())
    options = dict(draft_id=draft["draft_id"], draft_revision=0, mode="full")
    preview = core.preview(request, **options)
    options.update(preview_id=preview["preview_id"], confirmed=True, session_revision=0)
    core.submit(request, **options)
    core.execute(request.request_id)
    assert w.chat.call_args.args[0] == preview["messages"]
    w.source.unlink()
    assert core.submit(request, **options)["status"] == "COMPLETED"
    with pytest.raises(CoordinationError, match="uuid_conflict"):
        core.submit(replace(request, file_ranges=[span(item, 2, 4)]), **options)
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_ranges_http_estimate_transport_sources_and_clear(workspace):
    from test_http_090 import API, accepted, address, draft, error, ok, opened, preview, scope, wait_for

    w = workspace
    item = indexed(w)
    fid = str(item.file_id)
    ranges = [dict(span(item, a, b), file_id=fid) for a, b in ((2, 4), (6, 7))]
    selection_data = dict(model="cloud", file_ids=[], file_ranges=ranges)
    estimate_request = dict(selection_data, project_id=str(w.pid))
    endpoint = API + "/files/estimate"
    with opened(w) as http:
        estimate = ok(http.post(endpoint, json=estimate_request))
        assert estimate["items"] == [{"file_id": fid, "path": item.path}]
        assert estimate["tokens"] > 0 and "omitted" not in str(estimate)
        assert not rows(w.db, "SELECT id FROM llm_requests")
        error(http.post(endpoint, json=dict(estimate_request, project_id=str(w.foreign))), 404)
        error(http.post(endpoint, json=dict(estimate_request, file_ids=[fid])), 422)
        for change, status in (({"sha256": "0" * 64}, 404), ({"end_line": 99}, 422)):
            altered = dict(estimate_request, file_ranges=[{**ranges[0], **change}])
            error(http.post(endpoint, json=altered), status)
        w.factory.assert_not_called()

        payload = dict(selection_data, task=w.task.task, include_history=False)
        body = draft(http, w, payload=payload, mode="full")
        info = preview(http, body)
        plan = info["plan"]
        assert plan["file_ranges"] == [[item.path, 2, 4], [item.path, 6, 7]]
        assert 0 < estimate["tokens"] <= plan["tokens_by_section"]["materials"]
        accepted(http, dict(body, preview_id=info["preview_id"], confirmed=True))
        assert wait_for(http, body)["status"] == "COMPLETED"
        assert w.chat.call_args.args[0] == plan["messages"]
        assert "omitted" not in str(plan["messages"])
        url = address(body) + "/sources"
        sources = ok(http.get(url, params=scope(w)))["sources"]
        assert sources == [dict(file_id=fid, path=item.path, start_line=a, end_line=b)
                           for a, b in ((2, 4), (6, 7))]

        cleared = draft(http, w, payload=dict(payload, file_ranges=[]))
        empty = preview(http, cleared)["plan"]
        assert empty["files"] == empty["file_ranges"] == []
        assert "return 10" not in str(empty["messages"])
        w.source.write_bytes(w.source.read_bytes().replace(b"42", b"43"))
        error(http.post(endpoint, json=estimate_request), 404)
        assert ok(http.get(url, params=scope(w)))["sources"] == []
        w.source.write_bytes(w.source.read_bytes().replace(b"43", b"42"))
        assert ok(http.get(url, params=scope(w)))["sources"] == sources
        (w.source.parent / ".llmignore").write_text(item.path, encoding="utf-8")
        error(http.post(endpoint, json=estimate_request), 404)
        assert ok(http.get(url, params=scope(w)))["sources"] == []
        w.chat.assert_called_once()
