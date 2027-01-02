"""Журнал на временных Б+ и В+: реальные транзакции без сетевого транспорта."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import pytest

from llm_client.coordination import Coordinator, CoordinationError
from test_application_090 import workspace, rows


pytestmark = pytest.mark.parametrize("workspace", ["coord_0005", "coord_0006"], indirect=True)


def start(w, **kwargs):
    c = Coordinator(w.client, **kwargs)
    scope = dict(project_id=w.pid, session_id=w.sid)
    draft = c.create_draft(**scope)
    request = replace(w.task, request_id=uuid4())
    fields = dict(draft_id=draft["draft_id"], draft_revision=0)
    return c, request, scope, fields


def test_web13_web14_web49_web60(workspace):
    w = workspace
    times = [datetime.now(timezone.utc)]
    c, req, scope, kw = start(w, now=lambda: times[0])
    kw["mode"] = "full"
    view = c.preview(req, **kw)
    assert view["messages"] and not w.chat.called
    kw.update(session_revision=0, preview_id=view["preview_id"], confirmed=True)
    times[0] = view["expires_at"]
    with pytest.raises(CoordinationError, match="preview_expired"):
        c.submit(req, **kw)
    kw["preview_id"] = c.preview(req, mode="full", draft_id=kw["draft_id"], draft_revision=0)["preview_id"]
    gate = Barrier(2)

    def submit():
        gate.wait(5)
        return c.submit(req, **kw)

    with ThreadPoolExecutor(2) as pool:
        replies = [pool.submit(submit) for _ in range(2)]
        assert {f.result(10)["status"] for f in replies} == {"PENDING"}
    assert c.pending() == [str(req.request_id)]
    with pytest.raises(CoordinationError, match="session_busy"):
        w.client.run(w.task)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(c.execute, [req.request_id] * 2))
    snapshot = c.status(req.request_id, **scope)
    assert snapshot["status"] == "COMPLETED", snapshot
    assert snapshot["answer"] == "Ответ" and snapshot["terminal"]
    assert snapshot["session_revision"] == 1
    assert w.chat.call_count == 1
    assert rows(w.db, "SELECT count(*) FROM messages") == [(2,)]
    assert rows(w.db, "SELECT outcome,ordinal FROM op_dispatches") == [("completed", 1)]
    assert not rows(w.db, "SELECT * FROM op_model_slots")
    times[0] += timedelta(hours=1)
    w.source.unlink()
    restart = Coordinator(w.client)
    assert restart.submit(req, **kw)["answer"] == "Ответ"
    with pytest.raises(CoordinationError, match="uuid_conflict"):
        restart.submit(replace(req, task="Иная задача"), **kw)
    with pytest.raises(CoordinationError, match="not_found"):
        restart.status(req.request_id, project_id=w.pid, session_id=w.second)


def test_web11_web47_web54(workspace):
    w = workspace
    c, req, scope, kw = start(w)
    did = kw["draft_id"]
    c.preview(req, **kw)
    with pytest.raises(CoordinationError, match="uuid_conflict"):
        c.cancel_preparation(uuid4(), **scope, **kw)
    c.edit_draft(did, 0, **scope)
    with pytest.raises(CoordinationError, match="draft_changed"):
        c.edit_draft(did, 0, **scope)
    kw["draft_revision"] = 1
    with pytest.raises(CoordinationError, match="confirmation_required"):
        c.submit(req, session_revision=0, mode="simple", **kw)
    for coordinator in (c, Coordinator(w.client)):
        assert coordinator.cancel_preparation(req.request_id, **scope, **kw)["status"] == "preparation_cancelled"
        with pytest.raises(CoordinationError, match="preparation_cancelled"):
            coordinator.submit(req, session_revision=0, **kw)
    assert not rows(w.db, "SELECT * FROM op_roots")
    assert not rows(w.db, "SELECT * FROM llm_requests")
    c, req, scope, kw = start(w)
    c.submit(req, session_revision=0, **kw)
    w.source.write_bytes(b"new = 42")
    c.execute(req.request_id)
    assert c.status(req.request_id, **scope)["error_code"] == "context_changed"
    assert not w.chat.called


@pytest.mark.parametrize("delay", [2.999, 3, 3.001])
def test_web51_web54_deadline(workspace, delay):
    w = workspace
    times = [datetime.now(timezone.utc)]
    c, req, scope, kw = start(w, now=lambda: times[0], queue_timeout=3, execution_timeout=1)
    c.submit(req, session_revision=0, **kw)
    times[0] += timedelta(seconds=delay)
    c.execute(req.request_id)
    result = c.status(req.request_id, **scope)
    if delay < 3:
        assert result["status"] == "COMPLETED" and result["queue_ms"] == 2999
        assert w.chat.call_count == 1
        return
    assert result["error_code"] == "queue_timeout" and result["started_at"] is None
    assert not c.pending()
    c, req, scope, kw = start(w)
    c.submit(req, session_revision=0, **kw)
    assert c.cancel_preparation(req.request_id, **scope, **kw)["status"] == "CANCELLED"
    c.execute(req.request_id)
    assert not w.chat.called


@pytest.mark.parametrize("point", ["before", "accepted", "claimed"])
def test_web21_web41_commit_receipt(workspace, monkeypatch, point):
    from llm_client.storage.unit_of_work import ManagedUnitOfWork
    w = workspace
    c, req, scope, kw = start(w)
    commit = ManagedUnitOfWork.commit
    failures = []

    def fail_once(work):
        receipt = work.requests.db.info.get("interval_receipt")
        if receipt and not failures and (receipt["holder"] is not None) == (point == "claimed"):
            failures.append(point)
            if point != "before":
                commit(work)
            raise OSError("искусственный обрыв")
        commit(work)

    def offline(*args):
        raise OSError("подписчик отключён")

    c.publish = offline
    monkeypatch.setattr(ManagedUnitOfWork, "commit", fail_once)
    if point == "before":
        with pytest.raises(OSError):
            c.submit(req, session_revision=0, **kw)
        for table in ("op_roots", "op_intervals", "op_bindings", "op_ids", "llm_requests"):
            assert not rows(w.db, f"SELECT * FROM {table}")
        assert not c.pending() and not w.chat.called
    assert c.submit(req, session_revision=0, **kw)["status"] == "PENDING"
    assert c.pending() == [str(req.request_id)]
    c.execute(c.pending()[0])
    c.execute(req.request_id)
    assert failures == [point] and w.chat.call_count == 1
    assert c.status(req.request_id, **scope)["answer"] == "Ответ"
    assert not rows(w.db, "SELECT * FROM op_intervals WHERE finished_at IS NULL")


@pytest.mark.parametrize("winner", ["cancel", "accept"])
def test_web54_ordered_commit(workspace, monkeypatch, winner):
    w = workspace
    c, req, scope, kw = start(w)
    entered, release = Event(), Event()
    name = "_prepare" if winner == "cancel" else "_seal"
    original = getattr(c, name)

    def gate(*args, **kwargs):
        value = original(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        return value

    monkeypatch.setattr(c, name, gate)
    with ThreadPoolExecutor(2) as pool:
        submit = pool.submit(c.submit, req, session_revision=0, **kw)
        try:
            assert entered.wait(10)
            cancel = pool.submit(c.cancel_preparation, req.request_id, **scope, **kw)
            if winner == "cancel":
                assert cancel.result(10)["status"] == "preparation_cancelled"
        finally:
            release.set()
        if winner == "cancel":
            with pytest.raises(CoordinationError, match="preparation_cancelled"):
                submit.result(10)
            assert not rows(w.db, "SELECT * FROM op_roots")
        else:
            assert submit.result(10)["status"] in ("PENDING", "CANCELLED")
            assert cancel.result(10)["status"] == "CANCELLED"
    restart = Coordinator(w.client)
    assert restart.cancel_preparation(req.request_id, **scope, **kw)["terminal"]
    c.execute(req.request_id)
    assert not w.chat.called and not c.pending()
    assert not rows(w.db, "SELECT * FROM op_intervals WHERE finished_at IS NULL")


def test_web52_late_answer(workspace):
    w = workspace
    c, req, scope, kw = start(w)
    arrived, release = Event(), Event()

    def model(messages):
        arrived.set()
        assert release.wait(10)
        return w.chat.return_value

    w.chat.side_effect = model
    c.submit(req, session_revision=0, **kw)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(c.execute, req.request_id)
        try:
            assert arrived.wait(5)
            state = c.cancel(req.request_id, **scope)
            assert state["cancel_requested"] and not state["terminal"]
            assert rows(w.db, "SELECT count(*) FROM op_model_slots") == [(1,)]
        finally:
            release.set()
        job.result(5)
    assert c.status(req.request_id, **scope)["answer"] == "Ответ"
    assert w.chat.call_count == 1


def test_web31_web58_recovery(workspace, monkeypatch):
    w = workspace
    c, req, scope, kw = start(w)
    c.submit(req, session_revision=0, **kw)
    restart = Coordinator(w.client)
    assert not restart.recover()
    monkeypatch.setattr("llm_client.coordination._lost", lambda pid, start: True)
    assert restart.recover() == [req.request_id]
    assert not restart.recover()
    assert restart.status(req.request_id, **scope)["error_code"] == "before_send"
    c.execute(req.request_id)
    assert not w.chat.called
    w.client.run(w.task)
    assert w.chat.call_count == 1
    assert rows(w.db, "SELECT count(*) FROM op_intervals WHERE finished_at IS NULL") == [(0,)]


@pytest.mark.parametrize("point", ["queued", "dispatch", "provider", "before_commit", "after_commit"])
def test_web23_web41_web42_web43_process_loss(workspace, point):
    """Реальная потеря процесса, включая ответ в памяти до фиксации пары."""
    w = workspace
    program = """
from pathlib import Path
from uuid import UUID
import os, sys
from unittest.mock import Mock
import tiktoken
from sqlalchemy import event
from sqlalchemy.orm import Session
from llm_client import LLMClient, TaskRequest
from llm_client.coordination import Coordinator
from llm_client.providers.base import ChatResult, Usage
from llm_client.operation_journal import Lease
from llm_client.settings import profiles
path, pid, sid, rid, point = sys.argv[1:]
path = Path(path)
pid, sid, rid = map(UUID, (pid, sid, rid))
profiles.ROOT = path.parent
profiles.load_dotenv = Mock()
tiktoken.get_encoding = Mock(return_value=Mock(encode_ordinary=list))
def crash():
    os._exit(75)
def chat(messages):
    if point == 'provider':
        crash()
    return ChatResult('Сохранённое решение', 'stop', Usage(4, 2, 6))
def stop_at_commit(db):
    if rid in db.info.get('completed', ()):
        crash()
if point in ('before_commit', 'after_commit'):
    event.listen(Session, point, stop_at_commit)
if point == 'dispatch':
    original = Lease.dispatch
    def marked(self, *args):
        original(self, *args)
        crash()
    Lease.dispatch = marked
with LLMClient(path.parent, database=path, provider_factory=lambda p: Mock(chat=chat)) as client:
    c = Coordinator(client)
    draft = c.create_draft(project_id=pid, session_id=sid)
    task = TaskRequest('Синтетика', model='local', request_id=rid, project_id=pid, session_id=sid)
    c.submit(task, draft_id=draft['draft_id'], draft_revision=0, session_revision=0)
    if point == 'queued':
        crash()
    c.execute(rid)
"""
    rid = uuid4()
    outcome = subprocess.run([sys.executable, "-B", "-W", "error", "-c", program,
                              str(w.db), str(w.pid), str(w.sid), str(rid), point],
                             cwd=Path(__file__).resolve().parents[1], timeout=30)
    assert outcome.returncode == 75
    c = Coordinator(w.client)
    assert c.recover() == ([] if point == "after_commit" else [rid])
    assert not c.recover() and not c.pending()
    snapshot = c.status(rid, project_id=w.pid, session_id=w.sid)
    history = w.client.list_messages(w.pid, w.sid)
    if point == "after_commit":
        assert len(history) == 2 and history[-1].content == snapshot["answer"] == "Сохранённое решение"
        assert snapshot["status"] == "COMPLETED"
    else:
        assert not history and snapshot["status"] == "INTERRUPTED"
        assert snapshot["error_code"] == ("before_send" if point == "queued" else "outcome_unknown")
        assert bool(snapshot["unknown_attempt_id"]) == (point != "queued")
    assert not rows(w.db, "SELECT * FROM op_model_slots")
    assert not w.factory.called


@pytest.mark.parametrize("change", ["none", "cancel", "source"])
def test_web57_real_adapter_with_synthetic_429(workspace, monkeypatch, change):
    from test_http_429 import error
    from llm_client.providers.openai_compat import OpenAICompatProvider
    from unittest.mock import Mock
    from types import SimpleNamespace

    w = workspace
    c, req, scope, kw = start(w)
    calls = []

    def create(**params):
        calls.append(params)
        if len(calls) == 1:
            raise error({}, "0")
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Готово"), finish_reason="stop")], usage=None)

    def between(delay):
        if change == "cancel":
            c.cancel(req.request_id, **scope)
        elif change == "source":
            w.source.write_bytes(b"def sample():\n    return 20\n")

    sdk = Mock()
    sdk.chat.completions.create = create
    monkeypatch.setattr("llm_client.providers.openai_compat.OpenAI", lambda **kwargs: sdk)
    monkeypatch.setattr("llm_client.providers.retry.time.sleep", between)
    w.client._provider_factory = OpenAICompatProvider
    c.submit(req, session_revision=0, **kw)
    c.execute(req.request_id)
    expected = dict(none="COMPLETED", cancel="CANCELLED", source="FAILED")
    assert c.status(req.request_id, **scope)["status"] == expected[change]
    assert len(calls) == (2 if change == "none" else 1)
    attempts = rows(w.db, "SELECT outcome FROM op_dispatches ORDER BY ordinal")
    assert attempts == [("rate_limited",)] + ([("completed",)] if change == "none" else [])
    assert not rows(w.db, "SELECT * FROM op_model_slots")


@pytest.mark.parametrize("mutate", [False, True])
def test_web45_sync_delayed_local_slot(workspace, monkeypatch, mutate):
    from llm_client.operation_journal import Lease
    from llm_client.file_policy import ContextChanged
    import os
    w = workspace
    original = Lease.acquire

    def delayed(lease, profile):
        lease.waited = True
        stamp = w.source.stat()
        if mutate:
            w.source.write_bytes(w.source.read_bytes().replace(b"10", b"11"))
            os.utime(w.source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        original(lease, profile)

    monkeypatch.setattr(Lease, "acquire", delayed)
    if mutate:
        with pytest.raises(ContextChanged):
            w.client.run(w.task)
        assert not w.chat.called
        assert rows(w.db, "SELECT status,error_code FROM llm_requests") == [("FAILED", "context_changed")]
    else:
        w.client.run(w.task)
        assert w.chat.call_count == 1
    assert not rows(w.db, "SELECT * FROM op_model_slots")


def test_web58_reserve_replaced_by_fact_once(workspace, monkeypatch):
    from llm_client.operation_journal import remaining
    w = workspace
    c, req, scope, kw = start(w)
    monkeypatch.setattr("llm_client.operations.plan_upper_bound", lambda plan: (70, 60))
    w.chat.side_effect = TimeoutError()
    c.submit(req, session_revision=0, limit_nano=100, **kw)
    c.execute(req.request_id)
    rid = req.request_id
    state = c.status(rid, **scope)
    assert state["terminal"] and state["reserved_cost_usd_nano"] == 60
    attempt = state["unknown_attempt_id"]
    with c.transaction(False) as (_, db):
        assert remaining(db, rid, 100) == 40
    assert c.reconcile_attempt(rid, attempt, actual_cost=35, **scope)
    assert not c.reconcile_attempt(rid, attempt, actual_cost=35, **scope)
    with pytest.raises(CoordinationError, match="usage_conflict"):
        c.reconcile_attempt(rid, attempt, actual_cost=1, **scope)
    with c.transaction(False) as (_, db):
        assert remaining(db, rid, 100) == 65


def test_web19_running_event_sees_committed_request(workspace):
    """При первом RUNNING подписчик уже видит тот же статус в отдельной транзакции."""
    c, req, scope, kw = start(workspace)
    snapshots = []

    def observe(rid, event, payload):
        if event == "status" and payload["status"] == "RUNNING":
            snapshots.append(c.status(req.request_id, **scope)["status"])

    c.publish = observe
    c.submit(req, session_revision=0, **kw)
    c.execute(req.request_id)
    assert snapshots and set(snapshots) == {"RUNNING"}
    assert c.status(req.request_id, **scope)["status"] == "COMPLETED"
