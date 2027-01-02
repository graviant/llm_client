"""WEB15/17/41/44/59: транспорт событий и доставка без SQL и вызовов моделей."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from threading import Event, Lock
from uuid import uuid4

import pytest

from llm_client.web.dispatcher import Dispatcher
from llm_client.web.events import EventBuffer
from llm_client.web.pool import GenerationPool
from llm_client.web.subscriptions import subscribe
from test_application_090 import rows, workspace


def _frame(raw):
    assert raw.endswith(b"\n\n")
    fields = dict(line.split(": ", 1) for line in raw.decode().strip().splitlines())
    body = json.loads(fields["data"])
    assert fields["id"] == f"{body['stream_id']}:{body['seq']}"
    assert fields["event"] == body["type"]
    return body


def test_replay_includes_change_during_snapshot_and_excludes_duplicates():
    buf, key = EventBuffer(2), str(uuid4())
    first = buf.publish(key, "status", {"status": "PENDING"})
    cursor = buf.cursor(key)
    assert cursor == first.id
    during = buf.publish(key, "status", {"status": "RUNNING"})
    last = buf.publish(key, "done", {"status": "COMPLETED"})
    assert buf.replay(key, cursor) == (during, last)
    assert buf.replay(key, during.id) == (last,)
    assert buf.replay(key, last.id) == ()
    assert buf.replay(key, None)[0].type == "reset"


@pytest.mark.parametrize("value", ["", "abc", "{id}:-1", "{id}:1:2", "{id}:01",
                                   "{id}:2", "{id}:١", "{id}:1\n", "{id}:" + "1" * 5000])
def test_bad_cursor_does_not_change_others(value):
    buf, key = EventBuffer(), str(uuid4())
    event = buf.publish(key, "step_started", {"step": 1})
    reset, = buf.replay(key, value.format(id=event.stream_id))
    assert reset.type == "reset" and not reset.payload
    assert buf.replay(key) == (event,)


def test_eviction_restart_and_equal_sequence_numbers():
    buf = EventBuffer(max_operations=1)
    key, other = str(uuid4()), str(uuid4())
    old = buf.publish(key, "step_started")
    foreign = buf.publish(other, "status")
    new = buf.publish(key, "step_completed")
    restarted = EventBuffer()
    fresh = restarted.publish(key, "status")
    assert old.seq == new.seq == foreign.seq == fresh.seq == 1
    assert len({old.stream_id, new.stream_id, foreign.stream_id, fresh.stream_id}) == 4
    for stream, cursor in ((buf, old.id), (buf, foreign.id), (restarted, new.id)):
        reset, = stream.replay(key, cursor)
        assert reset.type == "reset" and reset.operation_id == key and not reset.payload


def test_payload_is_frozen_and_does_not_carry_provider_text():
    buf, key = EventBuffer(), str(uuid4())
    private = "PRIVATE_RESPONSE"
    assert buf.publish(key, "delta", {"text": private}) is None
    assert buf.publish(key, "reset", {"text": private}) is None
    data = {"text": private, "status": private, "step": [private], "attempt": True,
            "input_tokens": 0, "output_tokens": None, "reasoning": private, "secret": private}
    event = buf.publish(key, "usage", data)
    data["input_tokens"] = 500
    assert event.payload == {"input_tokens": 0, "output_tokens": None}
    with pytest.raises(TypeError):
        event.payload["input_tokens"] = 1
    buf.publish(key, "error", {"status": "FAILED", "answer": private})
    assert private not in repr(buf.replay(key))
    assert private.encode() not in b"".join(item.encode() for item in buf.replay(key))


def test_parallel_publish_preserves_contiguous_order():
    buf, key = EventBuffer(), str(uuid4())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: buf.publish(key, "progress", {"step": n}), range(100)))
    events = buf.replay(key)
    assert [e.seq for e in events] == list(range(1, 101))
    assert {e.payload["step"] for e in events} == set(range(100))
    assert {e.type for e in events} == {"status"}


def test_slow_subscriber_and_disconnect_do_not_block_generation():
    async def scenario():
        buf, key = EventBuffer(2), str(uuid4())
        gone = subscribe(buf, key)
        assert (await anext(gone)).startswith(b":")
        await gone.aclose()
        buf.publish(key, "status", {"status": "RUNNING"})
        slow = subscribe(buf, key)
        assert _frame(await anext(slow))["seq"] == 1
        buf.publish(key, "step_started")
        buf.publish(key, "step_completed")
        cursor = buf.cursor(key)
        end = buf.publish(key, "done")
        assert [_frame(item)["type"] async for item in slow] == ["reset"]
        assert [item async for item in subscribe(buf, key, cursor)] == [end.encode()]
        assert [item async for item in subscribe(buf, key, end.id, True)] == []
        lost = subscribe(EventBuffer(), key, terminal=True)
        assert [_frame(item)["type"] async for item in lost] == ["reset"]

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_suspended_subscriber_never_flushes_previous_generation():
    async def scenario():
        buf, key = EventBuffer(max_operations=1), str(uuid4())
        buf.publish(key, "status")
        buf.publish(key, "usage")
        stream = subscribe(buf, key)
        first = _frame(await anext(stream))
        buf.publish(str(uuid4()), "status")
        new = buf.publish(key, "done")
        reset, = [_frame(item) async for item in stream]
        assert reset["type"] == "reset"
        assert reset["stream_id"] == new.stream_id != first["stream_id"]

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_pool_refuses_duplicate_and_has_no_hidden_backlog():
    entered, release = Event(), Event()
    calls = []

    def execute(key):
        calls.append(key)
        entered.set()
        release.wait(5)

    pool = GenerationPool(execute, 2)
    first, second, third = (str(uuid4()) for _ in range(3))
    try:
        assert pool.offer(first) and entered.wait(3)
        assert not pool.offer(first)
        assert pool.offer(second)
        assert not pool.offer(third)
    finally:
        release.set()
        pool.close()
    assert calls == [first, second]
    assert not pool.offer(third)


def test_dispatcher_recovers_missed_wakeup_and_scans_when_full(caplog):
    # Два исполнителя на барьере. Десять ожидающих известны только ядру.
    keys = [str(uuid4()) for _ in range(12)]
    lock, ready, scanned, release, complete = Lock(), Event(), Event(), Event(), Event()
    waiting = []
    calls = []
    scans = 0

    def pending():
        nonlocal scans
        with lock:
            scans += 1
            if scans == 1:
                raise RuntimeError("PRIVATE_RESPONSE")
            if scans == 2:
                ready.set()
            if len(calls) == 2 and len(waiting) == 10:
                scanned.set()
            return waiting * 2

    def execute(key):
        with lock:
            if key not in waiting:
                return  # Условный захват ядра мог проиграть отмене после обхода.
            waiting.remove(key)
            calls.append(key)
            if len(calls) == 11:
                complete.set()
        release.wait(5)

    dispatcher = Dispatcher(pending, execute, interval=0.01)
    dispatcher.start()
    try:
        assert ready.wait(3)
        with lock:
            waiting.extend(keys)  # Нет notify после приёма.
        assert scanned.wait(3)
        with lock:
            assert set(calls) == set(keys[:2])
            waiting.remove(keys[-1])  # Ядро сняло ожидающее задание до захвата.
        dispatcher.notify()
        release.set()
        assert complete.wait(3)
    finally:
        release.set()
        dispatcher.close()
    assert len(calls) == 11 and set(calls) == set(keys[:-1])
    assert "PRIVATE_RESPONSE" not in caplog.text
    assert not waiting


def test_stale_delivery_after_cancel_cannot_bypass_core_claim():
    key = str(uuid4())
    copied, cancelled, delivered = Event(), Event(), Event()
    calls = []

    def pending():
        if copied.is_set():
            return []
        copied.set()
        cancelled.wait(5)
        return [key]

    def execute(identifier):
        if not cancelled.is_set():
            calls.append(identifier)
        delivered.set()

    dispatcher = Dispatcher(pending, execute)
    dispatcher.start()
    try:
        assert copied.wait(3)
        cancelled.set()
        assert delivered.wait(3)
    finally:
        cancelled.set()
        dispatcher.close()
    assert not calls


def test_failed_executor_releases_slot_without_transport_retry(caplog):
    first, second = str(uuid4()), str(uuid4())
    accepted, finished = Event(), Event()
    calls = []

    def pending():
        if accepted.is_set():
            return [] if finished.is_set() else [second]
        return [first]

    def execute(identifier):
        calls.append(identifier)
        if identifier == first:
            accepted.set()
            raise RuntimeError("PRIVATE_PROVIDER_DETAIL")
        finished.set()

    dispatcher = Dispatcher(pending, execute, workers=1, interval=0.01)
    dispatcher.start()
    try:
        assert finished.wait(3)
    finally:
        dispatcher.close()
    assert calls == [first, second]
    assert "PRIVATE_PROVIDER_DETAIL" not in caplog.text


def test_web59_resume_observed_before_queued_notification():
    async def scenario():
        key, buffer = str(uuid4()), EventBuffer()
        previous = buffer.publish(key, "error", {"generation": 1, "status": "UNKNOWN"})
        stream = subscribe(buffer, key, generation=2)
        assert (await anext(stream)).startswith(b":")
        assert buffer.publish(key, "error", {"generation": 1}) is None
        queued = buffer.publish(key, "status", {"generation": 2, "status": "QUEUED"})
        assert previous.seq == queued.seq == 1
        assert previous.stream_id != queued.stream_id
        assert buffer.replay(key, previous.id)[0].type == "reset"
        assert buffer.replay(key, generation=1)[0].type == "reset"
        done = buffer.publish(key, "done", {"generation": 2})
        assert buffer.publish(key, "status", {"generation": 2}) is None
        assert [frame async for frame in stream] == [queued.encode(), done.encode()]

    asyncio.run(asyncio.wait_for(scenario(), 3))


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web23_graceful_shutdown_unclaimed(workspace, monkeypatch):
    from llm_client.coordination import Coordinator
    from test_http_090 import accepted, draft, opened, wait_for

    w = workspace
    coordinator = Coordinator(w.client)
    monkeypatch.setattr(coordinator, "pending", lambda: [])
    with opened(w, coordinator=coordinator) as http:
        body = draft(http, w)
        accepted(http, body)
        assert not wait_for(http, body, terminal=False)["terminal"]
    with opened(w) as http:
        state = wait_for(http, body, terminal=False)
        assert state["terminal"] and state["started_at"] is None
        assert (state["status"], state["error_code"]) == ("INTERRUPTED", "before_send")
        assert not rows(w.db, "SELECT 1 FROM op_intervals WHERE finished_at IS NULL")
        assert not rows(w.db, "SELECT 1 FROM op_dispatches")
        w.chat.assert_not_called()
        other = draft(http, w)
        accepted(http, other)
        assert wait_for(http, other)["status"] == "COMPLETED"
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web59_same_server_resume_replaces_old_terminal(workspace):
    from test_http_090 import accepted, address, answer, chain_data, confirmed, draft, opened, scope, wait_for

    w = workspace
    chain_data(w)
    digest = sha256(b"candidate").hexdigest()
    verdict = dict(candidate_sha256=digest, verdict="approved", violations=[], recommendations=[])
    w.chat.side_effect = [TimeoutError(), answer(json.dumps(verdict))]
    with opened(w) as http:
        body = draft(http, w, kind="review", payload=dict(task="Проверка", candidate="candidate",
                                                         criteria=["Условие"], model="local"))
        accepted(http, confirmed(http, body, "/reviews/preview"), "/reviews")
        old = wait_for(http, body, "/reviews")
        assert old["status"] == "UNKNOWN"
        path = address(body, "/reviews")
        command = dict(**scope(w), review_revision=old["review_revision"], command_id=str(uuid4()),
                       candidate_sha256=digest, retry_unknown=True, attempt_id=old["unknown_attempt_id"])
        assert http.post(path + "/resume", json=command).status_code == 202
        final = wait_for(http, body, "/reviews")
        assert final["generation"] == 2 and final["model_status"] == "APPROVED"
        events = http.get(path + "/events", params=scope(w))
        frames = [json.loads(s[6:]) for s in events.text.splitlines() if s.startswith("data: ")]
        assert frames[0]["payload"]["status"] == "QUEUED"
        assert frames[-1]["type"] == "done" and not any(e["type"] == "error" for e in frames)
        assert frames[0]["stream_id"] != old["cursor"].split(":")[0]
        reset = http.get(path + "/events", params=scope(w), headers={"Last-Event-ID": old["cursor"]})
        assert "event: reset" in reset.text and "event: done" not in reset.text
        assert w.chat.call_count == 2
