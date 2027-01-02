"""Интеграция HTTP, координатора и SQLite. Только синтетический провайдер."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from threading import Barrier, Event
from time import monotonic
from uuid import UUID, uuid4
from unittest.mock import patch

import pytest
import yaml
from typer.testing import CliRunner

from llm_client import cli, run_cli, workflow
from llm_client.coordination import Coordinator
from llm_client.providers.base import ChatResult, Usage
from test_application_090 import history, index_sources, rows, workspace


pytest.importorskip("fastapi")
pytest.importorskip("jinja2")
pytest.importorskip("uvicorn")
from llm_client.web.app import create_app
from test_web_090 import API, ORIGIN, Page, browser, error, ok


@contextmanager
def opened(w, **options):
    app = create_app(w.client, **options)
    with browser(app) as http:
        http.headers.update({"Origin": ORIGIN, "X-CSRF-Token": Page(http.get("/")).token()})
        yield http


def scope(w, sid=None):
    return {"project_id": str(w.pid), "session_id": str(sid or w.sid)}


def draft(http, w, *, sid=None, task="Разбор", model="local", kind="request", payload=None, mode="simple",
          **options):
    pair = scope(w, sid)
    payload = {"task": task, "model": model} if payload is None else payload
    response = http.post(API + "/drafts", json={**pair, "kind": kind, "payload": payload,
                                              "mode": mode, **options})
    assert response.status_code in (200, 201), response.text
    data = response.json()
    return {**pair, "draft_id": data["draft_id"], "draft_revision": data["draft_revision"],
            "operation_id": str(uuid4()), "session_revision": data["session_revision"],
            "payload": payload, "mode": mode, **options}


def preview(http, body, path="/preview"):
    return ok(http.post(API + path, json={k: v for k, v in body.items() if k != "session_revision"}))


def confirmed(http, body, path="/preview"):
    plan = preview(http, body, path)
    return {**body, "preview_id": plan["preview_id"], "confirmed": True,
            "session_revision": plan["session_revision"]}


def accepted(http, body, path="/requests"):
    response = http.post(API + path, json=body)
    assert response.status_code == 202, response.text
    data = response.json()
    assert data["operation_id"] == body["operation_id"]
    return data


def address(body, path="/requests"):
    return API + path + "/" + body["operation_id"]


def wait_for(http, body, path="/requests", *, terminal=True):
    limit = monotonic() + 10
    while True:
        pair = {key: body[key] for key in ("project_id", "session_id")}
        status = ok(http.get(address(body, path), params=pair))
        if not terminal or status["terminal"]:
            return status
        assert monotonic() < limit, status
        Event().wait(0.02)


def published(coordinator):
    """Статус уже может быть зафиксирован, когда заключительное событие ещё не опубликовано."""
    ready, publish = Event(), coordinator.publish

    def observe(rid, kind, values):
        publish(rid, kind, values)
        if kind in {"done", "error"}:
            ready.set()

    coordinator.publish = observe
    return ready


def race(*actions):
    barrier = Barrier(len(actions), timeout=8)

    def enter(action):
        barrier.wait()
        return action()

    with ThreadPoolExecutor(max_workers=len(actions)) as workers:
        return list(workers.map(enter, actions))


@pytest.mark.parametrize("workspace", ["coord_0005", "coord_0006"], indirect=True)
def test_web13_web14_web18_web31_web46_accepted_once_after_restart(workspace):
    w = workspace
    index_sources(w)
    [item] = w.client.list_files(w.pid)
    with opened(w) as http:
        body = draft(http, w, payload={"task": w.task.task, "model": "local", "file_ids": [str(item.file_id)]})
        post = lambda: http.post(API + "/requests", json=body)
        replies = race(post, post)
        assert all(r.status_code in {200, 202} for r in replies), [r.text for r in replies]
        assert any(r.status_code == 202 for r in replies)
        assert all(r.json()["operation_id"] == body["operation_id"] for r in replies)
        final = wait_for(http, body)
        assert final["status"] == "COMPLETED" and final["answer"] == "Ответ"
        assert "return 10" in str(w.chat.call_args.args[0])
        assert len(w.client.list_messages(w.pid, w.sid)) == 2
        assert len(rows(w.db, "SELECT * FROM op_dispatches")) == 1
        sources = address(body) + "/sources"
        [saved] = ok(http.get(sources, params=scope(w)))["sources"]
        assert saved["file_id"] == str(item.file_id)
    w.source.unlink()
    w.config.unlink()
    with opened(w) as http:
        assert wait_for(http, body)["answer"] == "Ответ"
        assert ok(http.get(sources, params=scope(w)))["sources"] == []
        error(http.get(sources, params=scope(w, w.second)), 404)
        assert ok(http.post(API + "/requests", json=body))["status"] == "COMPLETED"
        altered = {**body, "payload": {**body["payload"], "task": "Иное намерение"}}
        error(http.post(API + "/requests", json=altered), 409)
        error(http.get(address(body), params=scope(w, w.second)), 404)
        error(http.post(address(body) + "/cancel", json=scope(w, w.second)), 404)
        error(http.get(address(body) + "/events", params=scope(w, w.second)), 404)
        error(http.get(address(body) + "/export", params=scope(w, w.second)), 404)
        state = run_cli.main(["--project-id", str(w.pid), "--session-id", str(w.sid),
                              "--request-id", body["operation_id"]], client=w.client)
        assert state.status.value == "COMPLETED"
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web04_web29_web49_create_rename_and_read_scope(workspace):
    w = workspace
    with opened(w) as http:
        url = f"{API}/projects/{w.pid}/sessions"
        created = http.post(url, json={"title": "Новый"})
        assert created.status_code in {200, 201}
        sid = created.json()["id"]
        update = {"project_id": str(w.pid), "title": "Уточнённый",
                  "expected_revision": 0, "expected_title": "Новый"}
        session = f"{API}/sessions/{sid}"
        error(http.patch(session, json={**update, "project_id": str(w.foreign)}), 404)
        assert ok(http.patch(session, json=update))["title"] == "Уточнённый"
        error(http.patch(session, json={**update, "title": "Затереть"}), 409)
        assert {s["id"]: s["title"] for s in ok(http.get(url))["items"]} == {
            sid: "Уточнённый", str(w.sid): "Первый", str(w.second): "Второй"}
        assert not w.client.list_messages(w.pid, sid)
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web47_two_tabs_one_edit_and_discard(workspace):
    w = workspace
    with opened(w) as http:
        first = draft(http, w)
        second = draft(http, w)
        assert second["draft_id"] != first["draft_id"]
        url = API + "/drafts/" + first["draft_id"]
        where = {**scope(w), "kind": "request"}
        common = {**where, "draft_revision": first["draft_revision"]}

        def edit(text):
            return http.patch(url, json={**common, "payload": {**first["payload"], "task": text}})

        results = race(lambda: edit("Левый"), lambda: edit("Правый"))
        assert sorted(r.status_code for r in results) == [200, 409]
        loser = next(r for r in results if r.status_code == 409)
        assert error(loser, 409)["code"] == "draft_changed"
        fresh = ok(http.get(url, params=where))
        assert fresh["draft_revision"] == first["draft_revision"] + 1
        assert fresh["payload"]["task"] in {"Левый", "Правый"}
        assert ok(http.get(API + "/drafts/" + second["draft_id"], params=where))["payload"]["task"] == "Разбор"
        error(http.get(url, params={**where, "session_id": str(w.second)}), 404)
        error(http.post(API + "/requests", json=first), 409)
        closed = http.request("DELETE", url, json={**where, "draft_revision": fresh["draft_revision"]})
        assert closed.status_code in {200, 204}
        error(http.post(API + "/requests", json={**first, "draft_revision": fresh["draft_revision"],
                                                 "payload": fresh["payload"]}), 409)
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web54_cancel_before_post_and_later_replay(workspace):
    w = workspace
    with opened(w) as http:
        body = draft(http, w)
        cancel = API + "/drafts/" + body["draft_id"] + "/cancel-preparation"
        stop = {**scope(w), "kind": "request", "operation_id": body["operation_id"],
                "draft_revision": body["draft_revision"]}
        error(http.post(cancel, json={**stop, "session_id": str(w.second)}), 404)
        for _ in range(2):
            assert http.post(cancel, json=stop).status_code == 200
    with opened(w) as http:
        assert error(http.post(API + "/requests", json=body), 409)["code"] == "preparation_cancelled"
    assert rows(w.db, "SELECT outcome FROM op_bindings") == [("preparation_cancelled",)]
    for table in ("op_roots", "op_intervals", "op_dispatches", "llm_requests", "messages"):
        assert not rows(w.db, f"SELECT * FROM {table}")
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web11_web33_web45_web60_same_size_and_time_conflict(workspace):
    w = workspace
    index_sources(w)
    [item] = w.client.list_files(w.pid)
    with opened(w) as http:
        body = draft(http, w, mode="full", payload={"task": "Тест", "model": "local",
                                                   "file_ids": [str(item.file_id)]})
        before = history(w.db)
        error(http.post(API + "/requests", json=body), 409)
        verified = confirmed(http, body)
        assert history(w.db) == before
        stat = w.source.stat()
        w.source.write_bytes(w.source.read_bytes().replace(b"10", b"20"))
        os.utime(w.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert w.source.stat().st_mtime_ns == stat.st_mtime_ns and w.source.stat().st_size == stat.st_size
        index_sources(w)
        error(http.post(API + "/requests", json=verified), 409)
        error(http.post(API + "/requests", json={**body, "mode": "simple"}), 409)
        error(http.post(API + "/preview", json={k: v for k, v in body.items()
                                               if k != "session_revision"}), 404)
        assert history(w.db) == before
        w.factory.assert_not_called()
        [changed] = w.client.list_files(w.pid)
        body["payload"]["file_ids"] = [str(changed.file_id)]
        patch = {key: body[key] for key in ("draft_revision", "payload", "mode")}
        refreshed = ok(http.patch(API + "/drafts/" + body["draft_id"], json={**scope(w), **patch}))
        body["draft_revision"] = refreshed["draft_revision"]
        current = confirmed(http, body)
        assert current["preview_id"] != verified["preview_id"]
        accepted(http, current)
        assert wait_for(http, current)["status"] == "COMPLETED"
        assert "return 20" in str(w.chat.call_args.args[0])
        w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web15_web19_web21_web22_queue_and_cancellation(workspace):
    w = workspace
    another = w.client.create_session(w.pid).id
    entered, release = Event(), Event()

    def slow(messages, **options):
        entered.set()
        assert release.wait(15)
        return ChatResult("Готово", "stop", Usage(10, 4, 14))

    w.chat.side_effect = slow
    with opened(w, workers=1, waiting=1) as http:
        try:
            first = draft(http, w)
            accepted(http, first)
            assert entered.wait(5)
            assert wait_for(http, first, terminal=False)["status"] == "RUNNING"
            error(http.post(API + "/requests", json=draft(http, w)), 409)
            queued = draft(http, w, sid=w.second)
            accepted(http, queued)
            extra = draft(http, w, sid=another)
            full = http.post(API + "/requests", json=extra)
            error(full, 503)
            assert int(full.headers["retry-after"]) >= 1
            accepted(http, queued)
            assert not rows(w.db, "SELECT status FROM llm_requests WHERE id=?", (UUID(extra["operation_id"]).hex,))
            assert not w.client.list_messages(w.pid, w.second)
            assert ok(http.post(address(queued) + "/cancel", json=scope(w, w.second)))["status"] == "CANCELLED"
            accepted(http, extra)
            assert w.chat.call_count == 1
            assert not w.client.list_messages(w.pid, w.sid)
        finally:
            release.set()
        assert wait_for(http, first)["status"] == "COMPLETED"
        assert wait_for(http, extra)["status"] == "COMPLETED"
        assert wait_for(http, queued)["status"] == "CANCELLED"
        assert w.chat.call_count == 2
    assert not w.client.list_messages(w.pid, w.second)
    assert not rows(w.db, "SELECT * FROM op_intervals WHERE finished_at IS NULL")


def chain_data(w):
    base = w.db.parent
    (base / "prompts/reviewer.md").write_text("Проверка", encoding="utf-8")
    config = yaml.safe_load(w.config.read_bytes())
    config["profiles"]["local"]["context_window"] = 4000
    for name in "ABC":
        config["profiles"][name] = {**config["profiles"]["local"], "model": "engine-" + name}
    w.config.write_text(yaml.safe_dump(config), encoding="utf-8")
    definitions = base / "workflows"
    definitions.mkdir()
    dependencies = {"plan": [], "implement": ["plan"], "review": ["implement"],
                    "fix": ["implement", "review"], "recheck": ["fix"], "summary": ["fix", "recheck"]}
    steps = [dict(name=name, task="Шаг " + name, depends_on=deps,
                  prompt="reviewer" if name in {"review", "recheck"} else "analyst")
             for name, deps in dependencies.items()]
    (definitions / "development.yaml").write_text(yaml.safe_dump(dict(name="development", steps=steps)),
                                                  encoding="utf-8")
    return list(dependencies.values())


def answer(text):
    return ChatResult(text, "stop", Usage(10, 4, 14))


@pytest.mark.parametrize("workspace", ["coord_0005", "coord_0006"], indirect=True)
def test_web24_web31_web32_w05_three_interfaces(workspace):
    w = workspace
    base = w.db.parent
    expected = chain_data(w)
    route = dict(role_profiles={"analyst": "A", "reviewer": "C"}, step_profiles={"implement": "B", "fix": "B"})
    calls = []

    def record():
        assert "".join(call.args[0].name for call in w.factory.call_args_list) == "ABCBCA"
        actual = deepcopy([call.args[0] for call in w.chat.call_args_list])
        assert [sorted(json.loads(turn[-1]["content"])["inputs"]) for turn in actual] == expected
        calls.append(actual)
        w.factory.reset_mock()
        w.chat.reset_mock()

    runner = workflow.WorkflowRunner
    w.chat.side_effect = [answer("Значение " + str(i)) for _ in range(3) for i in range(6)]
    with runner(w.db, base_dir=base, provider_factory=w.factory) as service:
        result = service.start(workflow.WorkflowSpec.load(base, "development"), w.pid, "Задача", **route)
        assert result.status == "COMPLETED"
    record()
    with patch.object(workflow, "WorkflowRunner", lambda db: runner(db, base_dir=base, provider_factory=w.factory)):
        result = CliRunner().invoke(cli.app, ["workflow", "run", "development", "--database", str(w.db),
                                             "--project-id", str(w.pid), "--role-profile", "analyst=A",
                                             "--role-profile", "reviewer=C", "--step-profile", "implement=B",
                                             "--step-profile", "fix=B"])
        assert result.exit_code == 0, (result.output, result.exception)
    record()
    with opened(w) as http:
        body = draft(http, w, kind="workflow", payload=dict(task="Задача", spec="development", **route))
        before = history(w.db)
        error(http.post(API + "/workflows", json=body), 409)
        verified = confirmed(http, body, "/workflows/preview")
        assert history(w.db) == before
        w.factory.assert_not_called()
        accepted(http, verified, "/workflows")
        status = wait_for(http, verified, "/workflows")
        assert status["status"] == "COMPLETED", status
        assert status["sent_requests"] == 6 and status["total_tokens"] == 84
        assert ok(http.post(API + "/workflows", json=verified))["terminal"]
        assert not w.client.list_messages(w.pid, w.sid)
    record()
    assert calls[0] == calls[1] == calls[2]


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web26_web29_web39_web56_review_retry_after_restart(workspace):
    w = workspace
    chain_data(w)
    digest = sha256(b"candidate").hexdigest()
    verdict = dict(candidate_sha256=digest, verdict="approved", violations=[], recommendations=[])
    w.chat.side_effect = [TimeoutError(), answer(json.dumps(verdict))]
    with opened(w) as http:
        body = draft(http, w, kind="review", payload=dict(task="Проверка", candidate="candidate",
                                                         criteria=["Условие"], model="local"))
        verified = confirmed(http, body, "/reviews/preview")
        accepted(http, verified, "/reviews")
        status = wait_for(http, verified, "/reviews")
        assert status["status"] == "UNKNOWN" and status["model_status"] != "APPROVED"
        assert len(status["workflow_ids"]) == 1
        assert ok(http.post(API + "/reviews", json=verified))["status"] == "UNKNOWN"
        w.chat.assert_called_once()
    with opened(w) as http:
        url = address(body, "/reviews")
        retry = url + "/resume"
        assert wait_for(http, body, "/reviews")["workflow_ids"] == status["workflow_ids"]
        cmd = dict(**scope(w), review_revision=status["review_revision"], command_id=str(uuid4()),
                   candidate_sha256=digest)
        error(http.post(retry, json=cmd), 409)
        cmd.update(retry_unknown=True, attempt_id=status["unknown_attempt_id"])
        for change, expected in (({"candidate_sha256": "0" * 64}, 409), ({"attempt_id": str(uuid4())}, 409),
                                 ({"session_id": str(w.second)}, 404)):
            error(http.post(retry, json={**cmd, **change}), expected)
        w.chat.assert_called_once()
        resume = lambda: http.post(retry, json=cmd)
        results = race(resume, resume)
        assert all(r.status_code in {200, 202} for r in results), [r.text for r in results]
        final = wait_for(http, verified, "/reviews")
        assert final["model_status"] == "APPROVED" and final["tool_status"] == "NOT_RUN"
        assert final["workflow_ids"] == status["workflow_ids"]
        assert len(set(a["request_id"] for a in final["attempts"])) == w.chat.call_count == 2
        assert final["total_tokens"] is None and final["known_total_tokens"] == 14
        assert ok(resume())["status"] == final["status"]
    assert w.chat.call_count == 2


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web05_web06_web10_web32_transport_parity(workspace):
    w = workspace
    index_sources(w)
    [file] = w.client.list_files(w.pid)
    third = w.client.create_session(w.pid).id
    stamp = datetime(2026, 10, 1, tzinfo=timezone.utc)
    task = replace(w.task, task="Задача", prompt="analyst", preset="code")
    direct = w.client.run(task)
    command = run_cli.main(["--project-id", str(w.pid), "--session-id", str(w.second), "--prompt", "analyst",
                            "--preset", "code", "--model", "local", "--files", w.source.name], client=w.client)
    with opened(w, coordinator=Coordinator(w.client, now=lambda: stamp)) as http:
        body = draft(http, w, sid=third, mode="full", payload=dict(task=task.task, model=task.model,
                     prompt=task.prompt, preset=task.preset, file_ids=[str(file.file_id)]))
        before = history(w.db)
        result = preview(http, body)
        assert history(w.db) == before and w.chat.call_count == 2
        plan = result["plan"]
        assert plan["host"] == "localhost:11434" and plan["external"] is False
        assert plan["files"] == [w.source.name]
        for key in ("estimated_tokens", "prompt_budget", "max_output", "usable_context",
                    "context_window", "remaining_tokens", "tokens_by_section"):
            assert plan[key] == getattr(direct.plan, key) == getattr(command.plan, key)
        accepted(http, {**body, "preview_id": result["preview_id"], "confirmed": True})
        final = wait_for(http, body)
        assert final["answer"] == direct.answer == command.answer == "Ответ"
        assert final["stats"]["total_tokens"] == direct.usage.total == command.usage.total == 14
    python, cli_call, web = w.chat.call_args_list
    assert python == cli_call == web
    assert plan["messages"] == web.args[0]
    first, second, third = [call.args[0] for call in w.factory.call_args_list]
    assert first == second == third
    assert first.sampling["temperature"] == 0.2 and first.model == "test-local"
    expected = (w.source.name, sha256(w.source.read_bytes()).hexdigest())
    assert rows(w.db, "SELECT relative_path,sha256 FROM request_contexts") == [expected] * 3


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_web33_web47_web60_ttl_to_microsecond(workspace, delta):
    w = workspace
    now = datetime(2026, 9, 7, tzinfo=timezone.utc)
    with opened(w, coordinator=Coordinator(w.client, now=lambda: now)) as http:
        body = draft(http, w, mode="full")
        verified = confirmed(http, body)
        now += timedelta(minutes=14)
        assert ok(http.get(API + "/drafts/" + body["draft_id"], params=scope(w)))["preview_id"] == verified["preview_id"]
        now += timedelta(minutes=1, microseconds=delta)
        if delta >= 0:
            assert error(http.post(API + "/requests", json=verified), 409)["code"] == "preview_expired"
            error(http.post(API + "/requests", json=body), 409)
            w.factory.assert_not_called()
            verified = confirmed(http, body)
        accepted(http, verified)
        assert wait_for(http, verified)["status"] == "COMPLETED"
        now += timedelta(days=1)
        assert ok(http.post(API + "/requests", json=verified))["terminal"]
        w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web05_web12_web33_web34_web37_preferences_not_permissions(workspace):
    w = workspace
    url = API + "/preferences"
    local = {"project_id": str(w.pid), "model": "local"}
    cloud = {**local, "model": "cloud"}
    with opened(w) as http:
        assert ok(http.get(url, params=local))["mode"] == "simple"
        assert ok(http.get(url, params=cloud))["mode"] == "full"
        profiles = ok(http.get(API + "/profiles", params={"project_id": str(w.pid)}))
        assert {p["host"] for p in profiles["items"]} == {"localhost:11434", "example.invalid"}
        assert "LLMC_TEST_KEY" not in str(profiles)
        assert ok(http.get(API + "/prompts", params={"project_id": str(w.pid)}))["items"] == [
            {"name": "analyst", "content": "Роль"}]
        body = draft(http, w, model="cloud", mode=None)
        error(http.post(API + "/requests", json=body), 409)
        approved = confirmed(http, body)
        assert not ok(http.get(url, params=cloud))["remembered"]
        assert ok(http.patch(url, json={**cloud, "mode": "simple"}))["remembered"]
        error(http.post(API + "/requests", json=approved), 409)
    with opened(w) as http:
        assert ok(http.get(url, params=cloud))["mode"] == "simple"
        retry = draft(http, w, model="cloud", mode=None)
        accepted(http, retry)
        assert wait_for(http, retry)["status"] == "COMPLETED"
        old = draft(http, w, model="cloud", mode="full")
        approved = confirmed(http, old)
        raw = w.config.read_text("utf-8")
        w.config.write_text(raw.replace("example.invalid", "replacement.invalid"), encoding="utf-8")
        assert ok(http.get(url, params=cloud))["mode"] == "full"
        error(http.post(API + "/requests", json=approved), 409)
        assert w.factory.call_args.args[0].base_url == "https://example.invalid/v1"
        w.chat.assert_called_once()


def tariff(w, *, extra=False):
    w.config.with_name("pricing.yaml").write_text(yaml.safe_dump(dict(rates=[dict(
        provider="perplexity" if extra else "test", model=model, base_url=base,
        effective_from="2025-01-01", source="local", input=0.001, output=0.002,
    ) for model, base in (("test-local", "http://localhost:11434/v1"),
                          ("test-cloud", "https://example.invalid/v1"))])), encoding="utf-8")


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("model,upper", [("local", 800), ("cloud", 1900)])
@pytest.mark.parametrize("offset,extra,reason", [(-1, False, "threshold_exceeded"),
                         (0, False, "no_confirmation_required"), (1, False, "no_confirmation_required"),
                         (1_000_000, True, "upper_cost_unknown"), (None, True, "no_confirmation_required")])
def test_web35_web36_web50_adaptive_cost_and_hard_limit(workspace, model, upper, offset, extra, reason):
    w = workspace
    threshold = None if offset is None else upper + offset
    tariff(w, extra=extra)
    with opened(w) as http:
        def adaptive(text):
            return draft(http, w, task=text, model=model, mode="adaptive", threshold_nano=threshold)

        initial = adaptive("Разбор")
        error(http.post(API + "/requests", json=initial), 409)
        first = preview(http, initial)
        assert first["plan"]["upper_cost_usd_nano"] == (None if extra else upper)
        assert first["plan"]["estimated_cost_usd_nano"] is not None
        assert first["reason"] == "scope_changed"
        accepted(http, {**initial, "preview_id": first["preview_id"], "confirmed": True})
        assert wait_for(http, initial)["status"] == "COMPLETED"
        for text in ("Что дальше?", "Пояснить " * 10):
            next_body = adaptive(text)
            result = preview(http, next_body)
            assert result["reason"] == reason, result
            assert result["plan"]["estimated_cost_usd_nano"] != first["plan"]["estimated_cost_usd_nano"]
        followup = adaptive("Продолжение")
        if reason == "no_confirmation_required":
            accepted(http, followup)
            assert wait_for(http, followup)["status"] == "COMPLETED"
        else:
            error(http.post(API + "/requests", json=followup), 409)
        calls = w.chat.call_count
        for mode in ("simple", "full", "adaptive"):
            blocked = draft(http, w, model=model, mode=mode, limit_nano=upper - 1)
            blocked = confirmed(http, blocked)
            error(http.post(API + "/requests", json=blocked), 403)
        assert w.chat.call_count == calls


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("model", ["local", "cloud"])
@pytest.mark.parametrize("blocked,streaming", [(True, True), (False, True), (False, False)])
def test_web16_web17_web28_web44_web59_stream_history_stats_export(workspace, caplog, blocked, streaming, model):
    w = workspace
    marker = "NEVER_PUBLISH_FRAGMENT"

    def emit(messages, on_token=None):
        assert (on_token is not None) == streaming
        if streaming:
            on_token(marker)
        return ChatResult(marker if blocked else "Часть ответа", "content_filter" if blocked else "length",
                          Usage(10, 4, 14))

    w.chat.side_effect = emit
    coordinator = Coordinator(w.client)
    with opened(w, coordinator=coordinator) as http:
        ready = published(coordinator)
        body = draft(http, w, payload={"task": "Вопрос", "model": model, "stream": streaming})
        accepted(http, body)
        status = wait_for(http, body)
        url = address(body)
        out = http.get(url + "/export", params=scope(w))
        assert status["stats"]["total_tokens"] == 14
        assert status["status"] == ("FAILED" if blocked else "COMPLETED")
        if blocked:
            error(out, 404)
            assert status["answer"] is None and status["error_code"] == "blocked_response"
            assert not w.client.list_messages(w.pid, w.sid)
        else:
            assert out.status_code == 200 and status["answer"] == "Часть ответа"
            assert "length" in out.text and status["answer"] in out.text
            assert len(w.client.list_messages(w.pid, w.sid)) == 2
        stats = ok(http.get(API + "/stats", params={**scope(w), "group_by": "profile"}))
        assert stats["total"]["requests"] == 1 and stats["total"]["failed"] == int(blocked)
        from llm_client.reports import StatsFilter
        with w.client.unit_of_work() as work:
            total = work.requests.stats(StatsFilter(w.pid, w.sid)).total
        assert stats["total"]["total_tokens"] == total.total_tokens
        if blocked:
            assert total.total_tokens is None
            for row in [stats["total"], *stats["groups"]]:
                other = row["other_usage"]
                assert (other["requests"], other["total_tokens"], other["total_known"]) == (1, 14, 1)
        assert [group["key"] for group in stats["groups"]] == [model]
        empty = ok(http.get(API + "/stats", params={**scope(w), "profile": "absent"}))
        assert empty["total"]["requests"] == 0
        assert ready.wait(5)
        stream = http.get(url + "/events", params=scope(w))
        assert stream.status_code == 200 and "text/event-stream" in stream.headers["content-type"]
        records = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert records and records[-1]["type"] in {"done", "error"}
        assert [item["seq"] for item in records] == list(range(1, len(records) + 1))
        assert {item["operation_id"] for item in records} == {body["operation_id"]}
        assert marker not in str((records, out.text, stats, status, history(w.db), caplog.text))
        original = records[0]["stream_id"]
        remaining = http.get(url + "/events", params=scope(w), headers={"Last-Event-ID": original + ":1"})
        assert [json.loads(line[6:]) for line in remaining.text.splitlines() if line.startswith("data: ")] == records[1:]
    with opened(w) as http:
        restarted = http.get(url + "/events", params=scope(w), headers={"Last-Event-ID": original + ":1"})
        assert "event: reset" in restarted.text and marker not in restarted.text
        assert wait_for(http, body)["answer"] == status["answer"]
    w.chat.assert_called_once()


@pytest.mark.parametrize("workspace", ["0005", "0006"], indirect=True)
def test_web31_old_generations_unchanged(workspace):
    w = workspace
    before = history(w.db)
    with opened(w) as http:
        endpoint = f"{API}/projects/{w.pid}/sessions"
        assert len(ok(http.get(endpoint))["items"]) == 2
        rejected = [http.post(endpoint, json={"title": "Создание"}),
                    http.patch(f"{API}/sessions/{w.sid}", json=dict(project_id=str(w.pid), title="Замена",
                               expected_title="Первый", expected_revision=0)),
                    http.post(API + "/drafts", json={**scope(w), "payload": {"task": "Вопрос"}})]
        for response in rejected:
            assert error(response, 409)["code"] == "migration_required"
    assert history(w.db) == before and not rows(w.db, "SELECT name FROM sqlite_master WHERE name LIKE 'op_%'")
    w.factory.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("model", ["local", "cloud"])
def test_web10_web33_web34_web35_explicit_scope_required(workspace, model):
    w = workspace
    settings = yaml.safe_load(w.config.read_bytes())
    settings["presets"]["changed"] = {"temperature": 0.8, "top_p": 0.5}
    w.config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    index_sources(w)
    [file] = w.client.list_files(w.pid)
    with opened(w) as http:
        for mode in ("adaptive", "simple", "full"):
            body = draft(http, w, model=model, mode=mode, task="Начать " + mode)
            if mode != "simple":
                error(http.post(API + "/requests", json=body), 409)
                body = confirmed(http, body)
            accepted(http, body)
            assert wait_for(http, body)["status"] == "COMPLETED"
        follow = draft(http, w, model=model, mode="adaptive", task="Уточнение")
        accepted(http, follow)
        assert wait_for(http, follow)["status"] == "COMPLETED"
        for change in ({"file_ids": [str(file.file_id)]}, {"preset": "changed"},
                       {"history_summary": True, "history_summary_level": "strong"},
                       {"temperature": 0.4}, {"max_output": 90}, {"search": True},
                       {"model": "cloud" if model == "local" else "local"}):
            payload = {"task": "sample", "model": model, **change}
            changed = draft(http, w, mode="adaptive", payload=payload)
            error(http.post(API + "/requests", json=changed), 409)
            view = preview(http, changed)
            assert view["reason"] == "scope_changed", change
            category = {"file_ids": "файлы", "preset": "параметры генерации",
                        "history_summary": "история и сжатие", "temperature": "параметры генерации",
                        "max_output": "окно, резерв и лимиты", "search": "поиск и фрагменты",
                        "model": "получатель"}[next(iter(change))]
            assert category in view["changes"], change
        other = draft(http, w, model=model, mode="adaptive", sid=w.second)
        error(http.post(API + "/requests", json=other), 409)
        instruction = w.db.parent / "prompts/analyst.md"
        original = instruction.read_text("utf-8")
        instruction.write_text("Изменена инструкция", encoding="utf-8")
        error(http.post(API + "/requests", json=draft(http, w, model=model, mode="adaptive")), 409)
        instruction.write_text(original, encoding="utf-8")
    with opened(w) as http:
        error(http.post(API + "/requests", json=draft(http, w, model=model, mode="adaptive")), 409)
    assert w.chat.call_count == 4


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web20_web22_web49_web52_transport_cancel_cli_and_tabs(workspace):
    from llm_client.coordination import CoordinationError
    w = workspace
    entered, release = Event(), Event()

    def chat(messages):
        if "Задержанный" in messages[-1]["content"]:
            entered.set()
            assert release.wait(15)
            return answer("Поздний")
        return answer("Независимый")

    w.chat.side_effect = chat
    app = create_app(w.client)
    # Две независимые вкладки, но единственный жизненный цикл сервера.
    with browser(app) as first, closing(browser(app)) as second:
        for tab in (first, second):
            tab.headers.update({"Origin": ORIGIN, "X-CSRF-Token": Page(tab.get("/")).token()})
        body = draft(first, w, task="Задержанный")
        other = draft(second, w, sid=w.second, model="cloud", task="Другой")
        try:
            accepted(first, body)
            assert entered.wait(5)
            w.client.select_session(w.pid, w.sid)
            with pytest.raises((CoordinationError, SystemExit)) as conflict:
                run_cli.main(["--project-id", str(w.pid), "--session-id", str(w.sid), "--model", "local"],
                             client=w.client)
            if isinstance(conflict.value, CoordinationError):
                assert conflict.value.code == "session_busy"
            else:
                assert conflict.value.code == 2
            w.client.select_session(w.foreign, w.outside)
            accepted(second, other)
            assert wait_for(second, other)["answer"] == "Независимый"
            cli_answer = run_cli.main(["--project-id", str(w.foreign), "--session-id", str(w.outside),
                                       "--model", "cloud"], client=w.client)
            assert cli_answer.answer == "Независимый"
            assert not w.client.list_messages(w.pid, w.sid)
            for _ in range(2):
                state = ok(first.post(address(body) + "/cancel", json=scope(w)))
                assert state["cancel_requested"] and not state["terminal"]
                assert state["status"] == "RUNNING" and state["answer"] is None
            assert len(rows(w.db, "SELECT * FROM op_model_slots")) == 1
            assert w.chat.call_count == 3
        finally:
            release.set()
            w.client.select_session(w.foreign, w.outside)
        completed = wait_for(first, body)
        assert completed["answer"] == "Поздний" and completed["stats"]["total_tokens"] == 14
        assert ok(first.post(address(body) + "/cancel", json=scope(w)))["status"] == "COMPLETED"
        assert [m.content for m in w.client.list_messages(w.pid, w.sid)] == ["Задержанный", "Поздний"]
        assert [m.content for m in w.client.list_messages(w.pid, w.second)] == ["Другой", "Независимый"]
        assert [m.content for m in w.client.list_messages(w.foreign, w.outside)] == ["Задача", "Независимый"]
        assert rows(w.db, "SELECT count(*), sum(total_tokens) FROM llm_requests") == [(3, 42)]
        assert not rows(w.db, "SELECT * FROM op_model_slots")


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
@pytest.mark.parametrize("change", ["same_stat", "policy", "prompt"])
def test_web11_web45_queued_source_no_longer_current(workspace, change):
    w = workspace
    index_sources(w)
    [item] = w.client.list_files(w.pid)
    coordinator = Coordinator(w.client)
    with opened(w, coordinator=coordinator, start_dispatcher=False) as http:
        payload = dict(task="Код", model="local", file_ids=[str(item.file_id)])
        body = confirmed(http, draft(http, w, payload=payload, mode="full"))
        accepted(http, body)
        assert coordinator.pending() == [body["operation_id"]]
        if change == "same_stat":
            initial = w.source.stat()
            w.source.write_bytes(w.source.read_bytes().replace(b"10", b"99"))
            os.utime(w.source, ns=(initial.st_atime_ns, initial.st_mtime_ns))
            assert w.source.stat().st_mtime_ns == initial.st_mtime_ns
            assert w.source.stat().st_size == initial.st_size
        elif change == "policy":
            (w.source.parent / ".llmignore").write_text(w.source.name, encoding="utf-8")
        else:
            (w.db.parent / "prompts/analyst.md").write_text("Иная роль", encoding="utf-8")
        coordinator.execute(body["operation_id"])
        result = wait_for(http, body)
        assert result["status"] == "FAILED" and result["error_code"] == "context_changed", result
        assert not result["answer"] and not result["dispatch_at"]
        events = http.get(address(body) + "/events", params=scope(w))
        assert events.status_code == 200
        for marker in ("sample.py", "return 10", "return 99", item.sha256):
            assert marker not in str((result, events.text))
        assert not w.client.list_messages(w.pid, w.sid)
        assert not rows(w.db, "SELECT * FROM op_dispatches")
        w.chat.assert_not_called()


@pytest.mark.parametrize("workspace", ["coord_0005"], indirect=True)
def test_web25_web29_cancel_workflow_between_committed_steps(workspace):
    w = workspace
    chain_data(w)
    first, release = Event(), Event()
    coordinator = Coordinator(w.client)
    with opened(w, coordinator=coordinator) as http:
        ready = published(coordinator)
        publish = coordinator.publish

        def pause(rid, kind, values):
            publish(rid, kind, values)
            if kind == "step_completed" and not first.is_set():
                first.set()
                assert release.wait(12)

        coordinator.publish = pause
        body = draft(http, w, kind="workflow", payload=dict(task="Разработка", spec="development", model="local"))
        verified = confirmed(http, body, "/workflows/preview")
        url = address(body, "/workflows")
        try:
            accepted(http, verified, "/workflows")
            assert first.wait(5)
            current = wait_for(http, body, "/workflows", terminal=False)
            assert not current["terminal"] and current["steps"][0]["answer"] == "Ответ"
            stream = http.get(url + "/events", params=scope(w), headers={"Last-Event-ID": "unknown:1"})
            assert stream.status_code == 200 and "event: reset" in stream.text
            assert not ok(http.get(url, params=scope(w)))["cancel_requested"]
            error(http.post(url + "/cancel", json=scope(w, w.second)), 404)
            assert ok(http.post(url + "/cancel", json=scope(w)))["cancel_requested"]
        finally:
            release.set()
        state = wait_for(http, body, "/workflows")
        assert state["status"] == "CANCELLED"
        assert state["steps"][0]["answer"] == "Ответ"
        assert ready.wait(5)
        resume = http.get(url + "/events", params=scope(w), headers={"Last-Event-ID": current["cursor"]})
        assert resume.status_code == 200 and "event: done" in resume.text
        assert "event: step_started" not in resume.text
        assert not rows(w.db, "SELECT * FROM op_model_slots")
        assert len(rows(w.db, "SELECT * FROM op_dispatches")) == 1
        w.chat.assert_called_once()
