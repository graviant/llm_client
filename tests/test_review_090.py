"""WEB24–27, 31, 39, 55–58: маршруты и восстановление на временной SQLite."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
import yaml
from openai import APIStatusError
from typer.testing import CliRunner

from llm_client.coordination import CoordinationError, Coordinator
from llm_client import cli, coordination, run_cli, workflow_coord
from llm_client.operation_journal import _current
from llm_client.providers import retry
from llm_client.providers.base import ChatResult, Usage
from llm_client.review import ReviewRunner, ToolCheck
from llm_client.storage import models as m
from llm_client.workflow import WorkflowLimits, WorkflowRunner, WorkflowStop
from llm_client.workflow_coord import ChainService, _actions, _dispatches, _reviews, chain_recover
from llm_client.workflow_spec import WorkflowSpec


BASE = Path(__file__).resolve().parents[1]
ROUTE = dict(role_profiles={"analyst": "A", "reviewer": "C"}, step_profiles={"implement": "B", "fix": "B"})


def digest(text):
    return sha256(text.encode()).hexdigest()


def answer(text):
    return ChatResult(text, "stop", Usage(10, 4, 14))


def verdict(text, approve=True):
    return answer(json.dumps(dict(candidate_sha256=digest(text), verdict="approved" if approve else "rejected",
                                  violations=[] if approve else ["x"], recommendations=[] if approve else ["y"])))


@pytest.fixture
def lab(tmp_path, config, run_client, scripted_provider, request):
    db = tmp_path / "coord.sqlite3"
    vector = getattr(request, "param", False)
    cfg = Config(str(BASE / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "0005")
    if vector:
        cfg = Config(str(BASE / "alembic.ini"), ini_section="semantic")
        cfg.attributes.update(database_path=db)
        command.upgrade(cfg, "0006")
    cfg = Config(str(BASE / "alembic.ini"), ini_section="coord_semantic" if vector else "coord")
    cfg.attributes.update(database_path=db, maintenance=True)
    command.upgrade(cfg, "coord_0006" if vector else "coord_0005")
    directory = tmp_path / "workflows"
    directory.mkdir()
    (directory / "development.yaml").write_bytes((BASE / "workflows/development.yaml").read_bytes())
    (tmp_path / "prompts/reviewer.md").write_text("Проверка", encoding="utf-8")
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["profiles"]["local"]["context_window"] = 4000
    for name in "ABC":
        data["profiles"][name] = dict(data["profiles"]["local"], model="engine-" + name)
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    log = []

    def factory(profile):
        log.append(profile.name)
        return scripted_provider

    root = tmp_path / "project"
    root.mkdir()
    with WorkflowRunner(db, base_dir=tmp_path, provider_factory=factory) as runner:
        pid = runner.client.register_project(root).id
        coordinator = Coordinator(runner.client)
        yield SimpleNamespace(runner=runner, pid=pid, log=log, provider=scripted_provider, config=config,
                              review=ReviewRunner(runner), coordinator=coordinator, service=ChainService(coordinator))


def prepare(lab, kind="review", **options):
    sid = lab.runner.client.create_session(lab.pid).id
    scope = dict(project_id=lab.pid, session_id=sid, kind=kind)
    payload = dict(task="задача", **options)
    if kind == "workflow":
        payload.update(spec="development", **ROUTE)
    else:
        payload.update(candidate="old", criteria=["criterion"], model="local")
    draft = lab.coordinator.create_draft(**scope, payload=dict(input=payload, mode="simple",
                                                               threshold_nano=None, limit_nano=None))
    args = dict(**scope, draft_id=draft["draft_id"], draft_revision=0, mode="simple",
                payload=payload, operation_id=uuid4())
    preview = lab.service.preview(**args)
    return scope, dict(**args, session_revision=preview["session_revision"], preview_id=preview["preview_id"])


@pytest.mark.parametrize("lab", [False, True], indirect=True)
def test_route_one_confirmation_and_replay(lab):
    scope, args = prepare(lab, "workflow")
    rid = args["operation_id"]
    with pytest.raises(CoordinationError, match="confirmation_required"):
        lab.service.submit(**args)
    assert not lab.provider.calls
    lab.provider.extend(answer(str(i)) for i in range(6))
    assert lab.service.submit(**args, confirmed=True)["status"] == "READY"
    lab.coordinator.execute(rid)
    result = lab.coordinator.status(rid, **scope)
    assert result["status"] == "COMPLETED", result
    assert result["sent_requests"] == 6 and result["total_tokens"] == 84
    assert "".join(lab.log) == "ABCBCA"
    assert lab.service.submit(**args)["terminal"]
    lab.coordinator.execute(rid)
    assert len(lab.provider.calls) == 6
    expected = [[], ["plan"], ["implement"], ["implement", "review"], ["fix"], ["fix", "recheck"]]
    assert [sorted(json.loads(m[-1]["content"])["inputs"]) for m in lab.provider.calls] == expected
    assert "localhost" not in str(result)


@pytest.mark.parametrize(("budget", "calls"), [(4127, 2), (4128, 3)])
def test_review_identity_and_budget(lab, budget, calls):
    rid = uuid4()
    args = dict(project_id=lab.pid, task="task", candidate="old", criteria=["criterion"], model="local",
                review_id=rid, tool_check=ToolCheck(digest("old"), "PASSED"),
                limits=WorkflowLimits(max_tokens=budget))
    lab.provider.extend([verdict("old", False), answer("new"), verdict("new")])
    result = lab.review.run(**args)
    assert result.candidate == "new", result
    assert result.tool_status == "NOT_RUN" and not result.verified
    assert result.model_status == ("APPROVED" if calls == 3 else "UNVERIFIED")
    assert lab.review.run(**args) == result
    assert len(lab.provider.calls) == calls and result.total_tokens == 14 * calls
    with pytest.raises(ValueError):
        lab.runner.resume(result.workflow_ids[0])
    with lab.runner.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(_actions)) == 3
        assert db.scalar(sa.select(sa.func.count()).select_from(m.ChatSession)) == 3
        assert not db.execute(sa.text("PRAGMA foreign_key_check")).all()


def test_explicit_retry_and_command_replay(lab):
    scope, args = prepare(lab)
    rid = args["operation_id"]
    lab.provider.extend([TimeoutError(), verdict("old")])
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(rid)
    state = lab.coordinator.status(rid, **scope)
    assert state["status"] == "UNKNOWN", state
    child = state["workflow_ids"][0]
    cmd = dict(**scope, operation_id=rid, revision=state["review_revision"], command_id=uuid4(),
               candidate_sha256=digest("old"))
    with pytest.raises(CoordinationError, match="outcome_unknown"):
        lab.service.resume(**cmd)
    with pytest.raises(CoordinationError):
        lab.service.resume(**cmd, unknown_attempt_id=uuid4())
    cmd["unknown_attempt_id"] = UUID(str(state["unknown_attempt_id"]))
    with pytest.raises(CoordinationError):
        lab.service.resume(**dict(cmd, candidate_sha256=digest("new")))
    assert not lab.service.resume(**cmd)["terminal"]
    assert not lab.service.resume(**cmd)["terminal"]
    lab.coordinator.execute(cmd["command_id"])
    final = lab.service.resume(**cmd)
    assert final["model_status"] == "APPROVED", final
    assert final["workflow_ids"] == [child]
    assert len({a["request_id"] for a in final["attempts"]}) == len(lab.provider.calls) == 2
    assert final["total_tokens"] is None and final["known_total_tokens"] == 14
    assert final["terminal"]
    with pytest.raises(CoordinationError):
        lab.service.resume(**dict(cmd, revision=cmd["revision"] + 1))


def test_cancel_between_steps(lab):
    scope, args = prepare(lab, "workflow")
    rid = args["operation_id"]

    def stop(_):
        lab.coordinator.cancel(rid, **scope)
        return answer("done")

    lab.provider.extend([stop])
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(rid)
    state = lab.coordinator.status(rid, **scope)
    assert state["status"] == "CANCELLED", state
    assert state["steps"][0]["answer"] == "done" and len(lab.provider.calls) == 1
    with pytest.raises(CoordinationError):
        lab.service.resume(**scope, operation_id=rid, revision=state["revision"], command_id=uuid4())


def test_review_reconcile_committed_answer_once(lab, monkeypatch):
    original = workflow_coord._apply

    def crash(*args):
        monkeypatch.setattr(workflow_coord, "_apply", original)
        raise RuntimeError("Остановка перед записью вердикта")

    monkeypatch.setattr(workflow_coord, "_apply", crash)
    scope, args = prepare(lab)
    rid = args["operation_id"]
    lab.provider.extend([verdict("old")])
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(rid)
    result = lab.coordinator.status(rid, **scope)
    assert result["model_status"] == "APPROVED", result
    with lab.runner.write_factory.begin() as db:
        when = db.scalar(sa.select(_actions.c.applied_at))
        assert when is not None and chain_recover(db, "review", rid) == "completed"
        assert db.scalar(sa.select(_actions.c.applied_at)) == when
        assert db.scalar(sa.select(_reviews.c.verdict))["verdict"] == "approved"
        assert db.scalar(sa.select(sa.func.count()).select_from(_dispatches)) == 1
    assert len(lab.provider.calls) == 1


def test_two_reviews_share_one_local_slot_and_reserve_dialogues(lab):
    jobs = [prepare(lab) for _ in range(2)]
    active = 0
    maximum = 0
    entered = Event()
    proceed = Event()
    lock = Lock()

    def check(_):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        entered.set()
        assert proceed.wait(10)
        with lock:
            active -= 1
        return verdict("old")

    lab.provider.extend([check, check])
    for _, args in jobs:
        lab.service.submit(**args, confirmed=True)
    barrier = Barrier(2, timeout=10)

    def execute(rid):
        barrier.wait()
        lab.coordinator.execute(rid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, args["operation_id"]) for _, args in jobs]
        try:
            assert entered.wait(10)
            for scope, args in jobs:
                with pytest.raises(CoordinationError, match="session_busy"):
                    lab.runner.client.ask("другой запрос", project_id=lab.pid, session_id=scope["session_id"],
                                          model="local")
        finally:
            proceed.set()
        for future in futures:
            future.result(timeout=10)
    for scope, args in jobs:
        assert lab.coordinator.status(args["operation_id"], **scope)["model_status"] == "APPROVED"
    assert maximum == 1 and len(lab.provider.calls) == 2


def test_python_workflow_resume_exact_attempt(lab):
    spec = WorkflowSpec.load(lab.runner.base_dir, "development")
    lab.provider.extend([answer("plan"), TimeoutError(), *(answer(str(i)) for i in range(5))])
    result = lab.runner.start(spec, lab.pid, "task", **ROUTE)
    assert result.status == "UNKNOWN" and len(lab.provider.calls) == 2
    with pytest.raises(ValueError):
        lab.runner.resume(result.id, retry_unknown=True)
    with pytest.raises(ValueError):
        lab.runner.resume(result.id, retry_unknown=True, attempt_id=uuid4())
    final = lab.runner.resume(result.id, retry_unknown=True, attempt_id=result.attempts[-1].request_id)
    assert final.status == "COMPLETED", final
    assert len(lab.provider.calls) == 7 and "".join(lab.log) == "ABBCBCA"
    assert final.attempts[1].request_id != final.attempts[2].request_id


def test_web55_two_reviews_between_children_block_cli(lab, monkeypatch):
    from test_http_090 import accepted, confirmed, draft, opened, wait_for
    lab.client = lab.runner.client
    lab.sid = lab.client.create_session(lab.pid).id
    second = lab.client.create_session(lab.pid).id
    barrier = Barrier(3, timeout=15)
    resume = Event()
    threads = set()
    execute = WorkflowRunner._execute

    def hold(self, *args, **kwargs):
        from threading import get_ident
        result = execute(self, *args, **kwargs)
        threads.add(get_ident())
        if result.steps[0].name == "check" and not resume.is_set():
            barrier.wait()
            assert resume.wait(15)
        return result

    def respond(messages):
        body = json.loads(json.loads(messages[-1]["content"])["original_task"])
        if "violations" in body:
            return answer("new")
        return verdict(body["candidate"], body["candidate"] == "new")

    monkeypatch.setattr(WorkflowRunner, "_execute", hold)
    original = run_cli.LLMClient
    monkeypatch.setattr(run_cli, "LLMClient",
                        lambda **kw: original(lab.runner.base_dir, provider_factory=lab.client._provider_factory, **kw))
    lab.provider.extend([respond] * 6)
    with opened(lab) as http:
        posts = []
        try:
            for sid, model in ((lab.sid, "A"), (second, "B")):
                payload = dict(task="Задача", candidate="old", criteria=["test"], model=model)
                body = draft(http, lab, sid=sid, kind="review", payload=payload)
                post = confirmed(http, body, "/reviews/preview")
                accepted(http, post, "/reviews")
                posts.append(post)
            barrier.wait()
            with lab.runner.factory() as db:
                service_sessions = db.scalars(sa.select(m.WorkflowRun.session_id)).all()
            assert len(service_sessions) == 2 and len(threads) == 2
            for sid in [lab.sid, second, *service_sessions]:
                result = CliRunner().invoke(cli.app, ["run", "--database", str(lab.runner.database),
                    "--project-id", str(lab.pid), "--session-id", str(sid), "--model", "local", "--no-files"])
                assert result.exit_code != 0, result.output
            assert len(lab.provider.calls) == 2
        finally:
            resume.set()
        for post in posts:
            final = wait_for(http, post, "/reviews")
            assert final["model_status"] == "APPROVED" and final["iteration"] == 1, final
            assert final["sent_requests"] == 3 and final["total_tokens"] == 42
    assert len(threads) == 2 and len(lab.provider.calls) == 6


def test_web39_web56_review_http_retry(lab):
    from test_http_090 import accepted, address, confirmed, draft, opened, scope, wait_for
    lab.client = lab.runner.client
    lab.sid = lab.client.create_session(lab.pid).id
    lab.provider.extend([TimeoutError(), verdict("old")])
    with opened(lab) as http:
        body = draft(http, lab, kind="review", payload=dict(task="Задача", model="local",
                                                          candidate="old", criteria=["ok"]))
        post = confirmed(http, body, "/reviews/preview")
        accepted(http, post, "/reviews")
        state = wait_for(http, post, "/reviews")
        assert state["status"] == "UNKNOWN", state
        url = address(post, "/reviews") + "/resume"
        cmd = dict(**scope(lab), candidate_sha256=state["candidate_sha256"],
                   command_id=str(uuid4()), review_revision=state["review_revision"])
        blocked = http.post(url, json=cmd)
        assert blocked.status_code == 409 and blocked.json()["code"] == "outcome_unknown", blocked.text
        cmd.update(attempt_id=state["unknown_attempt_id"], retry_unknown=True)
        response = http.post(url, json=cmd)
        assert response.status_code == 202, response.text
        final = wait_for(http, post, "/reviews")
        assert final["model_status"] == "APPROVED" and final["tool_status"] == "NOT_RUN", final
        assert http.post(url, json=cmd).status_code == 200
        assert len(lab.provider.calls) == 2


@pytest.mark.parametrize("kind", ["workflow", "review"])
def test_web57_only_one_429_per_attempt(lab, kind):
    response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                               headers={"retry-after": "0"}, history=[], next_request=None)
    rejected = APIStatusError("private-marker", response=response, body={"message": "Token rate limit exceeded"})
    transport = Mock(side_effect=rejected)
    lab.provider.extend([lambda _: retry.with_retry(transport)])
    scope, args = prepare(lab, kind)
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(args["operation_id"])
    state = lab.coordinator.status(args["operation_id"], **scope)
    assert state["status"] == "FAILED" and state["error_code"] == "http_429_token_rate", state
    assert "private-marker" not in str(state)
    transport.assert_called_once()
    with lab.runner.factory() as db:
        assert db.scalars(sa.select(_dispatches.c.outcome)).all() == ["rate_limited"]


@pytest.mark.parametrize("kind", ["workflow", "review"])
@pytest.mark.parametrize("code", ["http_429_token_rate", "blocked_response", "empty_response"])
def test_recovery_after_known_refusal_before_step_settlement(lab, kind, code, monkeypatch):
    scope, args = prepare(lab, kind)
    rid = args["operation_id"]
    if code == "http_429_token_rate":
        response = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                                   headers={"retry-after": "0"}, history=[], next_request=None)
        error = APIStatusError("private", response=response, body={"message": "Token rate limit exceeded"})
        lab.provider.extend([lambda _: retry.with_retry(Mock(side_effect=error))])
    else:
        lab.provider.extend([ChatResult("", "content_filter" if code == "blocked_response" else "stop",
                                        Usage(10, 4, 14))])
    coordinator = lab.coordinator
    coordinator.publish = None
    coordinator_id = coordinator.instance
    lab.service.submit(**args, confirmed=True)

    class LostOwner(Exception):
        pass

    def stop(*_):
        raise LostOwner()

    # Не вызываем финализатор задания: после фиксации LLMRequest владелец исчез.
    lease = coordinator._claim(rid)
    marker = _current.set(lease)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(WorkflowRunner, "_settle", stop)
            patch.setattr(WorkflowRunner, "_release", lambda *_: None)
            with pytest.raises(LostOwner):
                coordinator._jobs[rid][0](lease)
    finally:
        _current.reset(marker)
    with lab.runner.factory() as db:
        assert db.scalar(sa.select(m.LLMRequest.error_code)) == code
        assert db.scalar(sa.select(m.WorkflowAttempt.status)) == "RUNNING"
    monkeypatch.setattr(coordination, "_lost", lambda *_: True)
    fresh = Coordinator(lab.runner.client)
    assert fresh.instance != coordinator_id and fresh.recover() == [rid]
    assert fresh.recover() == []
    state = fresh.status(rid, **scope)
    assert not state["unknown_attempt_id"] and state["terminal"], state
    attempt, = state["attempts"]
    assert attempt["error_code"] == code and attempt["status"] == "FAILED"
    assert attempt["sent"] and len(lab.provider.calls) == 1
    assert attempt["total_tokens"] == (0 if code.startswith("http_429") else 14)
    if code.startswith("http_429"):
        assert attempt["cost_usd_nano"] == 0
        with lab.runner.factory() as db:
            run = db.scalar(sa.select(m.WorkflowRun.id))
            lab.runner._check_budget(db, (run,), WorkflowLimits(max_tokens=10, max_cost_usd_nano=10), 10, 10)
    with lab.runner.factory() as db:
        dispatch = db.execute(sa.select(_dispatches)).one()
        assert dispatch.outcome == ("rate_limited" if code.startswith("http_429") else "failed")
        assert dispatch.actual_tokens is None and dispatch.actual_cost is None


def test_web27_local_unavailable_does_not_use_external(lab):
    spec = WorkflowSpec.load(lab.runner.base_dir, "development")
    lab.provider.extend([ConnectionError(), answer("unexpected")])
    result = lab.runner.start(spec, lab.pid, "task", model="cloud", step_profiles={"plan": "local"},
                              allow_external_profiles=["cloud"])
    assert lab.log == ["local"] and result.status == "UNKNOWN"
    assert len(lab.provider.calls) == 1


def test_web48_restart_before_child_and_command_expiry(lab, monkeypatch):
    scope, args = prepare(lab)
    coordinator, rid = lab.coordinator, args["operation_id"]
    before = lab.service.submit(**args, confirmed=True)
    assert len(before["workflow_ids"]) == 1 and not lab.provider.calls
    monkeypatch.setattr(coordination, "_lost", lambda *_: True)
    now = coordinator.now()
    fresh = Coordinator(lab.runner.client, now=lambda: now, queue_timeout=1)
    assert fresh.recover() == [rid]
    assert not fresh.recover() and not fresh.pending()
    state = fresh.status(rid, **scope)
    assert state["workflow_ids"] == before["workflow_ids"] and state["status"] == "PAUSED"
    service = ChainService(fresh)
    cmd = dict(**scope, operation_id=rid, revision=state["revision"], command_id=uuid4(),
               candidate_sha256=state["candidate_sha256"])
    assert not service.resume(**cmd)["terminal"]
    now += timedelta(seconds=1)
    assert not fresh.pending()
    state = service.resume(**cmd)
    assert state["terminal"] and state["error_code"] == "queue_timeout" and not lab.provider.calls
    cmd.update(command_id=uuid4(), revision=state["revision"])
    lab.provider.extend([verdict("old")])
    service.resume(**cmd)
    fresh.execute(cmd["command_id"])
    final = service.resume(**cmd)
    assert final["model_status"] == "APPROVED" and final["workflow_ids"] == state["workflow_ids"]
    assert len(lab.provider.calls) == 1


def test_web56_competing_commands_and_route_change(lab):
    scope, args = prepare(lab)
    rid = args["operation_id"]
    lab.provider.extend([TimeoutError(), verdict("old")])
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(rid)
    state = lab.coordinator.status(rid, **scope)
    command = dict(**scope, operation_id=rid, revision=state["revision"], candidate_sha256=state["candidate_sha256"],
                   unknown_attempt_id=UUID(str(state["unknown_attempt_id"])))
    config = lab.config.read_text(encoding="utf-8")
    lab.config.write_text(config.replace("test-local", "replacement"), encoding="utf-8")
    with pytest.raises(CoordinationError, match="plan_changed"):
        lab.service.resume(**command, command_id=uuid4())
    lab.config.write_text(config, encoding="utf-8")
    services = [ChainService(Coordinator(lab.runner.client)) for _ in range(2)]
    barrier = Barrier(2, timeout=10)

    def accept(service):
        cid = uuid4()
        barrier.wait()
        try:
            service.resume(**command, command_id=cid)
            return service, cid
        except CoordinationError as exc:
            assert exc.code == "revision_conflict"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [item for item in pool.map(accept, services) if item]
    (owner, cid), = winners
    owner.coordinator.execute(cid)
    assert len(lab.provider.calls) == 2
    assert lab.coordinator.status(rid, **scope)["model_status"] == "APPROVED"


def test_web58_step_reserve_and_late_measurement(lab):
    rate = dict(provider="local", base_url="http://localhost:11434/v1", model="test-local",
                effective_from="2020-01-01", source="local", input="0.000015", output="0")
    (lab.config.parent / "pricing.yaml").write_text(yaml.safe_dump({"rates": [rate]}), encoding="utf-8")
    scope, args = prepare(lab, limits={"max_cost_usd_nano": 100})
    rid = args["operation_id"]
    lab.provider.extend([TimeoutError(), verdict("old")])
    lab.service.submit(**args, confirmed=True)
    lab.coordinator.execute(rid)
    state = lab.coordinator.status(rid, **scope)
    assert state["status"] == "UNKNOWN" and state["attempts"][0]["reserved_cost_usd_nano"] == 60, state
    attempt = UUID(str(state["unknown_attempt_id"]))
    cmd = dict(**scope, operation_id=rid, revision=state["revision"], candidate_sha256=state["candidate_sha256"],
               unknown_attempt_id=attempt, command_id=uuid4())
    with pytest.raises(CoordinationError, match="cost_limit"):
        lab.service.resume(**cmd)

    def boundary(limit):
        ids = [UUID(state["workflow_ids"][0])]
        limits = WorkflowLimits(max_cost_usd_nano=100)
        with lab.runner.factory() as db:
            lab.runner._check_budget(db, ids, limits, 1, limit)
            with pytest.raises(WorkflowStop, match="cost_limit"):
                lab.runner._check_budget(db, ids, limits, 1, limit + 1)

    boundary(40)
    assert lab.coordinator.reconcile_attempt(rid, attempt, **scope, actual_cost=35)
    assert not lab.coordinator.reconcile_attempt(rid, attempt, **scope, actual_cost=35)
    with pytest.raises(CoordinationError, match="usage_conflict"):
        lab.coordinator.reconcile_attempt(rid, attempt, **scope, actual_cost=34)
    boundary(65)
    cmd["revision"] = lab.coordinator.status(rid, **scope)["revision"]
    with pytest.raises(CoordinationError, match="outcome_unknown"):
        lab.service.resume(**dict(cmd, unknown_attempt_id=None))
    lab.service.resume(**cmd)
    lab.coordinator.execute(cmd["command_id"])
    final = lab.service.resume(**cmd)
    assert final["model_status"] == "APPROVED", final
    assert final["attempts"][0]["cost_usd_nano"] == 35
    assert final["cost_usd_nano"] == 35 + final["attempts"][1]["cost_usd_nano"]
