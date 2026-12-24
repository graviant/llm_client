from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from llm_client import LLMClient
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.workflow import WorkflowLimits, WorkflowRunner
from llm_client.workflow_spec import WorkflowSpec


def spec(n=6):
    return WorkflowSpec.from_mapping({"name": "chain", "steps": [
        {"name": f"s{i}", "prompt": "reviewer" if i % 2 else "analyst",
         "task": f"task {i}", "depends_on": [f"s{i-1}"] if i else []}
        for i in range(n)]})


@pytest.fixture
def env(tmp_path, run_client, scripted_provider, controlled_clock):
    db = tmp_path / "workflow.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    root = tmp_path / "project"
    root.mkdir()
    (root / "file.py").write_text("value = 1", encoding="utf-8")
    (tmp_path / "prompts/reviewer.md").write_text("review", encoding="utf-8")
    with LLMClient(database=db) as client:
        project = client.register_project(root)
    with WorkflowRunner(db, base_dir=tmp_path, provider_factory=lambda _: scripted_provider,
                        clock=controlled_clock) as runner:
        yield runner, project.id, root, scripted_provider, controlled_clock


def replies(provider, n):
    provider.extend([ChatResult(f"answer {i}", "stop", Usage(10, 4, 14)) for i in range(n)])


def test_preview_and_six_calls(env):
    runner, pid, root, provider, _ = env
    plan = runner.preview(spec(), pid, "original", files=["file.py"])
    assert len(plan) == 6 and plan[1].pending_inputs == ("s0",)
    with runner.engine.connect() as conn:
        for table in (m.WorkflowRun, m.ChatSession, m.LLMRequest):
            assert conn.scalar(sa.select(sa.func.count()).select_from(table)) == 0
    assert not provider.calls
    replies(provider, 6)
    result = runner.start(spec(), pid, "original", files=["file.py"])
    assert result.status == "COMPLETED" and result.sent_requests == 6
    assert result.total_tokens == 84 and result.cost_usd_nano is None
    assert len(set(s.request_id for s in result.steps)) == 6 and result.id not in [s.request_id for s in result.steps]
    for i, messages in enumerate(provider.calls):
        assert messages[0]["role"] == "system"
        assert (messages[0]["content"] == "review") == bool(i % 2)
        assert sum(msg["role"] == "system" for msg in messages) == 1
        assert not any(msg["role"] == "assistant" for msg in messages)
        assert "original" in messages[-1]["content"] and f"task {i}" in messages[-1]["content"]
        if i:
            assert f"answer {i-1}" in messages[-1]["content"]
    assert runner.start(spec(), pid, "original", files=["file.py"], run_id=result.id) == result
    assert runner.resume(result.id) == result
    assert len(provider.calls) == 6


def test_failed_third_blocks_dependents_and_resumes(env):
    runner, pid, _, provider, _ = env
    replies(provider, 2)
    provider.extend([ChatResult("", "stop", Usage(1, 0, 1))])
    result = runner.start(spec(), pid, "original")
    assert result.status == "FAILED"
    assert [s.status for s in result.steps] == ["COMPLETED", "COMPLETED", "FAILED", "READY", "READY", "READY"]
    replies(provider, 4)
    other = WorkflowRunner(runner.database, base_dir=runner.base_dir, provider_factory=lambda _: provider, clock=runner.clock)
    try:
        resumed = other.resume(result.id)
        assert resumed.status == "COMPLETED"
        assert resumed.steps[:2] == result.steps[:2]
        assert len(provider.calls) == 7
    finally:
        other.close()


@pytest.mark.parametrize("kind", ["requests", "tokens", "seconds", "unknown_cost"])
def test_limits_before_send(env, kind):
    runner, pid, _, provider, clock = env
    if kind == "requests":
        limits = WorkflowLimits(max_requests=1)
    elif kind == "tokens":
        plan = runner.preview(spec(2), pid, "original")[0]
        limits = WorkflowLimits(max_tokens=plan.upper_tokens)
    elif kind == "seconds":
        limits = WorkflowLimits(max_seconds=1)
    else:
        limits = WorkflowLimits(max_cost_usd_nano=1_000_000_000)
    def answer(messages):
        clock.advance(1)
        return ChatResult("ok", "stop", Usage(10, 4, 14))
    provider.extend([answer, answer])
    result = runner.start(spec(2), pid, "original", limits=limits)
    assert result.status == "LIMIT"
    assert len(provider.calls) == (0 if kind == "unknown_cost" else 1)
    with runner.engine.connect() as conn:
        assert conn.scalar(sa.select(sa.func.count()).select_from(m.LLMRequest)) == len(provider.calls)


def test_unknown_requires_explicit_retry(env):
    runner, pid, _, provider, _ = env
    provider.extend([TimeoutError("secret details"), ChatResult("ok", "stop", Usage(1, 1, 2))])
    result = runner.start(spec(1), pid, "original")
    assert result.status == "UNKNOWN" and result.sent_requests == 1
    assert runner.resume(result.id).status == "UNKNOWN"
    assert len(provider.calls) == 1
    resumed = runner.resume(result.id, retry_unknown=True)
    assert resumed.status == "COMPLETED" and resumed.sent_requests == 2
    assert resumed.steps[0].request_id != result.steps[0].request_id
    assert "secret details" not in repr(resumed)


def test_cancel_after_current_step(env):
    runner, pid, _, provider, _ = env
    rid = uuid4()
    def answer(messages):
        runner.cancel(rid)
        return ChatResult("first", "stop", Usage(1, 1, 2))
    provider.extend([answer, ChatResult("second", "stop", Usage(1, 1, 2))])
    result = runner.start(spec(2), pid, "original", run_id=rid)
    assert result.status == "CANCELLED" and len(provider.calls) == 1
    assert runner.resume(rid).status == "COMPLETED" and len(provider.calls) == 2


def test_same_uuid_parallel_worker_rejected(env):
    runner, pid, _, provider, _ = env
    rid = uuid4()
    entered, leave = Event(), Event()
    def answer(messages):
        entered.set()
        assert leave.wait(5)
        return ChatResult("ok", "stop", Usage(1, 1, 2))
    provider.extend([answer])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runner.start, spec(1), pid, "original", run_id=rid)
        assert entered.wait(5)
        try:
            with pytest.raises(ValueError):
                runner.resume(rid)
            assert runner.start(spec(1), pid, "original", run_id=rid).status == "RUNNING"
        finally:
            leave.set()
        assert future.result(timeout=5).status == "COMPLETED"
    assert len(provider.calls) == 1


@pytest.mark.parametrize("reason", ["length", None, "tool_calls"])
def test_incomplete_response_not_success(env, reason):
    runner, pid, _, provider, _ = env
    provider.extend([ChatResult("partial", reason, Usage(1, 1, 2))])
    assert runner.start(spec(2), pid, "original").status == "FAILED"
    assert len(provider.calls) == 1

@pytest.mark.parametrize("code", [400, 401, 403, 404, 429, 500, 503])
def test_http_failure_classification(env, code):
    from openai import APIStatusError
    from types import SimpleNamespace
    from llm_client.providers.retry import with_retry
    runner, pid, _, provider, _ = env
    attempts = []
    def answer(messages):
        def fail():
            attempts.append(1)
            response = SimpleNamespace(status_code=code, request=SimpleNamespace(headers={}),
                                       headers={}, history=[], next_request=None)
            raise APIStatusError("private marker", response=response, body={"message": "fake"})
        return with_retry(fail)
    provider.extend([answer])
    result = runner.start(spec(2), pid, "original")
    assert result.status == ("UNKNOWN" if code >= 500 else "FAILED")
    assert len(attempts) == len(provider.calls) == 1
    assert "private marker" not in repr(result)


def test_crash_before_send_and_after_saved(env, monkeypatch):
    runner, pid, _, provider, _ = env
    rid = uuid4()
    original = runner.client.run
    def before(request, **kwargs):
        if request.dry_run:
            return original(request, **kwargs)
        raise KeyboardInterrupt
    monkeypatch.setattr(runner.client, "run", before)
    with pytest.raises(KeyboardInterrupt):
        runner.start(spec(2), pid, "task", run_id=rid)
    assert runner.status(rid).status == "UNKNOWN" and not provider.calls
    monkeypatch.setattr(runner.client, "run", original)
    settle = runner._settle
    def after(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, "_settle", after)
    replies(provider, 2)
    with pytest.raises(KeyboardInterrupt):
        runner.resume(rid)
    assert len(provider.calls) == 1
    monkeypatch.setattr(runner, "_settle", settle)
    result = runner.resume(rid)
    assert result.status == "COMPLETED" and len(provider.calls) == 2


def test_crash_during_send_and_recover_owner(env):
    runner, pid, _, provider, _ = env
    rid = uuid4()
    provider.extend([KeyboardInterrupt(), ChatResult("ok", "stop", Usage(1, 1, 2))])
    with pytest.raises(KeyboardInterrupt):
        runner.start(spec(1), pid, "task", run_id=rid)
    with runner.write_factory.begin() as db:
        db.get(m.WorkflowRun, rid).owner = uuid4()
    with pytest.raises(ValueError):
        runner.resume(rid)
    assert runner.resume(rid, recover_stopped=True).status == "UNKNOWN"
    assert len(provider.calls) == 1
    assert runner.resume(rid, retry_unknown=True).status == "COMPLETED"
    assert len(provider.calls) == 2


def test_two_independent_parallel_runs(env):
    from threading import Barrier
    runner, pid, _, provider, _ = env
    barrier = Barrier(2)
    def answer(messages):
        barrier.wait(5)
        return ChatResult("ok", "stop", Usage(1, 1, 2))
    provider.extend([answer, answer])
    other = WorkflowRunner(runner.database, base_dir=runner.base_dir, provider_factory=lambda _: provider, clock=runner.clock)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            one = pool.submit(runner.start, spec(1), pid, "one")
            two = pool.submit(other.start, spec(1), pid, "two")
            a,b = one.result(timeout=10),two.result(timeout=10)
        assert a.status == b.status == "COMPLETED"
        assert a.session_id != b.session_id and a.steps[0].request_id != b.steps[0].request_id
    finally:
        other.close()


def test_money_boundary_and_missing_usage(env):
    runner, pid, _, provider, _ = env
    (runner.base_dir / "config/pricing.yaml").write_text("""rates:
  - provider: test
    model: test-cloud
    base_url: https://example.invalid/v1
    effective_from: 2020-01-01
    source: local
    input: 1
    output: 2
""", encoding="utf-8")
    bound = runner.preview(spec(2), pid, "task")[0].upper_cost_usd_nano
    assert bound == 1900000
    assert runner.start(spec(1), pid, "task", limits=WorkflowLimits(max_cost_usd_nano=bound-1)).sent_requests == 0
    replies(provider, 1)
    result = runner.start(spec(2), pid, "task", limits=WorkflowLimits(max_cost_usd_nano=bound))
    assert result.status == "LIMIT" and result.sent_requests == 1 and result.cost_usd_nano == 18000
    provider.extend([ChatResult("ok", "stop")])
    result = runner.start(spec(2), pid, "task", limits=WorkflowLimits(max_tokens=10_000))
    assert result.status == "FAILED" and result.error_code == "missing_usage"


def test_access_revoked_after_first_step(env):
    runner, pid, root, provider, _ = env
    def answer(messages):
        (root / ".llmignore").write_text("file.py", encoding="utf-8")
        return ChatResult("ok", "stop", Usage(1, 1, 2))
    provider.extend([answer])
    result = runner.start(spec(2), pid, "task", files=["file.py"])
    assert result.status == "FAILED" and len(provider.calls) == 1


def test_cli_python_parity(env, monkeypatch):
    import llm_client.workflow as module
    from llm_client import cli
    from typer.testing import CliRunner
    runner, pid, _, provider, _ = env
    (runner.base_dir / "workflows").mkdir()
    (runner.base_dir / "workflows/chain.yaml").write_text("""
name: chain
steps:
  - {name: s0, prompt: analyst, task: task 0}
  - {name: s1, prompt: reviewer, task: task 1, depends_on: [s0]}
""",encoding="utf-8")
    (runner.base_dir / "task.md").write_text("original", encoding="utf-8")
    replies(provider, 2)
    replies(provider, 2)
    python_result = runner.start(spec(2), pid, "original")
    real_class = module.WorkflowRunner
    monkeypatch.setattr(module, "WorkflowRunner", lambda db: real_class(db, base_dir=runner.base_dir,
                         provider_factory=lambda _: provider, clock=runner.clock))
    args = ["workflow", "run", "chain", "--project-id", str(pid), "--database", str(runner.database)]
    cr = CliRunner()
    preview = cr.invoke(cli.app, args + ["--dry-run"])
    assert preview.exit_code == 0 and "inputs=s0" in preview.output
    assert len(provider.calls) == 2
    result = cr.invoke(cli.app, args)
    assert result.exit_code == 0 and "COMPLETED" in result.output
    assert provider.calls[:2] == provider.calls[2:]
    assert python_result.status == "COMPLETED"


def test_recover_pending_request_without_retry_permission(env, monkeypatch):
    from llm_client.storage.repositories import SQLRequestRepository
    from llm_client.storage.entities import RequestStatus
    runner, pid, _, provider, _ = env
    rid = uuid4()
    transition = SQLRequestRepository.transition
    def crash(self, expected, state):
        if expected == RequestStatus.PENDING:
            raise KeyboardInterrupt
        return transition(self, expected, state)
    monkeypatch.setattr(SQLRequestRepository, "transition", crash)
    with pytest.raises(KeyboardInterrupt):
        runner.start(spec(1), pid, "task", run_id=rid)
    old = runner.status(rid).steps[0].request_id
    with runner.factory() as db:
        assert db.get(m.LLMRequest, old).status == "PENDING"
    assert not provider.calls
    monkeypatch.setattr(SQLRequestRepository, "transition", transition)
    replies(provider, 1)
    result = runner.resume(rid)
    assert result.status == "COMPLETED" and result.sent_requests == 1
    assert result.steps[0].request_id != old
    with runner.factory() as db:
        assert db.get(m.LLMRequest, old).status == "INTERRUPTED"


def test_changes_between_plan_and_dispatch_prevent_send(env, monkeypatch):
    runner, pid, root, provider, _ = env
    original = runner._guard
    def guard(*args):
        timeout = original(*args)
        (root / ".llmignore").write_text("file.py", encoding="utf-8")
        return timeout
    monkeypatch.setattr(runner, "_guard", guard)
    result = runner.start(spec(1), pid, "task", files=["file.py"])
    assert result.status == "FAILED" and result.error_code == "inputs_changed"
    assert result.sent_requests == 0 and not provider.calls


def test_uuid_mismatch_and_reported_usage_bound(env):
    runner, pid, _, provider, _ = env
    provider.extend([ChatResult("ok", "stop", Usage(10_000, 10_000, 20_000))])
    rid = uuid4()
    result = runner.start(spec(2), pid, "task", run_id=rid)
    assert result.status == "FAILED" and result.error_code == "usage_exceeds_bound"
    with pytest.raises(ValueError):
        runner.start(spec(2), pid, "task", run_id=rid, limits=WorkflowLimits(max_requests=1))
    assert len(provider.calls) == 1


@pytest.mark.parametrize("bad", [{"choices": []}, ChatResult(None, "stop")])
def test_malformed_provider_format(env, bad):
    runner, pid, _, provider, _ = env
    provider.extend([bad])
    result = runner.start(spec(2), pid, "task")
    assert result.status == "UNKNOWN" and len(provider.calls) == 1


def test_corrupt_workflow_path_is_rejected_before_client_read(env, monkeypatch):
    runner, pid, root, provider, _ = env
    rid = uuid4()
    runner.start(spec(1), pid, "task", files=["file.py"], run_id=rid,
                 limits=WorkflowLimits(max_requests=0))
    with runner.write_factory.begin() as db:
        row = db.get(m.WorkflowRun, rid)
        data = dict(row.definition)
        data["files"] = [["../task.md", "unknown"]]
        row.definition = data
    original = runner.client.run
    def forbidden(*args, **kwargs):
        pytest.fail("client must not prepare outside-project input")
    monkeypatch.setattr(runner.client, "run", forbidden)
    result = runner.resume(rid)
    assert result.status == "FAILED" and result.error_code == "inputs_changed"
    assert not provider.calls
    monkeypatch.setattr(runner.client, "run", original)


@pytest.mark.parametrize("change", ["ignore", "delete", "edit"], ids=["FIX01", "FIX02", "FIX03"])
def test_prompt_rechecked_before_dispatch(env, monkeypatch, change):
    runner, pid, _, provider, _ = env
    original = runner._send_guard
    prompt = runner.base_dir / "prompts/analyst.md"
    def change_prompt(*args, **kwargs):
        if change == "ignore":
            (runner.base_dir / ".llmignore").write_text("prompts/analyst.md\n", encoding="utf-8")
        elif change == "delete":
            prompt.unlink()
        else:
            prompt.write_text("changed instruction", encoding="utf-8")
        return original(*args, **kwargs)
    monkeypatch.setattr(runner, "_send_guard", change_prompt)
    replies(provider, 1)
    result = runner.start(spec(1), pid, "original")
    assert result.status == "FAILED" and result.sent_requests == 0
    assert not provider.calls


def test_prompt_access_revoked_during_last_read(env, monkeypatch):
    from llm_client.prompt_catalog import PromptCatalog
    runner, pid, _, provider, _ = env
    original = PromptCatalog.load
    guard = runner._send_guard
    calls = []
    def load(self, name=None):
        result = original(self, name)
        calls.append(1)
        if len(calls) == 2:
            (runner.base_dir / ".llmignore").write_text("prompts/analyst.md\n", encoding="utf-8")
        return result
    def during_guard(*args, **kwargs):
        monkeypatch.setattr(PromptCatalog, "load", load)
        return guard(*args, **kwargs)
    monkeypatch.setattr(runner, "_send_guard", during_guard)
    replies(provider, 1)
    result = runner.start(spec(1), pid, "original")
    assert result.status == "FAILED" and result.error_code == "prompt_changed"
    assert result.sent_requests == 0 and not provider.calls


@pytest.mark.parametrize("size,window,output", [
    ("small", 32_768, 8_192),
    ("medium", 131_072, 16_384),
    ("large", 262_144, 32_768),
    ("xl", 524_288, 65_536),
    ("full", 1_048_576, 65_536),
])
def test_helium_workflow(env, monkeypatch, size, window, output):
    """Проверяем штатную цепочку и параметры адаптера без сети и реального ключа."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from llm_client.providers import openai_compat

    runner, pid, _, _, clock = env
    repo = Path(__file__).resolve().parents[2]
    base = runner.base_dir
    (base / "config/models.yaml").write_bytes((repo / "config/models.yaml").read_bytes())
    spec_dev = WorkflowSpec.load(repo, "development")
    name = f"helium-{size}"
    monkeypatch.setenv("GEMINI_API_KEY", "offline-placeholder")
    sdk = Mock()
    monkeypatch.setattr(openai_compat, "OpenAI", sdk)
    create = sdk.return_value.chat.completions.create
    choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
    create.return_value = SimpleNamespace(choices=[choice], usage={"total_tokens": 14})
    upper = 1_048_576 + output
    with WorkflowRunner(runner.database, base_dir=base, clock=clock) as client:
        opts = dict(model=name, files=["file.py"])
        preview = client.preview(spec_dev, pid, "test", **opts)
        assert len(preview) == 6 and all(step.upper_tokens == upper for step in preview)
        blocked = client.start(spec_dev, pid, "test", **opts,
                               limits=WorkflowLimits(max_tokens=upper - 1))
        assert blocked.error_code == "token_limit" and blocked.sent_requests == 0
        sdk.assert_not_called()
        result = client.start(spec_dev, pid, "test", **opts,
                              limits=WorkflowLimits(max_tokens=upper + 5 * 14))
        assert result.status == "COMPLETED" and result.sent_requests == 6
        assert result.total_tokens == 84 and create.call_count == 6
        for call in sdk.call_args_list:
            assert call.kwargs["base_url"].rstrip("/") == "https://generativelanguage.googleapis.com/v1beta/openai"
            assert call.kwargs["api_key"] == "offline-placeholder"
        for call in create.call_args_list:
            assert call.kwargs["model"] == "gemini-helium"
            assert call.kwargs["max_tokens"] == output
        with client.factory() as db:
            for step in result.steps:
                request = db.get(m.LLMRequest, step.request_id)
                assert request.profile_name == name
                assert request.model_name == "gemini-helium"
                meta = request.plan_metadata
                assert meta["usable_context"] == window and meta["max_output"] == output
                assert meta["prompt_budget"] == window - output


def test_g13_disjoint_usage_and_missing_total(env):
    runner,pid,_,provider,_=env
    compat=Usage.from_api({"prompt_tokens":49,"completion_tokens":3,"total_tokens":128})
    native=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    provider.extend([ChatResult("first","stop",compat),ChatResult("second","stop",native)])
    result=runner.start(spec(2),pid,"original")
    assert result.status=="COMPLETED" and result.total_tokens==225
    complete=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"toolUsePromptTokenCount":0})
    provider.extend([ChatResult("complete","stop",complete)])
    result=runner.start(spec(1),pid,"original")
    assert result.total_tokens==97 and result.status=="COMPLETED"
    incompatible=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":60})
    provider.extend([ChatResult("contradiction","stop",incompatible)])
    result=runner.start(spec(2),pid,"original")
    assert result.total_tokens==97 and result.status=="FAILED" and result.error_code=="inconsistent_usage"


def test_g14_native_exact_limits_and_missing_usage(env):
    runner,pid,_,provider,_=env
    config=runner.base_dir/"config/models.yaml"
    raw=config.read_text(encoding="utf-8").replace("test-local","gemini-helium").replace("http://localhost:11434/v1","https://example.invalid/v1beta")
    raw=raw.replace("local:\n    provider: openai_compat","local:\n    provider: gemini_native")
    config.write_text(raw,encoding="utf-8")
    pricing=runner.base_dir/"config/pricing.yaml"
    pricing.write_text("rates:\n  - provider: gemini\n    base_url: https://example.invalid/v1beta\n    model: gemini-helium\n    effective_from: 2026-01-01\n    source: local\n    input: 1.50\n    output: 7.50\n",encoding="utf-8")
    preview=runner.preview(spec(1),pid,"original",model="local")[0]
    assert preview.upper_cost_usd_nano==preview.upper_tokens*7500
    usage=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    provider.extend([ChatResult("ok","stop",usage)])
    exact=WorkflowLimits(max_tokens=preview.upper_tokens,max_cost_usd_nano=preview.upper_cost_usd_nano)
    result=runner.start(spec(1),pid,"original",model="local",limits=exact)
    assert result.status=="COMPLETED" and result.total_tokens==97
    for limits in (WorkflowLimits(max_tokens=preview.upper_tokens-1),WorkflowLimits(max_cost_usd_nano=preview.upper_cost_usd_nano-1)):
        result=runner.start(spec(1),pid,"original",model="local",limits=limits)
        assert result.status=="LIMIT" and result.sent_requests==0
    previous=len(provider.calls)
    provider.extend([ChatResult("missing","stop",Usage.from_native({"promptTokenCount":10,"candidatesTokenCount":5}))])
    result=runner.start(spec(2),pid,"original",model="local",limits=WorkflowLimits(max_tokens=2*preview.upper_tokens))
    assert result.status=="FAILED" and result.error_code=="missing_usage" and len(provider.calls)==previous+1
    pricing.unlink()
    result=runner.start(spec(1),pid,"original",model="local",limits=WorkflowLimits(max_cost_usd_nano=10**9))
    assert result.status=="LIMIT" and result.sent_requests==0


def test_g15_native_recovery_after_saved_no_double_count(env,monkeypatch):
    runner,pid,_,provider,_=env
    rid=uuid4(); usage=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    provider.extend([ChatResult("first","stop",usage),ChatResult("second","stop",usage)])
    settle=runner._settle
    monkeypatch.setattr(runner,"_settle",lambda *args,**kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt): runner.start(spec(2),pid,"original",run_id=rid)
    assert len(provider.calls)==1
    monkeypatch.setattr(runner,"_settle",settle)
    result=runner.resume(rid)
    assert result.status=="COMPLETED" and result.total_tokens==194 and result.sent_requests==2
    assert runner.resume(rid)==result and len(provider.calls)==2


@pytest.mark.parametrize("finish,text", [("stop", "answer"), ("length", "piece"), ("content_filter", "")])
def test_g15_retry_reserves_inconsistent_usage(env, finish, text):
    runner, pid, _, provider, clock = env
    wrong = Usage.from_native({"promptTokenCount": 10, "candidatesTokenCount": 3,
        "thoughtsTokenCount": 2, "toolUsePromptTokenCount": 0, "totalTokenCount": 8})
    exact = Usage.from_native({"promptTokenCount": 10, "candidatesTokenCount": 3,
        "thoughtsTokenCount": 2, "toolUsePromptTokenCount": 0, "totalTokenCount": 15})
    provider.extend([ChatResult(text, finish, wrong), ChatResult("ok", "stop", exact)])
    upper = runner.preview(spec(1), pid, "original")[0].upper_tokens
    result = runner.start(spec(1), pid, "original", limits=WorkflowLimits(max_tokens=upper+15))
    assert result.status == "FAILED" and result.sent_requests == 1
    with WorkflowRunner(runner.database, base_dir=runner.base_dir,
                        provider_factory=lambda _: provider, clock=clock) as other:
        resumed = other.resume(result.id)
    assert resumed.status == "LIMIT" and resumed.error_code == "token_limit"
    assert resumed.sent_requests == len(provider.calls) == 1


def test_g14_compatible_gemini_missing_total_after_restart(env):
    import yaml
    runner, pid, _, provider, clock = env
    repo = Path(__file__).resolve().parents[2]
    base = runner.base_dir
    models = yaml.safe_load((repo/"config/models.yaml").read_text(encoding="utf-8"))
    models["profiles"]["helium-small"]["tariff_tier"] = "standard_paid"
    (base/"config/models.yaml").write_text(yaml.safe_dump(models), encoding="utf-8")
    (base/"config/pricing.yaml").write_bytes((repo/"config/pricing.yaml").read_bytes())
    raw = Usage.from_api({"prompt_tokens":49,"completion_tokens":3,
                          "prompt_tokens_details":{"cached_tokens":0}})
    provider.extend([ChatResult("answer","stop",raw)]*2)
    opts = {"model":"helium-small"}
    plan = runner.preview(spec(2),pid,"original",**opts)[0]
    assert plan.upper_cost_usd_nano is not None
    limits = WorkflowLimits(max_tokens=plan.upper_tokens+52,
                            max_cost_usd_nano=plan.upper_cost_usd_nano+96000)
    result = runner.start(spec(2),pid,"original",limits=limits,**opts)
    assert (result.status,result.error_code,result.sent_requests)==("FAILED","missing_usage",1)
    assert result.total_tokens is None and result.cost_usd_nano is None
    rid = result.steps[0].request_id
    with runner.engine.connect() as conn:
        meta = conn.scalar(sa.select(m.LLMRequest.plan_metadata).where(m.LLMRequest.id==rid))
        assert meta["usage_details"]["requires_reported_total"]
        assert meta["usage_details"]["minimum"]==52
        assert meta["usage_details"]["cost_reason"]=="incomplete_usage"
        assert conn.scalar(sa.select(m.LLMRequest.cost_usd_nano).where(m.LLMRequest.id==rid)) is None
    with WorkflowRunner(runner.database,base_dir=base,provider_factory=lambda _:provider,clock=clock) as other:
        retried=other.resume(result.id)
    assert retried.status=="LIMIT" and retried.error_code=="token_limit" and len(provider.calls)==1
    # Имитируем запись и попытку, сохранённые до исправления, не меняя их цену повторно.
    with runner.engine.begin() as conn:
        old_details = meta["usage_details"]
        del old_details["requires_reported_total"]
        old_details.update(accounted_total=52,total_source="calculated",unattributed_tokens=0,cost_reason=None)
        conn.execute(sa.update(m.LLMRequest).where(m.LLMRequest.id==rid).values(
            plan_metadata=meta,cost_usd_nano=96000))
        conn.execute(sa.update(m.WorkflowAttempt).where(m.WorkflowAttempt.id==rid).values(
            actual_tokens=52,actual_cost=96000))
    with WorkflowRunner(runner.database,base_dir=base,provider_factory=lambda _:provider,clock=clock) as other:
        retried=other.resume(result.id)
    assert retried.status=="LIMIT" and retried.error_code=="token_limit" and len(provider.calls)==1
    with runner.engine.connect() as conn:
        assert conn.scalar(sa.select(m.LLMRequest.cost_usd_nano).where(m.LLMRequest.id==rid))==96000
