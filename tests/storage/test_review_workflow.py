from hashlib import sha256
import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from llm_client import LLMClient
from llm_client.providers.base import ChatResult, Usage
from llm_client.review import ReviewRunner, ToolCheck, parse_verdict
from llm_client.workflow import WorkflowRunner, WorkflowLimits


def digest(text):
    return sha256(text.encode()).hexdigest()


def verdict(candidate, approved):
    return json.dumps({"candidate_sha256": digest(candidate), "verdict": "approved" if approved else "rejected",
                       "violations": [] if approved else ["bug"], "recommendations": [] if approved else ["fix"]})


@pytest.fixture
def env(tmp_path, run_client, scripted_provider, controlled_clock):
    db = tmp_path / "review.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    root = tmp_path / "project"
    root.mkdir()
    (root / "file.py").write_text("value = 1", encoding="utf-8")
    (tmp_path / "prompts/reviewer.md").write_text("review", encoding="utf-8")
    config = tmp_path / "config/models.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("context_window: 600", "context_window: 4000"), encoding="utf-8")
    with LLMClient(database=db) as client:
        project = client.register_project(root)
    profiles = []
    def factory(profile):
        profiles.append(profile.model)
        return scripted_provider
    with WorkflowRunner(db, base_dir=tmp_path, provider_factory=factory, clock=controlled_clock) as runner:
        yield ReviewRunner(runner), project.id, root, scripted_provider, profiles


def test_reject_fix_recheck_independent_context(env):
    review, pid, _, provider, profiles = env
    provider.extend([ChatResult(verdict("bad", False), "stop", Usage(10, 4, 14)),
                     ChatResult("fixed", "stop", Usage(10, 4, 14)),
                     ChatResult(verdict("fixed", True), "stop", Usage(10, 4, 14))])
    result = review.run(pid, "original task", ["criteria"], "bad", files=["file.py"], model="local",
                        max_corrections=1, tool_check=ToolCheck(digest("bad"), "PASSED"))
    assert result.candidate == "fixed" and result.model_status == "APPROVED"
    assert result.corrections == 1 and result.tool_status == "NOT_RUN" and not result.verified
    assert result.reviewed_sha256 == digest("fixed")
    assert len(provider.calls) == 3 and profiles == ["test-local"] * 3
    for messages in provider.calls:
        assert sum(m["role"] == "system" for m in messages) == 1
        assert not any(m["role"] == "assistant" for m in messages)
        assert "original task" in messages[-1]["content"] and "criteria" in messages[-1]["content"]
        assert any("value = 1" in m["content"] for m in messages)
    assert provider.calls[0][0]["content"] == provider.calls[2][0]["content"] == "review"
    assert "bug" in provider.calls[1][-1]["content"]
    assert "bug" not in provider.calls[2][-1]["content"]
    assert "fixed" in provider.calls[2][-1]["content"]


@pytest.mark.parametrize("reply,reason", [
    ("", "stop"), ("broken", "stop"), ("{}", "stop"), ("", "length"), ("partial", "length"),
    (verdict("old", True), "stop"),
    ('{"candidate_sha256":"x","verdict":"approved","verdict":"rejected","violations":[],"recommendations":[]}', "stop")
])
def test_bad_verdict_fail_closed(env, reply, reason):
    review, pid, _, provider, _ = env
    provider.extend([ChatResult(reply, reason, Usage(1, 1, 2))])
    result = review.run(pid, "task", ["criterion"], "candidate", max_corrections=2)
    assert result.model_status == "UNVERIFIED" and not result.verified
    assert result.corrections == 0 and result.candidate == "candidate"
    assert len(provider.calls) == 1


def test_model_false_approval_and_unavailable_reviewer(env):
    review, pid, _, provider, _ = env
    provider.extend([ChatResult(verdict("candidate", True), "stop", Usage(1, 1, 2)), TimeoutError()])
    result = review.run(pid, "task", ["criterion"], "candidate",
                        tool_check=ToolCheck(digest("candidate"), "FAILED"))
    assert result.model_status == "APPROVED" and result.tool_status == "FAILED" and not result.verified
    result = review.run(pid, "task", ["criterion"], "candidate")
    assert result.model_status == "UNVERIFIED" and not result.verified


def test_correction_limit_and_global_request_limit(env):
    review, pid, _, provider, _ = env
    provider.extend([ChatResult(verdict("candidate", False), "stop", Usage(1, 1, 2)),
                     ChatResult("fixed", "stop", Usage(1, 1, 2)),
                     ChatResult(verdict("fixed", False), "stop", Usage(1, 1, 2))])
    result = review.run(pid, "task", ["criterion"], "candidate", max_corrections=1)
    assert result.model_status == "REJECTED" and result.corrections == 1 and len(provider.calls) == 3
    provider.extend([ChatResult(verdict("candidate", False), "stop", Usage(1, 1, 2))])
    result = review.run(pid, "task", ["criterion"], "candidate", max_corrections=3,
                        limits=WorkflowLimits(max_requests=1))
    assert result.model_status == "REJECTED" and result.corrections == 0 and len(provider.calls) == 4


def test_parse_strict_status_and_lists():
    hash_ = digest("candidate")
    for value in [
        {"verdict": "approved", "violations": ["bad"], "recommendations": []},
        {"verdict": "rejected", "violations": [], "recommendations": ["fix"]},
        {"verdict": "rejected", "violations": ["bad"], "recommendations": "fix"},
        {"verdict": "yes", "violations": [], "recommendations": []},
    ]:
        with pytest.raises(ValueError):
            parse_verdict(json.dumps({"candidate_sha256": hash_, **value}), hash_)


def test_stale_material_after_fix_is_not_reviewed(env):
    review, pid, root, provider, _ = env
    def fix(messages):
        (root / "file.py").write_text("new input", encoding="utf-8")
        return ChatResult("fixed", "stop", Usage(1, 1, 2))
    provider.extend([ChatResult(verdict("bad", False), "stop", Usage(1, 1, 2)), fix])
    result = review.run(pid, "task", ["criterion"], "bad", files=["file.py"])
    assert result.model_status == "UNVERIFIED" and result.candidate == "fixed"
    assert result.reviewed_sha256 is None and len(provider.calls) == 2


def test_current_tool_check_is_separate_and_code_not_run(env):
    review, pid, root, provider, _ = env
    candidate = "from pathlib import Path; Path('never-executed').touch()"
    provider.extend([ChatResult(verdict(candidate, True), "stop", Usage(1, 1, 2))])
    result = review.run(pid, "task", ["criterion"], candidate,
                        tool_check=ToolCheck(digest(candidate), "PASSED"))
    assert result.verified and result.model_status == "APPROVED" and result.tool_status == "PASSED"
    assert not (root / "never-executed").exists()
    assert not (root.parent / "never-executed").exists()


def test_review_cli_uses_same_message(env, monkeypatch):
    import llm_client.workflow as module
    from llm_client import cli
    from typer.testing import CliRunner
    review, pid, root, provider, _ = env
    candidate = root / "candidate.txt"
    candidate.write_text("candidate", encoding="utf-8")
    task = root / "task.txt"
    task.write_text("task", encoding="utf-8")
    provider.extend([ChatResult(verdict("candidate", True), "stop", Usage(1, 1, 2))] * 2)
    assert review.run(pid, "task", ["criterion"], "candidate").model_status == "APPROVED"
    runner = review.workflow
    real = module.WorkflowRunner
    monkeypatch.setattr(module, "WorkflowRunner", lambda db: real(db, base_dir=runner.base_dir,
                        provider_factory=lambda _: provider, clock=runner.clock))
    result = CliRunner().invoke(cli.app, ["review", "--project-id", str(pid),
        "--database", str(runner.database), "--candidate", str(candidate), "--task", str(task),
        "--criterion", "criterion"])
    assert result.exit_code == 0 and "model=APPROVED tools=NOT_RUN verified=False" in result.output
    assert provider.calls[0] == provider.calls[1]


@pytest.mark.parametrize("slow_stage", [1, 2, 3], ids=["FIX04", "FIX05", "FIX06"])
def test_global_deadline_includes_preparation(env, monkeypatch, slow_stage):
    review, pid, _, provider, _ = env
    workflow = review.workflow
    original = workflow._prepare
    stages = []
    def prepare(*args, **kwargs):
        stages.append(1)
        plan = original(*args, **kwargs)
        if len(stages) == slow_stage:
            workflow.clock.advance(5)
        return plan
    monkeypatch.setattr(workflow, "_prepare", prepare)
    provider.extend([ChatResult(verdict("bad", False), "stop", Usage(1, 1, 2)),
                     ChatResult("fixed", "stop", Usage(1, 1, 2)),
                     ChatResult(verdict("fixed", True), "stop", Usage(1, 1, 2))])
    result = review.run(pid, "task", ["criterion"], "bad", limits=WorkflowLimits(max_seconds=2))
    assert len(provider.calls) == result.sent_requests == slow_stage - 1
    assert result.error_code == "time_limit" and not result.verified
    assert result.model_status == ("REJECTED" if slow_stage == 2 else "UNVERIFIED")


def test_g15_native_review_shared_budget(env):
    review,pid,_,provider,_=env
    native=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    replies=[ChatResult(verdict("bad",False),"stop",native),ChatResult("fixed","stop",native),ChatResult(verdict("fixed",True),"stop",native)]
    # Профиль cloud из фикстуры резервирует context_window + max_output = 1700 на каждую отправку.
    provider.extend(replies)
    result=review.run(pid,"task",["criterion"],"bad",limits=WorkflowLimits(max_tokens=1700+2*97))
    assert result.model_status=="APPROVED" and result.sent_requests==3 and result.total_tokens==291
    provider.extend(replies[:2])
    result=review.run(pid,"task",["criterion"],"bad",limits=WorkflowLimits(max_tokens=1700+2*97-1))
    assert result.model_status=="UNVERIFIED" and result.error_code=="token_limit" and result.sent_requests==2 and result.total_tokens==194


def test_g15_review_shared_monetary_budget(env):
    review,pid,_,provider,_=env
    (review.workflow.base_dir/"config/pricing.yaml").write_text("rates:\n  - provider: gemini\n    base_url: http://localhost:11434/v1\n    model: test-local\n    effective_from: 2026-01-01\n    source: local\n    input: 1.50\n    output: 7.50\n",encoding="utf-8")
    native=Usage.from_native({"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97})
    replies=[ChatResult(verdict("bad",False),"stop",native),ChatResult("fixed","stop",native),ChatResult(verdict("fixed",True),"stop",native)]
    cost=433500; upper=4100*7500
    provider.extend(replies)
    result=review.run(pid,"task",["criterion"],"bad",model="local",limits=WorkflowLimits(max_cost_usd_nano=upper+2*cost))
    assert result.model_status=="APPROVED" and result.sent_requests==3 and result.cost_usd_nano==3*cost
    provider.extend(replies[:2])
    result=review.run(pid,"task",["criterion"],"bad",model="local",limits=WorkflowLimits(max_cost_usd_nano=upper+2*cost-1))
    assert result.model_status=="UNVERIFIED" and result.error_code=="cost_limit" and result.sent_requests==2 and result.cost_usd_nano==2*cost


def test_g14_review_stops_on_compatible_gemini_without_total(env):
    import yaml
    review,pid,_,provider,_=env
    path=review.workflow.base_dir/"config/models.yaml"
    data=yaml.safe_load(path.read_text(encoding="utf-8"))
    data["profiles"]["local"]["model"]="gemini-helium"
    path.write_text(yaml.safe_dump(data),encoding="utf-8")
    usage=Usage.from_api({"prompt_tokens":49,"completion_tokens":3})
    provider.extend([ChatResult(verdict("bad",False),"stop",usage),
                     ChatResult("fixed","stop",usage)])
    result=review.run(pid,"task",["criterion"],"bad",model="local",
                      limits=WorkflowLimits(max_tokens=4100+52))
    assert result.model_status=="UNVERIFIED" and result.error_code=="missing_usage"
    assert result.sent_requests==len(provider.calls)==1 and result.total_tokens is None
