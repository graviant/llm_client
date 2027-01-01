"""R08, R10: маршруты независимых проверок и сохранность кандидата."""
import pytest
import sqlalchemy as sa
import yaml

from llm_client.catalog import InputError
from llm_client.providers.base import ChatResult, Usage
from llm_client.review import ToolCheck
from llm_client.storage import models as m
from llm_client.workflow import WorkflowLimits
from test_review_workflow import digest, env, verdict


@pytest.fixture
def routed(env):
    review, pid, root, provider, profiles = env
    path = root.parent / "config/models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["profiles"]["judge"] = dict(data["profiles"]["local"], model="judge-model")
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return review, pid, root, provider, profiles


ROUTES = {"role_profiles": {"reviewer": "judge"}, "step_profiles": {"fix": "local"}}


def reply(text):
    return ChatResult(text, "stop", Usage(10, 4, 14))


def test_conditional_preview_and_verified_candidate(routed):
    review, pid, _, provider, profiles = routed
    args = pid, "task", ["criterion"], "bad"
    preview = review.preview(*args, **ROUTES, max_corrections=2)
    assert [p.name for p in preview] == ["check", "fix", "check", "fix", "check"]
    assert [p.model for p in preview] == ["judge-model", "test-local"] * 2 + ["judge-model"]
    assert [p.conditional for p in preview] == [False, True, True, True, True]
    assert [p.pending_inputs for p in preview] == [(), ("check",), ("fix",), ("check",), ("fix",)]
    assert not profiles and not provider.calls
    with review.workflow.factory() as db:
        for table in (m.WorkflowRun, m.ChatSession, m.LLMRequest, m.Message):
            assert db.scalar(sa.select(sa.func.count()).select_from(table)) == 0
    provider.extend([reply(verdict("bad", False)), reply("new"), reply(verdict("new", True))])
    observed = []
    result = review.run(*args, **ROUTES, max_corrections=2,
                        on_preview=lambda p: observed.append((p, len(provider.calls))),
                        tool_check=ToolCheck(digest("new"), "PASSED"))
    assert observed == [(preview, 0)]
    assert profiles == ["judge-model", "test-local", "judge-model"]
    assert [a.model for a in result.attempts] == profiles
    assert [s.prompt for s in result.steps] == ["reviewer", "analyst", "reviewer"]
    assert [(g.profile, g.sent_requests, g.total_tokens) for g in result.models] == [
        ("judge", 2, 28), ("local", 1, 14)]
    assert result.verified and result.candidate == "new" and result.total_tokens == 42
    assert len({review.workflow.status(rid).session_id for rid in result.workflow_ids}) == 3
    assert "bug" in provider.calls[1][-1]["content"]
    assert "bug" not in provider.calls[2][-1]["content"]


@pytest.mark.parametrize("stage", ["first", "fix", "recheck", "invalid"])
def test_unavailable_model_preserves_latest_candidate(routed, stage):
    review, pid, _, provider, profiles = routed
    count = {"first": 1, "fix": 2, "recheck": 3, "invalid": 3}[stage]
    provider.extend([reply(verdict("bad", False)), reply("new")][:count-1])
    provider.extend([reply(verdict("bad", True)) if stage == "invalid" else TimeoutError("private")])
    result = review.run(pid, "task", ["criterion"], "bad", **ROUTES,
                        tool_check=ToolCheck(digest("bad"), "PASSED"))
    assert result.candidate == ("new" if count == 3 else "bad")
    assert result.model_status == ("REJECTED" if stage == "fix" else "UNVERIFIED")
    assert result.reviewed_sha256 == (digest("bad") if stage == "fix" else None)
    assert not result.verified and "private" not in repr(result)
    assert len(provider.calls) == result.sent_requests == count
    assert profiles == ["judge-model", "test-local", "judge-model"][:count]
    assert result.total_tokens == (42 if stage == "invalid" else None)
    assert result.known_total_tokens == (42 if stage == "invalid" else 14 * (count - 1))


def test_conditional_external_fix_requires_permission(routed):
    review, pid, _, provider, profiles = routed
    args = pid, "task", ["criterion"], "bad"
    route = {"check": "judge", "fix": "cloud"}
    assert [p.blocked for p in review.preview(*args, step_profiles=route)] == [False, True, False]
    with pytest.raises(InputError):
        review.run(*args, step_profiles=route)
    with pytest.raises(InputError):
        review.run(*args, step_profiles={"check": "judge"})
    with pytest.raises(InputError):
        review.run(*args, step_profiles=dict(route, fix="missing"))
    assert not profiles and not provider.calls
    provider.extend([reply(verdict("bad", False)), reply("new"), reply(verdict("new", True))])
    result = review.run(*args, step_profiles=route, allow_external_profiles=["cloud"])
    assert result.model_status == "APPROVED"
    assert profiles == ["judge-model", "test-cloud", "judge-model"]


@pytest.mark.parametrize("change", ["fix_prompt", "judge_model"])
def test_both_recipients_pinned_before_first_call(routed, change):
    review, pid, root, provider, profiles = routed

    def reject(messages):
        if change == "fix_prompt":
            (root.parent / "prompts/analyst.md").write_text("changed", encoding="utf-8")
        return reply(verdict("bad", False))

    def fix(messages):
        path = root.parent / "config/models.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("judge-model", "other"), encoding="utf-8")
        return reply("new")

    provider.extend([reject, fix, reply(verdict("new", True))])
    result = review.run(pid, "task", ["criterion"], "bad", **ROUTES)
    assert profiles == (["judge-model"] if change == "fix_prompt" else ["judge-model", "test-local"])
    assert len(provider.calls) == result.sent_requests == len(profiles)
    assert result.model_status == ("REJECTED" if change == "fix_prompt" else "UNVERIFIED")
    assert not result.verified and result.error_code


@pytest.mark.parametrize("budget, count", [(4128, 3), (4127, 2)])
def test_shared_review_limit_across_profiles(routed, budget, count):
    review, pid, _, provider, profiles = routed
    provider.extend([reply(verdict("bad", False)), reply("new"), reply(verdict("new", True))])
    result = review.run(pid, "task", ["criterion"], "bad", **ROUTES, limits=WorkflowLimits(max_tokens=budget))
    assert len(profiles) == len(provider.calls) == result.sent_requests == count
    assert result.total_tokens == 14 * count
    assert result.error_code == (None if count == 3 else "token_limit")


@pytest.mark.parametrize("budget, count", [(8242, 3), (8241, 2)])
def test_review_cost_with_two_rates(routed, budget, count):
    review, pid, root, provider, profiles = routed
    rate = dict(provider="local", base_url="http://localhost:11434/v1", model="test-local",
                effective_from="2020-01-01", source="local", input="0.001", output="0.001")
    rates = [rate, dict(rate, model="judge-model", input="0.002", output="0.002")]
    (root.parent / "config/pricing.yaml").write_text(yaml.safe_dump({"rates": rates}), encoding="utf-8")
    # После 28 + 14 нано-USD нужен резерв 4100 * 2 на повторную проверку.
    provider.extend([reply(verdict("bad", False)), reply("new"), reply(verdict("new", True))])
    result = review.run(pid, "task", ["criterion"], "bad", **ROUTES,
                        limits=WorkflowLimits(max_cost_usd_nano=budget))
    assert len(profiles) == len(provider.calls) == result.sent_requests == count
    assert result.cost_usd_nano == (70 if count == 3 else 42)
    assert [g.cost_usd_nano for g in result.models] == [28 * (count - 1), 14]
    assert result.error_code == (None if count == 3 else "cost_limit")


def test_preview_callback_cannot_redirect_conditional_action(routed):
    review, pid, root, provider, profiles = routed

    def change_fix(previews):
        path = root.parent / "config/models.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("test-local", "other"), encoding="utf-8")

    result = review.run(pid, "task", ["criterion"], "bad", **ROUTES, on_preview=change_fix)
    assert result.model_status == "UNVERIFIED" and result.candidate == "bad"
    assert result.error_code and not result.workflow_ids and not provider.calls and not profiles
