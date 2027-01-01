"""Новые намерения до приёма: управляемые часы, версии и целые нано-USD."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from llm_client import ContextPlan, InputError, Tariff
from llm_client.confirmation import (
    ModePreference, Preview, PreviewTarget, confirmation_decision, confirmation_mode,
)
from llm_client.operations import PreparedPlan
from llm_client.pricing import plan_upper_bound


NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def target():
    return PreviewTarget(uuid4(), uuid4(), uuid4(), uuid4(), "request", uuid4(),
                         7, 12, "plan-v1:example", 40, "scope-v1:example")


@pytest.mark.parametrize("external,default", [(True, "full"), (False, "simple")])
def test_mode_is_not_a_permission_or_a_profile_name(external, default):
    plan = ContextPlan("demo", "model", "example.invalid", [], [], 2, 300,
                       project_id=uuid4(), session_id=uuid4(), profile_fingerprint="first")
    prepared = PreparedPlan(plan, 8, "intent", "exact", 600, None, "scope", external)
    saved = ModePreference("first", "adaptive")
    assert confirmation_mode(prepared) == default
    assert confirmation_mode(prepared, saved=saved) == "adaptive"
    assert confirmation_mode(prepared, current="simple", saved=saved) == "simple"
    changed = replace(prepared, plan=replace(plan, profile_fingerprint="second"))
    assert confirmation_mode(changed, saved=saved) == default
    bound = PreviewTarget.request(prepared, owner_id=uuid4(), operation_id=uuid4(),
                                  draft_id=uuid4(), draft_revision=1)
    assert bound.session_id == plan.session_id and bound.project_id == plan.project_id
    assert confirmation_decision(bound, now=NOW, mode=confirmation_mode(prepared, saved=saved)).action == "preview"
    with pytest.raises(InputError):
        confirmation_mode(prepared, current="invalid")


def test_adaptive_unknown_cost_without_threshold(target):
    current = replace(target, operation_id=uuid4(), draft_id=uuid4(), upper_cost_usd_nano=None)
    assert confirmation_decision(current, now=NOW, mode="adaptive", previous_confirmation=target,
                                 history_continues=True).action == "satisfied"
    assert confirmation_decision(current, now=NOW, mode="adaptive", previous_confirmation=target,
                                 history_continues=True, remaining_nano=100).action == "deny"


@pytest.mark.parametrize("seconds,expected", [(899, "satisfied"), (900, "preview"), (901, "preview")])
def test_ttl_does_not_slide(target, seconds, expected):
    preview = Preview.issue(target, now=NOW)
    assert preview.expires_at == NOW + timedelta(minutes=15)
    assert confirmation_decision(target, now=NOW, mode="full", preview=preview).action == "confirm"
    decision = confirmation_decision(target, now=NOW + timedelta(seconds=seconds), mode="full",
                                     preview=preview, confirmed_preview_id=preview.id)
    assert decision.action == expected


@pytest.mark.parametrize("key", ["owner_id", "operation_id", "project_id", "session_id", "draft_id",
                                 "draft_revision", "session_revision", "plan_fingerprint", "kind"])
def test_binding_not_reusable_even_in_simple_mode(target, key):
    preview = Preview.issue(target, now=NOW)
    value = {"kind": "review", "plan_fingerprint": "plan-v1:new",
             "draft_revision": 8, "session_revision": 13}.get(key, uuid4())
    changed = replace(target, **{key: value})
    assert confirmation_decision(changed, now=NOW, mode="simple", preview=preview,
                                 confirmed_preview_id=preview.id).reason == "plan_changed"
    assert confirmation_decision(changed, now=NOW, mode="simple", review_required=True).action == "preview"
    fresh = Preview.issue(changed, now=NOW)
    assert confirmation_decision(changed, now=NOW, mode="simple", preview=fresh, review_required=True,
                                 confirmed_preview_id=fresh.id).action == "satisfied"


@pytest.mark.parametrize("mode", ["full", "adaptive", "simple"])
def test_confirmation_cannot_override_limits(target, mode):
    for cost, balance in [(41, 40), (None, 40), (0, None)]:
        current = replace(target, upper_cost_usd_nano=cost)
        preview = Preview.issue(current, now=NOW)
        assert confirmation_decision(current, now=NOW, mode=mode, remaining_nano=balance,
                                     preview=preview, confirmed_preview_id=preview.id).action == "deny"
    with pytest.raises(InputError):
        confirmation_decision(target, now=NOW, mode=mode, threshold_nano=True)


@pytest.mark.parametrize("cost,reason", [(39, "no_confirmation_required"), (40, "no_confirmation_required"),
                                        (41, "threshold_exceeded"), (None, "upper_cost_unknown")])
def test_adaptive_change_and_threshold(target, cost, reason):
    current = replace(target, operation_id=uuid4(), draft_id=uuid4(), session_revision=13,
                      upper_cost_usd_nano=cost, plan_fingerprint="plan-v1:other")
    args = dict(now=NOW, mode="adaptive", threshold_nano=40, previous_confirmation=target)
    assert confirmation_decision(current, **args).reason == "scope_changed"
    assert confirmation_decision(current, history_continues=True, **args).reason == reason
    changed = replace(current, adaptive_fingerprint="scope-v1:changed")
    assert confirmation_decision(changed, history_continues=True, **args).reason == "scope_changed"


def test_simple_mode_single_only_and_replaced_preview(target):
    assert confirmation_decision(target, now=NOW, mode="simple", remaining_nano=40).action == "satisfied"
    for kind in ("workflow", "review"):
        assert confirmation_decision(replace(target, kind=kind), now=NOW, mode="simple").action == "preview"
    old, new = Preview.issue(target, now=NOW), Preview.issue(target, now=NOW)
    assert confirmation_decision(target, now=NOW, mode="simple", preview=new,
                                 confirmed_preview_id=old.id).reason == "preview_changed"


def test_cost_bound_uses_window_not_estimate():
    plan = ContextPlan("mock", "model", "https://example.invalid", [], [], 2, 300,
                       context_window=500, max_output=100,
                       tariff=Tariff("test", "model", "2026-01-01", "local", "0.001", "0.002"))
    assert plan_upper_bound(plan) == (600, 700)
    assert plan_upper_bound(replace(plan, estimated_tokens=256)) == (600, 700)
    assert plan_upper_bound(replace(plan, base_url="https://perplexity.invalid")) == (600, None)
