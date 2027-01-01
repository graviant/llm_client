"""W05 и R02–R08: получатели, данные и пересчёт контекста без сети."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
import yaml

from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.workflow_spec import WorkflowSpec
from test_workflow import env, spec


@pytest.fixture
def routed(env, config, monkeypatch):
    runner, pid, root, provider, clock = env
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    local = data["profiles"]["local"]
    for name in "ABC":
        data["profiles"][name] = dict(local, model=f"engine-{name}", context_window=32768,
                                     max_output=8192, tokenizer="cl100k_base")
    data["profiles"]["B"].update(context_window=8192, max_output=1024, tokenizer="utf8_bytes")

    def save():
        config.write_text(yaml.safe_dump(data), encoding="utf-8")

    save()
    log = []
    active = False

    def factory(profile):
        def chat(messages):
            nonlocal active
            assert not active
            active = True
            log.append((profile.name, profile.model, profile.base_url))
            try:
                return provider.chat(messages)
            finally:
                active = False
        return SimpleNamespace(chat=chat)

    monkeypatch.setattr(runner.client, "_provider_factory", factory)
    return SimpleNamespace(runner=runner, pid=pid, root=root, provider=provider, clock=clock,
                           save=save, profiles=data["profiles"], data=data, log=log,
                           args=(spec(2), pid, "оригинал"), routes={"s0": "A", "s1": "B"})


def reply(text, reason="stop"):
    return ChatResult(text, reason, Usage(10, 4, 14))


def test_w05_development(routed):
    lab = routed
    runner = lab.runner
    development = WorkflowSpec.load(Path(__file__).resolve().parents[2], "development")
    args = (development, lab.pid, "оригинал")
    options = dict(role_profiles={"analyst": "A", "reviewer": "C"},
                   step_profiles={"implement": "B", "fix": "B"}, files=["file.py"])
    expected = ("plan", "implement", "review", "fix", "recheck", "summary")
    inputs = ((), ("plan",), ("implement",), ("implement", "review"), ("fix",), ("fix", "recheck"))
    plan = runner.preview(*args, **options)
    assert tuple(p.name for p in plan) == expected
    assert tuple(p.pending_inputs for p in plan) == inputs
    assert "".join(p.profile for p in plan) == "ABCBCA"
    assert all(not p.blocked and not p.external and p.files == ("file.py",) for p in plan)
    shown = []

    def publish(rows):
        assert not lab.log and rows == plan
        with runner.factory() as db:
            for table in (m.WorkflowRun, m.ChatSession, m.Message, m.LLMRequest, m.SearchChunk):
                assert db.scalar(sa.select(sa.func.count()).select_from(table)) == 0
        shown.append(rows)

    lab.provider.extend(reply(f"result:{name}") for name in expected)
    result = runner.start(*args, **options, on_preview=publish)
    assert result.status == "COMPLETED" and result.sent_requests == 6 and result.total_tokens == 84
    assert lab.log == [(p.profile, p.model, p.endpoint) for p in plan]
    assert lab.log == [(n, f"engine-{n}", "http://localhost:11434/v1") for n in "ABCBCA"]
    assert tuple(s.profile for s in result.steps) == tuple("ABCBCA")
    for step, needed, messages in zip(development.steps, inputs, lab.provider.calls, strict=True):
        assert [m["role"] for m in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == ("review" if step.prompt == "reviewer" else "Роль")
        assert "value = 1" in messages[1]["content"]
        assert json.loads(messages[2]["content"]) == {
            "original_task": "оригинал", "step_task": step.task,
            "inputs": {name: f"result:{name}" for name in needed}}
    with runner.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0
        assert db.scalar(sa.select(sa.func.count()).select_from(m.Message)) == 12
        definition = db.get(m.WorkflowRun, result.id).definition
        assert definition["route_version"] == 1
        assert definition["requested_routes"]["step_profiles"] == options["step_profiles"]
        assert all(definition["routes"][p.name]["fingerprint"] == p.fingerprint for p in plan)
    assert runner.start(*args, **options, run_id=result.id, on_preview=publish) == result
    assert shown == [plan] and len(lab.log) == 6


def test_no_cloud_after_local_failure(routed):
    lab = routed
    lab.provider.extend([ConnectionError("private"), reply("unexpected")])
    result = lab.runner.start(*lab.args, step_profiles={"s0": "A", "s1": "cloud"},
                              allow_external_profiles=["cloud"])
    assert result.status == "UNKNOWN" and result.steps[1].status == "READY"
    assert lab.runner.resume(result.id).status == "UNKNOWN"
    assert [entry[0] for entry in lab.log] == ["A"]


def test_external_requires_separate_grant(routed):
    lab = routed
    routes = {"s0": "A", "s1": "cloud"}
    plan = lab.runner.preview(*lab.args, step_profiles=routes)
    assert [p.blocked for p in plan] == [False, True]
    with pytest.raises(ValueError):
        lab.runner.start(*lab.args, step_profiles=routes)
    assert not lab.log
    lab.provider.extend([reply("one"), reply("two")])
    result = lab.runner.start(*lab.args, step_profiles=routes, allow_external_profiles=["cloud"])
    assert result.status == "COMPLETED"
    assert [entry[0] for entry in lab.log] == ["A", "cloud"]


@pytest.mark.parametrize("extra", [0, 1])
def test_r05_mandatory_input_recounted_at_byte_boundary(routed, extra):
    lab = routed
    plan = lab.runner.preview(*lab.args, step_profiles=lab.routes)
    assert [(p.tokenizer, p.context_window, p.max_output) for p in plan] == [
        ("cl100k_base", 32768, 8192), ("utf8_bytes", 8192, 1024)]
    body = dict(original_task=lab.args[2], step_task="task 1", inputs={"s0": ""})
    fixed = len("review") + len(json.dumps(body, ensure_ascii=False, sort_keys=True).encode())
    room = 8192 - 1024 - fixed + extra
    answer = "я" * (room // 2) + "!" * (room % 2)
    lab.provider.extend([reply(answer), reply("ok")])
    result = lab.runner.start(*lab.args, step_profiles=lab.routes)
    assert result.steps[0].answer == answer
    assert result.sent_requests == len(lab.log) == 2 - extra
    if extra:
        assert result.status == "FAILED" and result.error_code == "context_limit"
        assert not result.attempts[-1].sent
    else:
        assert result.status == "COMPLETED"
        assert sum(len(msg["content"].encode()) for msg in lab.provider.calls[1]) == 8192 - 1024
        with lab.runner.factory() as db:
            meta = db.get(m.LLMRequest, result.steps[1].request_id).plan_metadata
            assert meta["tokenizer"] == "utf8_bytes" and meta["prompt_budget"] == 8192 - 1024


@pytest.mark.parametrize("change", [{"preset": "missing"}, {"max_output": 8192},
                                    {"sampling": {"temperature": 0.2}, "supported_parameters": []}])
def test_last_invalid_recipient_blocks_all(routed, change):
    lab = routed
    lab.profiles["B"].update(change)
    lab.save()
    with pytest.raises(ValueError):
        lab.runner.start(spec(6), lab.pid, "task", model="A", step_profiles={"s5": "B"})
    assert not lab.log
