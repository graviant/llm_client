"""Независимые проверки 0.8.1: сопоставляем журнал транспорта с SQLite и публичным API."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
import yaml

from llm_client import LLMClient
from llm_client.providers.base import ChatResult, Usage
from llm_client.review import ReviewRunner, ToolCheck
from llm_client.storage import models as m
from llm_client.workflow import WorkflowLimits, WorkflowRunner
from llm_client.workflow_spec import WorkflowSpec


LOCAL = "http://localhost:11434/v1"
REMOTE = "https://example.invalid/v1"
ROUTE = {"draft": "alpha", "judge": "beta"}
STEPS = [
    {"name": "draft", "prompt": "analyst", "task": "Propose", "depends_on": [], "inputs": []},
    {"name": "judge", "prompt": "reviewer", "task": "Assess",
     "depends_on": ["draft"], "inputs": ["draft"]},
]


def answer(text="synthetic", reason="stop"):
    return ChatResult(text, reason, Usage(10, 2, 12, cached=4))


def digest(text):
    return sha256(text.encode()).hexdigest()


@pytest.fixture
def lab(tmp_path, config, run_client, controlled_clock, scripted_provider, monkeypatch):
    # Два псевдонима одного внешнего получателя должны требовать разных разрешений.
    monkeypatch.setenv("LLMC_TEST_KEY", "synthetic-value-081")
    profiles = {
        name: dict(provider="openai_compat", base_url=address, model=model,
                   api_key_env=None if address == LOCAL else "LLMC_TEST_KEY",
                   context_window=8192, max_output=256, tokenizer_safety=1.0,
                   sampling={"temperature": 0.3})
        for name, address, model in (
            ("alpha", LOCAL, "original"), ("beta", LOCAL, "second"),
            ("remote1", REMOTE, "shared"), ("remote2", REMOTE, "shared"),
        )
    }

    def save(default="alpha"):
        config.write_text(yaml.safe_dump({"default": default, "profiles": profiles}), encoding="utf-8")

    save()
    reviewer = tmp_path / "prompts/reviewer.md"
    reviewer.write_text("Review", encoding="utf-8")
    db = tmp_path / "audit.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "0005")
    root = tmp_path / "project"
    root.mkdir()
    source = root / "draft.py"
    source.write_text("original_marker = 1", encoding="utf-8")
    with LLMClient(base_dir=tmp_path, database=db) as client:
        pid = client.register_project(root).id
    lab = SimpleNamespace(
        pid=pid, profiles=profiles, save=save, source=source, reviewer=reviewer, config=config,
        spec=WorkflowSpec.from_mapping({"name": "audit", "steps": STEPS}),
        calls=[], before_factory=None, queue=scripted_provider.extend, clock=controlled_clock,
    )

    def factory(profile):
        if lab.before_factory:
            lab.before_factory(profile)

        def chat(messages, **kwargs):
            lab.calls.append((profile.name, profile.model, profile.base_url))
            return scripted_provider.chat(messages, **kwargs)

        return SimpleNamespace(chat=chat)

    def reopen(log=None):
        return WorkflowRunner(db, base_dir=tmp_path, provider_factory=factory, clock=controlled_clock, log=log)

    with reopen() as runner:
        lab.runner, lab.reopen = runner, reopen
        lab.args = (lab.spec, pid, "Synthetic task")
        yield lab


@pytest.mark.parametrize("endpoint,changed", [
    (LOCAL, False), ("http://localhost:11434/deployment/v1", False),
    ("http://localhost:11434/deployment/v1", True),
])
def test_080_definition_without_route_ignores_new_default(lab, endpoint, changed):
    # Снимок формата fd393c3, не полученный удалением полей из нового определения.
    definition = {
        "spec": {"name": "audit", "steps": STEPS}, "task": "Synthetic task", "files": [],
        "profile": "alpha", "context": "default", "preset": None,
        "limits": asdict(WorkflowLimits()), "requested_model": None, "requested_preset": None,
        "requested_files": [], "prompt_hashes": {"analyst": digest("Роль"), "reviewer": digest("Review")},
        "model_name": "original", "endpoint": endpoint,
    }
    rid = uuid4()
    with lab.runner.write_factory.begin() as db:
        session = m.ChatSession(project_id=lab.pid, title="Workflow: audit")
        db.add(session)
        db.flush()
        db.add(m.WorkflowRun(id=rid, session_id=session.id, project_id=lab.pid,
                             definition=definition, status="CANCELLED", cancel_requested=True,
                             started_clock=lab.clock()))
        db.flush()
        for pos, step in enumerate(STEPS):
            db.add(m.WorkflowStep(run_id=rid, position=pos, name=step["name"], status="READY", inputs=[]))
    lab.profiles["alpha"]["base_url"] = endpoint.replace("deployment", "other") if changed else endpoint
    lab.save(default="remote1")
    lab.queue([answer(), answer()])
    with lab.reopen() as runner:
        before = runner.status(rid)
        assert before.status == "CANCELLED" and not before.sent_requests
        assert runner.start(*lab.args, run_id=rid) == before
        assert not lab.calls
        result = runner.resume(rid)
        if changed:
            assert result.status == "FAILED" and result.sent_requests == 0 and not lab.calls
            return
        assert result.status == "COMPLETED" and result.total_tokens == 24
        assert runner.start(*lab.args, run_id=rid) == result
        with pytest.raises(ValueError):
            runner.start(*lab.args, run_id=rid, step_profiles=ROUTE)
        with runner.factory() as db:
            assert db.get(m.WorkflowRun, rid).definition == definition
    assert lab.calls == [("alpha", "original", endpoint)] * 2


def test_python_preview_and_logs_hide_custom_path(lab):
    lab.profiles["beta"]["base_url"] = "http://localhost:11434/private-path?access=private-query"
    lab.save()
    events = []
    with lab.reopen(log=events.append) as runner:
        preview = runner.preview(*lab.args, step_profiles=ROUTE)
        assert not lab.calls
        assert preview[1].endpoint == "http://localhost:11434"
        assert "private-" not in repr((preview, events))
        lab.queue([answer(), answer()])
        result = runner.start(*lab.args, step_profiles=ROUTE)
        assert result.status == "COMPLETED" and len(lab.calls) == 2
        with runner.factory() as db:
            assert "private-" not in repr((db.get(m.WorkflowRun, result.id).definition, events))


def test_replay_needs_neither_sources_nor_current_config(lab):
    lab.queue([answer(), answer()])
    args = dict(files=[lab.source.name], step_profiles=ROUTE.copy())
    result = lab.runner.start(*lab.args, **args)
    assert result.status == "COMPLETED"
    for path in (lab.source, lab.reviewer, lab.config):
        path.unlink()
    lab.clock.advance(90)
    with lab.reopen() as runner:
        args.update(run_id=result.id, step_profiles=dict(reversed(list(ROUTE.items()))))
        assert runner.start(*lab.args, **args) == runner.status(result.id) == result
        args["step_profiles"]["judge"] = "alpha"
        with pytest.raises(ValueError):
            runner.start(*lab.args, **args)
    assert lab.calls == [("alpha", "original", LOCAL), ("beta", "second", LOCAL)]


@pytest.mark.parametrize("allowed", [[], ["remote1"], ["remote2"]])
def test_external_aliases_are_not_interchangeable(lab, allowed):
    options = dict(step_profiles={"draft": "remote1", "judge": "remote2"},
                   allow_external_profiles=allowed)
    plan = lab.runner.preview(*lab.args, **options)
    assert len(plan) == 2 and "synthetic-value-081" not in repr(asdict(plan[0]))
    with pytest.raises(ValueError):
        lab.runner.start(*lab.args, **options)
    assert not lab.calls
    with lab.runner.factory() as db:
        for table in (m.WorkflowRun, m.ChatSession, m.LLMRequest):
            assert db.scalar(sa.select(sa.func.count()).select_from(table)) == 0


@pytest.mark.parametrize("unused", ["model", "role", "yaml"])
def test_unknown_profile_even_when_shadowed(lab, unused):
    options = {"step_profiles": ROUTE}
    spec = lab.spec
    if unused == "model":
        options["model"] = "missing"
    elif unused == "role":
        options["role_profiles"] = {"reviewer": "missing"}
    else:
        spec = WorkflowSpec.from_mapping({"name": "audit", "steps": [
            STEPS[0], dict(STEPS[1], profile="missing")]})
    with pytest.raises(ValueError):
        lab.runner.start(spec, lab.pid, "Synthetic task", **options)
    assert not lab.calls


@pytest.mark.parametrize("delta", [
    {"sampling": {"temperature": 0.4}}, {"tokenizer_safety": 1.2}, {"max_output": 257},
    {"base_url": "http://localhost:11435/v1"}, {"model": "surprise"},
])
def test_resume_checks_next_recipient_before_retry(lab, delta):
    lab.queue([answer("ready"), TimeoutError(), answer("retry")])
    first = lab.runner.start(*lab.args, step_profiles=ROUTE)
    assert first.status == "UNKNOWN" and first.sent_requests == 2
    expected = list(lab.calls)
    old_profile = lab.profiles["beta"].copy()
    lab.profiles["beta"].update(delta)
    lab.save()
    with lab.reopen() as runner:
        blocked = runner.resume(first.id, retry_unknown=True)
        assert blocked.status != "COMPLETED" and blocked.sent_requests == 2
        assert lab.calls == expected and blocked.steps[0].request_id == first.steps[0].request_id
        lab.profiles["beta"] = old_profile
        lab.save()
        # Несостоявшаяся попытка с подменой не снимает неопределённость предыдущей.
        assert runner.resume(first.id).status != "COMPLETED"
        assert lab.calls == expected
        final = runner.resume(first.id, retry_unknown=True)
        assert final.status == "COMPLETED" and final.sent_requests == 3
        assert final.total_tokens is None and final.steps[0].answer == "ready"
        assert final.steps[1].request_id != first.steps[1].request_id
    assert lab.calls == [("alpha", "original", LOCAL)] + [("beta", "second", LOCAL)] * 2


@pytest.mark.parametrize("change", ["factory_error", "file", "prompt", "recipient"])
def test_not_sent_between_provider_creation_and_dispatch(lab, change, capsys):
    def intercept(profile):
        if profile.name != "beta":
            return
        if change == "factory_error":
            raise ValueError("private_marker")
        if change == "file":
            lab.source.write_text("private_marker = 2", encoding="utf-8")
        elif change == "prompt":
            lab.reviewer.write_text("private_marker", encoding="utf-8")
        else:
            lab.profiles["beta"]["base_url"] = REMOTE
            lab.save()

    lab.before_factory = intercept
    lab.queue([answer("preserved"), answer("unexpected")])
    result = lab.runner.start(*lab.args, step_profiles=ROUTE, files=[lab.source.name])
    assert lab.calls == [("alpha", "original", LOCAL)]
    assert result.status == "FAILED" and result.steps[0].answer == "preserved"
    assert result.sent_requests == 1 and result.total_tokens == 12
    assert "private_marker" not in repr((asdict(result), capsys.readouterr()))
    with lab.runner.factory() as db:
        assert sorted(db.scalars(sa.select(m.WorkflowAttempt.sent))) == [False, True]


@pytest.mark.parametrize("short", [0, 1])
def test_price_bound_after_truncated_answer_and_restart(lab, short):
    # 6 обычных, 4 кешированных, 2 выходных: 6*10 + 4*2 + 2*20 = 108 нано-USD.
    rates = [{"provider": "example", "model": model, "base_url": LOCAL, "source": "local",
              "effective_from": "2025-01-01", "input": "0.01", "cached_input": "0.002",
              "output": "0.02"} for model in ("original", "second")]
    price = lab.config.with_name("pricing.yaml")
    price.write_text(yaml.safe_dump({"rates": rates}), encoding="utf-8")
    limit = 2 * 108 + 8192 * 10 + 256 * 20 - short
    lab.queue([answer(), answer("partial", "length"), answer("complete")])
    first = lab.runner.start(*lab.args, step_profiles=ROUTE,
                             limits=WorkflowLimits(max_cost_usd_nano=limit))
    assert first.status == "FAILED" and first.cost_usd_nano == 216 and first.total_tokens == 24
    with lab.reopen() as runner:
        final = runner.resume(first.id)
        assert final.status == ("LIMIT" if short else "COMPLETED")
        assert final.sent_requests == len(lab.calls) == 3 - short
        assert final.cost_usd_nano == 108 * (3 - short)
        assert final.total_tokens == 12 * (3 - short)
        assert final.steps[0].request_id == first.steps[0].request_id
        price.unlink()
        assert runner.status(final.id) == final
    assert lab.calls == [("alpha", "original", LOCAL)] + [("beta", "second", LOCAL)] * (2 - short)


def test_live_uuid_and_mutable_callers_map(lab):
    rid = uuid4()
    entered, leave = Event(), Event()
    route = ROUTE.copy()

    def pause(messages):
        entered.set()
        assert leave.wait(20)
        return answer()

    lab.queue([pause, answer()])
    with lab.reopen() as peer, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lab.runner.start, *lab.args, run_id=rid, step_profiles=route)
        try:
            assert entered.wait(20)
            route["judge"] = "alpha"
            with pytest.raises(ValueError):
                peer.start(*lab.args, run_id=rid, step_profiles=route)
            assert peer.start(*lab.args, run_id=rid, step_profiles=ROUTE).status == "RUNNING"
            with pytest.raises(ValueError):
                peer.resume(rid)
        finally:
            leave.set()
        result = future.result(timeout=20)
        assert peer.status(rid) == result and result.status == "COMPLETED"
    assert lab.calls == [("alpha", "original", LOCAL), ("beta", "second", LOCAL)]


def test_review_stale_approval_after_fix_is_not_verification(lab):
    def verdict(approved):
        return answer(json.dumps({"candidate_sha256": digest("before"),
                                  "verdict": "approved" if approved else "rejected",
                                  "violations": [] if approved else ["wrong"],
                                  "recommendations": [] if approved else ["replace"]}))

    lab.queue([verdict(False), answer("after"), verdict(True)])
    result = ReviewRunner(lab.runner).run(
        lab.pid, "Task", ["Correct"], "before", max_corrections=1,
        step_profiles={"check": "beta", "fix": "alpha"},
        tool_check=ToolCheck(digest("before"), "PASSED"))
    assert result.candidate == "after" and result.corrections == 1
    assert not result.verified and result.model_status == "UNVERIFIED"
    assert lab.calls == [("beta", "second", LOCAL), ("alpha", "original", LOCAL),
                         ("beta", "second", LOCAL)]


@pytest.mark.parametrize("adapter", ["gemini_native", "openai_compat"])
@pytest.mark.parametrize("case", ["expired", "cancel", "config", "remaining", "timeout"])
def test_transport_boundary_after_preparation(lab, monkeypatch, adapter, case):
    """Аудит 0.8.1 № 1–2: сравниваем реестр не с chat, а с транспортом."""
    from llm_client.providers import openai_compat
    from llm_client.providers.gemini_native import GeminiProvider
    from llm_client.settings.profiles import ModelProfile

    rid = uuid4()
    calls, prepared = [], []
    lab.profiles["alpha"].update(provider=adapter, base_url=REMOTE)
    lab.save()

    def prepare():
        prepared.append(1)
        assert lab.runner.status(rid).sent_requests == 0
        if case == "expired":
            lab.clock.advance(3)
        elif case == "cancel":
            lab.runner.cancel(rid)
        elif case == "config" and len(prepared) == 1:
            raise ValueError("Не удалось подготовить запрос")
        elif case == "remaining":
            lab.clock.advance(1)

    def transport(timeout):
        calls.append(timeout)
        if case == "timeout":
            raise TimeoutError()
        if adapter == "gemini_native":
            data = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12}}
            return SimpleNamespace(status_code=200, json=lambda: data, close=lambda: None)
        choice = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage={"total_tokens": 12})

    if adapter == "gemini_native":
        monkeypatch.setattr(ModelProfile, "api_key", lambda self: prepare())
        factory = lambda p: GeminiProvider(p, transport=lambda req, timeout: transport(timeout))
    else:
        class Completions:
            @property
            def create(self):
                prepare()
                return lambda **kw: transport(kw["timeout"])

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        monkeypatch.setattr(openai_compat, "OpenAI", lambda **kw: sdk)
        factory = openai_compat.OpenAICompatProvider

    monkeypatch.setattr(lab.runner.client, "_provider_factory", factory)
    spec = WorkflowSpec.from_mapping({"name": "single", "steps": STEPS[:1]})
    result = lab.runner.start(spec, lab.pid, "Task", run_id=rid, step_profiles={"draft": "alpha"},
                              allow_external_profiles=["alpha"], limits=WorkflowLimits(max_seconds=2, max_requests=1))
    assert prepared == [1]
    if case in {"expired", "cancel", "config"}:
        expected = {"expired": ("LIMIT", "time_limit"), "cancel": ("CANCELLED", "cancel_requested"),
                    "config": ("FAILED", "preflight_error")}
        assert (result.status, result.error_code) == expected[case]
        assert not calls and result.sent_requests == 0 and not result.attempts[0].sent
        assert result.attempts[0].status == "NOT_SENT"
        if case == "config":
            resumed = lab.runner.resume(rid)
            assert resumed.status == "COMPLETED" and calls == [2] and resumed.sent_requests == 1
            assert [a.sent for a in resumed.attempts] == [False, True]
    elif case == "timeout":
        assert result.status == "UNKNOWN" and result.sent_requests == 1
        assert lab.runner.resume(rid).status == "UNKNOWN" and calls == [2]
    else:
        assert calls == [1] and result.status == "COMPLETED" and result.sent_requests == 1


@pytest.mark.parametrize("blocked", ["content", "finish_reason", "missing_usage", "invalid_count"])
def test_blocked_response_retains_only_safe_metrics(lab, blocked):
    """№ 4: отказ не сохраняет содержимое ответа и не обнуляет известный расход."""
    rate = dict(provider="local", model="original", base_url=LOCAL, effective_from="2020-01-01",
                source="local", input="0.001", output="0.002", cached_input="0")
    price = lab.config.with_name("pricing.yaml")
    price.write_text(yaml.safe_dump({"rates": [rate]}), encoding="utf-8")
    marker = "synthetic-value-081"
    reply = answer(marker)
    if blocked == "finish_reason":
        reply.content, reply.finish_reason = "not stored", marker
    elif blocked == "missing_usage":
        reply.usage = Usage()
    elif blocked == "invalid_count":
        reply.usage.cached = marker
        reply.elapsed = float("nan")
    reply.usage.raw = {marker: marker}
    reply.reasoning = marker
    def respond(messages):
        lab.clock.advance(0.25)
        return reply

    lab.queue([respond, answer("unexpected")])
    result = lab.runner.start(*lab.args, step_profiles=ROUTE, limits=WorkflowLimits(max_requests=1))
    assert (result.status, result.error_code) == ("FAILED", "blocked_response")
    assert len(lab.calls) == result.sent_requests == 1 and result.steps[1].status == "READY"
    assert result.steps[0].answer is None and result.attempts[0].finish_reason is None
    if blocked == "invalid_count":
        assert result.attempts[0].elapsed_ms == 250  # измерено часами цепочки, не взято из nan
    expected = (None, None) if blocked == "missing_usage" else (12, None if blocked == "invalid_count" else 10)
    for row in (result, result.steps[0], result.attempts[0], result.models[0]):
        assert (row.total_tokens, row.cost_usd_nano) == expected
    with lab.runner.factory() as db:
        req = db.get(m.LLMRequest, result.attempts[0].request_id)
        assert req.finish_reason is None and marker not in json.dumps(req.plan_metadata)
        assert db.scalar(sa.select(sa.func.count()).select_from(m.Message)) == 0
    price.unlink()
    with lab.reopen() as other:
        assert other.status(result.id) == result
        retried = other.resume(result.id)
        assert retried.status == "LIMIT" and retried.sent_requests == len(lab.calls) == 1
        assert (retried.total_tokens, retried.cost_usd_nano) == expected


def _interrupted_failure(lab, monkeypatch, failure, limits):
    """Запрос уже записан, но сборка отчёта шага прервана."""
    rate = dict(provider="local", model="original", base_url=LOCAL, effective_from="2020-01-01",
                source="local", input="0.001", output="0.002", cached_input="0")
    lab.config.with_name("pricing.yaml").write_text(yaml.safe_dump({"rates": [rate]}), encoding="utf-8")
    spec = WorkflowSpec.from_mapping({"name": "single", "steps": STEPS[:1]})
    rid = uuid4()
    lab.queue([failure, answer("retry")])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(lab.runner, "_settle", interrupt)
        with pytest.raises(KeyboardInterrupt):
            lab.runner.start(spec, lab.pid, "task", run_id=rid, step_profiles={"draft": "alpha"}, limits=limits)
    assert len(lab.calls) == 1
    return rid


@pytest.mark.parametrize("failure", ["empty_response", "blocked_response"])
@pytest.mark.parametrize("limit,exact", [("max_tokens", 8448 + 12), ("max_cost_usd_nano", 8704 + 10)])
@pytest.mark.parametrize("short", [0, 1])
def test_recovered_failure_preserves_usage(lab, monkeypatch, failure, limit, exact, short):
    reply = answer("" if failure == "empty_response" else "synthetic-value-081")
    rid = _interrupted_failure(lab, monkeypatch, reply, WorkflowLimits(**{limit: exact - short}))
    with lab.reopen() as runner:
        result = runner.resume(rid, retry_unknown=True)
        assert result.status == ("LIMIT" if short else "COMPLETED")
        assert result.sent_requests == len(lab.calls) == 2 - short
        first = result.attempts[0]
        assert (first.status, first.error_code, first.total_tokens, first.cost_usd_nano) == ("FAILED", failure, 12, 10)
        assert result.steps[0].answer == (None if short else "retry")
        for row in (result, result.steps[0], result.models[0]):
            assert row.total_tokens == row.known_total_tokens == (2 - short) * 12
            assert row.cost_usd_nano == row.known_cost_usd_nano == (2 - short) * 10
    with lab.reopen() as runner:
        assert runner.status(rid) == result


@pytest.mark.parametrize("code", ["empty_response", "blocked_response", "outcome_unknown"])
def test_recovered_status_matches_attempt(lab, monkeypatch, code):
    reply = {"empty_response": answer(""), "blocked_response": answer("synthetic-value-081"),
             "outcome_unknown": TimeoutError()}[code]
    rid = _interrupted_failure(lab, monkeypatch, reply, WorkflowLimits())
    unknown = code == "outcome_unknown"
    with lab.reopen() as runner:
        first = runner.resume(rid)
        for row in (first, first.steps[0], first.attempts[0]):
            assert (row.status, row.error_code) == ("UNKNOWN" if unknown else "FAILED", code)
        assert first.sent_requests == len(lab.calls) == 1
        assert first.total_tokens == (None if unknown else 12)
        second = runner.resume(rid)
        if unknown:
            assert second.status == "UNKNOWN" and len(lab.calls) == 1
            second = runner.resume(rid, retry_unknown=True)
        assert second.status == "COMPLETED" and second.sent_requests == len(lab.calls) == 2
        assert second.total_tokens == (None if unknown else 24)
