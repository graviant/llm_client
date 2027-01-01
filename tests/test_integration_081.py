"""W05: два интерфейса, исходный development и фактический журнал транспорта."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from typer.testing import CliRunner
import yaml

from llm_client import cli, LLMClient, workflow
from llm_client.providers.base import ChatResult, Usage
from llm_client.storage import models as m
from llm_client.workflow import WorkflowRunner
from llm_client.workflow_spec import WorkflowSpec


ROOT = Path(__file__).resolve().parents[1]
STEPS = ("plan", "implement", "review", "fix", "recheck", "summary")
INPUTS = ((), ("plan",), ("implement",), ("implement", "review"), ("fix",), ("fix", "recheck"))
NAMES = tuple("ABCBCA")
CLI_ROUTE = ["--role-profile", "analyst=A", "--role-profile", "reviewer=C",
             "--step-profile", "implement=B", "--step-profile", "fix=B"]
PY_ROUTE = dict(role_profiles={"analyst": "A", "reviewer": "C"},
                step_profiles={"implement": "B", "fix": "B"})


@pytest.fixture
def scenario(tmp_path, config, run_client, monkeypatch, controlled_clock):
    data = {"default": "C", "profiles": {
        name: dict(provider="openai_compat", model="synthetic-" + name,
                   base_url=("https://review.invalid/v1?detail=hidden081" if name == "C"
                             else "http://127.0.0.1:8000/v1"),
                   api_key_env=None, context_window=8192 if name == "B" else 32768,
                   tokenizer="utf8_bytes" if name == "B" else "cl100k_base",
                   max_output=512, tokenizer_safety=1.0) for name in "ABC"}}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/development.yaml").write_bytes((ROOT / "workflows/development.yaml").read_bytes())
    (tmp_path / "prompts/reviewer.md").write_text("review-instruction", encoding="utf-8")
    (tmp_path / "task.md").write_text("original-081", encoding="utf-8")
    root = tmp_path / "source"
    root.mkdir()
    (root / "sample.py").write_text("synthetic_source = 204", encoding="utf-8")
    db = tmp_path / "w05.sqlite3"
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "0005")
    with LLMClient(base_dir=tmp_path, database=db) as client:
        pid = client.register_project(root).id
    calls, events, replies = [], [], []

    def factory(profile):
        def chat(messages, **kwargs):
            events.append("call")
            calls.append((profile.name, profile.model, deepcopy(messages)))
            controlled_clock.advance(0.25)
            answer = replies.pop(0) if replies else "reply-" + STEPS[(len(calls) - 1) % 6]
            return ChatResult(answer, "stop", Usage(10, 2, 12), elapsed=0.25)
        return SimpleNamespace(chat=chat)

    def open_runner(path):
        return WorkflowRunner(path, base_dir=tmp_path, provider_factory=factory, clock=controlled_clock)

    echo = cli.typer.echo

    def display(line, *args, **kwargs):
        events.append(str(line))
        return echo(line, *args, **kwargs)

    monkeypatch.setattr(cli.typer, "echo", display)
    monkeypatch.setattr(workflow, "WorkflowRunner", open_runner)
    with open_runner(db) as runner:
        yield SimpleNamespace(pid=pid, db=db, calls=calls, events=events, replies=replies,
                              runner=runner, config=config, spec=WorkflowSpec.load(tmp_path, "development"),
                              common=["--project-id", str(pid), "--database", str(db)],
                              args=["workflow", "run", "development", "--project-id", str(pid),
                                    "--database", str(db), "--file", "sample.py", *CLI_ROUTE])


def assert_empty(s):
    assert s.calls == []
    with s.runner.engine.connect() as conn:
        for table in (m.WorkflowRun, m.WorkflowAttempt, m.LLMRequest, m.ChatSession, m.Message):
            assert conn.scalar(sa.select(sa.func.count()).select_from(table)) == 0


def test_w05_python_and_cli(scenario):
    s = scenario
    args = s.args + ["--allow-external-profile", "C"]
    cli_run = CliRunner()
    opts = dict(**PY_ROUTE, allow_external_profiles=("C",), files=["sample.py"])
    plans = s.runner.preview(s.spec, s.pid, "original-081", **opts)
    assert tuple(p.profile for p in plans) == NAMES
    assert tuple(p.pending_inputs for p in plans) == INPUTS
    assert plans[1].tokenizer == "utf8_bytes" and plans[1].context_window == 8192
    preview = cli_run.invoke(cli.app, args + ["--dry-run"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    for p in plans:
        assert f"{p.name} prompt={p.prompt} profile={p.profile}" in preview.output
        assert f"inputs={','.join(p.pending_inputs) or '-'} " in preview.output
    assert "files=sample.py" in preview.output
    assert_empty(s)
    result = s.runner.start(s.spec, s.pid, "original-081", **opts)
    assert (result.status, result.sent_requests, result.total_tokens) == ("COMPLETED", 6, 72)
    assert [(r.profile, r.sent_requests, r.total_tokens) for r in result.models] == [
        ("A", 2, 24), ("B", 2, 24), ("C", 2, 24)]
    assert tuple(a.profile for a in result.attempts) == NAMES
    for i, (profile, model, messages) in enumerate(s.calls):
        assert (profile, model) == (NAMES[i], "synthetic-" + NAMES[i])
        assert [msg["role"] for msg in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == ("review-instruction" if profile == "C" else "Роль")
        assert "synthetic_source = 204" in messages[1]["content"]
        assert json.loads(messages[2]["content"]) == {
            "original_task": "original-081", "step_task": s.spec.steps[i].task,
            "inputs": {name: "reply-" + name for name in INPUTS[i]}}
    s.events.clear()
    run_id = str(uuid4())
    actual = cli_run.invoke(cli.app, args + ["--run-id", run_id])
    assert actual.exit_code == 0, (actual.output, actual.exception)
    assert len(s.calls) == 12 and s.calls[:6] == s.calls[6:]
    assert preview.output in actual.output and "calls=6 tokens=72" in actual.output
    assert sum(" prompt=" in x for x in s.events[:s.events.index("call")]) == 6
    assert all(x not in actual.output for x in ("original-081", "hidden081", "reply-plan", "synthetic_source"))
    s.config.unlink()
    for sub in ("status", "resume"):
        saved = cli_run.invoke(cli.app, ["workflow", sub, run_id, "--database", str(s.db)])
        assert saved.exit_code == 0 and "calls=6 tokens=72" in saved.output
        assert saved.output.count("attempt=") == 6
    assert len(s.calls) == 12


def test_r04_r08_cli_cannot_send_without_specific_permission(scenario):
    s = scenario
    preview = CliRunner().invoke(cli.app, s.args + ["--dry-run"])
    assert preview.exit_code == 0 and preview.output.count("blocked=True") == 2
    assert "hidden081" not in preview.output
    blocked = CliRunner().invoke(cli.app, s.args)
    assert blocked.exit_code != 0 and "hidden081" not in blocked.output
    assert_empty(s)


def test_r07_other_sessions_remain_private_and_unchanged(scenario, tmp_path):
    s = scenario
    foreign = tmp_path / "another_project"
    foreign.mkdir()
    other_pid = s.runner.client.register_project(foreign).id
    sessions = [s.runner.client.create_session(pid).id for pid in (s.pid, other_pid)]
    with s.runner.write_factory.begin() as db:
        for pos, sid in enumerate(sessions):
            for seq, role in enumerate(("user", "assistant"), start=1):
                db.add(m.Message(session_id=sid, sequence_number=seq, role=role,
                                 content=f"unrelated-history-{pos}-{seq}"))

    def snapshot():
        with s.runner.engine.connect() as conn:
            return conn.execute(sa.select(m.Message.__table__).where(m.Message.session_id.in_(sessions))
                                .order_by(m.Message.id)).all()

    previous = snapshot()
    assert len(previous) == 4
    result = s.runner.start(s.spec, s.pid, "original-081", **PY_ROUTE, allow_external_profiles=["C"])
    assert result.session_id not in sessions and result.sent_requests == 6
    assert all("unrelated-history" not in msg["content"] and msg["role"] != "assistant"
               for _, _, messages in s.calls for msg in messages)
    assert previous == snapshot()
    with s.runner.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.SearchChunk)) == 0
        requests = db.scalars(sa.select(m.LLMRequest).where(m.LLMRequest.session_id == result.session_id)).all()
        assert len(requests) == 6
        for req in requests:
            assert req.plan_metadata["tokenizer"] == ("utf8_bytes" if req.profile_name == "B" else "cl100k_base")


def test_review_cli_shows_only_conditional_steps_and_exact_verdict(scenario, tmp_path):
    s = scenario
    candidate = "candidate-081"
    path = tmp_path / "proposed.txt"
    path.write_text(candidate, encoding="utf-8")
    args = ["review", *s.common, "--candidate", str(path), "--task", str(tmp_path / "task.md"),
            "--criterion", "criterion-081", "--step-profile", "check=C", "--step-profile", "fix=B",
            "--allow-external-profile", "C", "--max-corrections", "2"]
    preview = CliRunner().invoke(cli.app, args + ["--dry-run", "--show-candidate"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    assert preview.output.count("conditional=True") == 4
    assert candidate not in preview.output and "criterion-081" not in preview.output
    assert_empty(s)
    s.replies.append(json.dumps(dict(candidate_sha256=sha256(candidate.encode()).hexdigest(),
                                     verdict="approved", violations=[], recommendations=[])))
    actual = CliRunner().invoke(cli.app, args)
    assert actual.exit_code == 0, (actual.output, actual.exception)
    assert "model=APPROVED tools=NOT_RUN verified=False" in actual.output
    assert len(s.calls) == 1 and s.calls[0][0] == "C"
    assert candidate not in actual.output and "hidden081" not in actual.output
    assert "calls=1 tokens=12" in actual.output and "attempt=check:1" in actual.output


def test_response_checked_against_later_recipient_before_storage(scenario, monkeypatch):
    s = scenario
    data = yaml.safe_load(s.config.read_text("utf-8"))
    data["profiles"]["C"]["api_key_env"] = "LLMC_TEST_SYNTHETIC081"
    s.config.write_text(yaml.safe_dump(data), encoding="utf-8")
    marker = "synthetic-guard-marker-081"
    monkeypatch.setenv("LLMC_TEST_SYNTHETIC081", marker)
    s.replies.append(marker)
    result = s.runner.start(s.spec, s.pid, "original-081", **PY_ROUTE, allow_external_profiles=["C"])
    assert result.status != "COMPLETED" and len(s.calls) == 1
    assert marker not in repr(result)
    with s.runner.factory() as db:
        assert all(marker not in text for text in db.scalars(sa.select(m.Message.content)))
        assert marker not in json.dumps(db.get(m.WorkflowRun, result.id).definition)


@pytest.mark.parametrize("status,code", [("LIMIT", "request_limit"), ("FAILED", "empty_response")])
def test_cli_exit_distinguishes_execution_from_inspection(scenario, status, code):
    """№ 5: код команды запуска отражает исход, status только читает его."""
    s, rid, cr = scenario, str(uuid4()), CliRunner()
    args = s.args + ["--allow-external-profile", "C", "--run-id", rid]
    if status == "LIMIT":
        args += ["--max-requests", "0"]
    else:
        s.replies.extend(["", ""])
    db = ["--database", str(s.db)]
    for command in (args, ["workflow", "resume", rid, *db]):
        run = cr.invoke(cli.app, command)
        assert run.exit_code == 1 and f"{rid} {status}" in run.output and code in run.output
        read = cr.invoke(cli.app, ["workflow", "status", rid, *db])
        assert read.exit_code == 0 and f"{rid} {status}" in read.output and code in read.output
    assert len(s.calls) == (0 if status == "LIMIT" else 2)


def _review_args(s, tmp_path):
    candidate = tmp_path / "proposal-private.txt"
    candidate.write_text("initial-candidate", encoding="utf-8")
    return ["review", *s.common, "--candidate", str(candidate), "--task", str(tmp_path / "task.md"),
            "--criterion", "criterion", "--step-profile", "check=A", "--step-profile", "fix=B"]


def _verdict(approved):
    return json.dumps(dict(candidate_sha256=sha256(b"initial-candidate").hexdigest(),
                           verdict="approved" if approved else "rejected",
                           violations=[] if approved else ["issue"], recommendations=[] if approved else ["fix"]))


@pytest.mark.parametrize("source", ["task", "default_task", "review_task", "candidate"])
@pytest.mark.parametrize("change", ["edit", "delete", "revoke"])
def test_cli_input_changed_after_preview(scenario, tmp_path, monkeypatch, source, change):
    s = scenario
    args = _review_args(s, tmp_path)
    task = tmp_path / "task.md"
    if source in ("task", "default_task"):
        args = s.args + ["--allow-external-profile", "C"]
        if source == "task":
            args += ["--task", str(task)]
    else:
        args += ["--show-candidate"]
        s.replies.append(_verdict(True))
    path = tmp_path / "proposal-private.txt" if source == "candidate" else task
    show = cli._show_preview

    def edit(plans):
        show(plans)
        if change == "revoke":
            (tmp_path / ".llmignore").write_text(path.name, encoding="utf-8")
        elif change == "delete":
            path.unlink()
        else:
            path.write_text("changed-input", encoding="utf-8")

    monkeypatch.setattr(cli, "_show_preview", edit)
    result = CliRunner().invoke(cli.app, args)
    assert "prompt=" in result.output
    assert_empty(s)
    assert result.exit_code in (1, 2)
    assert all(x not in result.output for x in (path.name, "initial-candidate", "changed-input", "model=APPROVED"))


def test_task_rechecked_before_next_step_and_resume(scenario, tmp_path):
    s = scenario
    rid = uuid4()
    task = tmp_path / "task.md"

    def change_before_second_request(profile):
        if len(s.calls) == 1:
            task.write_text("edited", encoding="utf-8")
        return factory(profile)

    factory = s.runner.client._provider_factory
    with pytest.MonkeyPatch.context() as patch:
        def open_runner(db):
            return WorkflowRunner(db, base_dir=tmp_path, provider_factory=change_before_second_request,
                                  clock=s.runner.clock)
        patch.setattr(workflow, "WorkflowRunner", open_runner)
        run = CliRunner().invoke(cli.app, s.args + ["--allow-external-profile", "C", "--run-id", str(rid)])
    assert run.exit_code == 1 and "inputs_changed" in run.output
    first = s.runner.status(rid)
    assert first.steps[0].answer == "reply-plan" and not first.attempts[-1].sent
    assert s.runner.resume(rid).error_code == "inputs_changed" and len(s.calls) == 1
    task.write_text("original-081", encoding="utf-8")
    final = s.runner.resume(rid)
    assert final.status == "COMPLETED" and len(s.calls) == 6
    assert final.steps[0].request_id == first.steps[0].request_id


def test_review_candidate_rechecked_on_fix(scenario, tmp_path, monkeypatch):
    s = scenario
    args = _review_args(s, tmp_path)
    s.replies.extend([_verdict(False), "unexpected"])
    original = WorkflowRunner._start_prepared

    def change_before_fix(runner, *args, **kwargs):
        if len(s.calls) == 1:
            (tmp_path / "proposal-private.txt").write_text("edited", encoding="utf-8")
        return original(runner, *args, **kwargs)

    monkeypatch.setattr(WorkflowRunner, "_start_prepared", change_before_fix)
    result = CliRunner().invoke(cli.app, args + ["--show-candidate"])
    assert len(s.calls) == 1 and result.exit_code != 0
    assert "initial-candidate" not in result.output and "proposal-private" not in result.output


@pytest.mark.parametrize("case,exit_code,model,reason,calls", [
    ("approve", 0, "APPROVED", None, 1),
    ("reject", 3, "REJECTED", "correction_limit", 1),
    ("unchanged", 3, "REJECTED", "unchanged_candidate", 2),
    ("limit", 1, "UNVERIFIED", "request_limit", 0),
    ("invalid", 1, "UNVERIFIED", "invalid_verdict", 1),
    ("empty", 1, "UNVERIFIED", "empty_response", 1),
    ("fix_failed", 1, "REJECTED", "empty_response", 2),
    ("recheck_failed", 1, "UNVERIFIED", "invalid_verdict", 3),
])
def test_cli_review_exit_codes(scenario, tmp_path, case, exit_code, model, reason, calls):
    s = scenario
    args = _review_args(s, tmp_path)
    if case == "limit":
        args += ["--max-requests", "0"]
    elif case == "reject":
        args = args[:-2] + ["--max-corrections", "0"]
    s.replies.extend({
        "approve": [_verdict(True)], "reject": [_verdict(False)], "limit": [],
        "unchanged": [_verdict(False), "initial-candidate"], "invalid": ["not-json"], "empty": [""],
        "fix_failed": [_verdict(False), ""], "recheck_failed": [_verdict(False), "new", "not-json"],
    }[case])
    result = CliRunner().invoke(cli.app, args)
    assert len(s.calls) == calls and f"model={model} tools=NOT_RUN verified=False" in result.output
    assert reason is None or reason in result.output
    assert result.exit_code == exit_code, result.output


def test_cli_does_not_publish_stale_approval(scenario, tmp_path, monkeypatch):
    from llm_client.review import ReviewRunner
    args = _review_args(scenario, tmp_path)
    scenario.replies.append(_verdict(True))
    run = ReviewRunner.run

    def edit_after_reply(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        assert result.model_status == "APPROVED"
        (tmp_path / "proposal-private.txt").write_text("new-candidate", encoding="utf-8")
        return result

    monkeypatch.setattr(ReviewRunner, "run", edit_after_reply)
    result = CliRunner().invoke(cli.app, args + ["--show-candidate"])
    assert len(scenario.calls) == 1 and result.exit_code == 1 and "inputs_changed" in result.output
    assert "APPROVED" not in result.output and "initial-candidate" not in result.output
