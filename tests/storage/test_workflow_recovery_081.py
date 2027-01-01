"""S01–S02: сохранённый маршрут, восстановление и повторная проверка доступа."""
from uuid import uuid4

import pytest
import sqlalchemy as sa

from llm_client.storage import models as m
from llm_client.workflow import WorkflowRunner
from test_workflow import env
from test_workflow_081 import reply, routed


@pytest.mark.parametrize("change", ["file", "profile", "prompt", "access"])
def test_recheck_after_preview_before_write(routed, change):
    lab = routed

    def revoke(rows):
        assert len(rows) == 2
        if change == "profile":
            lab.profiles["B"]["base_url"] = "https://example.invalid/v1"
            lab.save()
        elif change == "prompt":
            (lab.runner.base_dir / "prompts/reviewer.md").write_text("changed", encoding="utf-8")
        elif change == "access":
            (lab.root / ".llmignore").write_text("file.py", encoding="utf-8")
        else:
            (lab.root / "file.py").write_text("changed", encoding="utf-8")

    with pytest.raises(ValueError) as exc:
        lab.runner.start(*lab.args, step_profiles=lab.routes, files=["file.py"], on_preview=revoke)
    assert "file.py" not in str(exc.value) and "changed" not in str(exc.value).split(":")[0]
    assert not lab.log
    with lab.runner.factory() as db:
        assert db.scalar(sa.select(sa.func.count()).select_from(m.WorkflowRun)) == 0


def test_unknown_not_hidden_by_not_sent_after_restart(routed):
    lab = routed

    def fail(messages):
        lab.clock.advance(0.25)
        raise TimeoutError()

    lab.provider.extend([reply("draft"), fail, reply("ok")])
    result = lab.runner.start(*lab.args, step_profiles=lab.routes)
    assert result.status == "UNKNOWN" and result.attempts[-1].elapsed_ms == 250
    lab.profiles["B"]["tokenizer"] = "cl100k_base"
    lab.save()
    with WorkflowRunner(lab.runner.database, base_dir=lab.runner.base_dir, clock=lab.clock,
                        provider_factory=lab.runner.client._provider_factory) as other:
        blocked = other.resume(result.id, retry_unknown=True)
        assert blocked.error_code == "model_changed" and not blocked.attempts[-1].sent
        lab.profiles["B"]["tokenizer"] = "utf8_bytes"
        lab.save()
        assert other.resume(result.id).status == "UNKNOWN"
        assert len(lab.log) == 2
        final = other.resume(result.id, retry_unknown=True)
        assert final.status == "COMPLETED" and final.sent_requests == 3
        assert final.total_tokens is None and final.known_total_tokens == 28
        assert final.steps[0] == result.steps[0]
        assert [p for p, _, _ in lab.log] == ["A", "B", "B"]


def test_replay_without_configuration_or_materials(routed):
    lab = routed
    rid = uuid4()
    lab.provider.extend([reply("draft"), reply("ok")])
    options = dict(files=["file.py"], run_id=rid, step_profiles=lab.routes)
    result = lab.runner.start(*lab.args, **options)
    (lab.root / "file.py").unlink()
    (lab.runner.base_dir / "config/models.yaml").unlink()
    assert lab.runner.start(*lab.args, **options) == result
    lab.routes["s1"] = "A"
    with pytest.raises(ValueError):
        lab.runner.start(*lab.args, **options)
    assert len(lab.log) == 2


def test_legacy_resume_uses_saved_profile_and_preserves_definition(routed):
    lab = routed
    lab.data["default"] = "A"
    lab.save()
    rid = uuid4()
    lab.provider.extend([reply("saved"), KeyboardInterrupt(), reply("new")])
    with pytest.raises(KeyboardInterrupt):
        lab.runner.start(*lab.args, run_id=rid)
    with lab.runner.write_factory.begin() as db:
        run = db.get(m.WorkflowRun, rid)
        legacy = {k: v for k, v in run.definition.items()
                  if k not in {"route_version", "requested_routes", "routes", "elapsed_ms"}}
        run.definition = legacy
    lab.data["default"] = "cloud"
    lab.save()
    first = lab.runner.status(rid)
    assert lab.runner.start(*lab.args, run_id=rid) == first
    assert lab.runner.resume(rid).status == "UNKNOWN"
    final = lab.runner.resume(rid, retry_unknown=True)
    assert final.status == "COMPLETED" and [p for p, _, _ in lab.log] == ["A"] * 3
    assert final.steps[0] == first.steps[0]
    with lab.runner.factory() as db:
        assert db.get(m.WorkflowRun, rid).definition == legacy
