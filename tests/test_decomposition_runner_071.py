"""D07/D09 версии 0.7.1: сборка, границы и исполнение с подставным провайдером."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from llm_client import DecompositionPlan, DecompositionRunner, PlanError, WorkflowLimits, cli
from llm_client import decomposition_runner as runner_module
from llm_client.decomposition_assembly import _assembly, _check_interfaces, _parse_source
from llm_client.providers.base import ChatResult, Usage
from llm_client.providers.retry import with_retry
from test_decomposition_materials_071 import lab, setup_profile
from test_audit_071_stage2_b02 import change_sampling, profile_data, write_profile
from test_audit_071_stage2_b05 import delayed


def contract(lab):
    return {"steps": [
        {"id": "tests", "outputs": ["tests/test_negative.py"],
         "coverage": [{"requirement": "R3", "path": "tests/test_negative.py", "symbol": "test_negative"}]},
        {"id": "calculate", "outputs": ["calculator.py"],
         "coverage": [{"requirement": "R1", "path": "calculator.py", "symbol": "total"}]},
        {"id": "validate", "outputs": ["validator.py"],
         "coverage": [{"requirement": "R2", "path": "validator.py", "symbol": "validate"}]}],
        "interfaces": [
            {"consumer": "calculator.py", "provider": "validator.py", "symbol": "validate"},
            {"consumer": "tests/test_negative.py", "provider": "validator.py", "symbol": "validate"},
            {"consumer": "tests/test_negative.py", "provider": "calculator.py", "symbol": "total"}]}


SOURCES = {
    "validator.py": "def validate(value):\n    if value < 0: raise ValueError('negative')\n    return value  # NEW_VALIDATOR\n",
    "calculator.py": "import validator as v\n\ndef total(value):\n    return v.validate(value) * 2  # NEW_CALCULATOR\n",
    "tests/test_negative.py": "from calculator import total\nfrom validator import validate as check\n\n"
                              "def test_negative():\n    assert total(0) == 0\n    try: check(-1)\n"
                              "    except ValueError: pass\n    else: raise AssertionError('negative')\n"
                              "    # NEW_TEST\n",
}


def response(lab, uid, source=None, *, finish="stop", usage=None):
    spec = next(row for row in contract(lab)["steps"] if row["id"] == uid)
    value = {"step_id": uid, "files": [{"path": p, "source": SOURCES[p] if source is None else source}
                                      for p in spec["outputs"]], "coverage": spec["coverage"]}
    return ChatResult(json.dumps(value, ensure_ascii=False), finish, usage or Usage(20, 10, 30))


class Scripted:
    def __init__(self, lab, answers=None, *, on_create=None, on_chat=None):
        self.answers = list(answers if answers is not None else
                            [response(lab, uid) for uid in ("validate", "calculate", "tests")])
        self.on_create, self.on_chat = on_create, on_chat
        self.created, self.calls = [], []

    def __call__(self, profile):
        self.created.append(deepcopy(profile))
        if self.on_create:
            self.on_create(len(self.created), profile)
        outer = self

        class Provider:
            def __init__(self):
                self.profile = profile

            def chat(self, messages):
                outer.calls.append(deepcopy(messages))
                if outer.on_chat:
                    outer.on_chat(len(outer.calls), messages)
                item = outer.answers.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return Provider()


def execute(lab, fake, *, assembly=None, files=False, **options):
    r = DecompositionRunner(lab.db, base_dir=lab.base, provider_factory=fake, **options.pop("runner", {}))
    args = dict(project_id=lab.pid, session_id=lab.sid, **options)
    assembly = contract(lab) if assembly is None else assembly
    if files:
        paths = lab.documents()
        p = lab.base / "assembly.json"
        p.write_text(json.dumps(assembly), encoding="utf-8")
        return r.run_files(*paths, p, **args)
    return r.run(DecompositionPlan(lab.req, lab.plan), lab.spec, assembly, **args)


def inputs(call):
    return "\n".join(m["content"] for m in call)


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("files", [False, True])
def test_d07_d09_complete_explicit_dag_no_project_or_history_writes(lab, merge, files):
    setup_profile(lab.base, 8000, merge=merge)
    original_db = sha256(lab.db.read_bytes()).digest()
    original_files = {p: p.read_bytes() for p in lab.root.rglob("*") if p.is_file()}
    fake = Scripted(lab)
    result = execute(lab, fake, files=files)
    assert result.assembled and result.status == "ASSEMBLED" and result.provider_calls == 3
    assert result.total_tokens == 90 and result.cost_usd_nano is None
    assert result.tool_status == "not_run" and result.verified is False
    assert [s.plan_position for s in result.steps] == [3, 2, 1]
    assert all(s.status == "COMPLETED" and s.provider_called for s in result.steps)
    assert result.interfaces_checked == 3
    assert {e.requirement for e in result.coverage} == {"R1", "R2", "R3"}
    assert {f.path: f.source for f in result.files} == SOURCES
    assert all(f.sha256 == sha256(f.source.encode()).hexdigest() for f in result.files)
    assert "NEW_VALIDATOR" not in repr(result)
    assert len(fake.calls) == 3
    for s, call in zip(result.steps, fake.calls):
        assert s.estimated_tokens == sum(len(m["content"]) for m in call) <= s.prompt_budget
        assert [m["role"] for m in call] == ["system"] + (["user"] if merge else ["user", "user"])
        assert all(marker not in inputs(call) for marker in
                   ("UNRELATED_BODY", "OWN_HISTORY_BODY", "OTHER_SESSION_BODY", "FOREIGN_PROJECT_BODY"))
    assert "NEW_VALIDATOR" not in inputs(fake.calls[0])
    assert "NEW_VALIDATOR" in inputs(fake.calls[1]) and "NEW_CALCULATOR" not in inputs(fake.calls[1])
    assert all(marker in inputs(fake.calls[2]) for marker in ("NEW_VALIDATOR", "NEW_CALCULATOR"))
    assert "NEW_TEST" not in inputs(fake.calls[2])
    assert sha256(lab.db.read_bytes()).digest() == original_db
    assert {p: p.read_bytes() for p in lab.root.rglob("*") if p.is_file()} == original_files


def test_d07_incompatible_signature_cannot_assemble(lab):
    fake = Scripted(lab, [response(lab, "validate", "def validate(value, limit): return value\n"),
                          response(lab, "calculate")])
    result = execute(lab, fake)
    assert not result.assembled and not result.files and not result.coverage
    assert result.error_code == "assembly_interface" and result.provider_calls == 2
    assert [s.status for s in result.steps] == ["COMPLETED", "FAILED", "BLOCKED"]
    assert result.total_tokens == 60 and len(fake.answers) == 0


@pytest.mark.parametrize("disruption,expected", [
    ("failure", "outcome_unknown"), ("incomplete", "incomplete_response"),
    ("invalid_json", "structure"), ("missing_evidence", "assembly_coverage"),
    ("symbol", "assembly_coverage"), ("syntax", "assembly_syntax"),
    ("unassigned_path", "assembly_output"), ("extra_field", "structure"),
    ("wrong_step", "assembly_response"), ("missing_usage", "missing_usage"),
    ("inconsistent_usage", "inconsistent_usage"),
])
def test_d09_rejected_output_never_becomes_dependency(lab, disruption, expected):
    first = response(lab, "validate")
    limits = WorkflowLimits()
    if disruption == "failure":
        first = RuntimeError("PRIVATE_DIAGNOSTIC")
    elif disruption == "incomplete":
        first.finish_reason = "length"
    elif disruption == "invalid_json":
        first.content = "некорректный JSON PRIVATE_DIAGNOSTIC"
    elif disruption == "symbol":
        first = response(lab, "validate", "def wrong(value): return value\n")
    elif disruption == "syntax":
        first = response(lab, "validate", "def validate(value)\n")
    elif disruption == "missing_usage":
        first.usage = Usage()
        limits = WorkflowLimits(max_tokens=10_000_000)
    elif disruption == "inconsistent_usage":
        first.usage = Usage(20, 10, 5)
    else:
        body = json.loads(first.content)
        if disruption == "missing_evidence":
            body["coverage"][0]["requirement"] = "NEVER"
        elif disruption == "unassigned_path":
            body["files"][0]["path"] = "other.py"
        elif disruption == "extra_field":
            body["tests_passed"] = True
        elif disruption == "wrong_step":
            body["step_id"] = "calculate"
        first.content = json.dumps(body)
    fake = Scripted(lab, [first])
    result = execute(lab, fake, limits=limits)
    assert not result.assembled and not result.files and not result.coverage
    assert result.error_code == expected and result.provider_calls == 1
    assert len(fake.created) == len(fake.calls) == 1
    assert [s.status for s in result.steps[1:]] == ["BLOCKED", "BLOCKED"]
    assert "PRIVATE_DIAGNOSTIC" not in repr(result)


@pytest.mark.parametrize("change", ["cycle", "coverage", "duplicate_owner", "unknown_interface",
                                     "missing_dependency", "unassigned_output", "missing_material"])
def test_invalid_preflight_never_creates_provider(lab, change):
    spec = contract(lab)
    if change == "cycle":
        lab.plan["subtasks"][2]["depends_on"] = ["tests"]
    elif change == "coverage":
        spec["steps"][1]["coverage"][0]["requirement"] = "R2"
    elif change == "duplicate_owner":
        spec["steps"][1]["outputs"] = ["validator.py"]
    elif change == "unknown_interface":
        spec["interfaces"][0]["provider"] = "other.py"
    elif change == "missing_dependency":
        lab.plan["subtasks"][1]["depends_on"] = []
    elif change == "unassigned_output":
        spec["steps"][2]["outputs"] = ["other.py"]
        spec["steps"][2]["coverage"][0]["path"] = "other.py"
        spec["interfaces"] = [e for e in spec["interfaces"] if e["provider"] != "validator.py"]
    else:
        lab.spec["steps"][2]["required"] = [{"path": "missing.py"}]
    fake = Mock(side_effect=AssertionError("Нельзя создавать провайдер"))
    if change == "missing_material":
        result = execute(lab, fake, assembly=spec)
        assert not result.assembled and result.error_code == "materials_not_ready"
    else:
        with pytest.raises(PlanError):
            execute(lab, fake, assembly=spec)
    fake.assert_not_called()


@pytest.mark.parametrize("validator,caller,code", [
    ("def validate(value, /): return value", "validate(value=1)", "assembly_interface"),
    ("def validate(*, value): return value", "validate(1)", "assembly_interface"),
    ("def validate(value, extra=0): return value", "validate(1, extra=2)", None),
    ("def validate(value, *args, **kwargs): return value", "validate(1, 2, flag=True)", None),
    ("def validate(value): return value", "validate(1, 2)", "assembly_interface"),
    ("def validate(value): return value", "validate(other=1)", "assembly_interface"),
    ("def validate(value): return value", "validate(*[1])", "assembly_interface_unsupported"),
    ("def validate(value): return value", "validate(**{'value':1})", "assembly_interface_unsupported"),
    ("def validate(value): return value", "0", "assembly_interface"),
    ("def validate(value): return value", "helper(validate)", "assembly_interface_unsupported"),
    ("@decorator\ndef validate(value): return value", "validate(1)", "assembly_interface_unsupported"),
    ("async def validate(value): return value", "validate(1)", "assembly_interface_unsupported"),
    ("def validate(value): return value\nvalidate = something", "validate(1)", "assembly_interface"),
])
def test_static_actual_signature_and_calls(lab, validator, caller, code):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    trees = {"validator.py": _parse_source(validator),
             "calculator.py": _parse_source("from validator import validate\n\ndef total(value):\n    return " + caller)}
    if code is None:
        assert _check_interfaces(spec, trees) == 1
    else:
        with pytest.raises(PlanError) as err:
            _check_interfaces(spec, trees)
        assert err.value.code == code


@pytest.mark.parametrize("source,expected", [
    ("from validator import validate\n\ndef total(validate): return validate(1)", "assembly_interface_unsupported"),
    ("def total(x):\n    from validator import validate\n    return validate(x)", "assembly_interface_unsupported"),
    ("from validator import *\ndef total(x): return validate(x)", "assembly_interface_unsupported"),
    ("from validator import other\ndef total(x): return other(x)", "assembly_interface"),
    ("import validator\ndef total(x): return getattr(validator, 'validate')(x)", "assembly_interface_unsupported"),
])
def test_unconfirmed_interface_not_silently_accepted(lab, source, expected):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    with pytest.raises(PlanError) as err:
        _check_interfaces(spec, {"validator.py": _parse_source(SOURCES["validator.py"]),
                                 "calculator.py": _parse_source(source)})
    assert err.value.code == expected


@pytest.mark.parametrize("maximum,expected_calls", [(0, 0), (1, 1), (2, 2), (3, 3)])
def test_request_limit_exact(lab, maximum, expected_calls):
    fake = Scripted(lab)
    result = execute(lab, fake, limits=WorkflowLimits(max_requests=maximum))
    assert result.provider_calls == len(fake.calls) == len(fake.created) == expected_calls
    assert result.assembled == (maximum == 3)
    if maximum != 3:
        assert result.status == "LIMIT" and result.error_code == "request_limit"


@pytest.mark.parametrize("offset,expected_calls", [(-1, 0), (0, 1), (29, 1), (30, 2), (60, 3)])
def test_token_limit_reserves_physical_window_and_output(lab, offset, expected_calls):
    setup_profile(lab.base, 8000)
    fake = Scripted(lab)
    result = execute(lab, fake, limits=WorkflowLimits(max_tokens=8200+offset))
    assert result.provider_calls == len(fake.calls) == expected_calls
    assert result.total_tokens == 30 * expected_calls
    assert result.assembled == (expected_calls == 3)
    if expected_calls < 3:
        assert result.error_code == "token_limit"


def test_unknown_price_refuses_before_provider(lab):
    fake = Mock(side_effect=AssertionError("Не должен создаваться"))
    result = execute(lab, fake, limits=WorkflowLimits(max_cost_usd_nano=10_000_000))
    assert result.status == "LIMIT" and result.error_code == "cost_limit" and result.provider_calls == 0
    fake.assert_not_called()


def price(lab, rate="1"):
    path = lab.base / "config/pricing.yaml"
    path.write_text(json.dumps({"rates": [{"provider": "local", "model": "small",
                                           "base_url": "https://example.invalid/v1", "effective_from": "2020-01-01",
                                           "source": "local", "input": rate, "output": rate}]}), encoding="utf-8")
    return path


@pytest.mark.parametrize("offset,expected_calls", [(-1, 0), (0, 1), (30_000, 2), (60_000, 3)])
def test_money_limit_exact(lab, offset, expected_calls):
    setup_profile(lab.base, 8000)
    price(lab)
    fake = Scripted(lab)
    result = execute(lab, fake, limits=WorkflowLimits(max_cost_usd_nano=8_200_000+offset))
    assert result.provider_calls == len(fake.calls) == expected_calls
    assert result.cost_usd_nano == 30_000 * expected_calls
    assert result.assembled == (expected_calls == 3)


@pytest.mark.parametrize("merge", [False, True])
def test_dependency_results_are_mandatory_and_rebudgeted(lab, merge):
    long = SOURCES["validator.py"] + "# " + "x" * 5500 + "\n"
    setup_profile(lab.base, 16_000, merge=merge)
    answers = [response(lab, "validate", long), response(lab, "calculate"), response(lab, "tests")]
    control = execute(lab, Scripted(lab, answers))
    assert control.assembled
    required = control.steps[1].required_tokens
    for offset, count in ((-1, 1), (0, 2)):
        setup_profile(lab.base, required + offset, merge=merge)
        fake = Scripted(lab, answers)
        result = execute(lab, fake)
        assert result.provider_calls == len(fake.calls) == count
        assert result.steps[1].required_tokens == required
        assert result.steps[1].deficit == max(0, -offset)
        if offset < 0:
            assert result.error_code == "material_budget" and result.status == "LIMIT"
        else:
            assert sum(len(m["content"]) for m in fake.calls[1]) == required
            assert "x" * 5500 in inputs(fake.calls[1])


@pytest.mark.parametrize("change", ["source", "policy", "prompt", "profile", "index", "tariff", "provider_profile"])
def test_change_before_dispatch_refuses_stale_preview(lab, change):
    if change == "index":
        delayed(lab)
        lab.spec["steps"][2]["optional"] = [{"path": "manual_note.txt"}]
    if change == "tariff":
        price(lab)
    if change == "profile":
        change_sampling(lab, {"top_k": 1})
    def alter(n, profile):
        if change == "source":
            (lab.root / "validator.py").write_text("def validate(x): return x+1\n", encoding="utf-8")
        elif change == "policy":
            (lab.root / ".llmignore").write_text("validator.py\n", encoding="utf-8")
        elif change == "prompt":
            (lab.base / "prompts/analyst.md").write_text("Изменённая инструкция\n", encoding="utf-8")
        elif change == "profile":
            change_sampling(lab, {"top_k": True})
        elif change == "index":
            lab.index()
        elif change == "tariff":
            price(lab, "2")
        else:
            profile.sampling["temperature"] = 0.2
    fake = Scripted(lab, on_create=alter)
    result = execute(lab, fake)
    assert result.status == "FAILED" and result.provider_calls == len(fake.calls) == 0
    assert result.error_code == ("profile_changed" if change == "provider_profile"
                                 else "tariff_changed" if change == "tariff" else "material_changed")
    assert not result.files


def test_documents_rechecked_immediately_before_dispatch(lab):
    def alter(n, profile):
        (lab.base / "assembly.json").write_text("{}", encoding="utf-8")
    fake = Scripted(lab, on_create=alter)
    result = execute(lab, fake, files=True)
    assert result.status == "FAILED" and result.error_code == "material_changed"
    assert result.provider_calls == len(fake.calls) == 0


def test_after_response_changed_source_cannot_feed_dependency(lab):
    def alter(n, messages):
        (lab.root / ".llmignore").write_text("validator.py\n", encoding="utf-8")
    fake = Scripted(lab, on_chat=alter)
    result = execute(lab, fake)
    assert result.status == "FAILED" and result.error_code == "material_changed"
    assert result.provider_calls == len(fake.calls) == 1 and not result.files


def test_no_automatic_physical_retry(lab):
    from openai import APIStatusError
    from types import SimpleNamespace
    called = []
    class Provider:
        def __init__(self, profile):
            self.profile = profile

        def chat(self, messages):
            def send():
                called.append(1)
                res = SimpleNamespace(status_code=429, request=SimpleNamespace(headers={}),
                                      headers={}, history=[], next_request=None)
                raise APIStatusError("PRIVATE_DIAGNOSTIC", response=res, body=None)
            return with_retry(send, attempts=8, log=lambda _: pytest.fail("Нельзя журналировать ответ"))
    result = execute(lab, Provider)
    assert result.status == "FAILED" and result.error_code == "provider_rejected"
    assert result.provider_calls == len(called) == 1


def test_physical_guard_sees_change_inside_adapter(lab):
    physical = []
    class Provider:
        def __init__(self, profile):
            self.profile = profile

        def chat(self, messages):
            (lab.root / ".llmignore").write_text("validator.py\n", encoding="utf-8")
            return with_retry(lambda: physical.append(1) or response(lab, "validate"))
    result = execute(lab, Provider)
    assert result.error_code == "material_changed" and result.status == "FAILED"
    assert result.provider_calls == 1 and physical == []


@pytest.mark.parametrize("during", ["factory", "response"])
def test_time_limit_does_not_allow_late_success(lab, during):
    clock = [0]
    def create(n, profile):
        if during == "factory":
            clock[0] = 4
    def chat(n, messages):
        if during == "response":
            clock[0] = 4
    fake = Scripted(lab, on_create=create, on_chat=chat)
    result = execute(lab, fake, limits=WorkflowLimits(max_seconds=3), runner={"clock": lambda: clock[0]})
    assert result.status == "LIMIT" and result.error_code == "time_limit"
    assert result.provider_calls == len(fake.calls) == (0 if during == "factory" else 1)
    assert fake.created[0].timeout <= 3


def test_model_text_never_executed_even_when_parsed(lab, tmp_path):
    marker = tmp_path / "MUST_NOT_EXIST"
    code = "from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('NO')\n" + SOURCES["validator.py"]
    fake = Scripted(lab, [response(lab, "validate", code), response(lab, "calculate"), response(lab, "tests")])
    result = execute(lab, fake)
    assert result.assembled and not marker.exists() and not result.verified


def test_cli_explicit_execute_success_failure_and_safe_diagnostics(lab, monkeypatch):
    docs = lab.documents()
    assembly = lab.base / "assembly.json"
    assembly.write_text(json.dumps(contract(lab)), encoding="utf-8")
    argv = ["decomposition-run", "--requirements", str(docs[0]), "--plan", str(docs[1]),
            "--materials", str(docs[2]), "--assembly", str(assembly), "--project-id", str(lab.pid),
            "--session-id", str(lab.sid), "--database", str(lab.db), "--base-dir", str(lab.base)]
    fake = Scripted(lab)
    monkeypatch.setattr(runner_module, "create_provider", fake)
    omitted = CliRunner().invoke(cli.app, argv)
    assert omitted.exit_code != 0 and not fake.created
    good = CliRunner().invoke(cli.app, argv+["--execute"])
    assert good.exit_code == 0 and "ASSEMBLED" in good.output and "3, 2, 1" in good.output
    assert "NEW_VALIDATOR" not in good.output and "тесты предложения не запускались" in good.output
    fake2 = Scripted(lab, [RuntimeError("PRIVATE_DIAGNOSTIC")])
    monkeypatch.setattr(runner_module, "create_provider", fake2)
    bad = CliRunner().invoke(cli.app, argv+["--execute", "--show-result"])
    assert bad.exit_code == 1 and "UNKNOWN" in bad.output and "PRIVATE_DIAGNOSTIC" not in bad.output
    assert "NEW_VALIDATOR" not in bad.output
    fake3 = Scripted(lab)
    monkeypatch.setattr(runner_module, "create_provider", fake3)
    shown = CliRunner().invoke(cli.app, argv+["--execute", "--show-result"])
    assert shown.exit_code == 0 and "NEW_VALIDATOR" in shown.output


@pytest.mark.parametrize("stage", [1, 2])
def test_failure_at_later_step_prevents_global_success(lab, stage):
    answers = [response(lab, uid) for uid in ("validate", "calculate", "tests")]
    answers[stage] = TimeoutError("PRIVATE_DIAGNOSTIC")
    fake = Scripted(lab, answers)
    result = execute(lab, fake)
    assert result.status == "UNKNOWN" and result.provider_calls == stage+1
    assert not result.files and not result.coverage and not result.assembled
    assert all(s.status == "COMPLETED" for s in result.steps[:stage])
    assert result.steps[stage].status == "UNKNOWN"
    assert all(s.status == "BLOCKED" for s in result.steps[stage+1:])


def test_declared_missing_provider_symbol_detected_before_consumer(lab):
    # Якорь требования остался, но интерфейс, который нужен потребителю,
    # отсутствует. Модель не должна получать второй запрос.
    spec = contract(lab)
    spec["interfaces"][0]["symbol"] = "validate_v2"
    fake = Scripted(lab)
    result = execute(lab, fake, assembly=spec)
    assert result.error_code == "assembly_interface" and result.provider_calls == 1
    assert not result.assembled and not result.files


def test_only_direct_dependency_results_are_passed(lab):
    lab.plan["subtasks"][0]["depends_on"] = ["calculate"]
    spec = contract(lab)
    spec["interfaces"] = [e for e in spec["interfaces"]
                          if (e["consumer"], e["provider"]) != ("tests/test_negative.py", "validator.py")]
    body = "from calculator import total\ndef test_negative(): return total(0)\n"
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate"), response(lab, "tests", body)])
    result = execute(lab, fake, assembly=spec)
    assert result.assembled and result.interfaces_checked == 2
    assert "NEW_CALCULATOR" in inputs(fake.calls[2]) and "NEW_VALIDATOR" not in inputs(fake.calls[2])


def test_provider_profile_mutated_after_response_stops_next_step(lab):
    class Provider:
        def __init__(self, profile):
            self.profile = profile
        def chat(self, messages):
            self.profile.sampling["temperature"] = 0.1
            return response(lab, "validate")
    result = execute(lab, Provider)
    assert result.error_code == "profile_changed" and result.provider_calls == 1
    assert not result.files and not result.assembled


def test_usage_above_reserved_bound_stops_without_more_calls(lab):
    setup_profile(lab.base, 8000)
    fake = Scripted(lab, [response(lab, "validate", usage=Usage(8200, 1, 8201))])
    result = execute(lab, fake)
    assert result.status == "FAILED" and result.error_code == "usage_exceeds_bound"
    assert result.provider_calls == 1 and result.total_tokens == 8201


def test_native_reasoning_usage_shared_accounting(lab):
    data = profile_data(lab)
    profile = data["profiles"]["small"]
    profile.update(provider="gemini_native", model="gemini-helium",
                   base_url="https://generativelanguage.googleapis.com/v1beta")
    write_profile(lab, data)
    fake = Scripted(lab, [response(lab, uid, usage=Usage(20, 10, 35, reasoning=5, tool_tokens=0,
                                                       adapter="gemini_native"))
                         for uid in ("validate", "calculate", "tests")])
    result = execute(lab, fake)
    assert result.assembled and result.total_tokens == 105 and result.provider_calls == 3


def test_compatible_gemini_without_total_stops_limited_chain(lab):
    data = profile_data(lab)
    data["profiles"]["small"]["model"] = "gemini-helium"
    write_profile(lab, data)
    fake = Scripted(lab, [response(lab, "validate", usage=Usage(20, 10))])
    result = execute(lab, fake, limits=WorkflowLimits(max_tokens=10_000_000))
    assert result.error_code == "missing_usage" and result.provider_calls == 1
    assert result.total_tokens is None and not result.files


def test_scoped_search_change_outside_assembly_is_not_drift(lab):
    delayed(lab, "outside.txt", "Учебный внешний материал")
    def update(n, profile):
        if n == 1:
            lab.index()
    fake = Scripted(lab, on_create=update)
    result = execute(lab, fake)
    assert result.assembled and len(fake.calls) == 3
    assert all("Учебный внешний материал" not in inputs(call) for call in fake.calls)


def test_response_policy_checks_decoded_source_and_never_exposes_marker(lab, monkeypatch):
    marker = "PUBLIC_CLASSROOM_MARKER"
    setup_profile(lab.base, 8000, extra="LLMC_TEST_ASSEMBLY_POLICY")
    monkeypatch.setenv("LLMC_TEST_ASSEMBLY_POLICY", marker)
    fake = Scripted(lab, [response(lab, "validate", SOURCES["validator.py"] + "# " + marker + "\n")])
    result = execute(lab, fake)
    assert not result.assembled and not result.files and result.provider_calls == 1
    assert marker not in repr(result)


def test_ambiguous_module_in_current_index_is_rejected(lab):
    src = lab.root / "src"
    src.mkdir()
    (src / "validator.py").write_text("def helper(x): return x\n", encoding="utf-8")
    lab.index()
    fake = Mock(side_effect=AssertionError("Нельзя создавать провайдер"))
    with pytest.raises(PlanError) as err:
        execute(lab, fake)
    assert err.value.code == "assembly_interface_unsupported"
    fake.assert_not_called()


def test_explicit_foreign_project_dialogue_rejected(lab):
    fake = Mock(side_effect=AssertionError("Нельзя создавать провайдер"))
    engine = DecompositionRunner(lab.db, base_dir=lab.base, provider_factory=fake)
    with pytest.raises(PlanError):
        engine.run(DecompositionPlan(lab.req, lab.plan), lab.spec, contract(lab),
                   project_id=lab.pid, session_id=lab.other_sid)
    fake.assert_not_called()


def test_second_physical_attempt_is_rejected_even_with_two_retry_wrappers(lab):
    physical = []
    class Provider:
        def __init__(self, profile):
            self.profile = profile
        def chat(self, wire):
            def send():
                physical.append(1)
                return response(lab, "validate")
            with_retry(send)
            return with_retry(send)
    result = execute(lab, Provider)
    assert result.status == "UNKNOWN" and result.error_code == "retry_forbidden"
    assert physical == [1] and result.provider_calls == 1


@pytest.mark.parametrize("kind", ["duplicate", "missing", "unknown", "cycle", "malformed", "valid"])
def test_quality_stand_counts_id_coverage_separately_from_graph(kind):
    from decomposition_plan_quality import score
    plan = {"subtasks": [
        {"id": "A", "task": "Расчёт", "requirements": ["R1"], "depends_on": ["B"]},
        {"id": "B", "task": "Проверка", "requirements": ["R2"], "depends_on": []},
        {"id": "C", "task": "Тесты", "requirements": ["R3"], "depends_on": ["A"]}]}
    if kind == "duplicate":
        plan["subtasks"][0]["requirements"].append("R2")
    elif kind == "missing":
        plan["subtasks"].pop()
    elif kind == "unknown":
        plan["subtasks"][2]["requirements"].append("R4")
    elif kind == "cycle":
        plan["subtasks"][1]["depends_on"] = ["C"]
    result = score("не JSON" if kind == "malformed" else json.dumps(plan))
    assert result["required"] == 3
    assert result["valid"] == (kind == "valid")
    assert result["exactly_once"] == (None if kind == "malformed" else 2 if kind in {"duplicate", "missing"} else 3)
    if kind == "duplicate":
        assert result["duplicate"] == 1
    if kind == "unknown":
        assert result["unknown_references"] == 1


@pytest.mark.parametrize("kind", ["tools", "schema"])
def test_profile_with_tool_or_other_schema_rejected_before_provider(lab, kind):
    data = profile_data(lab)
    profile = data["profiles"]["small"]
    if kind == "tools":
        profile["extra"] = {"tools": []}
    else:
        profile["capabilities"]["json_schema"] = True
        profile["extra"] = {"response_format": {"type": "json_schema",
                           "json_schema": {"name": "other", "schema": {"type": "object"}}}}
    write_profile(lab, data)
    fake = Mock(side_effect=AssertionError("Нельзя создавать провайдер"))
    with pytest.raises(PlanError) as err:
        execute(lab, fake)
    assert err.value.code == "assembly_profile"
    fake.assert_not_called()
