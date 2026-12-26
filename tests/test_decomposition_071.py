"""Приёмка этапа 1 версии 0.7.1: D01, D04–D06 на искусственном проекте."""
from dataclasses import FrozenInstanceError
import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from llm_client import DecompositionPlan, PlanError
from llm_client.cli import app


def condition(subject, operator, value):
    return {"subject": subject, "operator": operator, "value": value}


@pytest.fixture
def example(tmp_path):
    project = tmp_path / "calculator_project"
    project.mkdir()
    files = {
        "calculator.py": "from validator import validate\n\ndef total(value):\n    return validate(value) * 2\n",
        "validator.py": "def validate(value):\n    return value\n",
        "checks.py": "from calculator import total\n\ndef check():\n    assert total(3) == 6\n",
        "other.py": "def label():\n    return 'sample'\n",
    }
    for name, body in files.items():
        (project / name).write_text(body, encoding="utf-8")
    # Источник требований отделён от предлагаемого плана; план не вправе
    # исключать требование, переписывая вместо него список исходных требований.
    requirements = {"requirements": [
        {"id": "R1", "text": "Расчёт удваивает допустимое число в calculator.py",
         "conditions": [condition("result.multiplier", "eq", 2)]},
        {"id": "R2", "text": "В validator.py отклонить отрицательный аргумент",
         "conditions": [condition("input.accept_negative", "eq", False)]},
        {"id": "R3", "text": "В checks.py проверить расчёт, ноль и отрицательный аргумент"},
    ]}
    # Декларация намеренно не в порядке выполнения.
    plan = {"subtasks": [
        {"id": "tests", "task": "Дополнить проверку checks.py", "requirements": ["R3"],
         "depends_on": ["calculate", "validate"]},
        {"id": "calculate", "task": "Обновить calculator.py", "requirements": ["R1"],
         "depends_on": ["validate"], "conditions": [condition("result.multiplier", "eq", 2)]},
        {"id": "validate", "task": "Дополнить validator.py", "requirements": ["R2"],
         "depends_on": [], "conditions": [condition("input.accept_negative", "eq", False)]},
    ]}
    return project, requirements, plan, files


def save_documents(path, requirements, plan):
    paths = (path / "requirements.json", path / "plan.json")
    for p, value in zip(paths, (requirements, plan)):
        p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return paths


def assert_rejected(requirements, plan, code):
    with pytest.raises(PlanError) as err:
        DecompositionPlan.from_mapping(requirements, plan)
    assert err.value.code == code


def test_d01_traceability_order_and_no_execution(example):
    project, req, data, files = example
    r_file, p_file = save_documents(project, req, data)
    plan = DecompositionPlan.load(r_file, p_file)
    assert tuple(s.id for s in plan.ordered_subtasks()) == plan.order == ("validate", "calculate", "tests")
    assert {q.id: s.id for s in plan.subtasks for q in plan.requirements if q.id in s.requirements} == {
        "R1": "calculate", "R2": "validate", "R3": "tests"}
    assert tuple(s.id for s in plan.subtasks) == ("tests", "calculate", "validate")
    assert {p.name: p.read_text("utf-8") for p in project.glob("*.py")} == files
    assert {p.name for p in project.iterdir()} == set(files) | {"requirements.json", "plan.json"}


def test_d01_snapshot_is_immutable_and_detached(example):
    _, req, data, _ = example
    plan = DecompositionPlan.from_mapping(req, data)
    req["requirements"].clear()
    data["subtasks"][1]["depends_on"].clear()
    data["subtasks"][2]["conditions"][0]["value"] = True
    assert len(plan.requirements) == 3 and plan.subtasks[1].depends_on == ("validate",)
    assert plan.subtasks[2].conditions[0].value is False
    with pytest.raises(FrozenInstanceError):
        plan.order = ()
    with pytest.raises(FrozenInstanceError):
        plan.subtasks[2].task = "Изменение"
    with pytest.raises(FrozenInstanceError):
        plan.requirements[1].conditions[0].value = True


def test_d01_independent_branches_order_and_multi_requirement(example):
    _, req, data, _ = example
    req["requirements"].append({"id": "R4", "text": "Отдельная проверка неиспользуемого интерфейса"})
    data["subtasks"][0]["requirements"].append("R4")
    data["subtasks"][1]["depends_on"].clear()
    assert DecompositionPlan(req, data).order == ("calculate", "validate", "tests")


@pytest.mark.parametrize("defect,code", [
    ("missing", "missing_requirement"),
    ("duplicate_req_id", "duplicate_requirement_id"),
    ("duplicate_req_text", "duplicate_requirement_text"),
    ("duplicate_step_id", "duplicate_subtask_id"),
    ("duplicate_step_text", "duplicate_subtask_text"),
    ("duplicate_owner", "duplicate_coverage"),
    ("duplicate_reference", "duplicate_reference"),
    ("duplicate_dep", "duplicate_reference"),
    ("unknown_requirement", "unknown_requirement"),
    ("unknown_dependency", "unknown_dependency"),
    ("self_cycle", "dependency_cycle"),
    ("cycle", "dependency_cycle"),
    ("conflict", "condition_conflict"),
    ("conflict_in_requirements_only", "condition_conflict"),
    ("conflict_in_task_only", "condition_conflict"),
    ("type_conflict", "condition_type"),
    ("duplicate_condition", "duplicate_condition"),
])
def test_d04_d06_rejected_before_publication(example, defect, code):
    _, req, plan, _ = example
    rows, steps = req["requirements"], plan["subtasks"]
    if defect == "missing":
        rows.append({"id": "R4", "text": "Проверка верхней границы"})
    elif defect == "duplicate_req_id":
        rows[0]["id"] = rows[1]["id"]
    elif defect == "duplicate_req_text":
        rows[0]["text"] = "  " + rows[1]["text"].upper().replace(" ", " \n  ")
    elif defect == "duplicate_step_id":
        steps[0]["id"] = steps[1]["id"]
    elif defect == "duplicate_step_text":
        steps[0]["task"] = steps[1]["task"].upper()
    elif defect == "duplicate_owner":
        steps[0]["requirements"].append("R1")
    elif defect == "duplicate_reference":
        steps[0]["requirements"].append("R3")
    elif defect == "duplicate_dep":
        steps[0]["depends_on"].append("validate")
    elif defect == "unknown_requirement":
        steps[0]["requirements"].append("unknown")
    elif defect == "unknown_dependency":
        steps[0]["depends_on"].append("unknown")
    elif defect == "self_cycle":
        steps[2]["depends_on"].append("validate")
    elif defect == "cycle":
        steps[2]["depends_on"].append("tests")
    elif defect == "conflict":
        steps[2]["conditions"][0]["value"] = True
    elif defect == "conflict_in_requirements_only":
        rows[2]["conditions"] = [condition("input.accept_negative", "eq", True)]
        steps[2].pop("conditions")
    elif defect == "conflict_in_task_only":
        steps[0]["conditions"] = [condition("test.run", "eq", True)]
        steps[1]["conditions"].append(condition("test.run", "eq", False))
    elif defect == "type_conflict":
        steps[2]["conditions"][0]["value"] = 0
    elif defect == "duplicate_condition":
        steps[2]["conditions"] *= 2
    assert_rejected(req, plan, code)


@pytest.mark.parametrize("predicates,accept", [
    ([("ge", 0), ("le", 0)], True),
    ([("gt", 0), ("lt", 2), ("ne", 1)], False),
    ([("ge", -1), ("le", 1), ("ne", -1), ("ne", 1)], True),
    ([("ge", -1), ("le", 1), ("ne", -1), ("ne", 0), ("ne", 1)], False),
    ([("ge", 0), ("lt", 0)], False),
    ([("eq", 1), ("gt", 1)], False),
    ([("eq", 1), ("ne", 1)], False),
    ([("eq", 1), ("eq", 2)], False),
    ([("gt", 0), ("eq", 1), ("le", 1)], True),
    ([("ge", -(10**100)), ("le", 10**100), ("ne", 0)], True),
    ([("ne", True), ("ne", False)], False),
    ([("eq", False), ("ne", True)], True),
    ([("eq", "reject"), ("ne", "reject")], False),
    ([("eq", "reject"), ("eq", "allow")], False),
    ([("ne", "reject"), ("ne", "allow")], True),
])
def test_d05_condition_solver_bounds_and_types(example, predicates, accept):
    _, req, plan, _ = example
    req["requirements"][2]["conditions"] = [condition("test.domain", op, val) for op, val in predicates]
    if accept:
        assert DecompositionPlan(req, plan).order[0] == "validate"
    else:
        assert_rejected(req, plan, "condition_conflict")


@pytest.mark.parametrize("broken", ["no_requirements", "no_tasks", "extra_key", "incomplete_task",
    "bad_id", "empty_task", "empty_owner", "bad_list", "nested_value", "float", "bad_operator",
    "bool_bound", "control_char", "too_many", "invalid_type", "oversize_int"])
def test_malformed_contract_fails_closed(example, broken):
    _, req, plan, _ = example
    steps = plan["subtasks"]
    if broken == "no_requirements":
        req["requirements"] = []
    elif broken == "no_tasks":
        plan["subtasks"] = []
    elif broken == "extra_key":
        steps[0]["command"] = ["anything"]
    elif broken == "incomplete_task":
        del steps[0]["depends_on"]
    elif broken == "bad_id":
        steps[0]["id"] = "../local"
    elif broken == "empty_task":
        steps[0]["task"] = "  "
    elif broken == "empty_owner":
        steps[0]["requirements"] = []
    elif broken == "bad_list":
        steps[0]["depends_on"] = "validate"
    elif broken == "nested_value":
        steps[0]["conditions"] = [condition("test.x", "eq", {"v": 1})]
    elif broken == "float":
        steps[0]["conditions"] = [condition("test.x", "eq", 1.0)]
    elif broken == "bad_operator":
        steps[0]["conditions"] = [condition("test.x", "ANY", 1)]
    elif broken == "bool_bound":
        steps[0]["conditions"] = [condition("test.x", "ge", True)]
    elif broken == "control_char":
        steps[0]["task"] = "Сбой\x00"
    elif broken == "too_many":
        plan["subtasks"] *= 50
    elif broken == "invalid_type":
        plan = ()
    elif broken == "oversize_int":
        steps[0]["conditions"] = [condition("test.x", "eq", 2**4097)]
    assert_rejected(req, plan, "structure")


@pytest.mark.parametrize("document,code", [
    ('{"subtasks":[],"subtasks":[]}', "duplicate_json_key"),
    ('{"subtasks":[{"id":"a","id":"b"}]}', "duplicate_json_key"),
    ('{"subtasks":', "structure"),
    ("[" * 1500 + "]" * 1500, "structure"),
    (" " * 250001, "structure"),
])
def test_strict_json(example, document, code):
    _, req, _, _ = example
    with pytest.raises(PlanError) as err:
        DecompositionPlan.from_json(json.dumps(req), document)
    assert err.value.code == code


def test_unreadable_or_blocked_input_and_sanitized_diagnostic(example):
    project, req, plan, _ = example
    r_file, p_file = save_documents(project, req, plan)
    p_file.write_bytes(b"\xff")
    with pytest.raises(PlanError) as err:
        DecompositionPlan.load(r_file, p_file)
    assert err.value.code == "unreadable"
    p_file.write_text(json.dumps(plan), encoding="utf-8")
    (project / ".llmignore").write_text("plan.json", encoding="utf-8")
    with pytest.raises(PlanError) as err:
        DecompositionPlan.load(r_file, p_file)
    assert err.value.code == "unreadable" and str(project) not in str(err.value)
    with pytest.raises(PlanError):
        DecompositionPlan.load(r_file, project / "missing.json")


@pytest.mark.parametrize("defect,code", [(None, None), ("missing", "missing_requirement"),
    ("duplicates", "duplicate_coverage"), ("conflict", "condition_conflict"), ("cycle", "dependency_cycle")])
def test_cli_validation_does_not_run_provider_db_or_workflows(example, monkeypatch, defect, code):
    project, req, plan, files = example
    import llm_client.cli as cli
    import llm_client.workflow as workflow
    import llm_client.catalog as catalog
    import llm_client.providers.registry as registry
    forbidden = Mock(side_effect=AssertionError("Нельзя запускать проект, провайдер или БД"))
    monkeypatch.setattr(cli, "LLMClient", forbidden)
    monkeypatch.setattr(cli, "create_provider", forbidden)
    monkeypatch.setattr(registry, "create_provider", forbidden)
    monkeypatch.setattr(workflow.WorkflowRunner, "start", forbidden)
    monkeypatch.setattr(workflow.WorkflowRunner, "__init__", forbidden)
    monkeypatch.setattr(catalog, "open_database", forbidden)
    if defect == "missing":
        req["requirements"].append({"id": "R4", "text": "Новая обязательная проверка"})
    elif defect == "duplicates":
        plan["subtasks"][0]["requirements"].append("R2")
    elif defect == "conflict":
        plan["subtasks"][2]["conditions"][0]["value"] = True
    elif defect == "cycle":
        plan["subtasks"][2]["depends_on"].append("tests")
    r_file, p_file = save_documents(project, req, plan)
    result = CliRunner().invoke(app, ["decomposition-plan", "--requirements", str(r_file), "--plan", str(p_file)])
    if defect is None:
        assert result.exit_code == 0, result.output
        assert "3, 2, 1" in result.output and "Выполнение не запускалось." in result.output
    else:
        assert result.exit_code != 0 and code in result.output
        assert "План проверен" not in result.output
    forbidden.assert_not_called()
    assert {p.name: p.read_text("utf-8") for p in project.glob("*.py")} == files
    assert set(p.name for p in project.iterdir()) == set(files) | {"requirements.json", "plan.json"}


def test_boolean_and_integer_are_different_valid_snapshots():
    req = {"requirements": [{"id": "r", "text": "Проверка предмета"}]}

    def build(value):
        return DecompositionPlan(req, {"subtasks": [
            {"id": "s", "task": "Проверить", "requirements": ["r"], "depends_on": [],
             "conditions": [condition("check.value", "eq", value)]}
        ]})

    boolean, integer = build(False), build(0)
    assert boolean != integer and len({boolean, integer}) == 2
    assert boolean == build(False)
