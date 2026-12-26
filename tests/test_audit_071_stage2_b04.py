"""B04 этапа 2 версии 0.7.1: адресация подзадач по исходному JSON."""
from dataclasses import FrozenInstanceError
from hashlib import sha256
from itertools import permutations
import json
import re

import pytest
from typer.testing import CliRunner

from llm_client import DecompositionPlan, MaterialPlanner, PlanError
from llm_client import cli
from test_decomposition_materials_071 import lab, setup_profile


def prepare_files(lab, paths):
    return MaterialPlanner(lab.db, base_dir=lab.base).prepare_files(
        *paths, project_id=lab.pid, session_id=lab.sid)


def invoke(lab, paths):
    req, plan, spec = paths
    harness = CliRunner()
    checked = harness.invoke(cli.app, ["decomposition-plan", "--requirements", str(req), "--plan", str(plan)])
    assert checked.exit_code == 0
    preview = harness.invoke(cli.app, ["decomposition-materials", "--requirements", str(req), "--plan", str(plan),
        "--materials", str(spec), "--project-id", str(lab.pid), "--session-id", str(lab.sid),
        "--database", str(lab.db), "--base-dir", str(lab.base)])
    return checked, preview


def positions(output):
    return [int(n) for n in re.findall(r"^Подзадача (\d+):", output, re.MULTILINE)]


def assert_order(plan, materials, expected):
    label = "Порядок подзадач (номера в JSON): " + ", ".join(map(str, expected))
    assert positions(plan.output) == expected
    assert positions(materials.output) == expected
    assert label in plan.output and label in materials.output


@pytest.mark.parametrize("permutation", list(permutations(("tests", "calculate", "validate"))))
def test_b04_original_plan_positions_in_both_apis_and_cli(lab, permutation):
    # Декларации плана и независимых материалов имеют разные порядки.
    rows = {r["id"]: r for r in lab.plan["subtasks"]}
    lab.plan["subtasks"] = [rows[uid] for uid in permutation]
    lab.spec["steps"].reverse()
    expected_ids = ("validate", "calculate", "tests")
    expected = [permutation.index(uid) + 1 for uid in expected_ids]
    paths = lab.documents()
    baseline = sha256(lab.db.read_bytes()).digest()
    mapping = lab.prepare()
    files = prepare_files(lab, paths)
    assert mapping == files and files.ready
    assert tuple(s.step_id for s in files.steps) == expected_ids
    assert [s.plan_position for s in files.steps] == expected
    with pytest.raises(FrozenInstanceError):
        files.steps[0].plan_position = 999
    checked, preview = invoke(lab, paths)
    assert preview.exit_code == 0
    assert_order(checked, preview, expected)
    assert "VALIDATE_REQUIREMENT" not in preview.output and "VALIDATOR_BODY" not in preview.output
    assert sha256(lab.db.read_bytes()).digest() == baseline


def test_b04_mixed_statuses_use_correct_original_numbers_and_anchor_positions(lab):
    # 3 (проверка) отсутствует, 2 (расчёт) не помещается, 1 (тесты) готов.
    for row in lab.spec["steps"]:
        row["include_related"] = False
    normal = lab.prepare()
    maximum = max(s.required_tokens for s in normal.steps)
    (lab.root / "large.txt").write_text("учебный материал\n" * 1000, encoding="utf-8")
    lab.index()
    validate = next(r for r in lab.spec["steps"] if r["id"] == "validate")
    validate["required"].append({"path": "missing_fixture_B04.txt"})
    calculate = next(r for r in lab.spec["steps"] if r["id"] == "calculate")
    calculate["required"].append({"path": "large.txt"})
    setup_profile(lab.base, budget=maximum)
    paths = lab.documents()
    before = sha256(lab.db.read_bytes()).digest()
    result = prepare_files(lab, paths)
    assert [s.status for s in result.steps] == ["missing", "budget", "ready"]
    assert [s.plan_position for s in result.steps] == [3, 2, 1]
    assert not result.ready and not result.steps[0].messages and not result.steps[1].messages
    checked, preview = invoke(lab, paths)
    assert preview.exit_code == 1
    assert_order(checked, preview, [3, 2, 1])
    out = preview.output
    assert "Подзадача 3: не найдены обязательные материалы." in out
    assert "  обязательный якорь 2:" in out
    assert "Подзадача 2: обязательная часть" in out and "дефицит" in out
    assert "Подзадача 1: материалы готовы" in out
    assert "missing_fixture_B04" not in out
    assert sha256(lab.db.read_bytes()).digest() == before


def test_b04_cli_uses_returned_validated_snapshot_not_a_second_plan_read(lab, monkeypatch):
    paths = lab.documents()
    real = MaterialPlanner.prepare_files
    def changed(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        # Изменение уже ПОСЛЕ выдачи снимка. Номер сообщения должен
        # остаться привязанным к реально проверенной декларации.
        data = json.loads(paths[1].read_text(encoding="utf-8"))
        data["subtasks"].reverse()
        paths[1].write_text(json.dumps(data), encoding="utf-8")
        return result
    monkeypatch.setattr(MaterialPlanner, "prepare_files", changed)
    checked, preview = invoke(lab, paths)
    assert preview.exit_code == 0
    assert_order(checked, preview, [3, 2, 1])


def test_b04_ids_and_task_text_are_not_printed_as_step_labels(lab):
    mapping = {"tests": "TEST_ID_FIXTURE", "calculate": "CALC_ID_FIXTURE", "validate": "VALID_ID_FIXTURE"}
    for row in lab.plan["subtasks"]:
        uid = row["id"]
        row["id"] = mapping[uid]
        row["depends_on"] = [mapping[d] for d in row["depends_on"]]
        row["task"] = "Номер и текст TASK_BODY_FIXTURE " + mapping[uid]
    for row in lab.spec["steps"]:
        row["id"] = mapping[row["id"]]
    paths = lab.documents()
    checked, preview = invoke(lab, paths)
    assert preview.exit_code == 0
    assert_order(checked, preview, [3, 2, 1])
    for out in (checked.output, preview.output):
        assert not any(token in out for token in (*mapping.values(), "TASK_BODY_FIXTURE"))
