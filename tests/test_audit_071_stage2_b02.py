"""B02 этапа 2 версии 0.7.1: повторная проверка типизированного профиля."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest
from typer.testing import CliRunner

from llm_client import DecompositionPlan, MaterialPlanner, PlanError
from llm_client import cli
from llm_client import decomposition_materials as materials
from test_decomposition_materials_071 import lab, setup_profile


def profile_data(lab):
    return json.loads((lab.base / "config/models.yaml").read_text(encoding="utf-8"))


def write_profile(lab, data):
    (lab.base / "config/models.yaml").write_text(json.dumps(data), encoding="utf-8")


def change_sampling(lab, values):
    data = profile_data(lab)
    data["profiles"]["small"]["sampling"] = deepcopy(values)
    write_profile(lab, data)


def after_step(monkeypatch, fn):
    original = MaterialPlanner._prepare_step
    applied = []
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        if not applied:
            applied.append(True)
            fn()
        return result
    monkeypatch.setattr(MaterialPlanner, "_prepare_step", changed)


def prepare(lab, interface):
    planner = MaterialPlanner(lab.db, base_dir=lab.base)
    options = dict(project_id=lab.pid, session_id=lab.sid)
    if interface == "files":
        return planner.prepare_files(*lab.documents(), **options)
    return planner.prepare(DecompositionPlan(lab.req, lab.plan), lab.spec, **options)


def protected_state(lab):
    return (sha256(lab.db.read_bytes()).digest(),
            {p.relative_to(lab.root): p.read_bytes() for p in lab.root.rglob("*") if p.is_file()})


@pytest.mark.parametrize("interface", ["mapping", "files"])
@pytest.mark.parametrize("before,after", [
    ({"top_k": 1}, {"top_k": True}),
    ({"top_k": 1}, {"top_k": 1.0}),
    ({"logprobs": False}, {"logprobs": 0}),
    ({"top_k": 1}, {"top_k": 2}),
    ({"temperature": 1}, {"temperature": 1.0}),
])
def test_b02_selected_profile_drift_rejects_preview(lab, monkeypatch, interface, before, after):
    change_sampling(lab, before)
    assert prepare(lab, interface).ready
    state = protected_state(lab)
    after_step(monkeypatch, lambda: change_sampling(lab, after))
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"
    assert protected_state(lab) == state


def schema(value):
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "CheckedAnswer",
        "schema": {"type": "object", "properties": {
            "sample": {"enum": [value]}}}}}}


@pytest.mark.parametrize("provider", ["openai_compat", "gemini_native"])
@pytest.mark.parametrize("interface", ["mapping", "files"])
@pytest.mark.parametrize("before,after", [(False, 0), (1, 1.0), (True, 1)])
def test_b02_nested_valid_schema_type_change_is_not_equal(lab, monkeypatch, provider, interface, before, after):
    data = profile_data(lab)
    p = data["profiles"]["small"]
    p.update(provider=provider, model="gemini-helium" if provider == "gemini_native" else "small",
             base_url="https://example.invalid/v1beta")
    p["capabilities"]["json_schema"] = True
    p["sampling"] = schema(before)
    write_profile(lab, data)
    assert prepare(lab, interface).ready
    after_step(monkeypatch, lambda: change_sampling(lab, schema(after)))
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"
    # Новый профиль допустим сам по себе; ошибка вызвана сменой контракта.
    assert prepare(lab, interface).ready


@pytest.mark.parametrize("interface", ["mapping", "files"])
def test_b02_same_effective_settings_survive_reordering(lab, monkeypatch, interface):
    data = profile_data(lab)
    p = data["profiles"]["small"]
    p["capabilities"]["json_schema"] = True
    p["sampling"] = {**schema(False), "temperature": 1.0, "top_k": 1}
    write_profile(lab, data)
    baseline = prepare(lab, interface)
    def reorder(value):
        if isinstance(value, dict):
            return {key: reorder(inner) for key, inner in reversed(tuple(value.items()))}
        if isinstance(value, list):
            return [reorder(item) for item in value]
        return value
    after_step(monkeypatch, lambda: write_profile(lab, reorder(data)))
    assert baseline.ready and prepare(lab, interface) == baseline


@pytest.mark.parametrize("interface", ["mapping", "files"])
def test_b02_unrelated_profile_change_does_not_invalidate_selected(lab, monkeypatch, interface):
    data = profile_data(lab)
    data["profiles"]["alternate"] = deepcopy(data["profiles"]["small"])
    write_profile(lab, data)
    baseline = prepare(lab, interface)
    def edit():
        data["profiles"]["alternate"]["sampling"] = {"top_k": 7}
        write_profile(lab, data)
    after_step(monkeypatch, edit)
    assert baseline.ready and prepare(lab, interface) == baseline


@pytest.mark.parametrize("mode", ["same", "type_change", "invalid"])
def test_b02_effective_adapter_parameters_are_recalculated(lab, monkeypatch, mode):
    actual = materials.generation_parameters
    calls = []
    effective = {"feature": [False]}
    def checked(profile, stream, overrides):
        calls.append(True)
        params = actual(profile, stream, overrides)
        # Подставные параметры адаптера не передаются никуда. Проверяем
        # снимок эффективных вложенных значений, в том числе общую ссылку.
        if len(calls) > 1 and mode == "invalid":
            raise ValueError("Недопустимый параметр подставного адаптера")
        params["extra_body"] = effective
        return params
    monkeypatch.setattr(materials, "generation_parameters", checked)
    before = protected_state(lab)
    if mode == "type_change":
        after_step(monkeypatch, lambda: effective["feature"].__setitem__(0, 0))
    if mode == "same":
        assert prepare(lab, "mapping").ready
    else:
        with pytest.raises(PlanError) as err:
            prepare(lab, "mapping")
        assert err.value.code == "material_changed"
    assert len(calls) == 2 and protected_state(lab) == before


@pytest.mark.parametrize("interface", ["mapping", "files"])
@pytest.mark.parametrize("status", ["missing", "budget"])
def test_b02_nonready_result_also_rejects_superseded_profile(lab, monkeypatch, interface, status):
    if status == "missing":
        lab.spec["steps"][2]["required"] = [{"path": "absent_fixture.py"}]
    else:
        setup_profile(lab.base, budget=1)
    change_sampling(lab, {"top_k": 1})
    assert prepare(lab, interface).steps[0].status == status
    after_step(monkeypatch, lambda: change_sampling(lab, {"top_k": True}))
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"


@pytest.mark.parametrize("interface", ["mapping", "files"])
def test_b02_profile_becomes_malformed_during_operation(lab, monkeypatch, interface):
    def edit():
        data = profile_data(lab)
        data["default"] = ["small"]
        write_profile(lab, data)
    after_step(monkeypatch, edit)
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"
    assert "unhashable" not in str(err.value)


def test_b02_cli_does_not_publish_prepared_steps_after_profile_change(lab, monkeypatch):
    req, plan, spec = lab.documents()
    change_sampling(lab, {"top_k": 1})
    args = ["decomposition-materials", "--requirements", str(req), "--plan", str(plan),
            "--materials", str(spec), "--project-id", str(lab.pid), "--session-id", str(lab.sid),
            "--database", str(lab.db), "--base-dir", str(lab.base)]
    before = protected_state(lab)
    assert CliRunner().invoke(cli.app, args).exit_code == 0
    after_step(monkeypatch, lambda: change_sampling(lab, {"top_k": True}))
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code != 0 and "material_changed" in result.output
    assert "материалы готовы" not in result.output and "VALIDATOR_BODY" not in result.output
    assert protected_state(lab) == before


def test_b02_snapshot_comparison_preserves_key_types_and_sequence_order():
    compare = materials._same_typed
    assert compare({"a": 1, "b": [False, (0,)]}, {"b": [False, (0,)], "a": 1})
    assert not compare({True: "x"}, {1: "x"})
    assert not compare([False, 1], [1, False])
    assert not compare([1], (1,))
    assert not compare({"a": [1]}, {"a": [True]})
