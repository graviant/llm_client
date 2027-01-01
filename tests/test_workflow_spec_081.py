"""R01: строгая форма сценария и совместимость со старыми записями."""

import pytest

from llm_client.catalog import InputError
from llm_client.workflow_spec import WorkflowSpec


def test_old_shape_without_assignments():
    spec = WorkflowSpec.from_yaml("name: x\nsteps: [{name: a, prompt: author, task: do}]")
    assert spec.as_mapping() == {
        "name": "x", "steps": ({"name": "a", "prompt": "author", "task": "do",
                                 "depends_on": (), "inputs": ()},),
    }
    assert spec.role_profiles == {} and spec.steps[0].profile is None


def test_profiles_survive_sort_and_roundtrip():
    spec = WorkflowSpec.from_yaml("""
name: development
role_profiles: {analyst: local-3.5}
steps:
  - {name: finish, prompt: analyst, task: end, profile: B, depends_on: [start]}
  - {name: start, prompt: analyst, task: begin}
""")
    assert spec.role_profiles == {"analyst": "local-3.5"}
    assert [(s.name, s.profile) for s in spec.steps] == [("start", None), ("finish", "B")]
    data = spec.as_mapping()
    assert "profile" not in data["steps"][0]
    assert WorkflowSpec.from_mapping(data) == spec
    data["role_profiles"]["analyst"] = "C"
    assert spec.role_profiles == {"analyst": "local-3.5"}


@pytest.mark.parametrize("assignment", [
    "role_profiles: {author: A, author: B}", "role_profiles: {author: null}",
    "role_profiles: {missing: B}", "role_profiles: {author: [A]}",
    "role_profiles: null", "role_profiles: []", "role_profiles: {author: ''}",
    "role_profiles: {author: 'https://example.invalid'}", "allow_external_profiles: [A]",
    "base_url: https://example.invalid", "api_key: hidden", "step_profiles: {a: A}",
    "role_profiles: {author: !!python/name:builtins.str ''}",
    "role_profiles: {author: !!int invalid}",
    "role_profiles: &roles {author: *roles}",
])
def test_invalid_assignments(assignment):
    with pytest.raises(InputError):
        WorkflowSpec.from_yaml(f"name: x\n{assignment}\nsteps: [{{name: a, prompt: author, task: do}}]")


@pytest.mark.parametrize("profile", [
    "null", "yes", "12", "' A '", "''", "{}", "[A]", "A, profile: B",
    "https://example.invalid", "../key", "A, temperature: 1", "A, api_key: hidden",
])
def test_invalid_step_profile(profile):
    with pytest.raises(InputError):
        WorkflowSpec.from_yaml(f"name: x\nsteps: [{{name: a, prompt: author, task: do, profile: {profile}}}]")
