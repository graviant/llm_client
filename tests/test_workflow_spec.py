import pytest
from llm_client.workflow_spec import WorkflowSpec


def test_yaml_topological_order():
    spec = WorkflowSpec.from_yaml("""
name: test
steps:
  - {name: b, prompt: reviewer, task: check, depends_on: [a]}
  - {name: a, prompt: analyst, task: start}
""")
    assert [s.name for s in spec.steps] == ["a", "b"]
    assert spec.steps[1].inputs == ("a",)
    assert WorkflowSpec.from_mapping(spec.as_mapping()) == spec


@pytest.mark.parametrize("text", [
    "name: x\nsteps: [",
    "name: x\nname: duplicate\nsteps: []",
    "name: x\nsteps: &a [*a]",
    "name: x\nsteps: [{name: a, prompt: analyst, task: test, depends_on: [missing]}]",
    "name: x\nsteps: [{name: a, prompt: analyst, task: test, depends_on: [b]}, {name: b, prompt: analyst, task: test, depends_on: [a]}]",
    "name: x\nsteps: [{name: a, prompt: analyst, task: test, inputs: [a]}]",
    "name: x\nsteps: [{name: a, prompt: analyst, task: test, model: other}]",
])
def test_bad_specs(text):
    with pytest.raises(ValueError):
        WorkflowSpec.from_yaml(text)
