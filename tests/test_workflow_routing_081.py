"""R01, R04, R06, R08: адресаты и контроль снимка без сети и рабочей БД."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import yaml

from llm_client.catalog import InputError
from llm_client.file_policy import FileBlocked
from llm_client.workflow_routing import (
    check_route, check_routes, normalize_routes, require_allowed, resolve_routes, route_policy,
)
from llm_client.workflow_spec import WorkflowSpec


@pytest.fixture
def spec():
    return WorkflowSpec.from_yaml("""
name: flow
steps:
  - {name: plan, prompt: analyst, task: design}
  - {name: check, prompt: reviewer, task: inspect, depends_on: [plan]}
  - {name: fix, prompt: analyst, task: improve, depends_on: [check]}
""")


@pytest.fixture
def resolve(tmp_path, config, context):
    def run(spec, model=None, preset=None, **options):
        return resolve_routes(tmp_path, spec, model, "default", preset, normalize_routes(spec, **options))
    return run


def _update(path, **fields):
    data = yaml.safe_load(path.read_text("utf-8"))
    data["profiles"]["local"].update(fields)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_precedence_and_blocked_preview(spec, resolve):
    data = spec.as_mapping()
    data["role_profiles"] = {"analyst": "cloud", "reviewer": "local"}
    data["steps"][0]["profile"] = "cloud"
    data["steps"][1]["profile"] = "cloud"
    spec = WorkflowSpec.from_mapping(data)
    options = dict(role_profiles={"analyst": "local"}, step_profiles={"check": "local"})
    routes = resolve(spec, **options)
    assert [(r["profile"], r["source"], r["overridden"], r["blocked"]) for r in routes.values()] == [
        ("cloud", "yaml.step", True, True),
        ("local", "step_profiles", True, False),
        ("local", "role_profiles", True, False),
    ]
    with pytest.raises(InputError):
        require_allowed(routes)
    require_allowed(resolve(spec, **options, allow_external_profiles={"cloud"}))
    assert routes["plan"]["blocked"]
    assert resolve(spec)["fix"]["source"] == "yaml.role"


def test_default_only_without_a_map(spec, resolve):
    routes = resolve(spec)
    assert all(r["source"] == "default" and r["external"] and not r["blocked"] for r in routes.values())
    with pytest.raises(InputError):
        resolve(spec, step_profiles={"plan": "local"})
    routes = resolve(spec, model="cloud", step_profiles={"plan": "local"})
    assert routes["check"]["source"] == "model" and routes["check"]["blocked"]
    assert not routes["plan"]["external"]
    assert routes["check"] is not routes["fix"]


def test_permissions_are_not_shared_by_endpoint(spec, config, resolve):
    data = yaml.safe_load(config.read_text("utf-8"))
    data["profiles"]["other"] = dict(data["profiles"]["cloud"], model="another")
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    routes = resolve(spec, model="cloud", step_profiles={"check": "other"},
                     allow_external_profiles=["cloud"])
    assert [r["blocked"] for r in routes.values()] == [False, True, False]
    assert routes["plan"]["endpoint"] == routes["check"]["endpoint"]
    assert routes["plan"]["fingerprint"] != routes["check"]["fingerprint"]


def test_request_is_canonical_and_detached(spec):
    roles = {"reviewer": "cloud", "analyst": "local"}
    allowed = ["local", "cloud"]
    requested = normalize_routes(spec, roles, allow_external_profiles=allowed)
    roles.clear()
    allowed.clear()
    assert list(requested["role_profiles"]) == ["analyst", "reviewer"]
    assert requested["allow_external_profiles"] == ["cloud", "local"]
    assert json.loads(json.dumps(requested)) == requested


@pytest.mark.parametrize("options", [
    {"role_profiles": {"plan": "cloud"}}, {"role_profiles": {"analyst": None}},
    {"role_profiles": {"analyst": ""}}, {"step_profiles": {"analyst": "cloud"}},
    {"step_profiles": [("plan", "cloud")]}, {"step_profiles": {"check": 1}},
    {"allow_external_profiles": "cloud"}, {"allow_external_profiles": {"cloud": False}},
    {"allow_external_profiles": ["cloud", "cloud"]}, {"allow_external_profiles": [None]},
])
def test_bad_request_fails_without_reading_config(spec, options):
    with pytest.raises(InputError):
        normalize_routes(spec, **options)


@pytest.mark.parametrize("options", [
    {"model": "embed"}, {"model": ""}, {"model": "absent"},
    {"allow_external_profiles": ["absent"]}, {"preset": "absent"},
    {"step_profiles": {"fix": "absent"}},
])
def test_generation_profiles_only(spec, resolve, config, options):
    with config.open("a", encoding="utf-8") as stream:
        stream.write("embedding_profiles: {embed: {model: fake}}\n")
    with pytest.raises(InputError):
        resolve(spec, **options)


def test_unknown_yaml_name_rejected_even_when_overridden(spec, resolve):
    data = spec.as_mapping()
    data["steps"][0]["profile"] = "absent"
    with pytest.raises(InputError):
        resolve(WorkflowSpec.from_mapping(data), model="local", step_profiles={"plan": "local"})


@pytest.mark.parametrize(("url", "external"), [
    ("http://localhost:8080/v1", False), ("http://LOCALHOST", False),
    ("http://127.0.0.2", False), ("http://[::1]:8888/v1", False),
    ("http://0.0.0.0", True), ("http://192.168.0.1", True),
    ("https://localhost.example.invalid", True), ("https://127.0.0.1.example.invalid", True),
    ("http://[2001:db8::1]", True),
])
def test_classification_without_dns(spec, resolve, config, url, external):
    _update(config, base_url=url)
    routes = resolve(spec, role_profiles={"analyst": "local", "reviewer": "local"})
    assert all(r["external"] is external and r["blocked"] is external for r in routes.values())


@pytest.mark.parametrize("url", [
    "http://name:private@localhost", "http://localhost:99999", "http://localhost:bad",
    "http://localhost\\other", "http://localhost\n", "file:///secret", "http://[::1]other",
])
def test_invalid_destination_is_not_reported(spec, resolve, config, url):
    _update(config, base_url=url)
    with pytest.raises(InputError) as caught:
        resolve(spec, model="local")
    assert url not in str(caught.value)


def test_full_endpoint_pinned_but_redacted(config, tmp_path, spec, resolve):
    url = "http://localhost:11434/private-path?access=private-query#private-fragment"
    _update(config, base_url=url)
    route = resolve(spec, model="local")["plan"]
    assert route["endpoint"] == "http://localhost:11434"
    assert "private" not in json.dumps(route)
    check_route(tmp_path, route)
    _update(config, base_url=url.replace("private-query", "new-query"))
    with pytest.raises(InputError):
        check_route(tmp_path, route)


@pytest.mark.parametrize("change", [
    {"model": "different"}, {"context_window": 700}, {"max_output": 101},
    {"tokenizer_safety": 1.5}, {"tokenizer": "utf8_bytes"}, {"timeout": 11},
    {"sampling": {"temperature": 0.5}}, {"extra": {"stop": ["abc"]}},
    {"api_key_env": "LLMC_SYNTHETIC_TEST"}, {"preset": "code"},
    {"provider": "unknown"}, {"base_url": "https://example.invalid/v1"},
])
def test_effective_settings_pinned(config, tmp_path, spec, resolve, change):
    route = resolve(spec, model="local")["plan"]
    check_route(tmp_path, route)
    _update(config, **change)
    with pytest.raises(InputError):
        check_route(tmp_path, route)


def test_plan_must_match_snapshot(tmp_path, spec, resolve):
    route = resolve(spec, model="local")["plan"]
    plan = SimpleNamespace(**route, parameters={"max_tokens": 100}, prompt_budget=500,
                           base_url=route["endpoint"], profile_fingerprint=route["fingerprint"])
    check_route(tmp_path, route, plan)
    for field, value in (("model", "changed"), ("profile_fingerprint", ""), ("prompt_budget", 501),
                         ("parameters", {"max_tokens": 101}), ("base_url", "http://localhost:9999")):
        other = deepcopy(plan)
        setattr(other, field, value)
        with pytest.raises(InputError):
            check_route(tmp_path, route, other)


def test_duplicate_config_key_rejected(config, spec, resolve):
    with config.open("a", encoding="utf-8") as stream:
        stream.write("default: local\n")
    with pytest.raises(InputError):
        resolve(spec)


def test_final_profile_rejects_common_preset_before_execution(config, spec, resolve):
    _update(config, supported_parameters=["temperature"])
    with pytest.raises(InputError):
        resolve(spec, model="cloud", step_profiles={"fix": "local"}, preset="code")


def test_all_keys_protected_without_storing_values(tmp_path, spec, resolve, monkeypatch):
    synthetic = "synthetic-sensitive-value"
    monkeypatch.setenv("LLMC_TEST_KEY", synthetic)
    routes = resolve(spec, model="local", step_profiles={"fix": "cloud"})
    assert synthetic not in json.dumps(routes)
    with pytest.raises(FileBlocked):
        route_policy(tmp_path, routes).check_text(synthetic, "тест")


def test_access_policy_always_refreshes_names_and_values(tmp_path, config, monkeypatch):
    route_policy(tmp_path, {})
    for name, value in (("LLMC_TEST_KEY", "synthetic-old"), ("LLMC_TEST_KEY", "synthetic-new"),
                        ("LLMC_SYNTHETIC_SECOND", "synthetic-other")):
        if name == "LLMC_SYNTHETIC_SECOND":
            _update(config, api_key_env=name)
        monkeypatch.setenv(name, value)
        with pytest.raises(FileBlocked):
            route_policy(tmp_path, {}).check_text(value, "тест")
    config.unlink()
    with pytest.raises(InputError):
        route_policy(tmp_path, {})


@pytest.mark.parametrize("field", ["model", "provider", "preset"])
def test_preview_does_not_allow_control_characters(config, spec, resolve, field):
    text = "private\x1b[1m\nother"
    data = yaml.safe_load(config.read_text("utf-8"))
    data["profiles"]["local"][field] = text
    data["presets"][text] = {}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(InputError) as caught:
        resolve(spec, model="local")
    assert "private" not in str(caught.value)


def test_batch_checks_even_reused_profile_and_future_steps(config, tmp_path, spec, resolve):
    routes = resolve(spec, model="cloud", step_profiles={"fix": "local"})
    check_routes(tmp_path, routes)
    changed = deepcopy(routes)
    changed["check"]["external"] = False
    with pytest.raises(InputError):
        check_routes(tmp_path, changed)
    _update(config, model="changed")
    with pytest.raises(InputError):
        check_routes(tmp_path, routes)
