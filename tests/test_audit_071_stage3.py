"""Регрессии независимого аудита этапа 3 версии 0.7.1."""
import ast
import json
from unittest.mock import Mock
import pytest
from llm_client import DecompositionPlan, PlanError, WorkflowLimits
from llm_client.decomposition_assembly import _assembly, _check_interfaces, _parse_source, _path
from test_decomposition_materials_071 import lab
from test_decomposition_runner_071 import contract, execute, response, Scripted, SOURCES

@pytest.mark.parametrize("star", ["from math import *", "from other import *", "from validator import *"])
@pytest.mark.parametrize("before", [False, True])
def test_c01_ambiguous_star_import_never_confirms_interface(lab, star, before):
    explicit = "from validator import validate as sqrt"
    source = "\n".join([star, explicit] if before else [explicit, star])
    source += "\ndef total(value): return sqrt(value)\n"
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", source)])
    result = execute(lab, fake)
    assert result.error_code == "assembly_interface_unsupported"
    assert not result.assembled and not result.files and result.provider_calls == 2


def test_c01_explicit_external_import_disjoint_name_is_allowed(lab):
    source = "from math import sqrt\nfrom validator import validate as other\n"
    source += "def total(value): return other(value) + sqrt(4)\n"
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", source), response(lab, "tests")])
    result = execute(lab, fake)
    assert result.assembled and result.interfaces_checked == 3

@pytest.mark.parametrize("path", ["study.units.py", "study.math/units.py", "src/study.units.py",
                                  "study/ﬁle.py", "package/return.py"])
def test_c02_path_must_have_importable_components(path):
    with pytest.raises(PlanError) as err:
        _path(path)
    assert err.value.code == "assembly_structure"


@pytest.mark.parametrize("path", ["study/units.py", "src/study/units.py", "study/__init__.py",
                                  "study_2.py", "учебный/модуль.py"])
def test_c02_real_components_are_allowed(path):
    assert _path(path) == path


@pytest.mark.parametrize("shadow", ["study.py", "src/study.py", "STUDY.py"])
def test_c02_module_prefix_blocks_namespace_import(lab, shadow):
    from llm_client.decomposition_assembly import _check_module_paths
    spec = contract(lab)
    spec["steps"][2]["outputs"] = ["study/units.py"]
    spec["steps"][2]["coverage"][0]["path"] = "study/units.py"
    for edge in spec["interfaces"]:
        if edge["provider"] == "validator.py":
            edge["provider"] = "study/units.py"
    a = _assembly(DecompositionPlan(lab.req, lab.plan), spec)
    with pytest.raises(PlanError) as err:
        _check_module_paths(a, ["study/units.py", shadow])
    assert err.value.code == "assembly_interface_unsupported"
    _check_module_paths(a, ["study/units.py", "study/__init__.py", "study/other.py"])

@pytest.mark.parametrize("alias,ok", [("__check", False), ("_check", True), ("__check__", True)])
@pytest.mark.parametrize("nested", [False, True])
def test_c06_private_alias_in_class_scope(lab, alias, ok, nested):
    code = "from validator import validate as " + alias + "\n"
    if nested:
        code += "class Outer:\n    class Inner:\n        def use(self,x): return " + alias + "(x)\n"
    else:
        code += "class Worker:\n    def use(self,x): return " + alias + "(x)\n"
    code += "def total(x): return x\n"
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", code), response(lab, "tests")])
    result = execute(lab, fake)
    assert result.assembled == ok
    if not ok:
        assert result.error_code == "assembly_interface_unsupported"


def test_c06_private_alias_outside_class_is_confirmable(lab):
    code = "from validator import validate as __check\ndef total(x): return __check(x)\n"
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", code), response(lab, "tests")])
    assert execute(lab, fake).assembled

@pytest.mark.parametrize("provider_extra", [
    "class Recorder:\n    def validate(self, x): return x\n",
    "def helper(validate): return validate\n",
    "def helper(x):\n    validate=x\n    return validate\n",
    "def helper(x):\n    def validate(y): return y\n    return validate(x)\n",
    "values = [validate for validate in [1,2]]\n",
])
def test_c03_local_names_do_not_replace_provider_definition(lab, provider_extra):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    provider = _parse_source(SOURCES["validator.py"] + provider_extra)
    caller = _parse_source(SOURCES["calculator.py"])
    assert _check_interfaces(spec, {"validator.py": provider, "calculator.py": caller}) == 1


@pytest.mark.parametrize("consumer_extra", [
    "def helper(validate): return validate\n",
    "class Recorder:\n    def validate(self,x): return x\n",
    "def helper(x):\n    validate=x\n    return validate\n",
    "def helper(x):\n    validate=x\n    def inner(): return validate\n    return inner()\n",
    "values = [validate for validate in [1,2]]\n",
    "helper = lambda validate: validate\n",
    "class Recorder:\n    validate=0\n    def run(self,x): return validate(x)\n",
])
def test_c03_independent_consumer_locals_are_not_global_uses(lab, consumer_extra):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    caller = "from validator import validate\ndef total(x): return validate(x)\n" + consumer_extra
    assert _check_interfaces(spec, {"validator.py": _parse_source(SOURCES["validator.py"]),
                                    "calculator.py": _parse_source(caller)}) == 1


@pytest.mark.parametrize("consumer", [
    "from validator import validate\ndef total(validate): return validate(0)\n",
    "from validator import validate\ndef total(x):\n    validate=x\n    return validate(0)\n",
    "from validator import validate\ndef total(x): return [validate(0) for validate in x]\n",
    "from validator import validate\ndef outer(validate):\n    def inner(): return validate(0)\n    return inner()\ndef total(x): return outer(x)\n",
    "from validator import validate\ndef total(x): return validate(x)\ndef mutate():\n    global validate\n    validate=0\n",
    "from validator import validate\nvalues = [(validate := x) for x in [1]]\ndef total(x): return validate(x)\n",
    "from validator import validate\nclass Recorder:\n    validate=0\n    value=validate(0)\ndef total(x): return x\n",
    "from validator import validate\ndef helper(validate=validate): return validate\ndef total(x): return validate(x)\n",
    "from validator import validate\ndef total(x): return validate(x, 0)\n",
])
def test_c03_actual_rebinding_or_unconfirmed_call_still_fails(lab, consumer):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    with pytest.raises(PlanError):
        _check_interfaces(spec, {"validator.py": _parse_source(SOURCES["validator.py"]),
                                 "calculator.py": _parse_source(consumer)})

def test_c03_deep_ast_fails_safely_or_confirms_direct_call(lab):
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), contract(lab))
    code = "from validator import validate\ndef total(x): return validate(x) + " + "+".join(["1"] * 650)
    try:
        actual = _check_interfaces(spec, {"validator.py": _parse_source(SOURCES["validator.py"]),
                                          "calculator.py": _parse_source(code)})
    except PlanError as exc:
        assert exc.code in ("assembly_syntax", "assembly_interface_unsupported")
    else:
        assert actual == 1

@pytest.mark.parametrize("adapter", ["gemini_native", "openai_compat"])
@pytest.mark.parametrize("delay", [0, 7, 9.0, 10])
def test_c04_timeout_is_capped_at_transport_not_creation(lab, monkeypatch, adapter, delay):
    import io
    from types import SimpleNamespace
    from llm_client.providers.gemini_native import GeminiProvider, NativeResponse
    from llm_client.providers.openai_compat import OpenAICompatProvider
    from llm_client.providers import openai_compat
    from test_audit_071_stage2_b02 import profile_data, write_profile
    data = profile_data(lab)
    data["profiles"]["small"].update(provider=adapter, timeout=60)
    if adapter == "gemini_native":
        data["profiles"]["small"].update(model="gemini-helium", base_url="https://example.invalid/v1")
    write_profile(lab, data)
    clock = [0]
    calls = []
    replies = iter(response(lab, uid).content for uid in ("validate", "calculate", "tests"))
    def record(timeout):
        calls.append((timeout, 10-clock[0]))
        return next(replies)
    def factory(profile):
        if adapter == "gemini_native":
            def transport(request, timeout):
                payload = {"candidates": [{"content": {"parts": [{"text": record(timeout)}]}, "finishReason": "STOP"}],
                           "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10, "totalTokenCount": 30}}
                return NativeResponse(200, io.BytesIO(json.dumps(payload).encode()))
            obj = GeminiProvider(profile, transport=transport)
        else:
            def sdk(**opts):
                def send(**params):
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=record(params.get("timeout", opts["timeout"]))),
                        finish_reason="stop")], usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30))
                return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
            monkeypatch.setattr(openai_compat, "OpenAI", sdk)
            obj = OpenAICompatProvider(profile)
        clock[0] = delay
        return obj
    out = execute(lab, factory, limits=WorkflowLimits(max_seconds=10), runner={"clock": lambda: clock[0]})
    assert out.assembled == (delay < 10)
    if delay < 10:
        assert len(calls) == 3 and all(0 < timeout <= left for timeout, left in calls)
    else:
        assert not calls and out.error_code == "time_limit"


def test_c04_timeout_scope_reset_and_smaller_profile_cap():
    from llm_client.providers.retry import dispatch_timeout, limit_dispatch_timeout
    assert dispatch_timeout(8) is None
    with limit_dispatch_timeout(lambda: 3.25):
        assert dispatch_timeout(8) == 3.25
        assert dispatch_timeout(2) == 2
        with pytest.raises(RuntimeError):
            with limit_dispatch_timeout(lambda: 1.5):
                assert dispatch_timeout(8) == 1.5
                raise RuntimeError("Учебный отказ")
        assert dispatch_timeout(8) == 3.25
    assert dispatch_timeout(8) is None

@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("level", ["root", "nested", "requirement"])
def test_c05_non_json_constant_has_unknown_counts(token, level):
    from decomposition_plan_quality import score
    rows = [{"id": f"S{i}", "task": f"Учебная задача {i}", "requirements": [f"R{i}"], "depends_on": []}
            for i in range(1,4)]
    if level == "root":
        raw = json.dumps({"subtasks": rows})[:-1] + ',"number":' + token + "}"
    elif level == "nested":
        rows[0]["conditions"] = [{"subject": "x", "operator": "eq", "value": "CONST"}]
        raw = json.dumps({"subtasks": rows}).replace('"CONST"', token)
    else:
        rows[0]["requirements"].append("CONST")
        raw = json.dumps({"subtasks": rows}).replace('"CONST"', token)
    report = score(raw)
    assert report["required"] == 3 and not report["valid"]
    assert report["validation_code"] == "structure"
    assert all(report[k] is None for k in ("exactly_once", "missing", "duplicate", "unknown_references"))


@pytest.mark.parametrize("value", ['"NaN"', '"Infinity"', "7", "1e5", "null"])
def test_c05_valid_json_extra_field_keeps_independent_coverage(value):
    from decomposition_plan_quality import score
    rows = [{"id": f"S{i}", "task": f"Учебная задача {i}", "requirements": [f"R{i}"], "depends_on": []}
            for i in range(1,4)]
    report = score(json.dumps({"subtasks": rows})[:-1] + ',"extra":' + value + "}")
    assert not report["valid"] and report["exactly_once"] == 3 and report["missing"] == 0


def test_c05_strict_json_disallows_constant_but_allows_text():
    from llm_client.decomposition import _json
    with pytest.raises(PlanError):
        _json('{"a":[Infinity]}')
    assert _json('{"a":"Infinity"}') == {"a": "Infinity"}

@pytest.mark.parametrize("files", [False, True])
@pytest.mark.parametrize("offset,ok", [(-1,True),(0,False),(1,False)])
def test_c07_physical_window_sum_boundary_has_typed_error(lab, files, offset, ok):
    from test_audit_071_stage2_b02 import profile_data, write_profile
    data = profile_data(lab)
    profile = data["profiles"]["small"]
    # Сумма окна и выходного резерва не может достигнуть 2**63.
    profile["context_window"] = 2**63 - profile["max_output"] + offset
    write_profile(lab, data)
    fake = Scripted(lab)
    if ok:
        assert execute(lab, fake, files=files).assembled
    else:
        with pytest.raises(PlanError) as err:
            execute(lab, fake, files=files)
        assert err.value.code == "assembly_limits"
        assert not fake.created and not fake.calls

@pytest.mark.parametrize("provider,package", [("src/study/units.py", "study/__init__.py"),
                                            ("study/units.py", "src/study/__init__.py")])
def test_c02_package_prefix_from_another_layout_is_ambiguous(lab, provider, package):
    from llm_client.decomposition_assembly import _check_module_paths
    value = contract(lab)
    value["steps"][2]["outputs"] = [provider]
    value["steps"][2]["coverage"][0]["path"] = provider
    for edge in value["interfaces"]:
        if edge["provider"] == "validator.py":
            edge["provider"] = provider
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), value)
    with pytest.raises(PlanError):
        _check_module_paths(spec, [provider, package])


@pytest.mark.parametrize("inside", [False, True])
def test_c06_private_module_attribute_also_mangled(lab, inside):
    value = contract(lab)
    value["steps"][2]["coverage"][0]["symbol"] = "__validate"
    for edge in value["interfaces"]:
        if edge["provider"] == "validator.py":
            edge["symbol"] = "__validate"
    spec = _assembly(DecompositionPlan(lab.req, lab.plan), value)
    code = "import validator as v\n"
    code += ("class Worker:\n    def apply(self,x): return v.__validate(x)\ndef total(x): return x\n"
             if inside else "def total(x): return v.__validate(x)\n")
    trees = {"validator.py": _parse_source("def __validate(x): return x\n"),
             "calculator.py": _parse_source(code)}
    if inside:
        with pytest.raises(PlanError) as err:
            _check_interfaces(spec, trees)
        assert err.value.code == "assembly_interface_unsupported"
    else:
        assert _check_interfaces(spec, trees)==1
