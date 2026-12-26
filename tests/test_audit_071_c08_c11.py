"""Автономные регрессии повторного аудита версии 0.7.1: C08–C11."""
import json

import pytest

from llm_client import PlanError
from llm_client.decomposition_assembly import (
    ModuleInterface, _Assembly, _StepAssembly, _check_interfaces, _check_module_paths,
    _parse_source, _path,
)
from test_decomposition_materials_071 import lab, setup_profile
from test_decomposition_runner_071 import Scripted, contract, execute, response


def check_pair(provider, consumer, caller, *, declared=True, src_package=False, supplier=None):
    """Проверяем два предложенных AST без импорта и исполнения этих модулей."""
    edge = ModuleInterface(consumer, provider, "validate")
    spec = _Assembly((_StepAssembly("p", (provider,), ()), _StepAssembly("c", (consumer,), ())),
                     (edge,) if declared else ())
    trees = {provider: _parse_source(supplier or "def validate(x): return x"),
             consumer: _parse_source(caller)}
    return _check_interfaces(spec, trees, final=True, src_package=src_package)


@pytest.mark.parametrize("line,expr", [
    ("from guard import validate", "validate"),
    ("from src.guard import validate as check", "check"),
    ("from src import guard as backend", "backend.validate"),
    ("import src.guard as checker", "checker.validate"),
])
@pytest.mark.parametrize("declared,extra,ok", [(False, False, False), (True, True, False), (True, False, True)])
def test_c08_both_absolute_roots_use_one_contract(line, expr, declared, extra, ok):
    source = f"{line}\ndef total(x): return {expr}(x{', 2' if extra else ''})"
    if ok:
        assert check_pair("src/guard.py", "calculator.py", source, declared=declared) == 1
    else:
        with pytest.raises(PlanError) as err:
            check_pair("src/guard.py", "calculator.py", source, declared=declared)
        assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("path,consumer,imp,applicable", [
    ("src/guard.py", "src/calc.py", "from .guard import validate", True),
    ("src/guard.py", "src/inner/calc.py", "from ..guard import validate", True),
    ("src/inner/guard.py", "src/inner/calc.py", "from .guard import validate", False),
    ("src/__init__.py", "src/inner/calc.py", "from .. import validate", True),
])
def test_c08_relative_package_or_layout(path, consumer, imp, applicable):
    assert _path(path) == path
    assert check_pair(path, consumer, imp + "\ndef total(x): return validate(x)", src_package=applicable) == 1
    with pytest.raises(PlanError) as err:
        check_pair(path, consumer, imp + "\ndef total(x): return validate(x, 2)", src_package=applicable)
    assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("other", ["src.py", "src/src/guard.py", "SRC/GUARD.py", "guard.py", "src/guard/__init__.py"])
def test_c08_ambiguous_names_fail_preflight(other):
    spec = _Assembly((_StepAssembly("step", ("src/guard.py",), ()),), ())
    with pytest.raises(PlanError) as err:
        _check_module_paths(spec, ("src/__init__.py", "src/guard.py", other))
    assert err.value.code == "assembly_interface_unsupported"


def test_c08_project_package_and_regular_layout_do_not_change_index_semantics():
    from llm_client.code_index import _module
    assert _module("src/guard.py") == "guard"
    spec = _Assembly((_StepAssembly("step", ("src/guard.py",), ()),), ())
    _check_module_paths(spec, ("src/__init__.py", "src/guard.py", "src/other.py"))


@pytest.mark.parametrize("files", [False, True])
def test_c08_undeclared_bad_package_call_stops_runner(lab, files):
    setup_profile(lab.base, 8000)
    folder = lab.root / "src"
    folder.mkdir()
    (folder / "__init__.py").write_text("", encoding="utf-8")
    (folder / "guard.py").write_text("def validate(x): return x", encoding="utf-8")
    lab.index()
    lab.spec["steps"][2]["required"] = [{"path": "src/guard.py"}]
    spec = json.loads(json.dumps(contract(lab)).replace('"validator.py"', '"src/guard.py"'))
    spec["interfaces"] = [edge for edge in spec["interfaces"] if edge["symbol"] != "validate"]
    first = response(lab, "validate")
    first.content = first.content.replace('"validator.py"', '"src/guard.py"')
    fake = Scripted(lab, [first, response(lab, "calculate",
                                         "from src.guard import validate\ndef total(x): return validate(x, 2)"),
                           response(lab, "tests")])
    result = execute(lab, fake, files=files, assembly=spec)
    assert result.error_code == "assembly_interface" and result.provider_calls == len(fake.calls) == 2
    assert result.status == "FAILED" and not result.files and not result.coverage


@pytest.mark.parametrize("cls,explicit", [("C", "_C__check"), ("_Type", "_Type__check"), ("__É", "_É__check")])
@pytest.mark.parametrize("extra,ok", [("", True), (", 2", False)])
def test_c09_effective_global_name_compared_with_compiler(cls, explicit, extra, ok):
    import dis
    from types import CodeType
    caller = (f"from validator import validate as {explicit}\nclass {cls}:\n"
              f"    def use(self,x): return __check(x{extra})\ndef total(x): return {explicit}(x)\n")
    # Только компиляция и наблюдение операнда, а не выполнение кода предложения.
    stack = [compile(caller, "<учебный код>", "exec")]
    names = []
    while stack:
        co = stack.pop()
        if co.co_name == "use":
            names = [i.argval for i in dis.get_instructions(co) if i.opname == "LOAD_GLOBAL"]
        stack.extend(c for c in co.co_consts if isinstance(c, CodeType))
    assert explicit in names
    if ok:
        assert check_pair("validator.py", "calculator.py", caller) == 1
    else:
        with pytest.raises(PlanError) as err:
            check_pair("validator.py", "calculator.py", caller)
        assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("body", [
    "def use(self,__check): return _C__check(1)",
    "def use(self,_C__check): return __check(1)",
    "def use(self):\n        __check = lambda x: x\n        return _C__check(1)",
    "def use(self):\n        def __check(x): return x\n        return _C__check(1)",
    "def use(self): return (lambda __check: _C__check(1))(self)",
    "def use(self): return [_C__check(1) for __check in []]",
    "def use(self, __check):\n        def nested(): return _C__check(1)\n        return nested()",
    "def use(self, __check):\n        def nested():\n            nonlocal __check\n            return _C__check(1)\n        return nested()",
    "def use(self):\n        global __check\n        __check = 1\n        return _C__check(1)",
    "__check = 1\n    field = _C__check(1)",
])
def test_c09_mangled_local_is_not_a_global_witness(body):
    caller = f"from validator import validate as _C__check\nclass C:\n    {body}\ndef total(x): return x\n"
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "calculator.py", caller)
    assert err.value.code == "assembly_interface_unsupported"


@pytest.mark.parametrize("caller", [
    # У класса из подчёркиваний преобразования нет.
    "from validator import validate as __check\nclass ___:\n    def apply(self,x): return __check(x)",
    # Декораторы и базы вложенного класса находятся в контексте внешнего.
    "from validator import validate as _Outer__check\nclass Outer:\n    class Inner(__check(1)): pass",
    # Внутренний класс заменяет имя внешнего класса для тела метода.
    "from validator import validate as _Inner__check\nclass Outer:\n    class Inner:\n        def apply(self,x): return __check(x)",
    # Аргумент локальный, но default в окружающем классе видит настоящий импорт.
    "from validator import validate as _C__check\nclass C:\n    def use(self,__check=__check(1)): return _C__check(1)",
    "from validator import validate as _C__check\nclass C:\n    def use(self,__check): return _C__check(1,2)\ndef total(x): return _C__check(x)",
    "from validator import validate as __check\nclass C(__check(1)): pass",
    "from validator import validate as __check__\nclass C:\n    def use(self,x): return __check__(x)",
])
def test_c09_separate_private_contexts_and_unrelated_uses(caller):
    assert check_pair("validator.py", "calculator.py", caller) == 1


@pytest.mark.parametrize("files", [False, True])
def test_c09_bad_mangled_call_blocks_public_runner(lab, files):
    caller = ("from validator import validate as _C__check\nclass C:\n"
              "    def use(self): return __check(1, 2)\ndef total(x): return _C__check(x)\n")
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", caller)])
    result = execute(lab, fake, files=files)
    assert result.status == "FAILED" and result.error_code == "assembly_interface"
    assert result.provider_calls == len(fake.calls) == 2 and result.total_tokens == 60
    assert not result.files and not result.coverage


@pytest.mark.parametrize("arg", ["ｃｌａｓｓ", "ｆｒｏｍ=1", "*ｇｌｏｂａｌ", "*, ｄｅｆ", "**ｆｏｒ"])
@pytest.mark.parametrize("files", [False, True])
def test_c10_valid_python_unsupported_signature_is_safe_failed_step(lab, arg, files):
    first = response(lab, "validate", f"def validate({arg}): return 'PRIVATE_SOURCE_SENTINEL'")
    fake = Scripted(lab, [first])
    result = execute(lab, fake, files=files)
    assert result.error_code == "assembly_interface_unsupported" and result.status == "FAILED"
    assert result.provider_calls == len(fake.created) == len(fake.calls) == 1
    assert result.total_tokens == result.steps[0].total_tokens == 30
    assert result.steps[0].provider_called and [s.status for s in result.steps] == ["FAILED", "BLOCKED", "BLOCKED"]
    assert not result.files and not result.coverage
    assert "PRIVATE_SOURCE_SENTINEL" not in repr(result) and arg not in repr(result)


@pytest.mark.parametrize("param,call", [
    ("значение", "validate(значение=x)"), ("ｖａｌｕｅ", "validate(value=x)"),
    ("x, *, размер=1", "validate(x,размер=2)"), ("ｘ, /", "validate(x)"),
    ("*аргументы, **параметры", "validate(x,порог=1)"),
])
def test_c10_representable_unicode_and_keyword_kinds_still_bind(param, call):
    caller = "from validator import validate\ndef total(x): return " + call
    assert check_pair("validator.py", "calculator.py", caller, supplier=f"def validate({param}): return 1") == 1


def test_c10_positional_only_normalized_keyword_is_not_an_unhandled_exception():
    # Некоторые версии inspect принимают ключевое слово в позиционном параметре.
    caller = "from validator import validate\ndef total(x): return validate(x)"
    try:
        checked = check_pair("validator.py", "calculator.py", caller,
                             supplier="def validate(ｃｌａｓｓ, /): return 1")
    except PlanError as exc:
        assert exc.code == "assembly_interface_unsupported"
    else:
        assert checked == 1


@pytest.mark.parametrize("factor", [1.0e308, 10**400])
@pytest.mark.parametrize("entry", ["prepare", "prepare_files", "run", "run_files"])
def test_c11_unrepresentable_token_scale_has_typed_error_before_dispatch(lab, factor, entry):
    from llm_client import MaterialPlanner
    import yaml
    from test_audit_071_stage2_b02 import profile_data
    data = profile_data(lab)
    data["profiles"]["small"]["tokenizer_safety"] = factor
    # У JSON-формы 1e+308 без десятичной точки PyYAML может прочитать строку.
    path = lab.base / "config/models.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    assert type(yaml.safe_load(path.read_text(encoding="utf-8"))["profiles"]["small"]["tokenizer_safety"]) is type(factor)
    fake = Scripted(lab)
    with pytest.raises(PlanError) as err:
        if entry == "prepare":
            lab.prepare()
        elif entry == "prepare_files":
            planner = MaterialPlanner(lab.db, base_dir=lab.base)
            planner.prepare_files(*lab.documents(), project_id=lab.pid, session_id=lab.sid)
        else:
            execute(lab, fake, files=entry == "run_files")
    assert err.value.code == "material_profile" and "tokenizer_safety" in str(err.value)
    assert str(factor) not in str(err.value) and not fake.created and not fake.calls


def test_c11_exact_float_boundary_and_next_float(context, monkeypatch, config):
    from dataclasses import replace
    import math
    import sys
    from llm_client.settings.profiles import load_profile, ProfileConfigurationError
    profile = load_profile(path=config)
    from llm_client.settings.profiles import _safe_scale_limit
    # На ширинах 16 и 32 проверяется округление частного вверх, на 64
    # дополнительный шаг вниз не нужен. Сам интерпретатор не заменяется.
    for width in (16, 32, 64):
        largest = 2 ** (width - 1) - 1
        limit = _safe_scale_limit(largest)
        assert math.isfinite(limit * largest)
        assert limit in (sys.float_info.max / largest, math.nextafter(sys.float_info.max / largest, 0))
    boundary = _safe_scale_limit(sys.maxsize)
    monkeypatch.setattr(context, "_count", lambda _text: sys.maxsize)
    for safety in (1, 1.37, math.nextafter(boundary, 0), boundary):
        replace(profile, tokenizer_safety=safety).validate()
        assert context.estimate_tokens("пример", safety) == int(sys.maxsize * safety)
    with pytest.raises(ProfileConfigurationError) as err:
        replace(profile, tokenizer_safety=math.nextafter(boundary, math.inf)).validate()
    assert "tokenizer_safety" in err.value.safe_reason


@pytest.mark.parametrize("coefficient", [1, 1.37, 2, 20.25])
def test_c11_valid_coefficients_keep_existing_rounding(context, config, coefficient):
    from dataclasses import replace
    from llm_client.settings.profiles import load_profile
    replace(load_profile(path=config), tokenizer_safety=coefficient).validate()
    for text in ("", "я", "адекватный пример"):
        assert context.estimate_tokens(text, coefficient) == int(len(text) * coefficient)
