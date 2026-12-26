"""Автономные регрессии C12–C14 сборки 0.7.1 с подставным провайдером."""
import dis
import json
import sys
from types import CodeType

import pytest

from llm_client import PlanError
from rag_benchmark import offline
from test_audit_071_c08_c11 import check_pair
from test_decomposition_materials_071 import lab, setup_profile
from test_decomposition_runner_071 import Scripted, contract, execute, response


@pytest.fixture(autouse=True)
def isolate():
    with offline():
        yield


def rejected(result):
    assert result.status == "FAILED", (result.status, result.interfaces_checked)
    assert result.error_code in {"assembly_interface", "assembly_interface_unsupported"}
    assert not result.files and not result.coverage
    assert result.provider_calls == 2


@pytest.mark.parametrize("module", ["pkg", "pkg.__init__"])
def test_c12_package_initializer(lab, module):
    """Незаявленный вызов с двумя аргументами при одном параметре."""
    setup_profile(lab.base, 8000)
    path = "pkg/__init__.py"
    (lab.root / "pkg").mkdir()
    (lab.root / path).write_text("def validate(value): return value\n", encoding="utf-8")
    lab.index()
    for row in lab.spec["steps"]:
        if row["id"] == "validate":
            row["required"] = [{"path": path}]
    spec = contract(lab)
    owner = next(row for row in spec["steps"] if row["id"] == "validate")
    owner["outputs"] = [path]
    owner["coverage"][0]["path"] = path
    spec["interfaces"] = [edge for edge in spec["interfaces"] if edge["symbol"] == "total"]
    first = response(lab, "validate")
    data = json.loads(first.content)
    data["files"][0]["path"] = path
    data["coverage"] = owner["coverage"]
    first.content = json.dumps(data)
    second = response(lab, "calculate", f"from {module} import validate\ndef total(x): return validate(x, 2)\n")
    third = response(lab, "tests", "from calculator import total\ndef test_negative(): assert total(0)==0\n")
    rejected(execute(lab, Scripted(lab, [first, second, third]), assembly=spec))


def run_consumer(lab, code):
    setup_profile(lab.base, 8000)
    fake = Scripted(lab, [response(lab, "validate"), response(lab, "calculate", code), response(lab, "tests")])
    return execute(lab, fake)


def instructions(code):
    yield from dis.get_instructions(code)
    for child in code.co_consts:
        if isinstance(child, CodeType):
            yield from instructions(child)


@pytest.mark.parametrize("case", ["missing", "local_annotation", "future_annotation", "real_call"])
def test_c13_witness(lab, case):
    """Неисполняемая аннотация не доказывает прямой вызов."""
    caller = "from validator import validate\n"
    if case == "local_annotation":
        caller += "def total(x):\n marker: validate(1)\n return x"
    elif case == "future_annotation":
        caller = "from __future__ import annotations\n" + caller + "def total(x: validate(1)): return x"
    elif case == "real_call":
        caller += "def total(x): return validate(x)"
    else:
        caller += "def total(x): return x"
    code = compile(caller, "<пример>", "exec", dont_inherit=True)
    assert any(i.opname.startswith("CALL") for i in instructions(code)) == (case == "real_call")
    result = run_consumer(lab, caller)
    if case == "real_call":
        assert result.assembled
    else:
        rejected(result)


@pytest.mark.parametrize("name", ["_C__check", "__check"])
def test_c14_independent_local(lab, name):
    """Обе записи параметра метода компилируются одинаково."""
    template = ("from validator import validate as __check\n"
                "class C:\n def apply(self,__check): return %s(1,2)\n"
                "def total(x): return __check(x)\n")
    def ops(n):
        co = compile(template % n, "<пример>", "exec", dont_inherit=True)
        return [(i.opname, i.arg) for i in instructions(co)]
    assert ops(name) == ops("_C__check")
    result = run_consumer(lab, template % name)
    assert result.assembled, (result.status, result.error_code)
    assert result.interfaces_checked == 3


@pytest.mark.parametrize("line,expr", [
    ("from pkg.__init__ import validate", "validate"),
    ("from src.pkg.__init__ import validate as check", "check"),
    ("import pkg.__init__ as impl", "impl.validate"),
    ("from .__init__ import validate", "validate"),
])
def test_c12_explicit_initializer(line, expr):
    def check(args, declared=True):
        return check_pair("src/pkg/__init__.py", "src/pkg/client.py",
                          f"{line}\n{expr}({args})", declared=declared)

    assert check("1") == 1
    for args, declared in [("1", False), ("1, 2", True)]:
        with pytest.raises(PlanError) as err:
            check(args, declared)
        assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("body", [
    "def f(x: validate(1)): pass",
    "def f() -> validate(1): pass",
    "class C:\n x: validate(1)",
    "x: validate(1)",
])
def test_c13_annotation_modes(body):
    source = "from validator import validate\n" + body
    if sys.version_info < (3, 14):
        assert check_pair("validator.py", "client.py", source) == 1
    deferred = "from __future__ import annotations\n" + source
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "client.py", deferred)
    assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("body", [
    "def f():\n x: validate(1, 2) = validate(1)",
    "def f():\n x: list[validate(1, 2)]\n return validate(1)",
    "async def f():\n x: validate(1, 2)\n return validate(1)",
    "def f(x: validate(1, 2) = validate(1)): pass",
    "class C:\n x: validate(1, 2) = validate(1)",
])
def test_c13_real_call_still_checked(body):
    source = "from __future__ import annotations\nfrom validator import validate\n" + body
    assert check_pair("validator.py", "client.py", source) == 1
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "client.py", source.replace("validate(1)", "validate(1, 2)"))
    assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("body", [
    "def f(self, _C__check): return __check(1, 2)",
    "def f(self):\n  __check = lambda a, b: a\n  return __check(1, 2)",
    "def f(self, __check):\n  def nested(): return __check(1, 2)\n  return nested()",
    "def f(self): return [__check(1, 2) for __check in []]",
])
def test_c14_only_global_call_is_evidence(body):
    source = f"from validator import validate as __check\nclass C:\n {body}\n"
    assert check_pair("validator.py", "client.py", source + "__check(1)") == 1
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "client.py", source)
    assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("module", ["src", "src.__init__", "__init__"])
def test_c12_src_initializer(module):
    source = f"from {module} import validate\nvalidate(1)"
    assert check_pair("src/__init__.py", "src/client.py", source) == 1
    with pytest.raises(PlanError) as err:
        check_pair("src/__init__.py", "src/client.py", source, declared=False)
    assert err.value.code == "assembly_interface"


def test_c13_local_annotation_without_future():
    source = "from validator import validate\ndef f():\n x: validate(1, 2) = validate(1)"
    assert check_pair("validator.py", "client.py", source) == 1
