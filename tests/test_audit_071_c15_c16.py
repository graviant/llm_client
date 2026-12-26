"""C15–C16. Связывания в аннотациях и настройки установленного пакета."""
import dis
from pathlib import Path
from types import CodeType

import pytest

from llm_client import PlanError
from llm_client.settings import profiles
from test_audit_071_c08_c11 import check_pair
from test_audit_071_c12_c14 import isolate, rejected, run_consumer
from test_decomposition_materials_071 import lab


@pytest.mark.parametrize("annotation,local", [
    ("(validate := 0)", True),
    ("list[(validate := 0)]", True),
    ("(other := 0)", False),
    ("validate(1, 2)", False),
])
def test_c15_annotation_binding(lab, annotation, local):
    source = (
        "from validator import validate\n"
        "def total(x):\n"
        f"    marker: {annotation}\n"
        "    return validate(x)\n"
    )
    # Компилируем только фиксированный пример, не выполняя его.
    module = compile(source, "<C15>", "exec", dont_inherit=True)
    func = next(c for c in module.co_consts if isinstance(c, CodeType) and c.co_name == "total")
    loads = [i.opname for i in dis.get_instructions(func)
             if i.argval == "validate" and i.opname.startswith("LOAD_")]
    assert len(loads) == 1
    assert loads[0].startswith("LOAD_FAST" if local else "LOAD_GLOBAL")
    result = run_consumer(lab, source)
    if local:
        rejected(result)
    else:
        assert result.assembled
        assert result.interfaces_checked == 3


@pytest.mark.parametrize("body", [
    "def f(x):\n marker: (validate := 1)\n return validate(x)",
    "async def f(x):\n marker: (validate := 1)\n return validate(x)",
    "def f(x):\n marker: (validate := 1)\n def inner(): return validate(x)\n return inner()",
    "def f(x):\n marker: (lambda y=(validate := 1): y)\n return validate(x)",
])
def test_c15_shadowed_import(body):
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "consumer.py", "from validator import validate\n" + body)
    assert err.value.code in {"assembly_interface", "assembly_interface_unsupported"}


@pytest.mark.parametrize("annotation", [
    "(lambda: (validate := 1))",
    "list[validate(1, 2)]",
    "[validate(1, 2) for validate in []]",
])
def test_c15_independent_annotation_scope(annotation):
    code = f"from validator import validate\ndef f(x):\n marker: {annotation}\n return validate(x)"
    assert check_pair("validator.py", "consumer.py", code) == 1


def test_c15_annotation_is_not_evidence():
    code = "from validator import validate\ndef f():\n marker: (other := validate(1))"
    with pytest.raises(PlanError) as err:
        check_pair("validator.py", "consumer.py", code)
    assert err.value.code == "assembly_interface"


@pytest.mark.parametrize("name", ["models.yaml", "pricing.yaml"])
def test_c16_distribution_config(name, tmp_path, monkeypatch):
    reference = Path(__file__).resolve().parents[1] / "config" / name
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / name).write_text("invalid", encoding="utf-8")
    actual = profiles.config_dir(profiles.ROOT) / name
    assert actual.read_bytes() == reference.read_bytes()
    package = Path(profiles.__file__).resolve().parents[1]
    if package.parent.name == "site-packages":
        assert actual == package / "config" / name
    assert profiles.MODELS_YAML.parent == actual.parent
    default, names = profiles.list_profiles()
    assert default in names


def test_c16_custom_base_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "load_dotenv", lambda *args, **kwargs: False)
    config = profiles.config_dir(tmp_path)
    assert config == tmp_path / "config"
    path = config / "models.yaml"
    with pytest.raises(FileNotFoundError):
        profiles.list_profiles(path)
    config.mkdir()
    path.write_text("default: custom\nprofiles:\n  custom:\n    api_key_env: PRIVATE_TEST_KEY\n",
                    encoding="utf-8")
    assert profiles.list_profiles(path) == ("custom", ["custom"])
    policy = profiles.IndexKeyPolicy(tmp_path)
    assert policy.names() == ("PRIVATE_TEST_KEY",)
    path.unlink()
    with pytest.raises(ValueError):
        policy.names()
