"""B03 этапа 2 версии 0.7.1: безопасная диагностика первоначальной конфигурации."""
from hashlib import sha256
import json
import traceback
from unittest.mock import Mock

import pytest
import yaml
from typer.testing import CliRunner

from llm_client import DecompositionPlan, MaterialPlanner, PlanError
from llm_client import cli
from llm_client import decomposition_materials as materials
from llm_client.settings.profiles import load_profile, list_profiles
from test_decomposition_materials_071 import lab


MARKER = "FIXTURE_B03_UNDISCLOSED"


def config(lab):
    return lab.base / "config/models.yaml"


def profile_data(lab):
    return json.loads(config(lab).read_text(encoding="utf-8"))


def write_config(lab, data):
    config(lab).write_text(json.dumps(data), encoding="utf-8")


def prepare(lab, interface, **options):
    planner = MaterialPlanner(lab.db, base_dir=lab.base)
    options.update(project_id=lab.pid, session_id=lab.sid)
    if interface == "files":
        return planner.prepare_files(*lab.documents(), **options)
    return planner.prepare(DecompositionPlan(lab.req, lab.plan), lab.spec, **options)


def formatted(err):
    return "".join(traceback.format_exception(type(err), err, err.__traceback__))


def err_on_both(lab, *, code="material_profile", word=None, **options):
    errors = []
    for interface in ("mapping", "files"):
        with pytest.raises(PlanError) as err:
            prepare(lab, interface, **options)
        ex = err.value
        assert ex.code == code
        if word:
            assert word in str(ex)
        ordinary_trace = formatted(ex)
        assert MARKER not in str(ex) and MARKER not in ordinary_trace
        assert str(config(lab)) not in str(ex) and config(lab).name not in str(ex)
        assert "unhashable" not in ordinary_trace and "ParserError" not in ordinary_trace
        errors.append((ex.code, str(ex)))
    assert errors[0] == errors[1]


def corrupt(lab, mode):
    if mode == "syntax":
        config(lab).write_text("profiles: [" + MARKER + ", second\n", encoding="utf-8")
    elif mode == "utf8":
        config(lab).write_bytes(b"\xff\xfe" + MARKER.encode("utf-8"))
    elif mode == "root":
        write_config(lab, [MARKER])
    elif mode == "profiles":
        write_config(lab, {"profiles": [MARKER]})
    elif mode == "profile_row":
        write_config(lab, {"profiles": {"small": [MARKER]}})
    elif mode == "presets":
        data = profile_data(lab)
        data["presets"] = [MARKER]
        write_config(lab, data)
    elif mode == "profile_keys":
        # Смешанные ключи строки профиля нельзя сортировать как строки.
        data = profile_data(lab)
        data["profiles"]["small"].update({7: MARKER, "unknown_field": "ordinary"})
        config(lab).write_text(yaml.safe_dump(data), encoding="utf-8")
    elif mode == "preset_keys":
        # Числовой YAML-ключ в пресете, не строка из JSON.
        data = profile_data(lab)
        data["presets"] = {"code": {7: MARKER}}
        config(lab).write_text(yaml.safe_dump(data), encoding="utf-8")
    else:
        raise AssertionError(mode)


@pytest.mark.parametrize("mode,word", [
    ("syntax", "YAML"), ("utf8", "UTF-8"), ("root", "profiles"),
    ("profiles", "profiles"), ("profile_row", "profiles"), ("presets", "presets"),
    ("profile_keys", "profiles"), ("preset_keys", "presets"),
])
def test_b03_malformed_config_same_safe_diagnostic_on_both_apis(lab, monkeypatch, mode, word):
    before = sha256(lab.db.read_bytes()).digest()
    corrupt(lab, mode)
    forbidden = Mock(side_effect=AssertionError("Нельзя открывать индекс до проверки конфигурации"))
    monkeypatch.setattr(materials, "CodeIndex", forbidden)
    err_on_both(lab, word=word)
    assert sha256(lab.db.read_bytes()).digest() == before
    forbidden.assert_not_called()


@pytest.mark.parametrize("default", [
    None, "", "   ", True, False, 0, 7, 1.5, [], ["small"], {}, {"name": MARKER},
])
def test_b03_default_requires_nonempty_string_before_lookup(lab, default):
    data = profile_data(lab)
    data["default"] = default
    write_config(lab, data)
    err_on_both(lab, word="по умолчанию")


def test_b03_missing_default_requires_explicit_profile(lab):
    data = profile_data(lab)
    del data["default"]
    write_config(lab, data)
    err_on_both(lab, word="по умолчанию")
    assert prepare(lab, "mapping", model="small").ready
    assert prepare(lab, "files", model="small").ready


@pytest.mark.parametrize("name", [True, False, 0, 1, 1.5, [], [MARKER], {}, "   "])
def test_b03_nonstring_or_blank_explicit_profile_is_rejected(lab, name):
    err_on_both(lab, word="профиля", model=name)


@pytest.mark.parametrize("default", [None, ["small"], "missing"])
def test_b03_valid_explicit_profile_preserves_override(lab, default):
    data = profile_data(lab)
    data["default"] = default
    write_config(lab, data)
    for interface in ("mapping", "files"):
        assert prepare(lab, interface, model="small").ready
    result = load_profile("small", config(lab), env_file=lab.base / ".env")
    assert result.name == "small"


@pytest.mark.parametrize("by_default", [False, True])
def test_b03_unknown_string_rejected_without_disclosing_name_in_materials(lab, by_default):
    data = profile_data(lab)
    if by_default:
        data["default"] = MARKER
        write_config(lab, data)
    options = {} if by_default else {"model": MARKER}
    # Прежняя диагностика неизвестного строкового профиля остаётся
    # обезличенной на публичной границе MaterialPlanner.
    err_on_both(lab, code="material_context", **options)
    with pytest.raises(ValueError, match=MARKER):
        load_profile(options.get("model"), config(lab), env_file=lab.base / ".env")


def test_b03_valid_config_ordinary_profile_commands_preserve_options(lab):
    assert list_profiles(config(lab)) == ("small", ["small"])
    p = load_profile(path=config(lab), env_file=lab.base / ".env")
    assert p.name == "small" and p.prompt_budget == 4000
    assert load_profile("small", config(lab), env_file=lab.base / ".env") == p
    # Прежнее отсутствие имени, в том числе пустая строка, выбирает default.
    assert load_profile("", config(lab), env_file=lab.base / ".env") == p
    assert prepare(lab, "mapping").ready and prepare(lab, "files").ready


@pytest.mark.parametrize("mode", ["syntax", "utf8", "profiles", "profile_keys"])
def test_b03_common_loader_uses_valueerror_without_raw_yaml(lab, mode):
    corrupt(lab, mode)
    for action in (lambda: list_profiles(config(lab)),
                   lambda: load_profile(path=config(lab), env_file=lab.base / ".env")):
        with pytest.raises(ValueError) as err:
            action()
        assert MARKER not in formatted(err.value) and str(config(lab)) not in str(err.value)


@pytest.mark.parametrize("interface", ["mapping", "files"])
@pytest.mark.parametrize("mode", ["syntax", "profiles", "default"])
def test_b03_invalid_config_after_first_step_is_b02_drift_not_initial_error(lab, monkeypatch, interface, mode):
    before = sha256(lab.db.read_bytes()).digest()
    actual = MaterialPlanner._prepare_step
    applied = []
    def changed(*args, **kwargs):
        result = actual(*args, **kwargs)
        if not applied:
            applied.append(True)
            if mode == "default":
                data = profile_data(lab)
                data["default"] = [MARKER]
                write_config(lab, data)
            else:
                corrupt(lab, mode)
        return result
    monkeypatch.setattr(MaterialPlanner, "_prepare_step", changed)
    with pytest.raises(PlanError) as err:
        prepare(lab, interface)
    assert err.value.code == "material_changed"
    assert MARKER not in formatted(err.value)
    assert sha256(lab.db.read_bytes()).digest() == before


@pytest.mark.parametrize("mode", ["syntax", "utf8", "profile_keys", "default"])
def test_b03_cli_status_and_output_are_safe(lab, mode):
    req, plan, spec = lab.documents()
    if mode == "default":
        data = profile_data(lab)
        data["default"] = [MARKER]
        write_config(lab, data)
    else:
        corrupt(lab, mode)
    before = sha256(lab.db.read_bytes()).digest()
    result = CliRunner().invoke(cli.app, ["decomposition-materials", "--requirements", str(req),
        "--plan", str(plan), "--materials", str(spec), "--project-id", str(lab.pid),
        "--session-id", str(lab.sid), "--database", str(lab.db), "--base-dir", str(lab.base)])
    assert result.exit_code == 2 and "material_profile" in result.output
    assert MARKER not in result.output and "VALIDATOR_BODY" not in result.output
    assert "материалы готовы" not in result.output and "unhashable" not in result.output
    assert sha256(lab.db.read_bytes()).digest() == before


@pytest.mark.parametrize("interface", ["mapping", "files"])
def test_b03_unexpected_runtime_error_is_not_swallowed(lab, monkeypatch, interface):
    monkeypatch.setattr(materials, "load_profile", Mock(side_effect=RuntimeError("fixture failure")))
    with pytest.raises(RuntimeError, match="fixture failure"):
        prepare(lab, interface)



@pytest.mark.parametrize("value", ["2026-99-99", '!!int ""', "!!bool nope", "!!timestamp nope"])
def test_b03_invalid_yaml_scalar_constructors_are_application_errors(lab, value):
    # Конструкторы скаляров PyYAML иногда сообщают ошибку не через YAMLError.
    config(lab).write_text("default: " + value + "\n# " + MARKER + "\nprofiles: {}\n", encoding="utf-8")
    err_on_both(lab, word="YAML")
    for action in (lambda: list_profiles(config(lab)),
                   lambda: load_profile(path=config(lab), env_file=lab.base / ".env")):
        with pytest.raises(ValueError) as err:
            action()
        assert "YAML" in str(err.value) and MARKER not in formatted(err.value)


def test_b03_parser_does_not_swallow_unexpected_runtime_error(lab, monkeypatch):
    monkeypatch.setattr(yaml, "safe_load", Mock(side_effect=RuntimeError("fixture parser failure")))
    with pytest.raises(RuntimeError, match="fixture parser failure"):
        load_profile(path=config(lab), env_file=lab.base / ".env")



@pytest.mark.parametrize("mode,word", [("syntax", "YAML"), ("utf8", "UTF-8"), ("structure", "profiles")])
def test_b03_index_key_policy_preserves_d05_diagnostic_and_safe_reason(lab, mode, word):
    from llm_client.settings.profiles import IndexKeyPolicy
    policy = IndexKeyPolicy(lab.base)
    policy.names()
    corrupt(lab, "profiles" if mode == "structure" else mode)
    with pytest.raises(ValueError) as err:
        policy.names()
    assert str(err.value) == "Не удалось прочитать политику ключей для локального индекса."
    assert MARKER not in formatted(err.value)
    # MaterialPlanner сохраняет одинаковую конкретную причину обоих API;
    # обычный индексатор продолжает выдавать своё прежнее сообщение.
    err_on_both(lab, word=word)
