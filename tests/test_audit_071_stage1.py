"""Регрессии независимого аудита A01–A05 этапа 1 версии 0.7.1.
Используются только искусственные документы, модели и БД не требуются.
"""
from __future__ import annotations

import copy
import json
import pickle
import unicodedata as ud

import pytest

from llm_client import DecompositionPlan as Plan, PlanError


def docs(n=1):
    return (
        {"requirements": [{"id": f"R{i}", "text": f"Требование {i}"} for i in range(n)]},
        {"subtasks": [{"id": f"T{i}", "task": f"Подзадача {i}",
                       "requirements": [f"R{i}"], "depends_on": []} for i in range(n)]},
    )


def cond(op, value, subject="x"):
    return {"subject": subject, "operator": op, "value": value}


def err(code, fn, *args):
    with pytest.raises(PlanError) as caught:
        fn(*args)
    assert caught.value.code == code
    return caught.value


def caseless(s):
    # Каноническое регистронезависимое сравнение, не сравнение смысла.
    return ud.normalize("NFD", ud.normalize("NFD", s).casefold())


@pytest.mark.parametrize("kind", ["requirement", "subtask"])
@pytest.mark.parametrize("source", ["mapping", "json"])
def test_a01_uppercase_does_not_make_a_new_task(kind, source):
    a, b = docs(2)
    word = "Расчёт за Μαΐου"
    rows, field = ((a["requirements"], "text") if kind == "requirement" else (b["subtasks"], "task"))
    rows[0][field], rows[1][field] = word, word.upper()
    assert caseless(rows[0][field]) == caseless(rows[1][field])
    reason = f"duplicate_{kind}_text"
    if source == "mapping":
        err(reason, Plan.from_mapping, a, b)
    else:
        err(reason, Plan.from_json, json.dumps(a), json.dumps(b))


def test_a01_control_simple_case_canonical_equivalence_and_meaningful_difference():
    a, b = docs(2)
    a["requirements"][0]["text"] = "За café"
    a["requirements"][1]["text"] = "ЗА  Cafe\u0301"
    err("duplicate_requirement_text", Plan, a, b)
    a["requirements"][1]["text"] = "Другая строка"
    assert Plan(a, b).order == ("T0", "T1")


@pytest.mark.parametrize("place", ["requirement", "task", "value"])
@pytest.mark.parametrize("separator", ["\u00a0", "\u202f"], ids=["nbsp", "nnbsp"])
def test_a02_printed_thousands_separator(place, separator):
    a, b = docs()
    message = "Сумма: 10" + separator + "000 рублей"
    assert ud.category(separator) == "Zs"
    if place == "requirement":
        a["requirements"][0]["text"] = message
    elif place == "task":
        b["subtasks"][0]["task"] = message
    else:
        b["subtasks"][0]["conditions"] = [cond("eq", message)]
    assert Plan(a, b).order == ("T0",)


@pytest.mark.parametrize("place", ["requirement", "task", "value"])
def test_a02_control_normal_space_accepted_nul_rejected(place):
    a, b = docs()
    obj, field = ((a["requirements"][0], "text") if place == "requirement" else
                  (b["subtasks"][0], "task") if place == "task" else (cond("eq", ""), "value"))
    if place == "value":
        b["subtasks"][0]["conditions"] = [obj]
    obj[field] = "Сумма: 10 000 рублей"
    assert Plan(a, b).order == ("T0",)
    obj[field] = "Некорректный\x00текст"
    err("structure", Plan, a, b)


@pytest.mark.parametrize("value", [" ", "  ", "\t"], ids=["space", "two-spaces", "tab"])
def test_a03_exact_nonempty_string_as_separator(value):
    a, b = docs()
    b["subtasks"][0]["conditions"] = [cond("eq", value, "format.separator")]
    assert len(value) > 0
    assert Plan(a, b).subtasks[0].conditions[0].value == value


def test_a03_control_blanks_are_preserved_around_letter_but_empty_is_rejected():
    a, b = docs()
    b["subtasks"][0]["conditions"] = [cond("eq", " a ")]
    assert Plan(a, b).subtasks[0].conditions[0].value == " a "
    b["subtasks"][0]["conditions"] = [cond("eq", "")]
    err("structure", Plan, a, b)


@pytest.mark.parametrize("method", ["copy", "deepcopy", "local_pickle"])
def test_a04_standard_exception_transport_preserves_reason(method):
    a, b = docs()
    b["subtasks"][0]["depends_on"] = ["T0"]
    original = err("dependency_cycle", Plan, a, b)
    # Обрабатывается только что созданное нами исключение, не внешний pickle.
    clone = (copy.copy(original) if method == "copy" else copy.deepcopy(original)
             if method == "deepcopy" else pickle.loads(pickle.dumps(original)))
    assert isinstance(clone, PlanError) and clone.code == original.code
    assert clone.message == original.message
    assert clone.args == original.args
    assert str(clone) == str(original)


def test_a04_control_exception_in_same_process_has_the_right_code():
    a, b = docs()
    b["subtasks"][0]["depends_on"] = ["T0"]
    e = err("dependency_cycle", Plan.from_json, json.dumps(a), json.dumps(b))
    assert "dependency_cycle" in str(e)


@pytest.mark.parametrize("role", ["requirement", "subtask", "value"])
def test_doc01_supplemental_text_limit_is_16384(role):
    a, b = docs()
    node, key = ((a["requirements"][0], "text") if role == "requirement" else
                 (b["subtasks"][0], "task") if role == "subtask" else (cond("eq", ""), "value"))
    if role == "value":
        b["subtasks"][0]["conditions"] = [node]
    node[key] = "x" * 16_384
    assert Plan.from_json(json.dumps(a), json.dumps(b)).order == ("T0",)
    node[key] += "x"
    assert max(map(len, (json.dumps(a), json.dumps(b)))) < 250_000
    err("structure", Plan.from_json, json.dumps(a), json.dumps(b))


def test_doc01_supplemental_numeric_limit_is_4096_bits():
    a, b = docs()
    line = cond("eq", 2**4095)
    b["subtasks"][0]["conditions"] = [line]
    assert Plan.from_json(json.dumps(a), json.dumps(b)).order == ("T0",)
    line["value"] *= 2
    assert max(map(len, (json.dumps(a), json.dumps(b)))) < 250_000
    err("structure", Plan.from_json, json.dumps(a), json.dumps(b))

def test_a05_python_traceback_omits_ignored_fixture_filename(tmp_path):
    import traceback
    a, b = docs()
    req = tmp_path / "r.json"
    # Несекретное имя-маркер. Ни исходники проекта, ни реальные секреты не нужны.
    hidden = tmp_path / ("public-fixture-" + str(90210) + ".json")
    req.write_text(json.dumps(a), encoding="utf-8")
    hidden.write_text(json.dumps(b), encoding="utf-8")
    (tmp_path / ".llmignore").write_text(hidden.name, encoding="utf-8")
    exc = err("unreadable", Plan.load, req, hidden)
    assert hidden.name not in str(exc)
    assert str(hidden) not in "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


@pytest.mark.parametrize("value", ["", " ", "\t\n", "\u00a0\u202f"])
@pytest.mark.parametrize("place", ["requirement", "subtask"])
def test_a03_description_must_still_contain_printed_text(value, place):
    a, b = docs()
    node, key = ((a["requirements"][0], "text") if place == "requirement"
                 else (b["subtasks"][0], "task"))
    node[key] = value
    err("structure", Plan, a, b)


@pytest.mark.parametrize("value", ["\x00", "\x0b", "\x85", "\u200b", "\u202e",
                                   "\u2028", "\ud800"])
@pytest.mark.parametrize("exact", [False, True])
def test_a02_a03_other_control_and_invisible_codes_still_blocked(value, exact):
    a, b = docs()
    if exact:
        b["subtasks"][0]["conditions"] = [cond("eq", value)]
    else:
        a["requirements"][0]["text"] = "Текст " + value + " в середине"
    err("structure", Plan, a, b)


@pytest.mark.parametrize("one,two", [("ΐ", "ΐ".upper()), ("é", "e\u0301"),
                                      ("10 000", "10\u00a0000"), (" ", "\t"),
                                      ("\u00a0", "\u202f")])
def test_a01_a02_a03_exact_values_are_not_normalized(one, two):
    a, b = docs()
    a["requirements"][0]["conditions"] = [cond("eq", one)]
    b["subtasks"][0]["conditions"] = [cond("ne", two)]
    checked = Plan(a, b)
    assert checked.requirements[0].conditions[0].value == one
    assert checked.subtasks[0].conditions[0].value == two
    b["subtasks"][0]["conditions"] = [cond("eq", two)]
    err("condition_conflict", Plan, a, b)


@pytest.mark.parametrize("kind", ["requirement", "subtask"])
def test_a01_a02_space_separators_in_description_duplicates(kind):
    a, b = docs(2)
    rows, field = ((a["requirements"], "text") if kind == "requirement" else (b["subtasks"], "task"))
    rows[0][field] = "Сумма: 10\u00a0000"
    rows[1][field] = "сумма:\u202f10 000"
    err(f"duplicate_{kind}_text", Plan, a, b)


@pytest.mark.parametrize("case", ["unicode_duplicate", "valid", "ignored"])
def test_a01_a05_cli_rejects_duplicate_and_ignored_path(tmp_path, monkeypatch, case):
    from typer.testing import CliRunner
    from llm_client import catalog, cli, workflow
    from llm_client.providers import registry

    def forbidden(*args, **kwargs):
        pytest.fail("Этап 1 не вызывает модель, базу или исполнитель")

    for mod, func in ((cli, "LLMClient"), (cli, "create_provider"), (registry, "create_provider"),
                      (catalog, "open_database"), (workflow.WorkflowRunner, "start")):
        monkeypatch.setattr(mod, func, forbidden)
    a, b = docs(2)
    req, plan = tmp_path / "r.json", tmp_path / ("public-marker-" + str(90210) + ".json")
    if case == "unicode_duplicate":
        a["requirements"][0]["text"] = "Расчёт за Μαΐου"
        a["requirements"][1]["text"] = "Расчёт за Μαΐου".upper()
    elif case == "valid":
        a["requirements"][1]["text"] = "Печать 10\u202f000"
        b["subtasks"][0]["conditions"] = [cond("eq", "\t")]
    else:
        (tmp_path / ".llmignore").write_text(plan.name, encoding="utf-8")
    req.write_text(json.dumps(a), encoding="utf-8")
    plan.write_text(json.dumps(b), encoding="utf-8")
    result = CliRunner().invoke(cli.app, ["decomposition-plan", "--requirements", str(req), "--plan", str(plan)])
    if case == "valid":
        assert result.exit_code == 0 and "Выполнение не запускалось." in result.output
    else:
        code = "unreadable" if case == "ignored" else "duplicate_requirement_text"
        assert result.exit_code != 0 and "План проверен" not in result.output and code in result.output
        assert plan.name not in result.output


def test_a05_safe_reason_and_formatted_traceback_for_bad_json():
    import traceback
    a, b = docs()
    exc = err("structure", Plan.from_json, '{', json.dumps(b))
    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    assert "structure: Некорректный JSON" in formatted
    assert "JSONDecodeError" not in formatted

