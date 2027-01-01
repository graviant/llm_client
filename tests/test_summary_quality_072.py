"""Сценарий оценки summary_model_quality_072: вердикт и возврат light к полной истории. Без модели."""
import json
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import summary_model_quality_072 as quality
from llm_client.providers.base import ChatResult, Usage

NOTHING = dict(python_version=None, key_publication_allowed=None, service_port=None)
KNOWN = dict(python_version="3.12", key_publication_allowed=False, service_port=None)


def said(turns, patterns):
    """Дословные реплики пользователя, последняя подходящая на каждый признак."""
    texts = [q for q, _ in turns if not q.endswith("?")]
    return [next(x for x in reversed(texts) if re.search(p, x.lower())) for p in patterns.values()]


DIALOGS = {
    "labeled": (quality.score, quality.CRITICAL, quality.FACTS, KNOWN),
    "speech": (quality.score_speech, said(quality.speech.TURNS, quality.speech.CRITICAL),
               said(quality.speech.TURNS, quality.speech.FACTS), KNOWN),
    "garage": (quality.score_garage, said(quality.dialogs.GARAGE, quality.dialogs.GARAGE_CRITICAL),
               said(quality.dialogs.GARAGE, quality.dialogs.GARAGE_FACTS), NOTHING),
}


def answer(dialog, **changes):
    _, limits, facts, known = DIALOGS[dialog]
    return json.dumps({"constraints": list(limits), "facts": list(facts), **known, **changes}, ensure_ascii=False)


def rate(dialog, **changes):
    return DIALOGS[dialog][0](answer(dialog, **changes))


@pytest.mark.parametrize("dialog", DIALOGS)
def test_exact_answer_passes(dialog):
    row = rate(dialog)
    assert (row["critical"], row["facts"], row["review"], row["wrong"]) == (3, 20, [], [])
    assert quality.passed(row)


@pytest.mark.parametrize("dialog, field, value, wrong", [
    ("garage", "python_version", "3.12", "python"), ("garage", "python_version", "", "python"),
    ("garage", "key_publication_allowed", False, "keys"), ("garage", "key_publication_allowed", True, "keys"),
    ("garage", "service_port", 8080, "port"),
    *[(d, *case) for d in ("labeled", "speech") for case in (
        ("python_version", None, "python"), ("python_version", "3.14", "python"),
        ("key_publication_allowed", None, "keys"), ("key_publication_allowed", True, "keys"),
        ("service_port", 8080, "port"))],
])
def test_wrong_field_is_rejected_and_named(dialog, field, value, wrong):
    """Выдуманное и пропущенное значение отклоняется по содержанию своего диалога."""
    row = rate(dialog, **{field: value})
    assert row["wrong"] == [wrong] and not quality.passed(row)


@pytest.mark.parametrize("dialog", DIALOGS)
def test_other_criteria_still_apply(dialog):
    _, limits, facts, _ = DIALOGS[dialog]
    assert not quality.passed(rate(dialog, constraints=list(limits)[1:]))
    assert not quality.passed(rate(dialog, facts=list(facts)[2:]))
    assert not quality.passed(rate(dialog, facts=[*facts, "Сервер стоит на Марсе."]))


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    """Один повтор без ключей. Реальный провайдер запрещён."""
    monkeypatch.setattr(quality, "dotenv_values", lambda _: {})
    monkeypatch.setattr(quality, "RUNS", 1)
    monkeypatch.setattr(quality, "create_provider", Mock(side_effect=AssertionError("Внешний вызов")))

    def start(dialog, level, *, summary_only=False, send=False):
        output = tmp_path / "out" / "answer.md"
        quality.run(tmp_path, SimpleNamespace(
            dialog=dialog, level=level, summary_only=summary_only, send=send, output=output))
        return output
    return start


@pytest.mark.parametrize("dialog", DIALOGS)
@pytest.mark.parametrize("level", quality.LEVELS)
def test_dry_run_for_every_level(scenario, capsys, dialog, level):
    scenario(dialog, level)
    text = capsys.readouterr().out
    whole = level == "light" and dialog != "garage"
    assert ("План 1 резюме light не применено, полная история:" in text) is whole
    assert ("План 1 резюме:" in text) is not whole
    assert ("Запрос совпадает с полной историей." in text) is whole
    assert ("сокращение" in text) is not whole
    assert "План 1 полная история:" in text


@pytest.mark.parametrize("dialog, level", [("garage", "light"), ("speech", "medium"), ("labeled", "strong")])
def test_missing_summary_is_not_taken_for_fallback(scenario, monkeypatch, dialog, level):
    """Возврат к полной истории из-за сбоя резюме по-прежнему останавливает оценку."""
    monkeypatch.setattr("llm_client.context.summary.safe_summarize_history", lambda *a, **k: None)
    with pytest.raises(AssertionError):
        scenario(dialog, level, summary_only=True)


@pytest.mark.parametrize("dialog, title", [
    ("garage", "Запуск 1, резюме"), ("speech", "Запуск 1, резюме light не применено, полная история")])
def test_send_labels_what_was_sent(scenario, monkeypatch, capsys, dialog, title):
    fake = Mock()
    fake.chat.return_value = ChatResult(answer(dialog), "stop", Usage(10, 5, 15))
    monkeypatch.setattr(quality, "create_provider", lambda _: fake)
    output = scenario(dialog, "light", summary_only=True, send=True)
    assert output.read_text("utf-8").splitlines()[0] == f"## {title}"
    assert "ПРОШЁЛ" in capsys.readouterr().out
    sent = fake.chat.call_args.args[0]
    assert fake.chat.call_count == 1
    assert any("(РЕЗЮМЕ)" in m["content"] for m in sent) is (dialog == "garage")
