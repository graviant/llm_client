"""Уровни сжатия истории strong, medium и light (0.7.2). Без вызова модели."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

import history_benchmark_072 as labeled
import summary_levels_dialogs_072 as dialogs
import summary_speech_dialog_072 as warehouse
from llm_client import InputError, LLMClient
from llm_client.context.builder import build_messages
from llm_client.context.summary import (
    DEFAULT_LEVEL, LEVELS, build_history_summary, extract_facts_and_constraints, recognize_summary,
    safe_summarize_history, validate_summary)
from llm_client.context_manager import estimate_tokens
from llm_client.providers.base import ChatResult
from llm_client.run_cli import main as run_cli
from test_decomposition_materials_071 import setup_profile

SPEECH = {
    "склад": (warehouse.history(), warehouse.CRITICAL, warehouse.FACTS),
    "автосервис": (dialogs.history(dialogs.GARAGE), dialogs.GARAGE_CRITICAL, dialogs.GARAGE_FACTS),
    "фотостудия": (dialogs.history(dialogs.STUDIO), dialogs.STUDIO_CRITICAL, dialogs.STUDIO_FACTS),
}


def pairs(*turns):
    return dialogs.history([t if isinstance(t, tuple) else (t, "Принял.") for t in turns])


def lines(level, *turns):
    return extract_facts_and_constraints(pairs(*turns), level).splitlines()


def measure(history, level):
    prefix = history[:-4]
    summary = build_history_summary(prefix, level=level)
    plan = build_messages(instruction="роль", task="Далее", history=history, materials="",
                          safety=1, budget=65536, history_summary=summary)
    before, tail = (sum(estimate_tokens(m["content"], 1) for m in part) for part in (prefix, history[-4:]))
    return summary.summary_text.splitlines()[1:], 1 - (plan.tokens["history"] - tail) / before


def test_source_dialogs_are_complete():
    for history, critical, facts in SPEECH.values():
        text = [m["content"] for m in history[:-4:2]]
        assert len(history) == 60 and len(facts) == 20 and len(critical) == 3
        assert not dialogs.missing(text, critical) and not dialogs.missing(text, facts)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", SPEECH)
def test_speech_levels(name, level):
    history, critical, facts = SPEECH[name]
    kept, saved = measure(history, level)
    lost = dialogs.missing(kept, facts)
    print(f"\n{name}, {level}: фактов {20 - len(lost)}/20, сокращение {saved:.1%}, нет: {lost}")
    assert not dialogs.missing(kept, critical)
    if level == "medium":
        assert len(lost) <= 1
    if level == "light":
        assert not lost


@pytest.mark.parametrize("name", SPEECH)
def test_each_next_level_keeps_more(name):
    saved = [measure(SPEECH[name][0], level)[1] for level in LEVELS]
    assert saved[0] > saved[1] > saved[2] >= 0


@pytest.mark.parametrize("level", LEVELS)
def test_labeled_dialog_levels(level):
    kept, saved = measure(labeled.generate_labeled_dataset(), level)
    text = "\n".join(kept)
    print(f"\nразмеченный, {level}: сокращение {saved:.1%}")
    assert all(x in text for x in (*labeled.CRITICAL, *labeled.FACTS))
    if level != "light":
        assert saved >= .70 and {labeled.unsigned(x) for x in kept} == {*labeled.CRITICAL, *labeled.FACTS}
        assert [x for x in kept if not x.startswith("Ассистент: ")] == ["Используется Python 3.12"]


@pytest.mark.parametrize("line", [
    "Записывать клиентов будет Ольга.", "Если клиент опоздал, запись снимаем.",
    "Отмена бесплатная за сутки.", "Скидку даём, если заказ большой.", "Сеть в офисе слабая.", "Хорошо, база лежит на сервере.",
])
def test_medium_keeps_plain_speech(line):
    assert line in lines("medium", "Цель: ревизия.", line)


@pytest.mark.parametrize("line", [
    "Наверное, летом добавим мойку.", "Может, подключим бота.", "Обнови описание.", "Понял, спасибо.",
    "Добрый день!", "Черновики будут рассмотрены позже.", "Какой цвет выбрать?",
])
def test_medium_skips_guesses_requests_and_filler(line):
    assert lines("medium", "Цель: ревизия.", line) == ["Цель: ревизия."]


def test_goal_request_only_in_first_turn():
    first, later = "Помоги с программой, открываемся в апреле.", "Помоги с отчётом, он нужен всем."
    assert lines("medium", first, later) == [first]


def test_light_keeps_order_questions_and_answers():
    turns = (("Нужен ли сайт?", "Да."), "Обнови описание.", ("Порт 8443.", "Порт занят другой службой."),
             "Порт 9000.", "Понял, спасибо.", "Порт 8443.")
    assert lines("light", *turns) == [
        "Нужен ли сайт?", "Ассистент: Да.", "Обнови описание.", "Ассистент: Порт занят другой службой.",
        "Порт 9000.", "Порт 8443."]


def test_light_keeps_repeated_answer_to_each_question():
    result = lines("light", ("Нужен сайт?", "Да."), ("Нужен бот?", "Да."), ("Готово.", "Поднять цены?"), "Нет.")
    assert result.count("Ассистент: Да.") == 2 and "Нет." in result


@pytest.mark.parametrize("level", LEVELS)
def test_version_change_in_speech(level):
    result = lines(level, "Пишу пока на Python 3.10, он у меня уже стоит.",
                   "Я тут обновился, теперь у нас Python 3.12.")
    assert result[-1] == "Используется Python 3.12"
    assert level == "light" or len(result) == 1


@pytest.mark.parametrize("level", ["strong", "medium"])
def test_optional_advice_is_not_a_rule(level):
    answer = "Можно, но это необязательно."
    assert lines(level, "Цель: ревизия.", ("Взять PostgreSQL?", answer)) == ["Цель: ревизия."]


def test_cached_summary_depends_on_level():
    history = SPEECH["автосервис"][0][:-4]
    saved = build_history_summary(history, level="strong")
    assert safe_summarize_history(history, existing_summary=saved, level="strong") is saved
    assert safe_summarize_history(history, existing_summary=saved, level="light").level == "light"
    assert not validate_summary(replace(saved, version="summary-7"), current_history_pairs=history)
    with pytest.raises(ValueError):
        build_history_summary(history, level="none")


@pytest.mark.parametrize("level", LEVELS)
def test_string_summary_of_any_level_is_recognized(level):
    history = SPEECH["автосервис"][0]
    text = build_history_summary(history[:-4], level=level).summary_text
    assert recognize_summary(text, history, ()).last_sequence_number == 56


@pytest.mark.parametrize("merge", [False, True])
def test_tight_budget_uses_shorter_level(merge):
    history = SPEECH["фотостудия"][0]
    options = dict(instruction="роль", task="Далее", history=history, materials="", safety=1,
                   merge_user_messages=merge)
    need = {level: sum(build_messages(**options, budget=65536, history_summary=build_history_summary(
        history[:-4], level=level)).tokens.values()) for level in LEVELS}
    light = build_history_summary(history[:-4], level="light")
    for budget, expected in ((need["light"], "light"), (need["light"] - 1, "medium"), (need["medium"], "medium"),
                             (need["medium"] - 1, "strong"), (need["strong"] - 1, None)):
        plan = build_messages(**options, budget=budget, history_summary=light)
        assert (plan.summary.level if plan.summary else None) == expected
        assert sum(plan.tokens.values()) <= budget


def test_light_sends_source_pairs_when_nothing_to_shorten():
    history = pairs(*[(f"Порт {i}.", f"Порт {i} свободен.") for i in range(6)])
    options = dict(instruction="роль", task="Далее", history=history, materials="", safety=1, budget=65536)
    plan = build_messages(**options, history_summary=build_history_summary(history[:-4], level="light"))
    assert plan == build_messages(**options)


@pytest.fixture
def client(tmp_path):
    setup_profile(tmp_path, budget=8192)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf8")
    provider = Mock()
    provider.chat.side_effect = [ChatResult(answer, "stop") for _, answer in dialogs.GARAGE]
    log = []
    with LLMClient(tmp_path, provider_factory=lambda _: provider, log=log.append) as app:
        for question, _ in dialogs.GARAGE:
            app.ask(question, no_files=True)
        provider.chat.side_effect = None
        provider.chat.return_value = ChatResult("Принял.", "stop")
        log.clear()
        yield app, provider, log


@pytest.mark.parametrize("level", [None, *LEVELS])
def test_level_reaches_provider(client, level):
    app, provider, log = client
    options = dict(no_files=True, history_summary=True, history_summary_level=level)
    preview = app.ask("Далее", dry_run=True, **options)
    expected = level or DEFAULT_LEVEL
    assert (preview.summary_level, preview.summary_pairs, preview.history_pairs_included) == (expected, 28, 2)
    assert any(f"уровень: {expected}" in line for line in log)
    app.ask("Далее", **options)
    assert provider.chat.call_args.args[0] == preview.messages


@pytest.mark.parametrize("options", [
    dict(history_summary=True, history_summary_level="none"), dict(history_summary=True, history_summary_level=1),
    dict(history_summary_level="light"), dict(history_summary="текст", history_summary_level="light")])
def test_wrong_level_is_rejected(client, options):
    app, provider, _ = client
    calls = provider.chat.call_count
    with pytest.raises(InputError, match="history_summary_level"):
        app.ask("Далее", no_files=True, **options)
    assert provider.chat.call_count == calls


def test_cli_levels(client, tmp_path):
    app, _, _ = client
    task = tmp_path / "task.md"
    task.write_text("Далее", encoding="utf8")
    base = ["--no-files", "--dry-run", "--task", str(task)]
    assert run_cli(base, client=app).summary_level is None
    assert run_cli([*base, "--history-summary"], client=app).summary_level == DEFAULT_LEVEL
    assert run_cli(["--history-summary", *base], client=app).summary_level == DEFAULT_LEVEL
    for level in LEVELS:
        assert run_cli([*base, "--history-summary", level], client=app).summary_level == level
    with pytest.raises(SystemExit):
        run_cli([*base, "--history-summary", "none"], client=app)


def test_text_summary_has_no_level(client):
    plan = client[0].ask("Далее", no_files=True, history_summary="Своё резюме.", dry_run=True)
    assert plan.summary_sha256 and plan.summary_level is None
