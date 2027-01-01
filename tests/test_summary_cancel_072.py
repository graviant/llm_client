"""Отмена перехода, автор решения и пары вопросов с ответами в резюме (0.7.2, summary-9)."""
from unittest.mock import Mock

import pytest
from llm_client import LLMClient
from llm_client.context.summary import LEVELS, extract_facts_and_constraints
from llm_client.providers.base import ChatResult
from test_decomposition_materials_071 import setup_profile

OLD, NEW = "Используется Python 3.12", "Используется Python 3.14"
CHANGE = (("Используется Python 3.12.", "Учту."), ("Переходим на Python 3.14.", "Принял."))


def history(*turns):
    return [dict(role=role, content=text) for turn in turns for role, text in zip(("user", "assistant"), turn)]


def last(level, *turns):
    return extract_facts_and_constraints(history(*turns), level).splitlines()[-1]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("phrase", [
    "Отбой. Остаёмся на Python 3.12.", "Отбой, остаёмся на Python 3.12.", "Отбой — остаёмся на Python 3.12.",
    "Отмена. Используем Python 3.12.", "Передумал. Остаёмся на Python 3.12.", "Отбой. Остаёмся на 3.12.",
    "Нет, возвращаемся на Python 3.12.", "Откатываемся до Python 3.12.", "Вернулись обратно на Python 3.12.",
    "Переход на Python 3.14 отменяется.", "Переход на 3.14 отменён, остаёмся на 3.12.",
    "Отбой. Переход на 3.14 отменён, остаёмся на прежней версии.", "Отменяем переход на Python 3.14.",
    "Переход с 3.12 на 3.14 отменён.", "Не переходим на Python 3.14.", "На 3.14 пока не переходим.",
    "Переход отменён.", "Остаёмся на прежней версии.", "Отбой.", "Переход отменён. Остаёмся на Python 3.12.",
    "Переход на Python 3.14 отменён, потому что библиотеки не готовы.",
    "Остаёмся на Python 3.12, переход на 3.14 отменён.",
    "ОТБОЙ! Остаёмся на Python 3.12!", "- Отбой\n- Остаёмся на Python 3.12", "**Отбой.** Остаёмся на Python 3.12.",
    "Отмена перехода на Python 3.14.", "Отмена. Тесты упали. Остаёмся на Python 3.12.",
])
def test_cancel_returns_previous_version(level, phrase):
    assert last(level, *CHANGE, (phrase, "Понял.")) == OLD


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("phrase", [
    "Переход на Python 3.14 отменён?", "Переход на Python 3.14 отменён не будет.",
    "Переход на Python 3.14 отменяется, если тесты упадут.", "Переход на Python 3.13 отменён.",
    "Переход на PostgreSQL 16.2 отменён.", "Остаёмся на прежней версии PostgreSQL.", "Переход на новую CRM отменён.",
    "Отмена бесплатная за сутки.", "Отбой по серверу.", "Остаёмся на 5.7.",
])
def test_other_phrases_do_not_cancel(level, phrase):
    assert last(level, *CHANGE, (phrase, "Понял.")) == NEW


@pytest.mark.parametrize("level", LEVELS)
def test_cancel_by_assistant_is_ignored(level):
    assert last(level, *CHANGE, ("Что нового?", "Переход на Python 3.14 отменён.")) == NEW


@pytest.mark.parametrize("level", LEVELS)
def test_cancel_sequence(level):
    cancel = ("Переход на Python 3.14 отменён.", "Понял.")
    to_313 = "Используется Python 3.13"
    assert last(level, *CHANGE, cancel, ("Переходим на Python 3.14.", "Ок.")) == NEW
    assert last(level, *CHANGE, ("Переходим на Python 3.15.", "Ок."),
                ("Переход на Python 3.15 отменён.", "Ок."), cancel) == OLD
    assert last(level, *CHANGE, ("Отбой, переходим на Python 3.13.", "Ок.")) == to_313
    assert last(level, *CHANGE, ("Переход на Python 3.14 отменён, переходим на Python 3.13.", "Ок.")) == to_313
    assert last(level, *CHANGE, ("Переход на Python 3.15 отменён, используем Python 3.13.", "Ок.")) == to_313
    # Предыдущая версия неизвестна, поэтому ни одну не называем действующей.
    assert "Используется Python" not in last(level, ("Переходим на Python 3.14.", "Ок."), cancel)
    # Отклонённое предложение снимает сомнение.
    assert last(level, CHANGE[0], ("Давай перейдём на Python 3.14.", "Ок."), cancel) == OLD


@pytest.mark.parametrize("level", LEVELS)
def test_vague_cancel_is_not_guessed(level):
    """Непонятно, что отменили. Не называем версию действующей и не меняем её."""
    doubt = "Ранее решено: Python 3.14. Новая формулировка неоднозначна, нужна проверка."
    vague = (*CHANGE, ("Отбой. Сервер покупать не будем.", "Ок."))
    assert last(level, *vague) == doubt
    assert last(level, *vague, ("Переход на Python 3.14 отменён.", "Ок.")) == OLD
    assert last(level, CHANGE[0], ("Переходим на Python 3.14. Сервер берём новый.", "Ок."), ("Отбой.", "Ок.")) == doubt
    far = (*CHANGE, ("Цель: ревизия.", "Ок."), ("Покупаем сервер.", "Ок."))
    assert last(level, *far, ("Остаёмся на прежней версии.", "Ок.")) == doubt
    assert last(level, *far, ("Отбой.", "Ок.")) == NEW


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("phrase", [
    "Знаешь, давай всё-таки останемся на Python 3.12.", "Откатываем Python до 3.12.", "Вернёмся на Python 3.12.",
    "Python 3.14 не берём, работаем на Python 3.12.", "Python 3.14 пока не берём, работаем на Python 3.12.",
    "Переход на Python 3.14 откладываем.",
    "Отменяй переход на Python 3.14.", "Отбой по Python 3.14, остаёмся на Python 3.12.",
    "Решили не переходить на Python 3.14.", "Переход на Python 3.14 не состоится.", "Python 3.14 отменяется.",
    "Стоп, переход на 3.14 отменён.", "Переход на Python 3.14 мы отменили.",
])
def test_unknown_cancel_phrase_requires_check(level, phrase):
    """Неразобранная отмена не оставляет уверенного утверждения о действующей версии."""
    result = last(level, *CHANGE, (phrase, "Понял."))
    assert result == "Ранее решено: Python 3.14. Новая формулировка неоднозначна, нужна проверка."
    assert last(level, *CHANGE, (phrase, "Понял."), ("Остаёмся на Python 3.12.", "Ок.")) == OLD


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("phrase", [
    "Тесты на Python 3.14 прошли.", "Скрипты пишем под Python 3.14.", "Сервер оставляем в подсобке.",
    "Отчёт 3.141 отложили.", "В старой ветке остаёмся на Python 3.10.", "Вернём клиенту 3 тысячи.",
])
def test_ordinary_phrases_do_not_raise_doubt(level, phrase):
    assert last(level, *CHANGE, (phrase, "Понял.")) == NEW


def test_rule_about_cancellation_keeps_decision():
    for text in ("Остаёмся на Python 3.12. Отмена бесплатная за сутки.",
                 "Отмена бесплатная за сутки. Используем Python 3.12."):
        result = extract_facts_and_constraints(history((text, "Ок.")), "medium").splitlines()
        assert result == ["Отмена бесплатная за сутки.", OLD]


def test_cancel_word_is_not_a_separate_fact():
    result = extract_facts_and_constraints(history(*CHANGE, ("Отбой. Остаёмся на Python 3.12.", "Ок.")), "medium")
    assert result == OLD
    # Отмена другого решения остаётся на своём месте.
    result = extract_facts_and_constraints(history(("Покупаем сервер.", "Ок."), ("Отбой.", "Ок.")), "medium")
    assert result.splitlines() == ["Покупаем сервер.", "Отбой."]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("claim", [
    "Решено: база данных — PostgreSQL.", "Факт: сервер работает на порту 9000.", "Запрещено хранить логи.",
    "Выбрано: REST.", "Нельзя менять схему.", "Запрещено хранить логи, если нет согласия.",
])
def test_assistant_claim_keeps_author(level, claim):
    turns = (("Цель: ревизия.", "Принял."), ("Сравни две базы, решение не принято.", claim))
    lines = extract_facts_and_constraints(history(*turns), level).splitlines()
    assert claim not in lines and f"Ассистент: {claim}" in lines
    # То же утверждение пользователя остаётся без подписи.
    assert claim in extract_facts_and_constraints(history(turns[0], (claim, "Понял.")), level).splitlines()


@pytest.mark.parametrize("level", LEVELS)
def test_verbatim_fallback_keeps_author(level):
    result = extract_facts_and_constraints(history(("Что взять?", "Возьмём PostgreSQL.")), level)
    assert result.splitlines() == ["Что взять?", "Ассистент: Возьмём PostgreSQL."]


def light(*turns):
    return extract_facts_and_constraints(history(*turns), "light").splitlines()


def test_light_keeps_question_with_each_answer():
    q = "Разрешить передачу отчёта?"
    goal = ("Цель: ревизия.", "Хорошо.")
    no, yes = [q, "Ассистент: Нет."], [q, "Ассистент: Да."]
    assert light((q, "Нет."), goal, (q, "Да.")) == [*no, "Цель: ревизия.", *yes]
    # Полностью совпавший обмен остаётся один раз, последним.
    assert light((q, "Да."), goal, (q, "Да.")) == ["Цель: ревизия.", *yes]
    assert light((q, "Нет."), (q, "Да."), (q, "Нет.")) == [*yes, *no]


def test_light_keeps_counter_question_chain():
    start, ask = "Какую базу взять?", "Подойдёт SQLite?"
    assert light((start, ask), ("Да.", "Ок."), (start, ask), ("Нет.", "Ок.")) == [
        start, f"Ассистент: {ask}", "Да.", start, f"Ассистент: {ask}", "Нет."]


@pytest.mark.parametrize("level", LEVELS)
def test_client_sends_corrected_summary(tmp_path, level):
    """60 сообщений, повторное сжатие, перезапуск и совпадение предпросмотра с отправкой."""
    setup_profile(tmp_path, budget=8192)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf-8")
    q, claim = "Разрешить передачу отчёта?", "Решено: база данных — PostgreSQL."
    turns = [("Цель: ревизия проекта.", "Хорошо."), *CHANGE, (q, "Нет."),
             ("Отбой. Переход на 3.14 отменён, остаёмся на прежней версии.", "Хорошо."),
             ("Сравни две базы, решение не принято.", claim), (q, "Да."),
             ("Запрещено:\n- Выгрузка кода\n\n- Передача паролей", "Понял.")]
    turns += [("Продолжим обсуждение ограничений проекта.", "Ок.")] * (30 - len(turns))
    provider = Mock()
    provider.chat.side_effect = [ChatResult(a, "stop") for _, a in turns] + [ChatResult("Готово.", "stop")]
    options = dict(no_files=True, history_summary=True, history_summary_level=level)
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        for i, (task, _) in enumerate(turns):
            app.ask(task, no_files=True, include_history=False)
            if i == 4:
                # Отмена ещё в несжатых парах, более старая часть содержит только переход.
                assert "3.14" in str(app.ask("Далее", dry_run=True, **options).messages)
    with LLMClient(tmp_path, provider_factory=lambda _: provider) as app:
        plan = app.ask("Итог", dry_run=True, **options)
        app.ask("Итог", **options)
    assert plan.messages == provider.chat.call_args.args[0]
    assert (plan.summary_level, plan.summary_pairs, plan.history_pairs_included) == (level, 28, 2)
    body = plan.messages[1]["content"]
    assert body.splitlines()[-1] == OLD and "Выгрузка кода" in body and "Передача паролей" in body
    assert claim not in body.splitlines() and f"Ассистент: {claim}" in body.splitlines()
    if level == "light":
        assert f"{q}\nАссистент: Нет." in body and f"{q}\nАссистент: Да." in body
