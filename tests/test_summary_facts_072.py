"""Факты без ключевых слов и сокращение истории в обычной речи (0.7.2). Без вызова модели."""
import pytest

from llm_client.context.builder import build_messages
from llm_client.context.summary import build_history_summary, extract_facts_and_constraints
from llm_client.context_manager import estimate_tokens

GOAL = "Цель: ревизия."


def memory(*turns):
    return extract_facts_and_constraints(
        [dict(role=r, content=t) for q in turns for r, t in (("user", q), ("assistant", "Принял."))])


@pytest.mark.parametrize("line", [
    "База данных — SQLite.",
    "Сейчас всё работает через SQLite.",
    "PostgreSQL пока нет.",
    "Порт сервиса 8443.",
    "Модель — local.",
    "Память 16 ГБ.",
    "Сервер стоит в офисе.",
    "Заказчик просит тёмную тему.",
    "- База данных — SQLite",
])
def test_plain_fact(line):
    assert line in memory(GOAL, line).splitlines()


def test_fact_next_to_question_and_request():
    result = memory(GOAL, "База данных — SQLite. Обнови README. Что дальше?").splitlines()
    assert "База данных — SQLite." in result
    assert not any("README" in s or "дальше" in s for s in result)


@pytest.mark.parametrize("line", [
    "База данных — PostgreSQL?",
    "Возможно, база данных — PostgreSQL.",
    "База данных — PostgreSQL. Согласен?",
    "Пример:\nБаза данных — PostgreSQL.",
    "```\nбаза = PostgreSQL\n```",
    "> База данных — PostgreSQL.",
    "Сравни SQLite и PostgreSQL.",
    "Обсудим PostgreSQL 16.",
    "Проверить PostgreSQL 16.",
])
def test_not_a_fact(line):
    assert memory(GOAL, line) == GOAL


@pytest.mark.parametrize("line", [
    "База данных — PostgreSQL. Это только пример.",
    "База данных — PostgreSQL.\nРешение не принято.",
])
def test_reservation_stays_with_fact(line):
    assert memory(GOAL, line).splitlines() == [line.replace("\n", " "), GOAL]


def test_separate_rule_is_kept():
    result = memory(GOAL, "Обсудим сборку.\nТолько после согласования.").splitlines()
    assert result == ["Только после согласования.", GOAL]


def test_assistant_statement_is_not_a_user_fact():
    pairs = [dict(role="user", content=GOAL), dict(role="assistant", content="База данных — PostgreSQL.")]
    assert "PostgreSQL" not in extract_facts_and_constraints(pairs)


def test_latest_value_is_last():
    result = memory("Порт сервиса 8443.", "Порт сервиса 9000.", "Порт сервиса 8443.").splitlines()
    assert result == ["Порт сервиса 9000.", "Порт сервиса 8443."]


SPOKEN = (
    "База данных — SQLite.", "Порт сервиса 8443.", "Журнал работает в режиме WAL.",
    "Интерфейс на русском, код на английском, версия 2.", "Сервер стоит в офисе.",
    "Заказчик просит тёмную тему.", "Резервные копии лежат на диске D.", "Тайм-аут записи 30 секунд.",
    "Отчёты хранятся в Markdown.", "В очереди 4 потока.", "Поиск — через FTS5.",
    "Профиль модели называется local.", "Память сервера 16 ГБ.", "Тесты написаны на pytest.",
    "Окно модели 32 768 токенов.", "Для ответа нужно 8 192 токена.", "Исходники в UTF-8.",
    "Номер запроса — UUID.", "Сборка работает на Windows.", "Пользователей пока 5.",
)
RULES = ("Не публикуй ключи API.", "Нельзя трогать рабочую базу.", "Сеть только по согласованию.")
ANSWER = (
    "Понял, учту это дальше. Пункт {i} влияет на несколько частей проекта, поэтому предлагаю идти по шагам. "
    "Сначала посмотрим, где эта настройка читается и какие модули от неё зависят. Затем сверим поведение "
    "с тестами и отдельно проверим граничные случаи. После этого можно будет обновить описание и ещё раз "
    "пройти весь сценарий от начала до конца. Если по дороге найдётся расхождение, я покажу его отдельно.")


def spoken_dialog(answer=ANSWER):
    questions = ["Наша цель — точный отбор фактов.", "Используем Python 3.10."]
    questions += [f"{fact} Что посоветуешь?" if i % 3 == 0 else fact for i, fact in enumerate(SPOKEN)]
    questions += [*RULES, "Теперь используем Python 3.12."]
    questions += [f"Обсудим пункт {i}?" for i in range(30 - len(questions))]
    return [dict(role=r, content=t) for i, q in enumerate(questions)
            for r, t in (("user", q), ("assistant", answer.format(i=i)))]


def measure(history):
    prefix, tail = history[:-4], history[-4:]
    summary = build_history_summary(prefix)
    plan = build_messages(instruction="роль", task="Далее", history=history, materials="",
                          safety=1, budget=65536, history_summary=summary)
    assert plan.summary == summary and plan.history == tail

    def tokens(messages):
        return sum(estimate_tokens(m["content"], 1) for m in messages)

    before, after = tokens(prefix), plan.tokens["history"] - tokens(tail)
    return summary.summary_text, before, after


def test_spoken_benchmark():
    history = spoken_dialog()
    assert len(history) == 60
    text, before, after = measure(history)
    lines = text.splitlines()
    assert all(rule in lines for rule in RULES)
    assert "Наша цель — точный отбор фактов." in lines and "Используется Python 3.12" in lines
    assert sum(fact in lines for fact in SPOKEN) / len(SPOKEN) >= .95
    known = {*RULES, *SPOKEN, "Наша цель — точный отбор фактов.", "Используется Python 3.12"}
    assert not set(lines[1:]) - known
    print(f"Обычная речь {before} → {after}, экономия {1 - after / before:.1%}")
    assert 1 - after / before >= .70
