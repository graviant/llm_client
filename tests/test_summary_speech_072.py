"""Решения о версии Python в обычной речи (0.7.2). Без вызова модели."""
from unittest.mock import Mock

import pytest

from llm_client import LLMClient
from llm_client.context.summary import extract_facts_and_constraints
from llm_client.providers.base import ChatResult
from test_decomposition_materials_071 import setup_profile

BASE = "Используется Python 3.10."


def memory(*turns, answer="Принял."):
    return extract_facts_and_constraints(
        [dict(role=r, content=t) for q in turns for r, t in (("user", q), ("assistant", answer))])


def current(text):
    return [s for s in text.splitlines() if s.startswith("Используется Python ")]


ACCEPTED = [
    "Теперь используем Python 3.12.",
    "Теперь у нас Python 3.12.",
    "Итак, переходим на Python 3.12.",
    "Мы переходим на Python 3.12",
    "Перешли на Python 3.12.",
    "Перейди на Python 3.12.",
    "Решили перейти на Python 3.12.",
    "Решение: переходим на Python 3.12.",
    "В итоге остаёмся на Python 3.12.",
    "Обновляем Python до 3.12.",
    "Переходим с Python 3.10 на 3.12.",
    "Переходим с 3.10 на Python 3.12.",
    "Переходим на Python 3.12 вместо 3.10.",
    "Переходим на Python 3.12, а не на 3.13.",
    "Переходим на Python 3.12, обнови CI.",
    "Переходим на Python 3.12 и обновляем CI.",
    "Переходим на Python 3.12 — обнови CI.",
    "Переходим на Python 3.12,\nобнови CI.",
    "Переходим на Python 3.12. Например, обнови CI.",
    "Переходим на Python 3.12. Если тесты упадут, сообщи.",
    "Если тесты упадут, сообщи. Переходим на Python 3.12.",
    "Переходим на Python 3.12. Решение по базе не принято.",
    "Переходим на Python 3.12.\n\nВопрос с базой:\nРешение не принято.",
    "Используется Python 3.14. Это пример. Переходим на Python 3.12.",
    "**Переходим на Python 3.12.**",
    "Переходим на **Python 3.12**.",
    "## Переходим на Python 3.12",
    "Решения:\n- Переходим на Python 3.12\n- Обновляем CI",
    "1. Обновляем CI\n2. Переходим на Python 3.12",
    "- Нельзя удалять записи\n- Переходим на Python 3.12",
    "Обнови документацию:\nПереходим на Python 3.12.",
    "Исправь примеры:\nПереходим на Python 3.12.",
    "Требования к истории:\nНельзя удалять записи.\nПереходим на Python 3.12.",
    "Для новой ветки, не для старой ветки,\nПереходим на Python 3.12.",
    "Если тесты упадут,\nсообщи.\nПереходим на Python 3.12.",
    "Было:\nИспользуется Python 3.10.\nСтало:\nИспользуется Python 3.12.",
    "Пример:\n```\nИспользуется Python 3.14.\n```\nПереходим на Python 3.12.",
    "Проект переводим на Python 3.12.",
    "Переходим на Python 3.12 (обнови CI).",
    "Переходим на Python 3.12, потому что 3.10 устарел.",
    "Переходим на Python 3.12. Только после этого обнови CI.",
    "Переходим на Python 3.12. Верно понял задачу?",
    "Переходим на Python 3.14. Хотя нет, переходим на Python 3.12.",
]


@pytest.mark.parametrize("line", ACCEPTED)
def test_spoken_decision(line):
    result = memory(BASE, line)
    assert current(result) == ["Используется Python 3.12"], result


UNCONFIRMED = [
    "Переходим на Python 3.14. Сборку обновим завтра. Но только если пройдут тесты.",
    "Переходим на Python 3.14.\nСборку обновим завтра.\nРешение не принято.",
    "Переходим на Python 3.14.\n\nРешение пока не принято.",
    "Переходим на Python 3.14. Если пройдут тесты.",
    "Переходим на Python 3.14\nесли пройдут тесты.",
    "Переходим на Python 3.14, но не сейчас.",
    "Переходим на Python 3.14. Согласен?",
    "Это только пример. Переходим на Python 3.14.",
    "Например, переходим на Python 3.14.",
    "Возможно, переходим на Python 3.14.",
    "Не переходим на Python 3.14.",
    "Переходим на Python 3.14?",
    "Используется Python 3.14 в старой ветке.",
    "> Переходим на Python 3.14.",
    "Варианты:\n- Переходим на Python 3.14\n- Остаёмся на Python 3.13",
    "Запрещено:\n- Ключи в логах.\n- Используем Python 3.14.",
    "Пример:\n```\nкод\n\nИспользуется Python 3.14.\n```",
    "```\nкод\n\nИспользуется Python 3.14.\n```",
    "**Пример:**\nИспользуется Python 3.14.",
    "В документации:\nИспользуется Python 3.14.",
    "Переходим на Python 3.14. Хотя нет, остаёмся на Python 3.10.",
    "Переходим на Python 3.14. Пока это предложение.",
    "Переходим на Python 3.14. Отбой.",
    "План на случай сбоя:\nПереходим на Python 3.14.",
    "Переходим на Python 3.14, если пройдут тесты, конечно.",
    "Коллега сказал: переходим на Python 3.14.",
]


@pytest.mark.parametrize("line", UNCONFIRMED)
def test_spoken_reservation(line):
    result = memory(BASE, line)
    assert current(result) == ["Используется Python 3.10"], result


UNCLEAR = [
    "Переходим на Python 3.12, но не в этой ветке.",
    "Переходим на Python 3.12 на сервере сборки.",
    "Используем Python 3.12 и 3.13.",
    "Давай перейдём на Python 3.12.",
    "Переходим на Python 3.12 после релиза.",
    "Переходим на Python 3.12, если тесты упадут, сообщи.",
    "Переходим на Python 3.12. Обнови README. Это пример для команды.",
]


@pytest.mark.parametrize("line", UNCLEAR)
def test_ambiguous_is_not_stated_as_current(line):
    result = memory(BASE, line)
    assert not current(result), result
    assert line in result and "Ранее решено: Python 3.10." in result
    assert current(memory(BASE, line, "Переходим на Python 3.12.")) == ["Используется Python 3.12"]


def test_tail_keeps_constraint():
    result = memory(BASE, "Переходим на Python 3.12, не меняй ABI.")
    assert current(result) == ["Используется Python 3.12"]
    assert "не меняй ABI." in result.splitlines()


def test_reservation_stays_with_decision():
    line = "Переходим на Python 3.14. Сборку обновим завтра. Но только если пройдут тесты."
    assert line in memory(BASE, line)


def test_code_in_constraint_is_kept():
    result = memory("Цель: ревизия.", "Запрещено публиковать:\n```\nключи\n\nпароли\n```")
    assert "ключи" in result and "пароли" in result


@pytest.mark.parametrize("answer", ["Теперь используем Python 3.14.",
                                    "Принято: используется Python 3.14."])
def test_assistant_does_not_override_user(answer):
    result = memory("Переходим на Python 3.12.", answer=answer)
    assert current(result) == ["Используется Python 3.12"]


@pytest.mark.parametrize("line, expected", [
    ("Теперь используем Python 3.12.", ["Используется Python 3.12"]),
    ("Обнови документацию:\nПереходим на Python 3.12.", ["Используется Python 3.12"]),
    (UNCONFIRMED[0], ["Используется Python 3.10"]),
    (UNCLEAR[0], []),
], ids=["spoken", "header", "condition", "unclear"])
def test_spoken_dialog_after_restart(tmp_path, line, expected):
    setup_profile(tmp_path, budget=8192)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/analyst.md").write_text("роль", encoding="utf8")
    provider = Mock()
    provider.chat.return_value = ChatResult("Принял.", "stop")

    def client():
        return LLMClient(tmp_path, provider_factory=lambda _: provider)

    with client() as app:
        for q in ("Цель: ревизия.", BASE, line, "Обсудим А?", "Обсудим Б?"):
            app.ask(q, no_files=True)
    with client() as app:
        preview = app.ask("Далее", no_files=True, history_summary=True, dry_run=True)
        app.ask("Далее", no_files=True, history_summary=True)
    assert preview.messages == provider.chat.call_args.args[0]
    assert preview.summary_pairs == 3
    assert current("\n".join(m["content"] for m in preview.messages)) == expected
