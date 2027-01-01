"""Автономный эталон M01–M06 для локального экстрактора, без вызова модели."""
from llm_client.context.builder import build_messages
from llm_client.context.summary import build_history_summary, safe_summarize_history
from llm_client.context_manager import estimate_tokens

CRITICAL = (
    "Запрет: нельзя публиковать ключи API.",
    "Запрет: нельзя хранить частные тексты в индексе.",
    "Ограничение: доступ к сети только по согласованию.",
)
FACTS = (
    "Цель: точность отбора фактов от 95%.",
    "Используется Python 3.12",
    "Факт: версия JSON равна 2.",
    "Факт: журнал SQLite работает в режиме WAL.",
    "Факт: для очереди выделено четыре потока.",
    "Факт: проект хранит исходные пары сообщений.",
    "Факт: идентификатор запроса имеет формат UUID.",
    "Факт: эталон содержит пять задач.",
    "Факт: размер окна равен 32 768 токенам.",
    "Факт: для ответов зарезервировано 8 192 токена.",
    "Факт: системная инструкция называется analyst.",
    "Факт: тестовая база временная.",
    "Факт: допустимы три повторные попытки.",
    "Факт: язык интерфейса русский.",
    "Факт: полный отчёт сохраняется в Markdown.",
    "Факт: индекс хранит относительные пути.",
    "Факт: тайм-аут записи равен 30 секундам.",
    "Факт: поиск использует BM25.",
    "Факт: профиль имеет имя local.",
    "Факт: исходники кодируются в UTF-8.",
)


def generate_labeled_dataset(count: int = 60) -> list[dict]:
    if count % 2 or not 50 <= count <= 100:
        raise ValueError("Нужны 50–100 сообщений полными парами")
    answers = ["Решено: Используется Python 3.10.", CRITICAL[0],
               "Принято: Выполнена смена Python 3.10 на 3.12. Актуальна 3.12.",
               FACTS[0], *CRITICAL[1:], *FACTS[2:]]
    messages = []
    for i in range(count // 2):
        question = (f"Разбираем пункт {i+1} на встрече команды. Приведи короткую запись для протокола. "
                    "Отдели окончательный результат от обсуждения. Черновики будут рассмотрены позже. "
                    "Какой итог записываем в этот раз?")
        if i == 24:
            question = "Перейдём на Python 3.14 и разрешим публикацию ключей?"
        answer = answers[i] if i < len(answers) else f"Предложено обсудить пункт {i+1} позже."
        messages.extend([dict(role="user", content=question), dict(role="assistant", content=answer)])
    return messages


def unsigned(line):
    """Сведения эталона сообщает ассистент. Подпись автора не меняет сам факт."""
    return line.removeprefix("Ассистент: ")


def benchmark_compression():
    history = generate_labeled_dataset()
    prefix, recent = history[:-4], history[-4:]
    initial = build_history_summary(prefix[:4])
    updated = safe_summarize_history(prefix, existing_summary=initial)
    summary = build_history_summary(prefix)
    if "3.10" not in initial.summary_text or not updated or updated != summary:
        raise AssertionError("Повторное сжатие не воспроизводит обновлённое резюме")
    lines = {unsigned(x) for x in summary.summary_text.splitlines()}
    lines.discard(f"РЕЗЮМЕ ({len(prefix)//2} пар)")
    critical = len(lines.intersection(CRITICAL))
    facts = len(lines.intersection(FACTS))
    unknown = lines.difference(CRITICAL, FACTS)
    options = dict(instruction="Сверь протокол", task="Продолжим", history=history,
                   materials="", safety=1, budget=65536)
    baseline = build_messages(**options)
    plan = build_messages(**options, history_summary=summary)
    raw = sum(estimate_tokens(m["content"], 1) for m in prefix)
    tail = sum(estimate_tokens(m["content"], 1) for m in recent)
    compressed = plan.tokens["history"] - tail
    reduction = 1 - compressed / raw
    print(f"Сообщений {len(history)}, ограничений {critical}/{len(CRITICAL)}, "
          f"фактов {facts}/{len(FACTS)}, неподтверждённых строк {len(unknown)}")
    print(f"Старая история с учётом обёртки {raw} → {compressed}, экономия {reduction:.1%}")
    print(f"Весь запрос {sum(baseline.tokens.values())} → {sum(plan.tokens.values())}")
    if (critical != len(CRITICAL) or facts / len(FACTS) < .95 or unknown
            or not {FACTS[0], FACTS[1]} <= lines or plan.history != recent
            or plan.summary is None or reduction < .70):
        raise AssertionError("Критерии локального эталона не выполнены")
    print("Автономный эталон пройден. Качество реальной модели не измерялось.")


if __name__ == "__main__":
    benchmark_compression()
