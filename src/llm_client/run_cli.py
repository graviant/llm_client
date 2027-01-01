"""Единый разбор аргументов задачи для src/main.py и llmc run."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from uuid import UUID

from llm_client import InputError, LLMClient, RequestState, RequestStatus, TaskRequest, TaskResult
from llm_client.context.summary import DEFAULT_LEVEL, LEVELS
from llm_client.pricing import format_cost, calculate_cost_details, format_cost_reason


def main(argv: list[str] | None = None, *, client: LLMClient | None = None, prog=None):
    ap = argparse.ArgumentParser(description='LLM-CLIENT', prog=prog, allow_abbrev=False)
    ap.add_argument('--database', type=Path, help='Файл SQLite с миграциями Alembic')
    ap.add_argument('--project-id', type=UUID, help='UUID зарегистрированного проекта')
    ap.add_argument('--session-id', type=UUID, help='UUID диалога SQLite')
    ap.add_argument('--request-id', type=UUID, help='UUID операции для защиты от повторной отправки')
    ap.add_argument('--model', help='Имя профиля из config/models.yaml')
    ap.add_argument('--context', default='default', help='Режим контекста: default (из профиля), 16k, 32k')
    ap.add_argument('--prompt', help='Имя системной инструкции из prompts (обычно analyst)')
    ap.add_argument('--preset', help='Пресет генерации из config/models.yaml на один запрос')
    ap.add_argument('--project', type=Path, help='Заменить набор файлов: все текстовые файлы папки')
    ap.add_argument('--files', type=Path, nargs='+', default=(), help='Заменить набор файлов: указанные файлы')
    ap.add_argument('--add', type=Path, nargs='+', default=(), help='Добавить файлы к текущему набору')
    ap.add_argument('--no-files', action='store_true', help='Не читать и не отправлять файлы в этом запросе')
    ap.add_argument('--history-summary', nargs='?', const=DEFAULT_LEVEL, choices=LEVELS,
                    help='Сжать старую историю, оставив две последние пары: strong (сильно), '
                         'medium (по умолчанию) или light (почти без сокращения)')
    ap.add_argument('--search', action='store_true', help='Явно дополнить контекст локальным поиском SQLite')
    ap.add_argument('--embedding-profile', help='Явно векторизовать запрос по профилю, только с --search')
    ap.add_argument('--search-mode', choices=('semantic', 'hybrid'), default='hybrid')
    ap.add_argument('--search-rerank', action='store_true', help='Дополнительно ранжировать результаты')
    ap.add_argument('--search-all-sessions', action='store_true', help='Искать также в других диалогах проекта')
    ap.add_argument('--search-limit', type=int, default=20, help='Число автоматических кандидатов (1–1000)')
    ap.add_argument('--search-pin', type=UUID, action='append', default=[], help='Закрепить UUID фрагмента; можно повторять')
    ap.add_argument('--search-exclude', type=UUID, action='append', default=[], help='Исключить UUID фрагмента; можно повторять')
    ap.add_argument('--task', type=Path, dest='task_file')
    ap.add_argument('--new-session', action='store_true', help='Начать новый диалог с пустым набором')
    ap.add_argument('--dry-run', action='store_true', help='Показать запрос без обращения к API')
    args = ap.parse_args(argv)
    database = vars(args).pop("database")
    args.history_summary_level = args.history_summary
    args.history_summary = args.history_summary is not None
    if client is not None and database is not None:
        ap.error("При переданном клиенте путь к БД задаётся в LLMClient")
    try:
        context = nullcontext(client) if client is not None else LLMClient(log=print, database=database)
        with context as runner:
            result = runner.run(TaskRequest(**vars(args)))
    except InputError as exc:
        ap.error(str(exc))
    if isinstance(result, TaskResult):
        print(result.answer)
        print(f"[usage] {result.usage_comparison.summary()}")
        reason = calculate_cost_details(result.usage, result.plan.tariff).reason
        print(f"[cost] {format_cost(result.cost_usd_nano)}" + (f" ({format_cost_reason(reason)})" if reason else ""))
        if result.output_path is not None:
            print('Сохранено:', result.output_path)
    elif isinstance(result, RequestState):
        print(f"[request] {result.id} | {result.status.value} | диалог {result.session_id}")
        if result.status == RequestStatus.COMPLETED:
            print(f"[usage] {result.usage_comparison.summary()}")
            reason = (result.stats.usage_details or {}).get("cost_reason")
            print(f"[cost] {format_cost(result.cost_usd_nano)}" + (f" ({format_cost_reason(reason)})" if reason else ""))
    return result
