"""Запуск задачи из PyCharm или командной строки."""
import argparse
from pathlib import Path

from llm_client import InputError, LLMClient, TaskRequest, TaskResult
from llm_client.file_policy import FileBlocked


def main(argv: list[str] | None = None, *, client: LLMClient | None = None):
    ap = argparse.ArgumentParser(description='LLM-CLIENT')
    ap.add_argument('--model', help='Имя профиля из config/models.yaml')
    ap.add_argument('--project', type=Path, help='Заменить набор файлов: все текстовые файлы папки')
    ap.add_argument('--files', type=Path, nargs='+', default=(), help='Заменить набор файлов: указанные файлы')
    ap.add_argument('--add', type=Path, nargs='+', default=(), help='Добавить файлы к текущему набору')
    ap.add_argument('--no-files', action='store_true', help='Не отправлять файлы в этом запросе')
    ap.add_argument('--task', type=Path, dest='task_file')
    ap.add_argument('--new-session', action='store_true', help='Очистить историю и набор файлов')
    ap.add_argument('--dry-run', action='store_true', help='Показать запрос без обращения к API')
    args = ap.parse_args(argv)
    if client is None:
        client = LLMClient(log=print)
    try:
        result = client.run(TaskRequest(**vars(args)))
    except InputError as exc:
        ap.error(str(exc))
    if isinstance(result, TaskResult):
        print(result.answer)
        print('Сохранено:', result.output_path)


if __name__ == '__main__':
    try:
        main()
    except FileBlocked as exc:
        raise SystemExit(str(exc)) from None
