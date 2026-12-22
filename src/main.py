"""Запуск задачи из PyCharm или командной строки."""
from llm_client.run_cli import main


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
