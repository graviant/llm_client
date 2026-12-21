import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from llm_client.context.history import Session, file_sha256
from llm_client.providers.registry import create_provider
from llm_client.settings.profiles import ROOT as BASE_DIR, load_profile
from context_manager import estimate_tokens, trim_history
from project_loader import scan_project, build_chunks, render_materials


def display(path: Path) -> str:
    """Путь относительно корня проекта, если файл внутри него."""
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser(description='LLM-CLIENT')
    ap.add_argument('--model', help='Имя профиля из config/models.yaml')
    ap.add_argument('--project', type=Path, help='Заменить набор файлов: все текстовые файлы папки')
    ap.add_argument('--files', type=Path, nargs='+', help='Заменить набор файлов: указанные файлы')
    ap.add_argument('--add', type=Path, nargs='+', help='Добавить файлы к текущему набору')
    ap.add_argument('--no-files', action='store_true', help='Не отправлять файлы в этом запросе')
    ap.add_argument('--task', type=Path, default=BASE_DIR / 'task.md')
    ap.add_argument('--new-session', action='store_true', help='Очистить историю и набор файлов')
    ap.add_argument('--dry-run', action='store_true', help='Показать запрос без обращения к API')
    args = ap.parse_args()
    if args.no_files and (args.project or args.files or args.add):
        ap.error('--no-files нельзя совмещать с --project, --files и --add')

    profile = load_profile(args.model)
    print(f'[profile] {profile.name}, model={profile.model}')

    def read_required(path: Path) -> str:
        path = path.resolve()
        if not path.is_file():
            ap.error(f'Файл не найден: {path}')
        text = path.read_text('utf-8-sig').strip()
        if not text:
            ap.error(f'Файл пуст или содержит только пробелы: {path}. Введите текст и сохраните файл.')
        print(f'[input] {display(path)}: {len(text)} символов')
        return text

    system_prompt = read_required(BASE_DIR / 'prompts' / 'analyst.md')
    task = read_required(args.task)

    # ── сессия и набор файлов ──────────────────────────────────────────
    session_path = BASE_DIR / 'sessions' / 'session.json'
    session = Session.new(session_path) if args.new_session else Session.load(session_path)

    if args.project is not None or args.files:
        if args.project is not None and not args.project.is_dir():
            ap.error(f'Папка не найдена: {args.project}')
        file_set = (scan_project(args.project) if args.project else []) + (args.files or [])
        source = 'новый набор'
    else:
        file_set = list(session.files)
        source = 'набор из сессии' if file_set else 'набор пуст'
    file_set += args.add or []
    file_set = list(dict.fromkeys(p.resolve() for p in file_set))

    for path in file_set:
        if path.name.lower().startswith('.env'):
            raise ValueError('Файлы .env нельзя отправлять модели')
        if not path.is_file():
            ap.error(f'Файл из набора не найден: {path}. Задайте набор заново через --project или --files.')

    hashes = {str(p): file_sha256(p) for p in file_set}
    print(f'[files] {source}: {len(file_set)}' + (', в этом запросе не отправляются' if args.no_files else ''))
    for path in file_set:
        status = session.file_status(path, hashes[str(path)])
        print(f'[file] {display(path)}' + (f'  ({status})' if status else ''))
    send = [] if args.no_files else file_set

    # ── сборка запроса: system (+ файлы) → история → задача ────────────
    materials = render_materials(build_chunks(send)) if send else ''
    system_content = system_prompt
    if materials:
        system_content += f'\n\nМАТЕРИАЛЫ ПРОЕКТА (актуальные версии файлов):\n{materials}'
    system = {'role': 'system', 'content': system_content}
    question = {'role': 'user', 'content': task}

    safety = profile.tokenizer_safety
    t_system = estimate_tokens(system_content, safety)
    t_task = estimate_tokens(task, safety)
    if t_system + t_task > profile.prompt_budget:
        raise ValueError(f'Промпт, файлы и задача ≈{t_system + t_task:,} токенов > бюджета '
                         f'{profile.prompt_budget:,}. Уменьшите набор файлов.')
    history = session.transport_history()
    # Файлы важнее истории: при нехватке бюджета обрезаются старые сообщения.
    transport = trim_history([system] + history + [question], profile.prompt_budget - t_system, safety)
    if not transport or transport[0] is not system or transport[-1] is not question:
        raise RuntimeError('Ошибка сборки запроса')
    kept = len(transport) - 2
    t_history = sum(estimate_tokens(m['content'], safety) for m in transport[1:-1])
    total = t_system + t_history + t_task
    print(f'[history] сообщений в запросе: {kept} из {len(history)}')
    print(f'[budget] промпт+файлы ≈{t_system:,}, история ≈{t_history:,}, задача ≈{t_task:,}; '
          f'итого ≈{total:,} / {profile.prompt_budget:,} токенов')
    if args.dry_run:
        print('[dry-run] Запрос в API не отправлялся. Сессия не изменена.')
        return

    # ── запрос ─────────────────────────────────────────────────────────
    provider = create_provider(profile)
    res = provider.chat(transport)
    answer, reason = res.content, res.finish_reason
    if not answer.strip():
        raise RuntimeError(f'Пустой ответ модели: {reason}. Сессия не изменена. '
                           f'Если reason=length, увеличьте max_output в профиле.')
    if reason == 'length':
        print('[warn] Ответ оборван по max_output. Увеличьте max_output в профиле.')

    # ── сохранение: только после успешного ответа ──────────────────────
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
    session.files = file_set
    for path in send:
        session.hashes[str(path)] = hashes[str(path)]
    session.add_turn(task, [display(p) for p in send], answer,
                     profile=profile.name, model=profile.model,
                     finish_reason=reason, usage=asdict(res.usage))
    backup = session.save(stamp)
    if backup:
        print('[backup]', backup)

    out = BASE_DIR / 'outputs' / f'answer_{stamp}.md'
    out.parent.mkdir(exist_ok=True)
    out.write_text(f'# Ответ {profile.name}\n\nmodel: {profile.model}\n'
                   f'finish_reason: {reason}\n'
                   f'usage: {res.usage}\n'
                   f'время: {res.elapsed:.1f} c\n'
                   f'файлы: {len(send)}\n\n---\n\n{answer}', encoding='utf-8')
    print(answer)
    print('Сохранено:', out)


if __name__ == '__main__':
    main()
