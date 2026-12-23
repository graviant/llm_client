"""Точка входа: llmc <команда>."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from uuid import UUID

import typer

from llm_client import LLMClient, format_report
from llm_client.run_cli import main as run_task
from llm_client.storage.database import DEFAULT_DATABASE

from llm_client.providers.registry import create_provider
from llm_client.settings.profiles import list_profiles, load_profile

app = typer.Typer(help="LLM-CLIENT", no_args_is_help=True)
projects = typer.Typer(help="Проекты SQLite", no_args_is_help=True)
sessions = typer.Typer(help="Диалоги SQLite", no_args_is_help=True)
app.add_typer(projects, name="projects")
app.add_typer(sessions, name="sessions")


@app.command("run", add_help_option=False,
             context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(ctx: typer.Context):
    """Запустить задачу с теми же аргументами, что и src/main.py."""
    try:
        run_task(ctx.args, prog="llmc run")
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("stats")
def stats(
    database: Path = typer.Option(DEFAULT_DATABASE, help="Существующая база SQLite"),
    project_id: Optional[UUID] = typer.Option(None, help="UUID проекта"),
    session_id: Optional[UUID] = typer.Option(None, help="UUID диалога"),
    provider: Optional[str] = typer.Option(None, help="Поставщик из сохранённого тарифа"),
    model: Optional[str] = typer.Option(None, help="Точный ID модели на сервере"),
    profile: Optional[str] = typer.Option(None, help="Имя профиля на момент запроса"),
    group_by: Optional[str] = typer.Option(None, help="project, session, provider, model или profile"),
):
    """Показать статистику всей БД или выбранных запросов без обращения к модели."""
    try:
        with LLMClient(database=database) as client:
            report = client.stats(project_id=project_id, session_id=session_id, provider=provider,
                                  model=model, profile=profile, group_by=group_by)
        typer.echo(format_report(report))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@projects.command("add")
def add_project(root: Path, name: Optional[str] = None, database: Path = DEFAULT_DATABASE):
    """Зарегистрировать корень или показать существующий UUID."""
    try:
        with LLMClient(database=database) as client:
            project = client.register_project(root, name)
            typer.echo(f"{project.id}  {project.name}  {project.root_path}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@projects.command("list")
def list_projects(database: Path = DEFAULT_DATABASE):
    """Показать зарегистрированные проекты."""
    try:
        with LLMClient(database=database) as client:
            for project in client.list_projects():
                typer.echo(f"{project.id}  {project.name}  {project.root_path}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@projects.command("snapshots")
def snapshots(project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
              enabled: Optional[bool] = typer.Option(None, "--enable/--disable")):
    """Показать режим или изменить хранение исходных байтов для будущих запросов."""
    try:
        with LLMClient(database=database) as client:
            if enabled is None:
                project = next((p for p in client.list_projects() if p.id == project_id), None)
                if project is None:
                    raise ValueError("Проект не найден")
            else:
                project = client.set_snapshots(project_id, enabled)
            mode = "включены" if project.snapshot_enabled else "выключены"
            typer.echo(f"{project.id}  Снимки {mode}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("export")
def export_answer(request_id: UUID = typer.Option(...), project_id: Optional[UUID] = None,
                  database: Path = DEFAULT_DATABASE,
                  overwrite: bool = typer.Option(False, help="Заменить отличающийся Markdown")):
    """Экспортировать завершённый ответ из SQLite без вызова модели."""
    try:
        with LLMClient(database=database) as client:
            typer.echo(client.export_answer(request_id, project_id=project_id, overwrite=overwrite))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


@sessions.command("create")
def create_session(project_id: UUID = typer.Option(...), title: str = "Новый диалог",
                   database: Path = DEFAULT_DATABASE):
    """Создать пустой диалог без обращения к модели."""
    try:
        with LLMClient(database=database) as client:
            session = client.create_session(project_id, title)
            typer.echo(f"{session.id}  {session.title}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@sessions.command("list")
def list_sessions(project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE):
    """Показать диалоги проекта без текста сообщений."""
    try:
        with LLMClient(database=database) as client:
            for session in client.list_sessions(project_id):
                typer.echo(f"{session.id}  {session.updated_at.isoformat()}  {session.title}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@sessions.command("import")
def import_session(source: Path, project_id: UUID = typer.Option(...),
                   timezone: Optional[str] = typer.Option(None, help="UTC или смещение ±HH:MM для местных дат"),
                   title: Optional[str] = None, database: Path = DEFAULT_DATABASE,
                   as_new: bool = typer.Option(False, help="Создать отдельный диалог для изменённой копии"),
                   dry_run: bool = typer.Option(False, help="Только проверить импорт")):
    """Импортировать одну JSON-сессию формата 2 в проект SQLite."""
    try:
        with LLMClient(database=database) as client:
            result = client.import_session(source, project_id=project_id, timezone=timezone,
                                           title=title, as_new=as_new, dry_run=dry_run)
            if result.session and not result.created:
                typer.echo(f"Уже импортировано  {result.session.id}")
                return
            typer.echo(f"Создан диалог  {result.session.id}" if result.session else "Предпросмотр без записи")
            typer.echo(f"Сообщений {result.messages}, файлов {result.files}, пропущено {result.skipped}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@sessions.command("use")
def use_session(project_id: UUID = typer.Option(...), session_id: UUID = typer.Option(...),
                database: Path = DEFAULT_DATABASE):
    """Сохранить выбор для последующих запусков с --database."""
    try:
        with LLMClient(database=database) as client:
            selected = client.select_session(project_id, session_id)
            typer.echo(f"Проект {selected.project_id}  Диалог {selected.session_id}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command()
def prompts():
    """Доступные системные инструкции (* — обычная)."""
    try:
        with LLMClient() as client:
            names = client.list_prompts()
        for name in names:
            typer.echo(f"{'*' if name == 'analyst' else ' '} {name}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command()
def profiles():
    """Список профилей из config/models.yaml (* — по умолчанию)."""
    default, names = list_profiles()
    for n in names:
        typer.echo(f"{'*' if n == default else ' '} {n}")


@app.command()
def ping(model: Optional[str] = typer.Option(None, "--model", "-m", help="Имя профиля"),
         stream: bool = typer.Option(True, help="Потоковый вывод")):
    """Короткий запрос: проверка ключа, адреса и параметров профиля."""
    profile = load_profile(model)
    typer.echo(f"[profile] {profile.name}: {profile.model} @ {profile.base_url}")
    typer.echo(f"[sampling] {sorted(profile.sampling)}  [extra] {sorted(profile.extra)}")
    provider = create_provider(profile)
    stream = stream and profile.capabilities.stream
    on_token = (lambda t: typer.echo(t, nl=False)) if stream else None
    res = provider.chat([{"role": "user", "content": "Ответь одним словом: работает?"}],
                        on_token=on_token, max_tokens=min(300, profile.max_output))
    if not stream:
        typer.echo(res.content)
    typer.echo(f"\n[finish] {res.finish_reason}  [usage] {res.usage}  [время] {res.elapsed:.1f} c")


if __name__ == "__main__":
    app()
