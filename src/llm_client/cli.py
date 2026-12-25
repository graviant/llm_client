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
workflow = typer.Typer(help="Последовательные сценарии", no_args_is_help=True)
app.add_typer(workflow, name="workflow")


@app.command("run", add_help_option=False,
             context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(ctx: typer.Context):
    """Запустить задачу с теми же аргументами, что и src/main.py."""
    try:
        run_task(ctx.args, prog="llmc run")
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from None


def _show_workflow(result):
    typer.echo(f"{result.id} {result.status} calls={result.sent_requests} tokens={result.total_tokens} cost_nano={result.cost_usd_nano}")
    if result.error_code:
        typer.echo(result.error_code)
    for step in result.steps:
        typer.echo(f"  {step.name} {step.status} {step.request_id or '-'}")


@workflow.command("run")
def workflow_run(name: str, project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
                 task_file: Optional[Path] = typer.Option(None, "--task"),
                 files: list[Path] = typer.Option([], "--file"), model: Optional[str] = None,
                 context: str = "default", preset: Optional[str] = None,
                 run_id: Optional[UUID] = None, dry_run: bool = typer.Option(False, "--dry-run"),
                 max_requests: int = 128, max_tokens: Optional[int] = None, max_seconds: int = 3600,
                 max_cost_usd_nano: Optional[int] = None):
    """Выбрать YAML-сценарий по имени и выполнить либо просмотреть."""
    from llm_client.workflow import WorkflowRunner, WorkflowLimits
    from llm_client.workflow_spec import WorkflowSpec
    from llm_client.file_policy import FilePolicy
    try:
        with WorkflowRunner(database) as runner:
            spec = WorkflowSpec.load(runner.base_dir, name)
            task = FilePolicy().require(task_file if task_file is not None else runner.base_dir / "task.md").read_text("utf-8-sig")
            kwargs = dict(files=files, model=model, context=context, preset=preset,
                          limits=WorkflowLimits(max_requests, max_tokens, max_seconds, max_cost_usd_nano))
            if dry_run:
                for plan in runner.preview(spec, project_id, task, **kwargs):
                    typer.echo(f"{plan.name} prompt={plan.prompt} inputs={','.join(plan.pending_inputs) or '-'} "
                               f"known_tokens={plan.estimated_known_tokens} upper_tokens={plan.upper_tokens} "
                               f"upper_cost_nano={plan.upper_cost_usd_nano}")
            else:
                _show_workflow(runner.start(spec, project_id, task, run_id=run_id, **kwargs))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


@workflow.command("status")
def workflow_status(run_id: UUID, database: Path = DEFAULT_DATABASE):
    """Проверить состояние цепочки без отправки."""
    from llm_client.workflow import WorkflowRunner
    try:
        with WorkflowRunner(database) as runner:
            _show_workflow(runner.status(run_id))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@workflow.command("cancel")
def workflow_cancel(run_id: UUID, database: Path = DEFAULT_DATABASE):
    """Остановить последующие шаги (текущий запрос не отзывается)."""
    from llm_client.workflow import WorkflowRunner
    try:
        with WorkflowRunner(database) as runner:
            _show_workflow(runner.cancel(run_id))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@workflow.command("resume")
def workflow_resume(run_id: UUID, database: Path = DEFAULT_DATABASE,
                    recover_stopped: bool = typer.Option(False, "--recover-stopped",
                        help="Подтверждаю, что прежний исполнитель остановлен"),
                    retry_unknown: bool = typer.Option(False, "--retry-unknown",
                        help="Явно разрешаю новую попытку с неизвестным прошлым исходом")):
    """Продолжить с незавершённого шага."""
    from llm_client.workflow import WorkflowRunner
    try:
        with WorkflowRunner(database) as runner:
            _show_workflow(runner.resume(run_id, recover_stopped=recover_stopped, retry_unknown=retry_unknown))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("review")
def independent_review(project_id: UUID = typer.Option(...), candidate: Path = typer.Option(...),
                       task_file: Path = typer.Option(..., "--task"), criteria: list[str] = typer.Option(..., "--criterion"),
                       database: Path = DEFAULT_DATABASE, files: list[Path] = typer.Option([], "--file"),
                       model: Optional[str] = None, context: str = "default", preset: Optional[str] = None,
                       max_corrections: int = 1, max_requests: int = 128, max_tokens: Optional[int] = None,
                       max_seconds: int = 3600, max_cost_usd_nano: Optional[int] = None,
                       show_candidate: bool = typer.Option(False, "--show-candidate")):
    """Независимое модельное ревью с ограниченным исправлением, без исполнения кода."""
    from llm_client.workflow import WorkflowRunner, WorkflowLimits
    from llm_client.review import ReviewRunner
    from llm_client.file_policy import FilePolicy
    try:
        policy = FilePolicy()
        task = policy.require(task_file).read_text("utf-8-sig")
        text = policy.require(candidate).read_text("utf-8-sig")
        with WorkflowRunner(database) as runner:
            result = ReviewRunner(runner).run(project_id, task, criteria, text, files=files,
                model=model, context=context, preset=preset, max_corrections=max_corrections,
                limits=WorkflowLimits(max_requests, max_tokens, max_seconds, max_cost_usd_nano))
        typer.echo(f"model={result.model_status} tools={result.tool_status} verified={result.verified} "
                   f"corrections={result.corrections} calls={result.sent_requests}")
        if result.error_code:
            typer.echo(result.error_code)
        for rid in result.workflow_ids:
            typer.echo(str(rid))
        if show_candidate:
            typer.echo(result.candidate)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("index")
def update_index(project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
                 force: bool = typer.Option(False, "--force")):
    """Обновить локальный AST-индекс зарегистрированного проекта."""
    from llm_client.code_index import CodeIndex
    try:
        with CodeIndex(database) as index:
            result = index.refresh(project_id, force=force)
        typer.echo(f"parsed={result.parsed} unchanged={result.unchanged} removed={result.removed} syntax_errors={result.syntax_errors}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("index-files")
def index_files(project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE):
    """Показать актуальные файлы и символы без исходного текста."""
    from llm_client.code_index import CodeIndex
    try:
        with CodeIndex(database) as index:
            for entry in index.entries(project_id):
                typer.echo(f"{entry.path} {entry.sha256} {entry.status}")
                for symbol in entry.symbols:
                    typer.echo(f"  {symbol.name} {symbol.start_line}-{symbol.end_line}")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("search-index")
def update_search_index(project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
                        session_id: Optional[UUID] = None, all_sessions: bool = False,
                        force: bool = False):
    """Обновить координаты поисковых фрагментов без сохранения текста."""
    from llm_client.search_index import SearchIndex
    try:
        with SearchIndex(database) as index:
            result = index.refresh(project_id, session_id=session_id, all_sessions=all_sessions, force=force)
        typer.echo(f"Добавлено {result.added}, без изменений {result.unchanged}, удалено {result.removed}")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("search")
def search(query: str, project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
           session_id: Optional[UUID] = None, all_sessions: bool = False,
           limit: int = 20, show_text: bool = False):
    """Локальный поиск отдельно от запроса к модели."""
    from llm_client.search_index import SearchIndex
    try:
        with SearchIndex(database) as index:
            result = index.search(project_id, query, session_id=session_id, all_sessions=all_sessions, limit=limit)
        typer.echo("FTS5 + BM25" if result.fts_available else "FTS5 недоступен: имена и связи")
        for hit in result.hits:
            if hit.path is not None:
                source = f"{hit.path}:{hit.start_line}-{hit.end_line}:{hit.start_column}"
            else:
                source = (f"Диалог {hit.session_id}, сообщение {hit.sequence_number} {hit.role} (история), "
                          f"символы {hit.start_char}-{hit.end_char}, {hit.created_at.isoformat()}, "
                          f"модель {hit.model or 'неизвестна'}, завершение {hit.finish_reason or 'неизвестно'}")
            typer.echo(f"{hit.id} | {source} SHA-256={hit.source_sha256} ~{hit.estimated_tokens} токенов")
            typer.echo("; ".join(hit.reasons))
            if hit.heading:
                typer.echo(f"Раздел: {hit.heading}")
            if hit.warning:
                typer.echo(hit.warning)
            if show_text:
                if hit.question:
                    typer.echo(f"Вопрос: {hit.question}")
                typer.echo(hit.text)
    except (ValueError, OSError) as exc:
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
