"""Точка входа: llmc <команда>."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from uuid import UUID

import typer

from llm_client import LLMClient, format_report
from llm_client.file_policy import FileBlocked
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


@app.command("web")
def web(port: int = typer.Option(8000, min=1, max=65535, help="Порт на 127.0.0.1."),
        workers: int = typer.Option(2, min=1, max=64, help="Потоки исполнения в одном процессе."),
        waiting: int = typer.Option(10, min=1, max=10000, help="Места ожидания сверх активных операций."),
        queue_timeout: int = typer.Option(300, min=1, help="Лимит ожидания, с."),
        execution_timeout: Optional[int] = typer.Option(None, min=1, help="Лимит исполнения, с."),
        database: Optional[Path] = typer.Option(None, help="Путь к SQLite. По умолчанию data/llm_client.sqlite3."),
        demo: bool = typer.Option(False, "--demo", help="Показать примеры без открытия SQLite.")):
    """Открыть локальный веб-интерфейс. База не создаётся и не обновляется автоматически."""
    from contextlib import nullcontext

    try:
        import uvicorn
        from llm_client.web.app import create_app
    except ImportError:
        typer.echo('Установите веб-зависимости: python -m pip install "llm-client[web]"', err=True)
        raise typer.Exit(code=1) from None

    if demo and database is not None:
        raise typer.BadParameter("Выберите либо --demo, либо --database.", param_hint="--demo")
    if not demo:
        database = DEFAULT_DATABASE if database is None else database
        if not database.is_file():
            raise typer.BadParameter(
                f"База не найдена: {database}. Подготовьте SQLite по инструкции в docs/DATABASE.md, "
                "укажите готовую базу через --database или запустите web --demo.",
                param_hint="--database")
    context = LLMClient(database=database) if database is not None else nullcontext()
    with context as client:
        try:
            application = create_app(client, port=port, workers=workers, waiting=waiting,
                                     queue_timeout=queue_timeout, execution_timeout=execution_timeout)
        except (OSError, ValueError, RuntimeError):
            raise typer.BadParameter("Проверьте доступ к SQLite и версию схемы.",
                                     param_hint="--database") from None
        if demo:
            typer.echo("Деморежим: примеры без SQLite и отправки запросов.")
        elif not application.state.writable:
            typer.echo("Только чтение. Для создания диалогов и отправки нужна отдельная миграция "
                       "до coord_0005 или coord_0006. См. docs/DATABASE.md.", err=True)
        else:
            typer.echo(f"Рабочий режим. SQLite: {database.resolve()}")
        uvicorn.run(application, host="127.0.0.1", port=port, workers=1, ws="none",
                    proxy_headers=False, access_log=False, server_header=False)


@app.command("run", add_help_option=False,
             context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(ctx: typer.Context):
    """Запустить задачу с теми же аргументами, что и src/main.py."""
    try:
        run_task(ctx.args, prog="llmc run")
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from None


def _assignments(entries, option):
    """Дубликаты нельзя терять при преобразовании повторяемых опций в словарь."""
    assignments = {}
    for item in entries:
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip() or "=" in value or (
                key != key.strip() or value != value.strip()):
            raise ValueError(f"{option}: требуется ИМЯ=ПРОФИЛЬ без лишних пробелов.")
        if key in assignments:
            raise ValueError(f"{option}: повтор назначения в одном источнике.")
        assignments[key] = value
    return assignments or None


def _routes(roles, steps, allowed):
    if len(set(allowed)) != len(allowed) or any(not x.strip() or x.strip() != x for x in allowed):
        raise ValueError("--allow-external-profile: укажите непустые имена без повторов.")
    return dict(role_profiles=_assignments(roles, "--role-profile"),
                step_profiles=_assignments(steps, "--step-profile"),
                allow_external_profiles=tuple(allowed))


def _value(number):
    return "неизвестно" if number is None else str(number)


def _show_preview(plans):
    """Только метаданные закреплённого маршрута, без сообщений и ключей."""
    for plan in plans:
        mode = "external" if plan.external else "local"
        typer.echo(f"{plan.name} prompt={plan.prompt} profile={plan.profile} source={plan.source} "
                   f"overridden={plan.overridden} provider={plan.provider} model={plan.model} "
                   f"endpoint={plan.endpoint} mode={mode} blocked={plan.blocked} conditional={plan.conditional}")
        typer.echo(f"  inputs={','.join(plan.pending_inputs) or '-'} (будущие результаты) "
                   f"files={','.join(plan.files) or '-'} data={','.join(plan.data_types) or '-'}")
        typer.echo(f"  tokenizer={plan.tokenizer} safety={plan.tokenizer_safety} window={plan.context_window} "
                   f"usable={plan.usable_context} reserve={plan.max_output} "
                   f"known_tokens={plan.estimated_known_tokens} upper_tokens={plan.upper_tokens} "
                   f"upper_cost_nano={_value(plan.upper_cost_usd_nano)}")


def _metrics(row):
    return (f"calls={row.sent_requests} tokens={_value(row.total_tokens)} "
            f"cost_nano={_value(row.cost_usd_nano)} input={_value(row.prompt_tokens)} "
            f"output={_value(row.completion_tokens)} elapsed_ms={_value(row.elapsed_ms)}")


def _show_details(result):
    if result.error_code:
        typer.echo(result.error_code)
    for step in result.steps:
        typer.echo(f"  {step.name} {step.status} {step.request_id or '-'} prompt={step.prompt} "
                   f"profile={step.profile} provider={step.provider} model={step.model} {_metrics(step)}")
    for attempt in result.attempts:
        typer.echo(f"  attempt={attempt.step}:{attempt.number} id={attempt.request_id} "
                   f"profile={attempt.profile} provider={attempt.provider} model={attempt.model} "
                   f"sent={attempt.sent} status={attempt.status} elapsed_ms={_value(attempt.elapsed_ms)} "
                   f"input={_value(attempt.prompt_tokens)} output={_value(attempt.completion_tokens)} "
                   f"tokens={_value(attempt.total_tokens)} cost_nano={_value(attempt.cost_usd_nano)} "
                   f"finish={attempt.finish_reason or '-'} error={attempt.error_code or '-'}")
    for row in result.models:
        typer.echo(f"  profile={row.profile} provider={row.provider} model={row.model} {_metrics(row)}")
    if result.cost_usd_nano is None:
        typer.echo(f"  known_cost_nano={result.known_cost_usd_nano} (только известная часть)")


def _show_workflow(result, *, require_completed=False):
    typer.echo(f"{result.id} {result.status} {_metrics(result)}")
    _show_details(result)
    if require_completed and result.status != "COMPLETED":
        raise typer.Exit(code=1)


@workflow.command("run")
def workflow_run(name: str, project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
                 task_file: Optional[Path] = typer.Option(None, "--task"),
                 files: list[Path] = typer.Option([], "--file"), model: Optional[str] = None,
                 role_profile: list[str] = typer.Option([], "--role-profile", help="РОЛЬ=ПРОФИЛЬ, можно повторять."),
                 step_profile: list[str] = typer.Option([], "--step-profile", help="ШАГ=ПРОФИЛЬ, важнее роли."),
                 allow_external_profile: list[str] = typer.Option([], "--allow-external-profile",
                     help="Разрешить передачу указанному внешнему профилю для этого запуска."),
                 context: str = "default", preset: Optional[str] = None,
                 run_id: Optional[UUID] = None, dry_run: bool = typer.Option(False, "--dry-run"),
                 max_requests: int = 128, max_tokens: Optional[int] = None, max_seconds: int = 3600,
                 max_cost_usd_nano: Optional[int] = None):
    """Выбрать YAML-сценарий по имени и выполнить либо просмотреть."""
    from llm_client.workflow import WorkflowRunner, WorkflowLimits, _read_cli_input
    from llm_client.workflow_spec import WorkflowSpec
    try:
        with WorkflowRunner(database) as runner:
            spec = WorkflowSpec.load(runner.base_dir, name)
            task, source = _read_cli_input(task_file if task_file is not None else runner.base_dir / "task.md")
            kwargs = dict(files=files, model=model, context=context, preset=preset, _cli_inputs=(source,),
                          **_routes(role_profile, step_profile, allow_external_profile),
                          limits=WorkflowLimits(max_requests, max_tokens, max_seconds, max_cost_usd_nano))
            if dry_run:
                _show_preview(runner.preview(spec, project_id, task, **kwargs))
            else:
                result = runner.start(spec, project_id, task, run_id=run_id, on_preview=_show_preview, **kwargs)
                _show_workflow(result, require_completed=True)
    except (OSError, UnicodeError, FileBlocked):
        raise typer.BadParameter("Сценарий или материалы недоступны. Проверьте права и кодировку.") from None
    except ValueError as exc:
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
                    attempt_id: Optional[UUID] = typer.Option(None, "--attempt-id",
                        help="UUID неопределённой попытки для повтора с риском повторной оплаты"),
                    recover_stopped: bool = typer.Option(False, "--recover-stopped",
                        help="Подтверждаю, что прежний исполнитель остановлен"),
                    retry_unknown: bool = typer.Option(False, "--retry-unknown",
                        help="Явно разрешаю новую попытку с неизвестным прошлым исходом")):
    """Продолжить с незавершённого шага."""
    from llm_client.workflow import WorkflowRunner
    try:
        with WorkflowRunner(database) as runner:
            result = runner.resume(run_id, recover_stopped=recover_stopped, retry_unknown=retry_unknown,
                                   **({"attempt_id": attempt_id} if attempt_id is not None else {}))
            _show_workflow(result, require_completed=True)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("review")
def independent_review(project_id: UUID = typer.Option(...), candidate: Path = typer.Option(...),
                       task_file: Path = typer.Option(..., "--task"), criteria: list[str] = typer.Option(..., "--criterion"),
                       database: Path = DEFAULT_DATABASE, files: list[Path] = typer.Option([], "--file"),
                       model: Optional[str] = None, context: str = "default", preset: Optional[str] = None,
                       role_profile: list[str] = typer.Option([], "--role-profile", help="РОЛЬ=ПРОФИЛЬ, можно повторять."),
                       step_profile: list[str] = typer.Option([], "--step-profile", help="check=ПРОФИЛЬ или fix=ПРОФИЛЬ."),
                       allow_external_profile: list[str] = typer.Option([], "--allow-external-profile",
                           help="Разрешить передачу указанному внешнему профилю для этого запуска."),
                       dry_run: bool = typer.Option(False, "--dry-run", help="Показать условный маршрут без отправки."),
                       max_corrections: int = 1, max_requests: int = 128, max_tokens: Optional[int] = None,
                       max_seconds: int = 3600, max_cost_usd_nano: Optional[int] = None,
                       show_candidate: bool = typer.Option(False, "--show-candidate")):
    """Ревью без исполнения кода. Выход: 0 одобрение/просмотр, 1 сбой, 2 ввод, 3 отклонение."""
    from llm_client.workflow import WorkflowRunner, WorkflowLimits, _read_cli_input, _check_cli_inputs
    from llm_client.review import ReviewRunner
    from llm_client.file_policy import FilePolicy
    try:
        task, task_source = _read_cli_input(task_file)
        text, candidate_source = _read_cli_input(candidate)
        sources = (task_source, candidate_source)
        with WorkflowRunner(database) as runner:
            review = ReviewRunner(runner)
            kwargs = dict(files=files, model=model, context=context, preset=preset, _cli_inputs=sources,
                          max_corrections=max_corrections,
                          **_routes(role_profile, step_profile, allow_external_profile),
                          limits=WorkflowLimits(max_requests, max_tokens, max_seconds, max_cost_usd_nano))
            if dry_run:
                _show_preview(review.preview(project_id, task, criteria, text, **kwargs))
                return
            result = review.run(project_id, task, criteria, text, on_preview=_show_preview, **kwargs)
        # Не публикуем вердикт или текст как актуальный после отзыва или правки.
        try:
            _check_cli_inputs(sources, FilePolicy())
        except (ValueError, OSError):
            typer.echo("inputs_changed: задача или кандидат недоступны либо изменились.", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(f"model={result.model_status} tools={result.tool_status} verified={result.verified} "
                   f"corrections={result.corrections} {_metrics(result)}")
        _show_details(result)
        for rid in result.workflow_ids:
            typer.echo(str(rid))
        if show_candidate:
            typer.echo(result.candidate)
        # При сбое исправления прежний вердикт остаётся REJECTED, но
        # сама процедура не завершилась штатно. Это не код отклонения.
        if result.model_status == "REJECTED" and result.error_code in {"correction_limit", "unchanged_candidate"}:
            raise typer.Exit(code=3)
        if result.model_status != "APPROVED" or result.error_code is not None:
            raise typer.Exit(code=1)
    except (OSError, UnicodeError, FileBlocked):
        raise typer.BadParameter("Материалы проверки недоступны. Проверьте права и кодировку.") from None
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("decomposition-plan")
def decomposition_plan(requirements: Path = typer.Option(..., help="Независимый список требований JSON"),
                       plan: Path = typer.Option(..., help="Предложенные подзадачи JSON")):
    """Проверить декомпозицию и показать порядок; без выполнения и без модели."""
    from llm_client.decomposition import DecompositionPlan, PlanError
    try:
        checked = DecompositionPlan.load(requirements, plan)
    except PlanError as exc:
        raise typer.BadParameter(str(exc)) from None
    # В CLI показываем позиции, а не произвольный текст предложенного плана.
    positions = {s.id: i for i, s in enumerate(checked.subtasks, 1)}
    requirements_pos = {r.id: i for i, r in enumerate(checked.requirements, 1)}
    typer.echo(f"План проверен: требований {len(checked.requirements)}, подзадач {len(checked.subtasks)}.")
    typer.echo("Порядок подзадач (номера в JSON): " + ", ".join(str(positions[i]) for i in checked.order))
    for task in checked.ordered_subtasks():
        refs = ", ".join(str(requirements_pos[r]) for r in task.requirements)
        typer.echo(f"Подзадача {positions[task.id]}: требования {refs}")
    typer.echo("Выполнение не запускалось.")


@app.command("decomposition-materials")
def decomposition_materials(requirements: Path = typer.Option(...), plan: Path = typer.Option(...),
                            materials: Path = typer.Option(..., help="Независимые обязательные и необязательные якоря JSON"),
                            project_id: UUID = typer.Option(...), session_id: UUID = typer.Option(...),
                            database: Path = DEFAULT_DATABASE, base_dir: Optional[Path] = None,
                            model: Optional[str] = None, context: str = "default",
                            preset: Optional[str] = None, prompt: Optional[str] = None,
                            search_limit: int = 20):
    """Проверить материалы и бюджет каждого шага без исполнения и модели."""
    from llm_client.decomposition import PlanError
    from llm_client.decomposition_materials import MaterialPlanner
    try:
        planner = MaterialPlanner(database, **({"base_dir": base_dir} if base_dir is not None else {}))
        result = planner.prepare_files(requirements, plan, materials, project_id=project_id,
                                       session_id=session_id, model=model, context=context,
                                       preset=preset, prompt=prompt, search_limit=search_limit)
    except PlanError as exc:
        raise typer.BadParameter(str(exc)) from None
    # Порядок проверки топологический, но номера относятся к тому же
    # исходному JSON, что и в команде decomposition-plan.
    typer.echo("Порядок подзадач (номера в JSON): " + ", ".join(str(step.plan_position) for step in result.steps))
    for step in result.steps:
        title = f"Подзадача {step.plan_position}: "
        if step.status == "missing":
            typer.echo(title + "не найдены обязательные материалы.")
        elif step.status == "budget":
            typer.echo(title + f"обязательная часть ≈{step.required_tokens:,} > бюджета {step.prompt_budget:,}; "
                       f"дефицит ≈{step.deficit:,} токенов.")
        else:
            typer.echo(title + f"материалы готовы; ≈{step.estimated_tokens:,} / {step.prompt_budget:,} токенов "
                       f"(обязательные ≈{step.required_tokens:,}).")
            for item in step.required_files:
                typer.echo(f"  обязательный файл: {item.path}")
            scope = {item.path: item.reason for item in step.optional_scope}
            typer.echo(f"  необязательная область поиска: {len(scope)} файлов")
            for decision in step.search.decisions:
                relation = {"related": "связь индекса", "explicit": "явный необязательный файл"}.get(scope.get(decision.path), "")
                label = f"{decision.path} ({relation}) | " if relation else (
                    f"{decision.path} | " if decision.path is not None else "")
                typer.echo(f"  {label}{decision.chunk_id}: {decision.explanation}")
        for issue in step.issues:
            group = "обязательный" if issue.required else "необязательный"
            reason = "неоднозначный символ" if issue.reason == "ambiguous" else "нет разрешённого актуального источника"
            typer.echo(f"  {group} якорь {issue.position}: {reason}")
    typer.echo("Все материалы готовы к предпросмотру." if result.ready else "Материалы не готовы для всех шагов.")
    typer.echo("Выполнение не запускалось.")
    if not result.ready:
        raise typer.Exit(1)


@app.command("decomposition-run")
def decomposition_run(requirements: Path = typer.Option(...), plan: Path = typer.Option(...),
                      materials: Path = typer.Option(...), assembly: Path = typer.Option(...),
                      project_id: UUID = typer.Option(...), session_id: UUID = typer.Option(...),
                      database: Path = DEFAULT_DATABASE, base_dir: Optional[Path] = None,
                      model: Optional[str] = None, context: str = "default",
                      preset: Optional[str] = None, prompt: Optional[str] = None,
                      search_limit: int = 20, max_requests: int = 128,
                      max_tokens: Optional[int] = None, max_seconds: int = 3600,
                      max_cost_usd_nano: Optional[int] = None,
                      execute: bool = typer.Option(False, "--execute", help="Явно разрешить запросы выбранной модели"),
                      show_result: bool = typer.Option(False, "--show-result", help="Показать полный собранный JSON")):
    """Собрать предложения подзадач без записи в проект и исполнения кода."""
    import json
    from dataclasses import asdict
    from llm_client.decomposition import PlanError
    from llm_client.decomposition_runner import DecompositionRunner
    from llm_client.workflow import WorkflowLimits
    if not execute:
        raise typer.BadParameter("Для запуска требуется явный --execute; для предпросмотра используется decomposition-materials.")
    try:
        runner = DecompositionRunner(database, **({"base_dir": base_dir} if base_dir is not None else {}))
        result = runner.run_files(requirements, plan, materials, assembly, project_id=project_id,
                                  session_id=session_id, model=model, context=context, preset=preset,
                                  prompt=prompt, search_limit=search_limit,
                                  limits=WorkflowLimits(max_requests, max_tokens, max_seconds, max_cost_usd_nano))
    except PlanError as exc:
        raise typer.BadParameter(str(exc)) from None
    except (ValueError, OSError):
        raise typer.BadParameter("Не удалось подготовить безопасную сборку; проверьте параметры.") from None
    typer.echo("Порядок подзадач (номера в JSON): " + ", ".join(str(s.plan_position) for s in result.steps))
    for step in result.steps:
        label = f"Подзадача {step.plan_position}: {step.status}"
        if step.error_code:
            label += f" ({step.error_code})"
        if step.deficit:
            label += f"; дефицит ≈{step.deficit:,} токенов"
        typer.echo(label)
    typer.echo(f"Сборка: {result.status}; вызовов провайдера {result.provider_calls}; "
               f"токенов {result.total_tokens if result.total_tokens is not None else 'нет данных'}; "
               f"стоимость (нано-USD) {result.cost_usd_nano if result.cost_usd_nano is not None else 'нет данных'}.")
    if result.error_code:
        typer.echo(result.error_code)
    if result.assembled:
        typer.echo(f"Формальные якоря требований: {len(result.coverage)}/{result.requirement_count}; "
                   f"сверено интерфейсов {result.interfaces_checked}.")
        if show_result:
            typer.echo(json.dumps({"files": [asdict(f) for f in result.files],
                                   "coverage": [asdict(e) for e in result.coverage]}, ensure_ascii=False))
    typer.echo("Код не исполнялся; тесты предложения не запускались.")
    if not result.assembled:
        raise typer.Exit(1)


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
                        force: bool = False, embedding_profile: Optional[str] = None):
    """Обновить координаты поисковых фрагментов без сохранения текста."""
    from llm_client.search_index import SearchIndex
    try:
        with SearchIndex(database) as index:
            if embedding_profile is not None:
                from llm_client.embeddings import create_embedding_provider, load_embedding_profile
                from llm_client.semantic import SQLiteVectorStore
                from llm_client.settings.profiles import config_dir
                with index.factory() as db:
                    SQLiteVectorStore.require_schema(db)
                profile = load_embedding_profile(embedding_profile, config_dir(index.base_dir) / "models.yaml")
                provider = create_embedding_provider(profile)
            active = index._active(project_id, session_id, all_sessions)
            result = index.refresh(project_id, session_id=active, all_sessions=all_sessions,
                                   force=force, use_active=False)
            if embedding_profile is not None:
                update = index.refresh_embeddings(project_id, provider, session_id=active,
                                                  all_sessions=all_sessions, use_active=False)
                typer.echo(f"Вычислено {update.added}, повторно использовано {update.reused}, "
                           f"без изменений {update.unchanged}")
        typer.echo(f"Добавлено {result.added}, без изменений {result.unchanged}, удалено {result.removed}")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


@app.command("search")
def search(query: str, project_id: UUID = typer.Option(...), database: Path = DEFAULT_DATABASE,
           session_id: Optional[UUID] = None, all_sessions: bool = False,
           limit: int = 20, show_text: bool = False, embedding_profile: Optional[str] = None,
           search_mode: str = "hybrid", search_rerank: bool = False):
    """Поиск без генерации. Только --embedding-profile вызывает векторизацию запроса."""
    from llm_client.search_index import SearchIndex
    try:
        with SearchIndex(database) as index:
            options = {}
            if limit <= 0:
                raise ValueError("Лимит поиска должен быть положительным.")
            if embedding_profile is not None:
                session_id = index._active(project_id, session_id, all_sessions)
                options["use_active"] = False
                options["semantic"] = index.prepare_semantic(project_id, query, embedding_profile,
                    session_id=session_id, mode=search_mode, rerank=search_rerank)
            elif search_mode != "hybrid" or search_rerank:
                raise ValueError("Для выбора режима укажите --embedding-profile.")
            result = index.search(project_id, query, session_id=session_id, all_sessions=all_sessions,
                                  limit=limit, **options)
        if embedding_profile is not None:
            typer.echo(search_mode + (" + rerank" if search_rerank else ""))
        if search_mode != "semantic":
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
