"""Сборка локального HTTP-приложения без сетевых вызовов и выбора SQLite."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from secrets import token_urlsafe

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_client import InputError, LLMClient
from llm_client.catalog import NotFound
from llm_client.context.builder import RequiredBudgetExceeded
from llm_client.coordination import CoordinationError, Coordinator
from llm_client.file_policy import ContextChanged, FileBlocked
from llm_client.storage.repositories import RevisionConflict

from .dispatcher import Dispatcher
from .events import EventBuffer
from .routes import catalog, operations, projects, reading
from .schemas import command_error, error_response
from .security import LocalAccess

_ROOT = Path(__file__).resolve().parent
_ASSETS = {
    "app.css": "text/css",
    "app.js": "text/javascript",
    "demo.js": "text/javascript",
    "read.js": "text/javascript",
    "files.js": "text/javascript",
    "projects.js": "text/javascript",
    "projects.css": "text/css",
    "actions.js": "text/javascript",
    "markdown.js": "text/javascript",
    "workflows.js": "text/javascript",
    "controls.js": "text/javascript",
    "monitor.js": "text/javascript",
    "vendor/htmx.min.js": "text/javascript",
    "vendor/htmx.LICENSE": "text/plain",
}


def create_app(client: LLMClient | None = None, *, port: int = 8000, coordinator=None,
               workers: int = 2, waiting: int = 10, queue_timeout: float = 300,
               execution_timeout: float | None = None, start_dispatcher: bool = True) -> FastAPI:
    """Переданный клиент закрывает владелец. Без клиента доступен только макет."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Ожидается порт от 1 до 65535")
    if coordinator is not None:
        if client is not None and coordinator.client is not client:
            raise ValueError("Координатор привязан к другому клиенту")
        client = coordinator.client
    elif isinstance(client, LLMClient):
        if not client._use_database and not client._external_uow:
            raise ValueError("Требуется явная база данных или фабрика единиц работы")
        coordinator = Coordinator(client, workers=workers, waiting=waiting, queue_timeout=queue_timeout,
                                  execution_timeout=execution_timeout)
    events = EventBuffer()
    if coordinator is not None:
        coordinator.publish = events.publish

    @asynccontextmanager
    async def lifespan(application):
        dispatcher = None
        if coordinator is not None and coordinator.available:
            await run_in_threadpool(coordinator.recover)
            if start_dispatcher:
                dispatcher = Dispatcher(coordinator.pending, coordinator.execute, workers=coordinator.workers)
                application.state.dispatcher = dispatcher
                dispatcher.start()
        try:
            yield
        finally:
            if dispatcher is not None:
                try:
                    await run_in_threadpool(dispatcher.close)
                finally:
                    application.state.dispatcher = None
                    await run_in_threadpool(coordinator.shutdown)

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False,
                  lifespan=lifespan)
    app.state.client = client
    app.state.coordinator = coordinator
    app.state.writable = bool(coordinator and coordinator.available)
    vector_supported = False
    if app.state.writable:
        from llm_client.storage.database import SEMANTIC_REVISIONS, schema_revision
        with client.unit_of_work() as work:
            vector_supported = schema_revision(work.requests.db) in SEMANTIC_REVISIONS
    app.state.events = events
    app.state.dispatcher = None
    csrf_token = token_urlsafe(32)
    app.add_middleware(LocalAccess, port=port, csrf_token=csrf_token)
    templates = Jinja2Templates(env=Environment(
        loader=FileSystemLoader(_ROOT / "templates"), autoescape=select_autoescape(),
    ))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error_response(exc.status_code)

    @app.exception_handler(NotFound)
    async def missing(request: Request, exc: NotFound):
        return error_response(404)

    @app.exception_handler(FileBlocked)
    async def forbidden(request: Request, exc: FileBlocked):
        return error_response(403)

    @app.exception_handler(RevisionConflict)
    async def changed(request: Request, exc: RevisionConflict):
        return error_response(409)

    @app.exception_handler(CoordinationError)
    async def coordination_error(request: Request, exc: CoordinationError):
        return command_error(exc.status, exc.code)

    @app.exception_handler(ContextChanged)
    async def context_changed(request: Request, exc: ContextChanged):
        return command_error(409, "plan_changed")

    @app.exception_handler(RequiredBudgetExceeded)
    async def over_budget(request: Request, exc: RequiredBudgetExceeded):
        return JSONResponse({"code": "context_over_budget", "next_action": "reduce_input",
                             "message": f"Обязательный контекст: ≈{exc.required} токенов, доступно {exc.budget}. "
                                        "Сократите задачу, выберите меньше строк или увеличьте окно."},
                            status_code=422)

    @app.exception_handler(ValueError)
    @app.exception_handler(InputError)
    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: Exception):
        return error_response(422)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html", context={
            "csrf_token": csrf_token, "demo": client is None, "writable": app.state.writable,
            "vector_supported": vector_supported,
        })

    @app.get("/static/{path:path}", name="static")
    def static(path: str):
        # Только ресурсы поставки. Не зависим от типа .js в реестре Windows.
        if path not in _ASSETS:
            raise HTTPException(404)
        directory = _ROOT / "static"
        resource = (directory / path).resolve()
        if not resource.is_relative_to(directory) or not resource.is_file():
            raise HTTPException(404)
        return FileResponse(resource, media_type=_ASSETS[path])

    app.include_router(reading.router)
    app.include_router(projects.router)
    app.include_router(catalog.router)
    app.include_router(operations.router)
    return app
