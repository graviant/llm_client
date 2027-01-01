"""Сборка локального HTTP-приложения без сетевых вызовов и выбора SQLite."""
from __future__ import annotations

from pathlib import Path
from secrets import token_urlsafe

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_client import InputError, LLMClient
from llm_client.catalog import NotFound
from llm_client.file_policy import FileBlocked
from llm_client.storage.repositories import RevisionConflict

from .routes.reading import router
from .schemas import error_response
from .security import LocalAccess

_ROOT = Path(__file__).resolve().parent
_ASSETS = {
    "app.css": "text/css",
    "app.js": "text/javascript",
    "demo.js": "text/javascript",
    "read.js": "text/javascript",
    "vendor/htmx.min.js": "text/javascript",
    "vendor/htmx.LICENSE": "text/plain",
}


def create_app(client: LLMClient | None = None, *, port: int = 8000) -> FastAPI:
    """Переданный клиент закрывает владелец. Без клиента доступен только макет."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Ожидается порт от 1 до 65535")
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False)
    app.state.client = client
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

    @app.exception_handler(InputError)
    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: Exception):
        return error_response(422)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html",
                                          context={"csrf_token": csrf_token, "demo": client is None})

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

    app.include_router(router)
    return app
