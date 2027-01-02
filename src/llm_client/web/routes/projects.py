"""Регистрация только через локальный выбор, без передачи пути браузеру."""
from __future__ import annotations

from os.path import samestat
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import sys
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, Field, StrictBool, field_validator

from llm_client import project_management as management
from llm_client.file_policy import FilePolicy

from ..schemas import NoParams, ProjectView
from .reading import Client

router = APIRouter(prefix="/api/v1/projects")
_TTL = 15 * 60
_COOKIE = "llmc_folder_session"
_PATH = "/api/v1/projects"
_tickets_lock = Lock()
_dialog = Lock()


class ProjectDetails(ProjectView):
    folder: str
    file_count: int
    session_count: int
    indexed_at: AwareDatetime | None


class Registered(ProjectDetails):
    created: bool


class Rename(NoParams):
    name: str = Field(min_length=1, max_length=120)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return management.project_name(value)


class Registration(Rename):
    ticket: str = Field(pattern=r"^[a-zA-Z0-9_-]{43}$")


class IndexOptions(NoParams):
    search: StrictBool = True


class IndexResult(NoParams):
    file_count: int
    indexed_at: AwareDatetime | None
    search_ready: bool


def pick_folder() -> Path | None:
    # Tk создаётся и завершается в главном потоке отдельного интерпретатора.
    script = """
import sys
from tkinter import Tk, filedialog
root = Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(parent=root, mustexist=True, title="Выберите папку проекта")
    if folder:
        sys.stdout.buffer.write(folder.encode("utf-8"))
finally:
    root.destroy()
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=_TTL)
    return Path(result.stdout.decode("utf-8")) if result.stdout else None


def _error(status: int, code: str, message: str):
    return JSONResponse({"code": code, "message": message, "next_action": "pick_folder"},
                        status_code=status)


def _tickets(request: Request):
    # Только внутри блокировки. Завершение приложения также отзывает все билеты.
    state = request.app.state
    now = monotonic()
    state.folder_tickets = {key: value for key, value in getattr(state, "folder_tickets", {}).items()
                            if value[0] > now}
    return state.folder_tickets


@router.post("/pick-folder")
def choose(request: Request, response: Response, client: Client, body: NoParams):
    if not _dialog.acquire(blocking=False):
        return _error(409, "folder_picker_busy", "Завершите выбор в открытом окне.")
    try:
        selected = pick_folder()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return _error(503, "folder_picker_unavailable",
                      "Не удалось открыть выбор папки. Проверьте доступ к рабочему столу и наличие Tk.")
    finally:
        _dialog.release()
    if selected is None:
        return {"ticket": None, "folder": None}
    root = FilePolicy().require(selected, directory=True)
    if not root.is_dir():
        return _error(422, "folder_unavailable", "Выберите существующую папку.")
    folder = management.folder_name(root)
    original = root.stat()
    ticket = token_urlsafe(32)
    session = request.cookies.get(_COOKIE)
    with _tickets_lock:
        tickets = _tickets(request)
        # Второй выбор в том же браузере не отзывает билет соседней вкладки.
        if not session or not any(value[1] == session for value in tickets.values()):
            session = token_urlsafe(32)
        if len(tickets) >= 64:
            tickets.pop(next(iter(tickets)))
        tickets[ticket] = (monotonic() + _TTL, session, root, original)
    response.set_cookie(_COOKIE, session, path=_PATH, httponly=True, samesite="strict")
    return {"ticket": ticket, "folder": folder}


@router.post("", response_model=Registered)
def register(request: Request, body: Registration, client: Client):
    with _tickets_lock:
        tickets = _tickets(request)
        entry = tickets.get(body.ticket)
        if not entry or entry[1] != request.cookies.get(_COOKIE):
            return _error(409, "folder_ticket_invalid", "Снова выберите папку проекта.")
        _, _, root, original = tickets.pop(body.ticket)
    if not root.is_dir() or not samestat(root.stat(), original):
        return _error(409, "folder_ticket_invalid", "Папка изменилась. Снова выберите её.")
    return management.register(client, root, body.name)


@router.get("/{project_id}", response_model=ProjectDetails)
def details(project_id: UUID, client: Client, params: Annotated[NoParams, Query()]):
    return management.details(client, project_id)


@router.patch("/{project_id}", response_model=ProjectDetails)
def rename(project_id: UUID, body: Rename, client: Client):
    return management.rename(client, project_id, body.name)


@router.post("/{project_id}/index", response_model=IndexResult)
def refresh(project_id: UUID, body: IndexOptions, client: Client):
    return management.refresh(client, project_id, search=body.search)
