"""Синхронные обработчики чтения FastAPI выполняет вне цикла HTTP."""
from __future__ import annotations

import json
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from llm_client import LLMClient
from llm_client.coordination import CoordinationError

from ..schemas import (
    FilePageParams, FileView, MessageParams, MessageView, NoParams, Page, PageParams, Projects, SessionView,
    SourceParams, SourceView, SymbolParams, SymbolView,
)

router = APIRouter(prefix="/api/v1")


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise HTTPException(422)
    return data


async def _client(request: Request) -> LLMClient:
    # Не выбирать последнее значение среди противоречивых идентификаторов.
    params = request.query_params
    if len(params) != len(params.multi_items()) or (params and request.method != "GET"):
        raise HTTPException(422)
    if request.method != "GET":
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            raise HTTPException(422)
        # FastAPI уже прочитал и проверил синтаксис, но обычный JSON-декодер
        # сохраняет только последнее одноимённое поле, в том числе для UUID.
        json.loads(await request.body(), object_pairs_hook=_unique)
    client = request.app.state.client
    if client is None:
        raise HTTPException(503)
    # На прежних версиях SQLite доступны чтение и явно заданный поиск.
    # Даже запись заголовка не должна обходить общий протокол новой схемы.
    if (not request.app.state.writable and request.method != "GET"
            and request.scope["path"] != "/api/v1/search"):
        raise CoordinationError("migration_required")
    return client


Client = Annotated[LLMClient, Depends(_client)]


def _offset_page(items: list, params: PageParams) -> dict:
    # При заполненной странице следующая может быть пустой.
    after = params.after + params.limit if len(items) == params.limit else None
    return {"items": items, "next_after": after}


@router.get("/projects", response_model=Projects)
def projects(client: Client, params: Annotated[NoParams, Query()]):
    return {"items": client.list_projects()}


@router.get("/projects/{project_id}/sessions", response_model=Page[SessionView])
def sessions(client: Client, project_id: UUID, params: Annotated[PageParams, Query()]):
    items = client.list_sessions(project_id, after=params.after, limit=params.limit)
    return _offset_page(items, params)


@router.get("/sessions/{session_id}/messages", response_model=Page[MessageView])
def messages(client: Client, session_id: UUID, params: Annotated[MessageParams, Query()]):
    items = client.list_messages(params.project_id, session_id, after=params.after, limit=params.limit)
    after = items[-1].sequence_number if len(items) == params.limit else None
    return {"items": items, "next_after": after}


@router.get("/projects/{project_id}/files", response_model=Page[FileView])
def files(client: Client, project_id: UUID, params: Annotated[FilePageParams, Query()]):
    items = client._project_files(project_id).list_files(**params.model_dump())
    return _offset_page(items, params)


@router.get("/projects/{project_id}/symbols", response_model=Page[SymbolView])
def symbols(client: Client, project_id: UUID, params: Annotated[SymbolParams, Query()]):
    items = client.list_symbols(project_id, params.file_id, after=params.after, limit=params.limit)
    return _offset_page(items, params)


@router.get("/projects/{project_id}/source", response_model=SourceView)
def source(client: Client, project_id: UUID, params: Annotated[SourceParams, Query()]):
    return client.read_source(project_id, params.file_id,
                              start_line=params.start_line, end_line=params.end_line)
