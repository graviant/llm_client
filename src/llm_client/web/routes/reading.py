"""Синхронные обработчики чтения FastAPI выполняет вне цикла HTTP."""
from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from llm_client import LLMClient

from ..schemas import (
    FileView, MessageParams, MessageView, NoParams, Page, PageParams, Projects, SessionView,
    Snapshot, SourceParams, SourceView, StatusParams, SymbolParams, SymbolView,
)

router = APIRouter(prefix="/api/v1")


async def _client(request: Request) -> LLMClient:
    # Не выбирать последнее значение среди противоречивых идентификаторов.
    params = request.query_params
    if len(params) != len(params.multi_items()):
        raise HTTPException(422)
    client = request.app.state.client
    if client is None:
        raise HTTPException(503)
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


@router.get("/requests/{request_id}", response_model=Snapshot)
def status(client: Client, request_id: UUID, params: Annotated[StatusParams, Query()]):
    return client.get_status(params.project_id, params.session_id, request_id)


@router.get("/projects/{project_id}/files", response_model=Page[FileView])
def files(client: Client, project_id: UUID, params: Annotated[PageParams, Query()]):
    items = client.list_files(project_id, after=params.after, limit=params.limit)
    return _offset_page(items, params)


@router.get("/projects/{project_id}/symbols", response_model=Page[SymbolView])
def symbols(client: Client, project_id: UUID, params: Annotated[SymbolParams, Query()]):
    items = client.list_symbols(project_id, params.file_id, after=params.after, limit=params.limit)
    return _offset_page(items, params)


@router.get("/projects/{project_id}/source", response_model=SourceView)
def source(client: Client, project_id: UUID, params: Annotated[SourceParams, Query()]):
    return client.read_source(project_id, params.file_id,
                              start_line=params.start_line, end_line=params.end_line)
