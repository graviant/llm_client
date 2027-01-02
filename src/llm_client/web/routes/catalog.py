"""Каталог, локальный поиск и отчёты. Не изменяет текущий выбор CLI."""
from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request

from llm_client import InputError, web_support

from ..schemas import (
    FileEstimate, NameInput, PreferenceInput, PreferenceParams, ProjectParams, RenameInput, SearchInput,
    SearchView, SemanticInput, SessionView, StatsParams,
)
from .reading import Client

router = APIRouter(prefix="/api/v1")


@router.post("/files/estimate")
def estimate(client: Client, body: FileEstimate):
    return web_support.estimate_selection(client, **body.model_dump())


@router.post("/projects/{project_id}/sessions", response_model=SessionView, status_code=201)
def create_session(project_id: UUID, body: NameInput, client: Client):
    return client.create_session(project_id, body.title)


@router.patch("/sessions/{session_id}", response_model=SessionView)
def rename_session(session_id: UUID, body: RenameInput, client: Client):
    return client.rename_session(session_id=session_id, **body.model_dump())


@router.get("/profiles")
def profiles(client: Client, params: Annotated[ProjectParams, Query()]):
    return web_support.profiles(client, params.project_id)


@router.get("/prompts")
def prompts(client: Client, params: Annotated[ProjectParams, Query()]):
    return web_support.prompts(client, params.project_id)


@router.get("/preferences")
def preferences(client: Client, params: Annotated[PreferenceParams, Query()]):
    return web_support.preferences(client, params.project_id, params.model)


@router.patch("/preferences")
def remember_preferences(client: Client, body: PreferenceInput):
    update = body.model_dump(exclude={"project_id", "model", "profile_revision"}, exclude_unset=True)
    return web_support.preferences(client, body.project_id, body.model, update=update,
                                   expected_revision=body.profile_revision)


@router.post("/search/prepare-semantic")
def prepare_semantic(client: Client, request: Request, body: SemanticInput):
    if not body.confirmed:
        raise HTTPException(403)
    coordinator = request.app.state.coordinator
    if coordinator is None:
        raise InputError("Недоступно хранение подготовленного запроса")
    prepared = web_support.prepare_semantic(client, **body.model_dump(exclude={"confirmed"}))
    key = coordinator.remember_semantic(prepared, project_id=body.project_id, session_id=body.session_id)
    return {"semantic_id": key}


@router.post("/search", response_model=SearchView)
def search(client: Client, request: Request, body: SearchInput):
    semantic = None
    if body.semantic_id:
        coordinator = request.app.state.coordinator
        if coordinator is None:
            raise InputError("Подготовленный запрос недоступен")
        semantic = coordinator.semantic(body.semantic_id, project_id=body.project_id, session_id=body.session_id)
        if (body.search_mode not in (None, semantic.mode)
                or body.embedding_profile not in (None, semantic.profile.name)
                or body.search_rerank not in (None, semantic.rerank)):
            raise InputError("Условия векторного поиска изменились")
    elif body.search_mode not in (None, "lexical") or body.embedding_profile is not None or body.search_rerank:
        raise InputError("Сначала подготовьте вектор запроса")
    options = body.model_dump(exclude={"semantic_id", "search_mode", "search_rerank", "embedding_profile"})
    result = web_support.search(client, semantic=semantic, **options)
    return {"items": result.hits, "fts_available": result.fts_available,
            "status": "ok" if result.fts_available else "no_fts"}


@router.get("/stats")
def stats(client: Client, params: Annotated[StatsParams, Query()]):
    return web_support.stats(client, **params.model_dump())
