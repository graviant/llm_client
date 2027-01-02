"""HTTP-привязки намерения. Права, дедупликация, резерв и переходы принадлежат ядру."""
from __future__ import annotations

from contextlib import suppress
from typing import Annotated
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse

from llm_client import TaskRequest
from llm_client.coordination import CoordinationError
from llm_client.web_support import answer_sources, check_draft, check_scope, export, public_plan
from llm_client.workflow_coord import ChainService

from ..schemas import (
    CancelPreparation, DraftScope, DraftVersion, EditDraft, EventParams, NewDraft, PreviewInput,
    ProjectParams, RequestView, ResumeInput, Snapshot, StatusParams, SubmitInput,
)
from ..subscriptions import subscribe
from .reading import Client

router = APIRouter(prefix="/api/v1")


def _core(request: Request):
    core = request.app.state.coordinator
    if core is None:
        raise CoordinationError("migration_required")
    return core


def _stored(body, checked):
    return {"input": checked.model_dump(mode="json", exclude_unset=True), **body.settings()}


def _draft(data):
    info = dict(data)
    payload = info.pop("payload") or {}
    return {**info, "payload": payload.get("input"), "mode": payload.get("mode"),
            "threshold_nano": payload.get("threshold_nano"), "limit_nano": payload.get("limit_nano")}


@router.post("/drafts", status_code=201)
def create_draft(client: Client, request: Request, body: NewDraft):
    payload = _stored(body, body.checked(body.kind))
    check_draft(client, payload)
    return _draft(_core(request).create_draft(project_id=body.project_id, session_id=body.session_id,
                                              kind=body.kind, payload=payload))


@router.get("/drafts/{draft_id}")
def get_draft(client: Client, request: Request, draft_id: UUID, params: Annotated[DraftScope, Query()]):
    return _draft(_core(request).get_draft(draft_id, **params.model_dump()))


@router.patch("/drafts/{draft_id}")
def edit_draft(client: Client, request: Request, draft_id: UUID, body: EditDraft):
    payload = _stored(body, body.checked(body.kind))
    check_draft(client, payload)
    return _draft(_core(request).edit_draft(draft_id, body.draft_revision, project_id=body.project_id,
                                            session_id=body.session_id, kind=body.kind, payload=payload))


@router.delete("/drafts/{draft_id}")
def discard_draft(client: Client, request: Request, draft_id: UUID, body: DraftVersion):
    return _draft(_core(request).discard_draft(draft_id, **body.model_dump()))


@router.post("/drafts/{draft_id}/cancel-preparation")
def cancel_preparation(client: Client, request: Request, draft_id: UUID, body: CancelPreparation):
    data = _core(request).cancel_preparation(draft_id=draft_id, **body.model_dump())
    if data["status"] == "preparation_cancelled":
        return {**data, "code": "preparation_cancelled"}
    return _snapshot(data)


def _launch(request, kind, body):
    core = _core(request)
    checked = body.checked(kind, launch=True)
    stored = _stored(body, checked)
    submitting = isinstance(body, SubmitInput)
    args = dict(draft_id=body.draft_id, draft_revision=body.draft_revision, **body.settings())
    if submitting:
        args.update(session_revision=body.session_revision, preview_id=body.preview_id,
                    confirmed=body.confirmed)
    if kind != "request":
        if submitting and (body.retry_of or body.unknown_attempt_id):
            raise HTTPException(422)
        service = ChainService(core)
        method = service.submit if submitting else service.preview
        return method(project_id=body.project_id, session_id=body.session_id, kind=kind,
                      operation_id=body.operation_id, payload=stored["input"], **args)

    # Идентификаторы файлов и вектора нельзя разрешать до поиска повтора UUID.
    # В частности, никогда не передаём embedding_profile в TaskRequest автоматически.
    fields = checked.model_dump(exclude={"file_ids", "semantic_id", "embedding_profile", "profile_revision",
                                         "search_mode", "search_rerank"}, exclude_none=True)
    task = TaskRequest(request_id=body.operation_id, project_id=body.project_id,
                       explicit_selection=bool(checked.model_fields_set & {"file_ids", "file_ranges"}),
                       session_id=body.session_id, **fields)
    args.update(file_ids=tuple(checked.file_ids), semantic_id=checked.semantic_id, payload=stored)
    if submitting:
        return core.submit(task, retry_of=body.retry_of, unknown_attempt_id=body.unknown_attempt_id, **args)
    data = core.preview(task, **args)
    plan = public_plan(data.pop("prepared"), data.pop("messages", None))
    return {**data, "plan": plan}


def _snapshot(data):
    result = dict(data)
    if "finish_reason" in result:
        result["finish_reason"] = RequestView.known_finish(result["finish_reason"])
    return result


def _accepted(request, response, resource, data):
    # Приём уже зафиксирован. Уведомление ускоряет доставку, но не является
    # вторым условием приёма и не отменяет последующий обход очереди.
    response.status_code = 200 if data["terminal"] else 202
    dispatcher = request.app.state.dispatcher
    if dispatcher is not None and not data["terminal"]:
        with suppress(Exception):
            dispatcher.notify()
    query = urlencode({"project_id": data["project_id"], "session_id": data["session_id"]})
    path = f"/api/v1/{resource}/{data['operation_id']}"
    return {**_snapshot(data), "status_url": f"{path}?{query}", "events_url": f"{path}/events?{query}"}


def _status(request, client, operation_id, kind, project_id, session_id):
    core = request.app.state.coordinator
    if core is not None and core.available:
        try:
            return _snapshot(core.status(operation_id, kind=kind, project_id=project_id, session_id=session_id))
        except CoordinationError as error:
            if error.code != "legacy":
                raise
    if kind != "request":
        raise HTTPException(404)
    # Записи до миграции доступны на чтение; произвольный отказ координатора
    # не даёт права обратиться к старому интерфейсу в обход владельца.
    old = Snapshot.model_validate(client.get_status(project_id, session_id, operation_id))
    return {**old.model_dump(), "operation_id": operation_id, "kind": kind,
            "status": old.state.status, "terminal": old.state.finished_at is not None}


@router.get("/workflows")
def workflows(client: Client, request: Request, params: Annotated[ProjectParams, Query()]):
    check_scope(client, params.project_id)
    return ChainService(_core(request)).definitions(params.project_id)


@router.get("/requests/{request_id}/export")
def download(client: Client, request: Request, request_id: UUID, params: Annotated[StatusParams, Query()]):
    _status(request, client, request_id, "request", params.project_id, params.session_id)
    text = export(client, request_id, **params.model_dump())
    return Response(text, media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="answer_{request_id}.md"'})


@router.get("/requests/{request_id}/sources")
def sources(client: Client, request: Request, request_id: UUID, params: Annotated[StatusParams, Query()]):
    _status(request, client, request_id, "request", params.project_id, params.session_id)
    return answer_sources(client, request_id, **params.model_dump())


def _register(kind: str, resource: str):
    """Одинаковая область авторизации для снимка, SSE, отмены и команд."""
    prefix = f"/{resource}"
    path = prefix + "/{operation_id}"

    @router.post("/preview" if kind == "request" else prefix + "/preview")
    def preview(client: Client, request: Request, body: PreviewInput):
        return _launch(request, kind, body)

    @router.post(prefix)
    def submit(client: Client, request: Request, response: Response, body: SubmitInput):
        return _accepted(request, response, resource, _launch(request, kind, body))

    @router.get(path)
    def status(client: Client, request: Request, operation_id: UUID, params: Annotated[StatusParams, Query()]):
        cursor = request.app.state.events.cursor(str(operation_id))
        data = _status(request, client, operation_id, kind, params.project_id, params.session_id)
        return {**data, "cursor": cursor}

    @router.get(path + "/events")
    def events(client: Client, request: Request, operation_id: UUID, params: Annotated[EventParams, Query()]):
        data = _status(request, client, operation_id, kind, params.project_id, params.session_id)
        cursor = request.headers.get("last-event-id", params.cursor)
        stream = subscribe(request.app.state.events, str(operation_id), cursor,
                           terminal=data["terminal"], generation=data.get("generation"))
        return StreamingResponse(stream, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @router.post(path + "/cancel")
    def cancel(client: Client, request: Request, operation_id: UUID, body: StatusParams):
        return _snapshot(_core(request).cancel(operation_id, kind=kind, **body.model_dump()))

    if kind == "request":
        return

    @router.post(path + "/resume")
    def resume(client: Client, request: Request, response: Response, operation_id: UUID, body: ResumeInput):
        if (kind == "review") != bool(body.candidate_sha256):
            raise HTTPException(422)
        data = ChainService(_core(request)).resume(
            project_id=body.project_id, session_id=body.session_id, operation_id=operation_id,
            command_id=body.command_id, revision=body.revision, candidate_sha256=body.candidate_sha256,
            kind=kind, unknown_attempt_id=body.attempt_id)
        return _accepted(request, response, resource, data)

    @router.get(path + "/report")
    def report(client: Client, request: Request, operation_id: UUID, params: Annotated[StatusParams, Query()]):
        return ChainService(_core(request)).report(operation_id=operation_id, kind=kind, **params.model_dump())


for _kind in ("request", "workflow", "review"):
    _register(_kind, _kind + "s")
