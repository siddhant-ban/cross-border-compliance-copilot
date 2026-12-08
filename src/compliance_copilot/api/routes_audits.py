"""FastAPI & HTMX routes for isolated deal-packet audits, status polling, Q&A, and RF-2 purge."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.audit.qa import QaAnswer, ScopedQaEngine
from compliance_copilot.audit.schemas import TransactionProfile
from compliance_copilot.audit.session_manager import (
    SessionDetail,
    SessionManager,
    SessionNotFoundError,
)
from compliance_copilot.config import UPL_DISCLAIMER_TEXT, Settings
from compliance_copilot.db.jobs import PostgresJobQueue
from compliance_copilot.db.models import AuditSessionRow, CorpusSnapshotRow
from compliance_copilot.domain.models import JobType, RetrievalProfile
from compliance_copilot.evals.runner import infer_document_role

router = APIRouter()


class SessionSubmitResponse(BaseModel):
    session_id: str
    job_id: str
    status: str


class DeleteSessionResponse(BaseModel):
    session_id: str
    deleted: bool


def _templates(request: Request) -> Jinja2Templates:
    return cast(Jinja2Templates, request.app.state.templates)


def _session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    return cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)


def _session_manager(request: Request) -> SessionManager:
    return cast(SessionManager, request.app.state.session_manager)


def _job_queue(request: Request) -> PostgresJobQueue:
    return cast(PostgresJobQueue, request.app.state.job_queue)


def _qa_engine(request: Request) -> ScopedQaEngine:
    return cast(ScopedQaEngine, request.app.state.qa_engine)


def _settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


async def _resolve_snapshot_id(
    session_factory: async_sessionmaker[AsyncSession],
    explicit: str | None,
) -> str:
    if explicit is not None and explicit.strip() and explicit.strip() != "auto":
        return explicit.strip()
    async with session_factory() as session:
        row = await session.scalar(
            select(CorpusSnapshotRow)
            .where(CorpusSnapshotRow.is_active.is_(True))
            .order_by(CorpusSnapshotRow.created_at.desc())
            .limit(1)
        )
        if row is not None:
            return row.id
    return "snap-v1"


def _render_macro(
    templates: Jinja2Templates,
    macro_name: str,
    *args: Any,
) -> str:
    tmpl = templates.env.get_template("audit_workbench.html")
    mod = tmpl.make_module(
        vars={
            "disclaimer": UPL_DISCLAIMER_TEXT,
            "sessions": [],
            "default_snapshot_id": "snap-v1",
            "active_detail": None,
        }
    )
    fn = getattr(mod, macro_name)
    return str(fn(*args))


@router.get("/", response_class=HTMLResponse)
async def workbench_home(
    request: Request,
    session_id: str | None = None,
) -> HTMLResponse:
    """Render the Audit Workbench UI."""
    sf = _session_factory(request)
    async with sf() as session:
        sessions = list(
            (
                await session.scalars(
                    select(AuditSessionRow).order_by(AuditSessionRow.created_at.desc()).limit(25)
                )
            ).all()
        )
    default_snapshot_id = await _resolve_snapshot_id(sf, None)
    active_detail: SessionDetail | None = None
    if session_id:
        try:
            active_detail = await _session_manager(request).get_session_detail(session_id)
        except SessionNotFoundError:
            active_detail = None

    return _templates(request).TemplateResponse(
        request=request,
        name="audit_workbench.html",
        context={
            "disclaimer": UPL_DISCLAIMER_TEXT,
            "sessions": sessions,
            "default_snapshot_id": default_snapshot_id,
            "active_detail": active_detail,
        },
    )


@router.post("/api/v1/sessions", status_code=status.HTTP_202_ACCEPTED)
async def create_audit_session(
    request: Request,
    files: Annotated[list[UploadFile], File(...)],
    title: Annotated[str, Form()] = "Untitled Deal Packet",
    transaction_profile: Annotated[str | None, Form()] = None,
    transaction_profile_json: Annotated[str | None, Form()] = None,
    direction: Annotated[str, Form()] = "import",
    product_kind: Annotated[str, Form()] = "hybrid",
    origin_country: Annotated[str, Form()] = "US",
    destination_country: Annotated[str, Form()] = "CA",
    cusma_claimed: Annotated[bool, Form()] = False,
    is_us_origin_item: Annotated[bool, Form()] = False,
    end_user_type: Annotated[str, Form()] = "commercial",
    language: Annotated[str, Form()] = "en",
    retrieval_profile: Annotated[RetrievalProfile, Form()] = RetrievalProfile.BGE_M3,
    corpus_snapshot_id: Annotated[str | None, Form()] = None,
) -> Response:
    """Upload an isolated deal packet to ObjectStore and enqueue a packet_audit job."""
    raw_tx_json = transaction_profile or transaction_profile_json
    try:
        if raw_tx_json and raw_tx_json.strip():
            tx = TransactionProfile.model_validate_json(raw_tx_json)
        else:
            tx = TransactionProfile(
                direction=cast(Literal["import", "export"], direction),
                product_kind=cast(Literal["hardware", "software", "hybrid"], product_kind),
                origin_country=origin_country.strip().upper(),
                destination_country=destination_country.strip().upper(),
                cusma_claimed=cusma_claimed,
                is_us_origin_item=is_us_origin_item,
                end_user_type=cast(
                    Literal["commercial", "consumer", "government", "military", "unknown"],
                    end_user_type,
                ),
                language=cast(Literal["en", "fr"], language),
            )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc

    sf = _session_factory(request)
    session_mgr = _session_manager(request)
    job_queue = _job_queue(request)
    snapshot_id = await _resolve_snapshot_id(sf, corpus_snapshot_id)

    session_id = await session_mgr.create_session(
        transaction=tx,
        title=title.strip() or "Untitled Deal Packet",
        retrieval_profile=retrieval_profile,
        corpus_snapshot_id=snapshot_id,
    )

    for upload in files:
        raw_bytes = await upload.read()
        fname = upload.filename or "document.bin"
        role = infer_document_role(fname)
        await session_mgr.upload_document(
            session_id=session_id,
            filename=fname,
            raw_bytes=raw_bytes,
            document_role=role,
            content_type=upload.content_type or "application/octet-stream",
        )

    async with sf() as db_sess, db_sess.begin():
        sess_row = await db_sess.get(AuditSessionRow, session_id)
        if sess_row is not None:
            sess_row.status = "queued"
            sess_row.updated_at = datetime.now(UTC)

    job_id = await job_queue.enqueue(
        job_type=JobType.PACKET_AUDIT,
        payload={
            "session_id": session_id,
            "corpus_snapshot_id": snapshot_id,
            "retrieval_profile": retrieval_profile.value,
        },
        idempotency_key=f"packet_audit:{session_id}",
    )

    if request.headers.get("HX-Request", "").lower() == "true":
        detail = await session_mgr.get_session_detail(session_id)
        html_fragment = _render_macro(
            _templates(request),
            "render_session_status",
            detail,
            UPL_DISCLAIMER_TEXT,
        )
        return HTMLResponse(content=html_fragment, status_code=status.HTTP_202_ACCEPTED)

    payload = SessionSubmitResponse(
        session_id=session_id,
        job_id=job_id,
        status="queued",
    )
    return JSONResponse(
        content=payload.model_dump(mode="json"),
        status_code=status.HTTP_202_ACCEPTED,
    )


@router.get("/api/v1/sessions/{session_id}", response_model=SessionDetail)
async def get_audit_session(request: Request, session_id: str) -> SessionDetail:
    """Fetch isolated deal-packet session metadata, documents, latest report, and Q&A turns."""
    try:
        return await _session_manager(request).get_session_detail(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit session {session_id!r} not found.",
        ) from exc


@router.get("/ui/sessions/{session_id}/status", response_class=HTMLResponse)
async def get_session_status_partial(request: Request, session_id: str) -> HTMLResponse:
    """Render HTMX status partial with 4-state verdict cards and clickable verbatim citations."""
    try:
        detail = await _session_manager(request).get_session_detail(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit session {session_id!r} not found.",
        ) from exc

    html_fragment = _render_macro(
        _templates(request),
        "render_session_status",
        detail,
        UPL_DISCLAIMER_TEXT,
    )
    return HTMLResponse(content=html_fragment, status_code=status.HTTP_200_OK)


@router.post("/api/v1/sessions/{session_id}/qa")
async def ask_session_qa(request: Request, session_id: str) -> Response:
    """Answer a packet-scoped compliance question (max 3 tool steps, verified citations)."""
    content_type = (request.headers.get("content-type") or "").lower()
    question_raw: str = ""
    if "application/json" in content_type:
        try:
            body: Any = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid JSON body.",
            ) from exc
        if isinstance(body, dict):
            question_raw = str(body.get("question") or "")
    else:
        form = await request.form()
        question_raw = str(form.get("question") or "")

    question = question_raw.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Field 'question' must be non-empty.",
        )

    try:
        detail = await _session_manager(request).get_session_detail(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit session {session_id!r} not found.",
        ) from exc

    snapshot_id = await _resolve_snapshot_id(
        _session_factory(request),
        detail.corpus_snapshot_id,
    )
    qa_answer: QaAnswer = await _qa_engine(request).ask(
        session_id=session_id,
        question=question,
        corpus_snapshot_id=snapshot_id,
        profile=detail.retrieval_profile,
    )

    if request.headers.get("HX-Request", "").lower() == "true":
        html_fragment = _render_macro(
            _templates(request),
            "render_qa_turn",
            qa_answer,
        )
        return HTMLResponse(content=html_fragment, status_code=status.HTTP_200_OK)

    return JSONResponse(content=qa_answer.model_dump(mode="json"), status_code=status.HTTP_200_OK)


@router.delete("/api/v1/sessions/{session_id}")
async def delete_audit_session(
    request: Request, session_id: str
) -> Response:
    """Hard-delete an isolated session across ObjectStore and PostgreSQL (RF-2)."""
    deleted = await _session_manager(request).delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audit session {session_id!r} not found.",
        )

    if request.headers.get("HX-Request", "").lower() == "true":
        return HTMLResponse(
            content=(
                '<div class="card"><strong>Session purged.</strong> '
                "All deal-packet files in ObjectStore and PostgreSQL records were deleted."
                "</div>"
            ),
            status_code=status.HTTP_200_OK,
        )

    payload = DeleteSessionResponse(session_id=session_id, deleted=True)
    return JSONResponse(content=payload.model_dump(mode="json"), status_code=status.HTTP_200_OK)
