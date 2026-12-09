"""Isolated deal-packet session manager handling ObjectStore & PostgreSQL lifecycle (RF-2)."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.audit.qa import QaAnswer, QaToolStep
from compliance_copilot.audit.schemas import TransactionProfile
from compliance_copilot.db.models import (
    AuditFindingRow,
    AuditReportRow,
    AuditSessionRow,
    QaTurnRow,
    SessionDocumentRow,
)
from compliance_copilot.domain.models import (
    AuditReport,
    Authority,
    CitationSpan,
    DocumentRole,
    RetrievalProfile,
    RuleFinding,
    StageLatenciesMs,
    VerdictStatus,
)
from compliance_copilot.ports.object_store import ObjectStore


class SessionNotFoundError(LookupError):
    """Raised when an audit session ID does not exist."""


class SessionDocumentSummary(BaseModel):
    id: str
    filename: str
    document_role: DocumentRole
    content_type: str
    object_key: str
    sha256: str
    size_bytes: int
    created_at: datetime


class SessionDetail(BaseModel):
    session_id: str
    title: str
    status: str
    corpus_snapshot_id: str | None = None
    retrieval_profile: RetrievalProfile
    transaction: TransactionProfile
    documents: list[SessionDocumentSummary] = Field(default_factory=list)
    latest_report: AuditReport | None = None
    qa_turns: list[QaAnswer] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


def _cast_finding_source(raw: str) -> Literal["deterministic", "llm_verified", "hybrid"]:
    if raw in ("deterministic", "llm_verified", "hybrid"):
        return raw  # type: ignore[return-value]
    return "deterministic"


def _cast_severity(raw: str) -> Literal["critical", "high", "medium", "low"]:
    if raw in ("critical", "high", "medium", "low"):
        return raw  # type: ignore[return-value]
    return "high"


def _validate_session_id(session_id: str) -> str:
    if not session_id or not session_id.strip():
        raise ValueError("session_id must not be empty or whitespace.")
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        raise ValueError(
            f"Invalid session_id {session_id!r}: path separators and '..' are disallowed."
        )
    return session_id


class SessionManager:
    """Manages isolated deal-packet sessions, ObjectStore uploads, and complete RF-2 purge."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        object_store: ObjectStore,
    ) -> None:
        self._session_factory = session_factory
        self._object_store = object_store

    async def create_session(
        self,
        transaction: TransactionProfile,
        title: str = "Untitled Deal Packet",
        retrieval_profile: RetrievalProfile = RetrievalProfile.BGE_M3,
        corpus_snapshot_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Create a new isolated audit session row and return its session_id."""
        if session_id is not None:
            resolved_id = _validate_session_id(session_id)
        else:
            resolved_id = str(uuid.uuid4())
        now = datetime.now(UTC)

        async with self._session_factory() as session, session.begin():
            session.add(
                AuditSessionRow(
                    id=resolved_id,
                    title=title,
                    status="created",
                    corpus_snapshot_id=corpus_snapshot_id,
                    retrieval_profile=retrieval_profile.value,
                    transaction_profile_json=transaction.model_dump(mode="json"),
                    created_at=now,
                    updated_at=now,
                )
            )
        return resolved_id

    async def upload_document(
        self,
        session_id: str,
        filename: str,
        raw_bytes: bytes,
        document_role: DocumentRole = DocumentRole.OTHER,
        content_type: str = "application/octet-stream",
        parsed_markdown: str | None = None,
        doc_id: str | None = None,
    ) -> SessionDocumentSummary:
        """Upload a deal-packet document under sessions/{session_id}/{doc_id}/{filename}."""
        resolved_doc_id = doc_id or str(uuid.uuid4())
        safe_name = Path(filename).name or "document.bin"
        object_key = f"sessions/{session_id}/{resolved_doc_id}/{safe_name}"
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        now = datetime.now(UTC)

        async with self._session_factory() as session, session.begin():
            sess_row = await session.get(AuditSessionRow, session_id)
            if sess_row is None:
                raise SessionNotFoundError(f"Audit session {session_id!r} not found.")

            await self._object_store.put_bytes(
                object_key,
                raw_bytes,
                content_type=content_type,
            )

            session.add(
                SessionDocumentRow(
                    id=resolved_doc_id,
                    session_id=session_id,
                    filename=safe_name,
                    document_role=document_role.value,
                    content_type=content_type,
                    object_key=object_key,
                    sha256=sha256,
                    size_bytes=len(raw_bytes),
                    parsed_markdown=parsed_markdown,
                    created_at=now,
                )
            )
            sess_row.updated_at = now

        return SessionDocumentSummary(
            id=resolved_doc_id,
            filename=safe_name,
            document_role=document_role,
            content_type=content_type,
            object_key=object_key,
            sha256=sha256,
            size_bytes=len(raw_bytes),
            created_at=now,
        )

    async def get_session_detail(self, session_id: str) -> SessionDetail:
        """Load full session metadata, documents, latest AuditReport, and QaTurns."""
        async with self._session_factory() as session:
            sess_row = await session.get(AuditSessionRow, session_id)
            if sess_row is None:
                raise SessionNotFoundError(f"Audit session {session_id!r} not found.")

            doc_rows = list(
                (
                    await session.scalars(
                        select(SessionDocumentRow)
                        .where(SessionDocumentRow.session_id == session_id)
                        .order_by(SessionDocumentRow.created_at.asc())
                    )
                ).all()
            )
            report_row = await session.scalar(
                select(AuditReportRow)
                .where(AuditReportRow.session_id == session_id)
                .order_by(AuditReportRow.created_at.desc())
                .limit(1)
            )
            finding_rows: list[AuditFindingRow] = []
            if report_row is not None:
                finding_rows = list(
                    (
                        await session.scalars(
                            select(AuditFindingRow)
                            .where(AuditFindingRow.report_id == report_row.id)
                            .order_by(AuditFindingRow.obligation_id.asc())
                        )
                    ).all()
                )
            qa_rows = list(
                (
                    await session.scalars(
                        select(QaTurnRow)
                        .where(QaTurnRow.session_id == session_id)
                        .order_by(QaTurnRow.created_at.asc())
                    )
                ).all()
            )

        documents = [
            SessionDocumentSummary(
                id=d.id,
                filename=d.filename,
                document_role=DocumentRole(d.document_role),
                content_type=d.content_type,
                object_key=d.object_key,
                sha256=d.sha256,
                size_bytes=d.size_bytes,
                created_at=d.created_at,
            )
            for d in doc_rows
        ]

        latest_report: AuditReport | None = None
        if report_row is not None:
            findings = [
                RuleFinding(
                    finding_id=f.id,
                    obligation_id=f.obligation_id,
                    authority=Authority(f.authority),
                    rule_title=f.rule_title,
                    verdict=VerdictStatus(f.verdict),
                    severity=_cast_severity(f.severity),
                    rationale=f.rationale,
                    remediation=f.remediation,
                    citations=[CitationSpan.model_validate(c) for c in f.citations_json],
                    evidence_facts=dict(f.evidence_facts_json),
                    downgrade_reason=f.downgrade_reason,
                    source=_cast_finding_source(f.source),
                )
                for f in finding_rows
            ]
            latest_report = AuditReport(
                report_id=report_row.id,
                session_id=report_row.session_id,
                corpus_snapshot_id=report_row.corpus_snapshot_id,
                playbook_version=report_row.playbook_version,
                retrieval_profile=RetrievalProfile(report_row.retrieval_profile),
                llm_model=report_row.llm_model,
                overall_verdict=VerdictStatus(report_row.overall_verdict),
                findings=findings,
                latencies=StageLatenciesMs.model_validate(report_row.latencies_json),
                disclaimer=report_row.disclaimer,
                created_at=report_row.created_at,
            )

        qa_turns = [
            QaAnswer(
                turn_id=q.id,
                session_id=q.session_id,
                question=q.question,
                answer=q.answer,
                citations=[CitationSpan.model_validate(c) for c in q.citations_json],
                tool_steps=[QaToolStep.model_validate(s) for s in q.tool_steps_json],
                retrieval_profile=RetrievalProfile(q.retrieval_profile),
                llm_model=q.llm_model,
                created_at=q.created_at,
            )
            for q in qa_rows
        ]

        return SessionDetail(
            session_id=sess_row.id,
            title=sess_row.title,
            status=sess_row.status,
            corpus_snapshot_id=sess_row.corpus_snapshot_id,
            retrieval_profile=RetrievalProfile(sess_row.retrieval_profile),
            transaction=TransactionProfile.model_validate(sess_row.transaction_profile_json),
            documents=documents,
            latest_report=latest_report,
            qa_turns=qa_turns,
            created_at=sess_row.created_at,
            updated_at=sess_row.updated_at,
        )

    async def delete_session(self, session_id: str) -> bool:
        """Purge all ObjectStore objects under sessions/{session_id}/ and cascade delete DB rows."""
        _validate_session_id(session_id)
        await self._object_store.delete_prefix(f"sessions/{session_id}/")
        async with self._session_factory() as session, session.begin():
            sess_row = await session.get(AuditSessionRow, session_id)
            if sess_row is None:
                return False
            await session.delete(sess_row)
            return True
