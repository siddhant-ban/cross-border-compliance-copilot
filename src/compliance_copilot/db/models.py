"""Dialect-portable SQLAlchemy ORM models for all 12 PostgreSQL 16 tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from compliance_copilot.db.session import Base

JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


class TZDateTime(TypeDecorator[datetime]):
    """Timezone-aware DateTime preserving UTC tzinfo across PostgreSQL and SQLite."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class CorpusSnapshotRow(Base):
    __tablename__ = "corpus_snapshots"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    snapshot_label: Mapped[str] = mapped_column(String(128), nullable=False)
    snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    retrieval_profile: Mapped[str] = mapped_column(String(32), nullable=False, default="bge_m3")
    document_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)

    documents: Mapped[list[RegulatoryDocumentRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    parent_sections: Mapped[list[ParentSectionRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    citation_edges: Mapped[list[CitationEdgeRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class RegulatoryDocumentRow(Base):
    __tablename__ = "regulatory_documents"
    __table_args__ = (
        UniqueConstraint("corpus_snapshot_id", "doc_id", name="uq_reg_doc_snapshot_docid"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    corpus_snapshot_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False)
    authority: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    source_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    raw_object_key: Mapped[str] = mapped_column(String(512), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    version_tag: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)

    parent_sections: Mapped[list[ParentSectionRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class ParentSectionRow(Base):
    __tablename__ = "parent_sections"
    __table_args__ = (
        UniqueConstraint(
            "corpus_snapshot_id", "doc_id", "section_id", name="uq_parent_snapshot_doc_section"
        ),
    )

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    corpus_snapshot_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    regulatory_document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("regulatory_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    authority: Mapped[str] = mapped_column(String(16), nullable=False)
    section_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    heading_path: Mapped[list[str]] = mapped_column(JSON_TYPE, nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    markdown_text: Mapped[str] = mapped_column(Text, nullable=False)


class CitationEdgeRow(Base):
    __tablename__ = "citation_edges"
    __table_args__ = (
        Index("ix_citation_edges_src", "corpus_snapshot_id", "source_doc_id", "source_section_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    corpus_snapshot_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_doc_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_section_id: Mapped[str] = mapped_column(String(128), nullable=False)
    target_ref: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    target_doc_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_section_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    edge_type: Mapped[str] = mapped_column(String(32), nullable=False, default="cross_reference")


class AuditSessionRow(Base):
    __tablename__ = "audit_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False, default="Untitled Deal Packet")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="created")
    corpus_snapshot_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    retrieval_profile: Mapped[str] = mapped_column(String(32), nullable=False, default="bge_m3")
    transaction_profile_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)

    documents: Mapped[list[SessionDocumentRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    reports: Mapped[list[AuditReportRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    findings: Mapped[list[AuditFindingRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )
    qa_turns: Mapped[list[QaTurnRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class SessionDocumentRow(Base):
    __tablename__ = "session_documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("audit_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    document_role: Mapped[str] = mapped_column(String(32), nullable=False, default="other")
    content_type: Mapped[str] = mapped_column(
        String(128), nullable=False, default="application/octet-stream"
    )
    object_key: Mapped[str] = mapped_column(String(512), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    parsed_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)


class JobRow(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_claimable", "status", "locked_until", "created_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(256), unique=True, nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON_TYPE, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    locked_until: Mapped[datetime | None] = mapped_column(TZDateTime(), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)


class AuditReportRow(Base):
    __tablename__ = "audit_reports"
    __table_args__ = (UniqueConstraint("job_id", name="uq_audit_report_job_id"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("audit_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    corpus_snapshot_id: Mapped[str] = mapped_column(String(64), nullable=False)
    playbook_version: Mapped[str] = mapped_column(String(32), nullable=False)
    retrieval_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    llm_model: Mapped[str] = mapped_column(String(128), nullable=False)
    overall_verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    latencies_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    extracted_packet_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)

    findings: Mapped[list[AuditFindingRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class AuditFindingRow(Base):
    __tablename__ = "audit_findings"
    __table_args__ = (
        UniqueConstraint("report_id", "obligation_id", name="uq_finding_report_obligation"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    report_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("audit_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("audit_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    obligation_id: Mapped[str] = mapped_column(String(128), nullable=False)
    authority: Mapped[str] = mapped_column(String(16), nullable=False)
    rule_title: Mapped[str] = mapped_column(String(512), nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    remediation: Mapped[str | None] = mapped_column(Text, nullable=True)
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON_TYPE, nullable=False)
    evidence_facts_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    downgrade_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)


class QaTurnRow(Base):
    __tablename__ = "qa_turns"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("audit_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON_TYPE, nullable=False)
    tool_steps_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON_TYPE, nullable=False)
    retrieval_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    llm_model: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)


class EvalRunRow(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    suite_name: Mapped[str] = mapped_column(String(64), nullable=False, default="golden_suite_v1")
    git_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    dirty_worktree: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    corpus_snapshot_id: Mapped[str] = mapped_column(String(64), nullable=False)
    corpus_snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    playbook_version: Mapped[str] = mapped_column(String(32), nullable=False)
    retrieval_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    llm_model: Mapped[str] = mapped_column(String(128), nullable=False)
    layer1_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    layer2_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    layer3_metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON_TYPE, nullable=True)
    drift_flip_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    stage_latencies_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(TZDateTime(), nullable=False, default=_utcnow)

    case_results: Mapped[list[EvalCaseResultRow]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True
    )


class EvalCaseResultRow(Base):
    __tablename__ = "eval_case_results"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    eval_run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("eval_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    case_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="en")
    predicted_verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    expected_verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    false_clearance: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retrieval_recall_at_5: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    retrieval_recall_at_10: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    xref_completeness: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    citation_verified_rate: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    latencies_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, nullable=False)
