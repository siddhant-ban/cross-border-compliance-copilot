"""Initial PostgreSQL 16 schema with all 12 tables, cascades, and indexes.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-08 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "corpus_snapshots",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("snapshot_label", sa.String(length=128), nullable=False),
        sa.Column("snapshot_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "retrieval_profile",
            sa.String(length=32),
            nullable=False,
            server_default="bge_m3",
        ),
        sa.Column("document_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "regulatory_documents",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "corpus_snapshot_id",
            sa.String(length=64),
            sa.ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("doc_id", sa.String(length=64), nullable=False),
        sa.Column("authority", sa.String(length=16), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("source_url", sa.String(length=1024), nullable=False),
        sa.Column("raw_object_key", sa.String(length=512), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("version_tag", sa.String(length=32), nullable=False, server_default="v1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("corpus_snapshot_id", "doc_id", name="uq_reg_doc_snapshot_docid"),
    )
    op.create_index(
        "ix_regulatory_documents_corpus_snapshot_id",
        "regulatory_documents",
        ["corpus_snapshot_id"],
    )

    op.create_table(
        "parent_sections",
        sa.Column("id", sa.String(length=128), primary_key=True),
        sa.Column(
            "corpus_snapshot_id",
            sa.String(length=64),
            sa.ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "regulatory_document_id",
            sa.String(length=64),
            sa.ForeignKey("regulatory_documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("doc_id", sa.String(length=64), nullable=False),
        sa.Column("authority", sa.String(length=16), nullable=False),
        sa.Column("section_id", sa.String(length=128), nullable=False),
        sa.Column("heading_path", JSON_TYPE, nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("page_end", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("markdown_text", sa.Text(), nullable=False),
        sa.UniqueConstraint(
            "corpus_snapshot_id", "doc_id", "section_id", name="uq_parent_snapshot_doc_section"
        ),
    )
    op.create_index(
        "ix_parent_sections_corpus_snapshot_id", "parent_sections", ["corpus_snapshot_id"]
    )
    op.create_index("ix_parent_sections_doc_id", "parent_sections", ["doc_id"])
    op.create_index("ix_parent_sections_section_id", "parent_sections", ["section_id"])

    op.create_table(
        "citation_edges",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "corpus_snapshot_id",
            sa.String(length=64),
            sa.ForeignKey("corpus_snapshots.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source_doc_id", sa.String(length=64), nullable=False),
        sa.Column("source_section_id", sa.String(length=128), nullable=False),
        sa.Column("target_ref", sa.String(length=128), nullable=False),
        sa.Column("target_doc_id", sa.String(length=64), nullable=True),
        sa.Column("target_section_id", sa.String(length=128), nullable=True),
        sa.Column(
            "edge_type",
            sa.String(length=32),
            nullable=False,
            server_default="cross_reference",
        ),
    )
    op.create_index(
        "ix_citation_edges_corpus_snapshot_id", "citation_edges", ["corpus_snapshot_id"]
    )
    op.create_index("ix_citation_edges_target_ref", "citation_edges", ["target_ref"])
    op.create_index(
        "ix_citation_edges_src",
        "citation_edges",
        ["corpus_snapshot_id", "source_doc_id", "source_section_id"],
    )

    op.create_table(
        "audit_sessions",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "title",
            sa.String(length=256),
            nullable=False,
            server_default="Untitled Deal Packet",
        ),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="created"),
        sa.Column("corpus_snapshot_id", sa.String(length=64), nullable=True),
        sa.Column(
            "retrieval_profile",
            sa.String(length=32),
            nullable=False,
            server_default="bge_m3",
        ),
        sa.Column("transaction_profile_json", JSON_TYPE, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "session_documents",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("audit_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("filename", sa.String(length=512), nullable=False),
        sa.Column("document_role", sa.String(length=32), nullable=False, server_default="other"),
        sa.Column(
            "content_type",
            sa.String(length=128),
            nullable=False,
            server_default="application/octet-stream",
        ),
        sa.Column("object_key", sa.String(length=512), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("parsed_markdown", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_session_documents_session_id", "session_documents", ["session_id"])

    op.create_table(
        "jobs",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
        sa.Column("idempotency_key", sa.String(length=256), unique=True, nullable=True),
        sa.Column("payload", JSON_TYPE, nullable=False),
        sa.Column("result", JSON_TYPE, nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"])
    op.create_index("ix_jobs_locked_until", "jobs", ["locked_until"])
    op.create_index("ix_jobs_claimable", "jobs", ["status", "locked_until", "created_at"])

    op.create_table(
        "audit_reports",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("audit_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("job_id", sa.String(length=64), nullable=True),
        sa.Column("corpus_snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("playbook_version", sa.String(length=32), nullable=False),
        sa.Column("retrieval_profile", sa.String(length=32), nullable=False),
        sa.Column("llm_model", sa.String(length=128), nullable=False),
        sa.Column("overall_verdict", sa.String(length=32), nullable=False),
        sa.Column("latencies_json", JSON_TYPE, nullable=False),
        sa.Column("extracted_packet_json", JSON_TYPE, nullable=False),
        sa.Column("disclaimer", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_audit_reports_session_id", "audit_reports", ["session_id"])

    op.create_table(
        "audit_findings",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "report_id",
            sa.String(length=64),
            sa.ForeignKey("audit_reports.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("audit_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("obligation_id", sa.String(length=128), nullable=False),
        sa.Column("authority", sa.String(length=16), nullable=False),
        sa.Column("rule_title", sa.String(length=512), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("remediation", sa.Text(), nullable=True),
        sa.Column("citations_json", JSON_TYPE, nullable=False),
        sa.Column("evidence_facts_json", JSON_TYPE, nullable=False),
        sa.Column("downgrade_reason", sa.String(length=128), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.UniqueConstraint("report_id", "obligation_id", name="uq_finding_report_obligation"),
    )
    op.create_index("ix_audit_findings_report_id", "audit_findings", ["report_id"])
    op.create_index("ix_audit_findings_session_id", "audit_findings", ["session_id"])

    op.create_table(
        "qa_turns",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(length=64),
            sa.ForeignKey("audit_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("citations_json", JSON_TYPE, nullable=False),
        sa.Column("tool_steps_json", JSON_TYPE, nullable=False),
        sa.Column("retrieval_profile", sa.String(length=32), nullable=False),
        sa.Column("llm_model", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_qa_turns_session_id", "qa_turns", ["session_id"])

    op.create_table(
        "eval_runs",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "suite_name",
            sa.String(length=64),
            nullable=False,
            server_default="golden_suite_v1",
        ),
        sa.Column("git_sha", sa.String(length=64), nullable=False),
        sa.Column("dirty_worktree", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("corpus_snapshot_id", sa.String(length=64), nullable=False),
        sa.Column("corpus_snapshot_hash", sa.String(length=64), nullable=False),
        sa.Column("playbook_version", sa.String(length=32), nullable=False),
        sa.Column("retrieval_profile", sa.String(length=32), nullable=False),
        sa.Column("llm_model", sa.String(length=128), nullable=False),
        sa.Column("layer1_metrics_json", JSON_TYPE, nullable=False),
        sa.Column("layer2_metrics_json", JSON_TYPE, nullable=False),
        sa.Column("layer3_metrics_json", JSON_TYPE, nullable=True),
        sa.Column("drift_flip_accuracy", sa.Float(), nullable=True),
        sa.Column("stage_latencies_summary_json", JSON_TYPE, nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost_usd", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "eval_case_results",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "eval_run_id",
            sa.String(length=64),
            sa.ForeignKey("eval_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("case_id", sa.String(length=128), nullable=False),
        sa.Column("language", sa.String(length=8), nullable=False, server_default="en"),
        sa.Column("predicted_verdict", sa.String(length=32), nullable=False),
        sa.Column("expected_verdict", sa.String(length=32), nullable=False),
        sa.Column("false_clearance", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("retrieval_recall_at_5", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("retrieval_recall_at_10", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("xref_completeness", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("citation_verified_rate", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("latencies_json", JSON_TYPE, nullable=False),
        sa.Column("details_json", JSON_TYPE, nullable=False),
    )
    op.create_index("ix_eval_case_results_eval_run_id", "eval_case_results", ["eval_run_id"])
    op.create_index("ix_eval_case_results_case_id", "eval_case_results", ["case_id"])


def downgrade() -> None:
    op.drop_table("eval_case_results")
    op.drop_table("eval_runs")
    op.drop_table("qa_turns")
    op.drop_table("audit_findings")
    op.drop_table("audit_reports")
    op.drop_table("jobs")
    op.drop_table("session_documents")
    op.drop_table("audit_sessions")
    op.drop_table("citation_edges")
    op.drop_table("parent_sections")
    op.drop_table("regulatory_documents")
    op.drop_table("corpus_snapshots")
