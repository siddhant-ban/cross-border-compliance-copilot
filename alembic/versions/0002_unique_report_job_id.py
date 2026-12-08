"""Add unique constraint uq_audit_report_job_id on audit_reports.job_id.

Revision ID: 0002_unique_report_job_id
Revises: 0001_initial_schema
Create Date: 2026-12-08 18:25:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_unique_report_job_id"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_unique_constraint("uq_audit_report_job_id", "audit_reports", ["job_id"])


def downgrade() -> None:
    op.drop_constraint("uq_audit_report_job_id", "audit_reports", type_="unique")
