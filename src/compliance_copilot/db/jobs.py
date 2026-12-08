"""PostgreSQL SKIP LOCKED job queue with lease reclamation and idempotent enqueue."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from pydantic import BaseModel
from sqlalchemy import or_, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.db.models import JobRow
from compliance_copilot.domain.models import JobStatus, JobType


class StaleLeaseError(RuntimeError):
    """Raised when a worker attempts to commit or finalize a job after losing its lease."""


class ClaimedJob(BaseModel):
    id: str
    job_type: str
    payload: dict[str, Any]
    attempts: int
    idempotency_key: str | None = None
    locked_until: datetime
    worker_id: str


class PostgresJobQueue:
    """Durable async job queue backed by PostgreSQL FOR UPDATE SKIP LOCKED."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def enqueue(
        self,
        job_type: JobType | str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> str:
        job_type_str = job_type.value if isinstance(job_type, JobType) else str(job_type)
        now = datetime.now(UTC)

        async with self._session_factory() as session:
            if idempotency_key is not None:
                existing = await session.scalar(
                    select(JobRow).where(JobRow.idempotency_key == idempotency_key)
                )
                if existing is not None:
                    return existing.id

            job_id = str(uuid.uuid4())
            row = JobRow(
                id=job_id,
                job_type=job_type_str,
                status=JobStatus.PENDING.value,
                idempotency_key=idempotency_key,
                payload=payload,
                attempts=0,
                max_attempts=max_attempts,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                await session.commit()
                return job_id
            except IntegrityError:
                await session.rollback()
                if idempotency_key is not None:
                    existing_after: JobRow | None = await session.scalar(
                        select(JobRow).where(JobRow.idempotency_key == idempotency_key)
                    )
                    if existing_after is not None:
                        return str(existing_after.id)
                raise

    async def claim_next(self, worker_id: str, lease_seconds: int = 120) -> ClaimedJob | None:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            stmt = (
                select(JobRow)
                .where(
                    JobRow.status.in_([JobStatus.PENDING.value, JobStatus.LEASED.value]),
                    or_(JobRow.locked_until.is_(None), JobRow.locked_until < now),
                    JobRow.attempts < JobRow.max_attempts,
                )
                .order_by(JobRow.created_at.asc())
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            row = await session.scalar(stmt)
            if row is None:
                return None

            locked_until = now + timedelta(seconds=lease_seconds)
            row.status = JobStatus.LEASED.value
            row.worker_id = worker_id
            row.attempts = row.attempts + 1
            row.locked_until = locked_until
            row.updated_at = now

            return ClaimedJob(
                id=row.id,
                job_type=row.job_type,
                payload=dict(row.payload),
                attempts=row.attempts,
                idempotency_key=row.idempotency_key,
                locked_until=locked_until,
                worker_id=worker_id,
            )

    async def complete(
        self,
        job_id: str,
        result: dict[str, Any] | None = None,
        *,
        worker_id: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            stmt = (
                update(JobRow)
                .where(
                    JobRow.id == job_id,
                    JobRow.status == JobStatus.LEASED.value,
                )
                .values(
                    status=JobStatus.COMPLETED.value,
                    result=result,
                    locked_until=None,
                    updated_at=now,
                )
            )
            if worker_id is not None:
                stmt = stmt.where(JobRow.worker_id == worker_id)
            if expected_attempts is not None:
                stmt = stmt.where(JobRow.attempts == expected_attempts)
            res = cast(CursorResult[Any], await session.execute(stmt))
            return res.rowcount == 1

    async def fail(
        self,
        job_id: str,
        error_message: str,
        *,
        worker_id: str | None = None,
        expected_attempts: int | None = None,
    ) -> bool:
        now = datetime.now(UTC)
        async with self._session_factory() as session, session.begin():
            stmt = (
                update(JobRow)
                .where(
                    JobRow.id == job_id,
                    JobRow.status == JobStatus.LEASED.value,
                )
                .values(
                    status=JobStatus.FAILED.value,
                    error_message=error_message,
                    locked_until=None,
                    updated_at=now,
                )
            )
            if worker_id is not None:
                stmt = stmt.where(JobRow.worker_id == worker_id)
            if expected_attempts is not None:
                stmt = stmt.where(JobRow.attempts == expected_attempts)
            res = cast(CursorResult[Any], await session.execute(stmt))
            return res.rowcount == 1
